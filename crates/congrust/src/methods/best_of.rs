use crate::aligner::Aligner;
use crate::blocks::groups::Groups;
use crate::blocks::refine;
use crate::methods::{
    FrameAlign, FramePrepared, FrameWorkspace, IterativeAlign, IterativePrepared, SphericalAlign,
    SphericalPrepared, SphericalWorkspace,
};
use crate::{Alignment, Error, Point, Result};

#[derive(Clone)]
#[non_exhaustive]
pub enum AnyAligner {
    Iterative(IterativeAlign),
    Spherical(SphericalAlign),
    Frame(FrameAlign),
}

impl From<IterativeAlign> for AnyAligner {
    fn from(m: IterativeAlign) -> Self {
        AnyAligner::Iterative(m)
    }
}

impl From<SphericalAlign> for AnyAligner {
    fn from(m: SphericalAlign) -> Self {
        AnyAligner::Spherical(m)
    }
}

impl From<FrameAlign> for AnyAligner {
    fn from(m: FrameAlign) -> Self {
        AnyAligner::Frame(m)
    }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnyPrepared {
    Iterative(IterativePrepared),
    Spherical(SphericalPrepared),
    Frame(FramePrepared),
}

#[non_exhaustive]
pub enum AnyWorkspace {
    Iterative(Box<refine::Workspace>),
    Spherical(Box<SphericalWorkspace>),
    Frame(Box<FrameWorkspace>),
}

impl AnyAligner {
    fn groups(&self) -> &Groups {
        match self {
            AnyAligner::Iterative(m) => m.groups(),
            AnyAligner::Spherical(m) => m.groups(),
            AnyAligner::Frame(m) => m.groups(),
        }
    }

    fn prepare(&self, structure: &[Point]) -> Result<AnyPrepared> {
        Ok(match self {
            AnyAligner::Iterative(m) => AnyPrepared::Iterative(m.prepare(structure)?),
            AnyAligner::Spherical(m) => AnyPrepared::Spherical(m.prepare(structure)?),
            AnyAligner::Frame(m) => AnyPrepared::Frame(m.prepare(structure)?),
        })
    }

    fn workspace(&self) -> AnyWorkspace {
        match self {
            AnyAligner::Iterative(m) => AnyWorkspace::Iterative(Box::new(m.workspace())),
            AnyAligner::Spherical(m) => AnyWorkspace::Spherical(Box::new(m.workspace())),
            AnyAligner::Frame(m) => AnyWorkspace::Frame(Box::new(m.workspace())),
        }
    }

    fn align_prepared(
        &self,
        reference: &AnyPrepared,
        target: &AnyPrepared,
        ws: &mut AnyWorkspace,
    ) -> Result<Alignment> {
        match (self, reference, target, ws) {
            (
                AnyAligner::Iterative(m),
                AnyPrepared::Iterative(r),
                AnyPrepared::Iterative(t),
                AnyWorkspace::Iterative(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyAligner::Spherical(m),
                AnyPrepared::Spherical(r),
                AnyPrepared::Spherical(t),
                AnyWorkspace::Spherical(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyAligner::Frame(m),
                AnyPrepared::Frame(r),
                AnyPrepared::Frame(t),
                AnyWorkspace::Frame(w),
            ) => m.align_prepared(r, t, w),
            _ => Err(Error::InvalidParameter(
                "prepared structure or workspace does not belong to this combinator".into(),
            )),
        }
    }

    pub fn align(&self, reference: &[Point], target: &[Point]) -> Result<Alignment> {
        match self {
            AnyAligner::Iterative(m) => m.align(reference, target),
            AnyAligner::Spherical(m) => m.align(reference, target),
            AnyAligner::Frame(m) => m.align(reference, target),
        }
    }
}

/// Runs every member in order and keeps the lowest distance, the earlier member on exact ties.
#[derive(Clone)]
pub struct BestOf {
    members: Vec<AnyAligner>,
}

impl BestOf {
    pub fn new(members: Vec<AnyAligner>) -> Result<BestOf> {
        let first = members
            .first()
            .ok_or_else(|| Error::InvalidParameter("best-of needs at least one member".into()))?;
        let n_atoms = first.groups().n_atoms();
        for m in &members {
            let found = m.groups().n_atoms();
            if found != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found,
                });
            }
        }
        Ok(BestOf { members })
    }

    pub fn members(&self) -> &[AnyAligner] {
        &self.members
    }
}

impl Aligner for BestOf {
    type Prepared = Vec<AnyPrepared>;
    type Workspace = Vec<AnyWorkspace>;

    fn groups(&self) -> &Groups {
        self.members[0].groups()
    }

    fn prepare(&self, structure: &[Point]) -> Result<Vec<AnyPrepared>> {
        self.members.iter().map(|m| m.prepare(structure)).collect()
    }

    fn workspace(&self) -> Vec<AnyWorkspace> {
        self.members.iter().map(AnyAligner::workspace).collect()
    }

    fn align_prepared(
        &self,
        reference: &Vec<AnyPrepared>,
        target: &Vec<AnyPrepared>,
        ws: &mut Vec<AnyWorkspace>,
    ) -> Result<Alignment> {
        if reference.len() != self.members.len()
            || target.len() != self.members.len()
            || ws.len() != self.members.len()
        {
            return Err(Error::InvalidParameter(
                "prepared structure or workspace does not belong to this combinator".into(),
            ));
        }
        let mut best: Option<Alignment> = None;
        for (i, m) in self.members.iter().enumerate() {
            let a = m.align_prepared(&reference[i], &target[i], &mut ws[i])?;
            if best.as_ref().is_none_or(|b| a.distance < b.distance) {
                best = Some(a);
            }
        }
        best.ok_or(Error::Empty)
    }
}
