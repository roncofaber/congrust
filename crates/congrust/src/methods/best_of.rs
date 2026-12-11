use crate::aligner::{public_aligner, GroupAligner, Labelled, Recompose};
use crate::alignment::Method;
use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::blocks::refine;
use crate::methods::{BranchBoundAlign, FrameAlign, IterativeAlign, PeriodicAlign, SphericalAlign};
use crate::methods::{
    BranchBoundKernel, BranchBoundPrepared, BranchBoundWorkspace, FrameKernel, FramePrepared,
    FrameWorkspace, IterativeKernel, IterativePrepared, PeriodicKernel, PeriodicMethod,
    PeriodicPrepared, PeriodicWorkspace, SphericalKernel, SphericalPrepared, SphericalWorkspace,
};
use crate::{Alignment, Error, Point, Result};

#[derive(Debug, Clone)]
#[non_exhaustive]
pub(crate) enum AnyKernel {
    Iterative(IterativeKernel),
    Spherical(SphericalKernel),
    Frame(FrameKernel),
    BranchBound(BranchBoundKernel),
    Periodic(PeriodicKernel),
}

impl From<PeriodicKernel> for AnyKernel {
    fn from(m: PeriodicKernel) -> Self {
        AnyKernel::Periodic(m)
    }
}

impl From<BranchBoundKernel> for AnyKernel {
    fn from(m: BranchBoundKernel) -> Self {
        AnyKernel::BranchBound(m)
    }
}

impl From<IterativeKernel> for AnyKernel {
    fn from(m: IterativeKernel) -> Self {
        AnyKernel::Iterative(m)
    }
}

impl From<SphericalKernel> for AnyKernel {
    fn from(m: SphericalKernel) -> Self {
        AnyKernel::Spherical(m)
    }
}

impl From<FrameKernel> for AnyKernel {
    fn from(m: FrameKernel) -> Self {
        AnyKernel::Frame(m)
    }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub(crate) enum AnyPrepared {
    Iterative(IterativePrepared),
    Spherical(SphericalPrepared),
    Frame(FramePrepared),
    BranchBound(BranchBoundPrepared),
    Periodic(PeriodicPrepared),
}

#[derive(Debug)]
#[non_exhaustive]
pub(crate) enum AnyWorkspace {
    Iterative(Box<refine::Workspace>),
    Spherical(Box<SphericalWorkspace>),
    Frame(Box<FrameWorkspace>),
    BranchBound(Box<BranchBoundWorkspace>),
    Periodic(Box<PeriodicWorkspace>),
}

impl AnyKernel {
    fn aligner(&self) -> AnyAligner {
        match self {
            AnyKernel::Iterative(m) => IterativeAlign(Labelled::from_kernel(m.clone())).into(),
            AnyKernel::Spherical(m) => SphericalAlign(Labelled::from_kernel(m.clone())).into(),
            AnyKernel::Frame(m) => FrameAlign(Labelled::from_kernel(m.clone())).into(),
            AnyKernel::BranchBound(m) => BranchBoundAlign(Labelled::from_kernel(m.clone())).into(),
            AnyKernel::Periodic(m) => PeriodicAlign(Labelled::from_kernel(m.clone())).into(),
        }
    }

    fn groups(&self) -> &Groups {
        match self {
            AnyKernel::Iterative(m) => m.groups(),
            AnyKernel::Spherical(m) => m.groups(),
            AnyKernel::Frame(m) => m.groups(),
            AnyKernel::BranchBound(m) => m.groups(),
            AnyKernel::Periodic(m) => m.groups(),
        }
    }

    fn producer(&self) -> Method {
        match self {
            AnyKernel::Iterative(m) => m.producer(),
            AnyKernel::Spherical(m) => m.producer(),
            AnyKernel::Frame(m) => m.producer(),
            AnyKernel::BranchBound(m) => m.producer(),
            AnyKernel::Periodic(m) => m.producer(),
        }
    }

    fn cell(&self) -> Option<&Cell> {
        match self {
            AnyKernel::Periodic(m) => Some(m.cell()),
            _ => None,
        }
    }

    fn symmetric(&self) -> bool {
        match self {
            AnyKernel::Iterative(m) => m.symmetric(),
            AnyKernel::Spherical(m) => m.symmetric(),
            AnyKernel::Frame(m) => m.symmetric(),
            AnyKernel::BranchBound(m) => m.symmetric(),
            AnyKernel::Periodic(m) => m.symmetric(),
        }
    }

    fn prepare(&self, structure: &[Point]) -> Result<AnyPrepared> {
        Ok(match self {
            AnyKernel::Iterative(m) => AnyPrepared::Iterative(m.prepare(structure)?),
            AnyKernel::Spherical(m) => AnyPrepared::Spherical(m.prepare(structure)?),
            AnyKernel::Frame(m) => AnyPrepared::Frame(m.prepare(structure)?),
            AnyKernel::BranchBound(m) => AnyPrepared::BranchBound(m.prepare(structure)?),
            AnyKernel::Periodic(m) => AnyPrepared::Periodic(m.prepare(structure)?),
        })
    }

    fn workspace(&self) -> AnyWorkspace {
        match self {
            AnyKernel::Iterative(m) => AnyWorkspace::Iterative(Box::new(m.workspace())),
            AnyKernel::Spherical(m) => AnyWorkspace::Spherical(Box::new(m.workspace())),
            AnyKernel::Frame(m) => AnyWorkspace::Frame(Box::new(m.workspace())),
            AnyKernel::BranchBound(m) => AnyWorkspace::BranchBound(Box::new(m.workspace())),
            AnyKernel::Periodic(m) => AnyWorkspace::Periodic(Box::new(m.workspace())),
        }
    }

    fn named(&self, alignment: Alignment) -> Alignment {
        alignment.named(self.producer())
    }

    fn align_prepared(
        &self,
        reference: &AnyPrepared,
        target: &AnyPrepared,
        ws: &mut AnyWorkspace,
    ) -> Result<Alignment> {
        let found = match (self, reference, target, ws) {
            (
                AnyKernel::Iterative(m),
                AnyPrepared::Iterative(r),
                AnyPrepared::Iterative(t),
                AnyWorkspace::Iterative(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyKernel::Spherical(m),
                AnyPrepared::Spherical(r),
                AnyPrepared::Spherical(t),
                AnyWorkspace::Spherical(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyKernel::Frame(m),
                AnyPrepared::Frame(r),
                AnyPrepared::Frame(t),
                AnyWorkspace::Frame(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyKernel::BranchBound(m),
                AnyPrepared::BranchBound(r),
                AnyPrepared::BranchBound(t),
                AnyWorkspace::BranchBound(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyKernel::Periodic(m),
                AnyPrepared::Periodic(r),
                AnyPrepared::Periodic(t),
                AnyWorkspace::Periodic(w),
            ) => m.align_prepared(r, t, w),
            _ => Err(Error::InvalidParameter(
                "prepared structure or workspace does not belong to this combinator".into(),
            )),
        };
        Ok(self.named(found?))
    }

    fn refit_weighted(
        &self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
        found: Alignment,
    ) -> Result<Alignment> {
        let refit = match self {
            AnyKernel::Iterative(m) => m.refit_weighted(reference, target, weights, found),
            AnyKernel::Spherical(m) => m.refit_weighted(reference, target, weights, found),
            AnyKernel::Frame(m) => m.refit_weighted(reference, target, weights, found),
            AnyKernel::BranchBound(m) => m.refit_weighted(reference, target, weights, found),
            AnyKernel::Periodic(m) => m.refit_weighted(reference, target, weights, found),
        };
        Ok(self.named(refit?))
    }

    fn weights_unsupported(&self) -> Option<&'static str> {
        match self {
            AnyKernel::Iterative(m) => m.weights_unsupported(),
            AnyKernel::Spherical(m) => m.weights_unsupported(),
            AnyKernel::Frame(m) => m.weights_unsupported(),
            AnyKernel::BranchBound(m) => m.weights_unsupported(),
            AnyKernel::Periodic(m) => m.weights_unsupported(),
        }
    }

    fn inverts(&self) -> bool {
        match self {
            AnyKernel::Iterative(m) => m.invert,
            AnyKernel::Spherical(m) => m.invert(),
            AnyKernel::Frame(m) => m.invert(),
            AnyKernel::BranchBound(m) => m.invert(),
            AnyKernel::Periodic(m) => m.inverts(),
        }
    }

    /// Whether the member searches lattice symmetry operations; members without that notion count as searching them.
    fn symmetries(&self) -> bool {
        match self {
            AnyKernel::Periodic(m) => m.symmetries(),
            _ => true,
        }
    }

    /// The certificate tolerance `abs_tol + rel_tol * distance` of a member that proves lower bounds.
    fn certificate_tolerance(&self, distance: f64) -> Option<f64> {
        match self {
            AnyKernel::BranchBound(m) => Some(m.abs_tol() + m.rel_tol() * distance),
            AnyKernel::Periodic(m) => (m.method() == PeriodicMethod::BranchBound)
                .then(|| m.abs_tol() + m.rel_tol() * distance),
            _ => None,
        }
    }
}

/// The members of a [`BestOf`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnyAligner {
    Iterative(IterativeAlign),
    Spherical(SphericalAlign),
    Frame(FrameAlign),
    BranchBound(BranchBoundAlign),
    Periodic(PeriodicAlign),
}

macro_rules! any_aligner_from {
    ($($variant:ident($ty:ty)),*) => {$(
        impl From<$ty> for AnyAligner {
            fn from(m: $ty) -> Self {
                AnyAligner::$variant(m)
            }
        }
    )*};
}
any_aligner_from!(
    Iterative(IterativeAlign),
    Spherical(SphericalAlign),
    Frame(FrameAlign),
    BranchBound(BranchBoundAlign),
    Periodic(PeriodicAlign)
);

impl AnyAligner {
    fn kernel(&self) -> AnyKernel {
        match self {
            AnyAligner::Iterative(m) => AnyKernel::Iterative(m.0.template().clone()),
            AnyAligner::Spherical(m) => AnyKernel::Spherical(m.0.template().clone()),
            AnyAligner::Frame(m) => AnyKernel::Frame(m.0.template().clone()),
            AnyAligner::BranchBound(m) => AnyKernel::BranchBound(m.0.template().clone()),
            AnyAligner::Periodic(m) => AnyKernel::Periodic(m.0.template().clone()),
        }
    }

    fn periodic(&self) -> bool {
        matches!(self, AnyAligner::Periodic(_))
    }
}

public_aligner! {
    /// Runs every member and keeps the lowest distance, the earlier member on exact ties; the result names the winning member in `method`.
    BestOf(BestOfKernel)
}

impl BestOf {
    pub fn new(members: Vec<AnyAligner>) -> Result<BestOf> {
        let first = members
            .first()
            .ok_or_else(|| Error::InvalidParameter("best-of needs at least one member".into()))?;
        if members.iter().any(|m| m.periodic() != first.periodic()) {
            return Err(Error::InvalidParameter(
                "best-of cannot mix periodic and non-periodic members".into(),
            ));
        }
        let members = members.iter().map(AnyAligner::kernel).collect();
        Ok(Self(Labelled::from_kernel(BestOfKernel { members })))
    }

    /// The members in the order they run, with the settings they were given.
    pub fn members(&self) -> Vec<AnyAligner> {
        self.0
            .template()
            .members
            .iter()
            .map(AnyKernel::aligner)
            .collect()
    }
}

impl Recompose for AnyKernel {
    fn recompose(&self, groups: Groups, cell: Option<&Cell>) -> Result<Self> {
        Ok(match self {
            AnyKernel::Iterative(m) => AnyKernel::Iterative(m.recompose(groups, cell)?),
            AnyKernel::Spherical(m) => AnyKernel::Spherical(m.recompose(groups, cell)?),
            AnyKernel::Frame(m) => AnyKernel::Frame(m.recompose(groups, cell)?),
            AnyKernel::BranchBound(m) => AnyKernel::BranchBound(m.recompose(groups, cell)?),
            AnyKernel::Periodic(m) => AnyKernel::Periodic(m.recompose(groups, cell)?),
        })
    }
}

impl Recompose for BestOfKernel {
    fn recompose(&self, groups: Groups, cell: Option<&Cell>) -> Result<Self> {
        let members = self
            .members
            .iter()
            .map(|m| m.recompose(groups.clone(), cell))
            .collect::<Result<Vec<_>>>()?;
        BestOfKernel::new(members)
    }
}

/// Runs every member in order and keeps the lowest distance, the earlier member on exact ties. A lower bound proven by a member holds for every member's alignments only if its search covers them, so a bound of a member that does not search mirror images is ignored when any member inverts, and a periodic member that does not search lattice symmetry operations is ignored when another periodic member does. The result keeps the largest valid bound and is certified when that bound is within the tolerance of any member that proved a valid bound, measured at the winning distance. All members must partition the atoms into the same groups.
#[derive(Debug, Clone)]
pub(crate) struct BestOfKernel {
    members: Vec<AnyKernel>,
}

impl BestOfKernel {
    pub fn new(members: Vec<AnyKernel>) -> Result<BestOfKernel> {
        let first = members
            .first()
            .ok_or_else(|| Error::InvalidParameter("best-of needs at least one member".into()))?;
        let expected = first.groups();
        let cell = first.cell();
        for m in &members {
            match (cell, m.cell()) {
                (None, None) => {}
                (Some(a), Some(b)) if a == b => {}
                (Some(_), Some(_)) => {
                    return Err(Error::InvalidParameter(
                        "periodic best-of members must share one cell".into(),
                    ))
                }
                _ => {
                    return Err(Error::InvalidParameter(
                        "best-of cannot mix periodic and non-periodic members".into(),
                    ))
                }
            }
            let found = m.groups();
            if found.n_atoms() != expected.n_atoms() {
                return Err(Error::ShapeMismatch {
                    expected: expected.n_atoms(),
                    found: found.n_atoms(),
                });
            }
            if !found.same_partition(expected) {
                return Err(Error::InvalidGroups(
                    "best-of members must use the same groups".into(),
                ));
            }
        }
        Ok(BestOfKernel { members })
    }

    fn check_prepared(
        &self,
        reference: &[AnyPrepared],
        target: &[AnyPrepared],
        ws: &[AnyWorkspace],
    ) -> Result<()> {
        if reference.len() != self.members.len()
            || target.len() != self.members.len()
            || ws.len() != self.members.len()
        {
            return Err(Error::InvalidParameter(
                "prepared structure or workspace does not belong to this combinator".into(),
            ));
        }
        Ok(())
    }
}

impl BestOfKernel {
    /// Whether the member's search covers the alignments of every member, so that its lower bound holds for the result.
    fn covers(&self, m: &AnyKernel) -> bool {
        let mirrored = self.members.iter().any(AnyKernel::inverts);
        let rotated = self
            .members
            .iter()
            .any(|m| m.cell().is_some() && m.symmetries());
        (m.inverts() || !mirrored) && (m.cell().is_none() || m.symmetries() || !rotated)
    }
}

impl GroupAligner for BestOfKernel {
    type Prepared = Vec<AnyPrepared>;
    type Workspace = Vec<AnyWorkspace>;

    fn groups(&self) -> &Groups {
        self.members[0].groups()
    }

    /// The first member wins every exact tie, so it names the exact-zero diagonal of a pairwise call.
    fn producer(&self) -> Method {
        self.members[0].producer()
    }

    fn named(&self, alignment: Alignment) -> Alignment {
        alignment
    }

    fn symmetric(&self) -> bool {
        self.members.iter().all(AnyKernel::symmetric)
    }

    fn certificate_tolerance(&self, distance: f64) -> Option<f64> {
        self.members
            .iter()
            .filter(|m| self.covers(m))
            .filter_map(|m| m.certificate_tolerance(distance))
            .max_by(f64::total_cmp)
    }

    fn weights_unsupported(&self) -> Option<&'static str> {
        self.members.iter().find_map(AnyKernel::weights_unsupported)
    }

    fn periodic_cell(&self) -> Option<&Cell> {
        self.members[0].cell()
    }

    fn prepare(&self, structure: &[Point]) -> Result<Vec<AnyPrepared>> {
        self.members.iter().map(|m| m.prepare(structure)).collect()
    }

    fn workspace(&self) -> Vec<AnyWorkspace> {
        self.members.iter().map(AnyKernel::workspace).collect()
    }

    /// Refits every member's result under the weights before comparing, so the winner is the best weighted distance, the earlier member on exact ties, and each result is refit with its own member's settings.
    fn align_prepared_weighted(
        &self,
        reference: &Vec<AnyPrepared>,
        target: &Vec<AnyPrepared>,
        reference_points: &[Point],
        target_points: &[Point],
        weights: &[f64],
        ws: &mut Vec<AnyWorkspace>,
    ) -> Result<Alignment> {
        self.check_prepared(reference, target, ws)?;
        let mut best: Option<Alignment> = None;
        for (i, m) in self.members.iter().enumerate() {
            let found = m.align_prepared(&reference[i], &target[i], &mut ws[i])?;
            let a = m.refit_weighted(reference_points, target_points, weights, found)?;
            if best.as_ref().is_none_or(|b| a.distance < b.distance) {
                best = Some(a);
            }
        }
        best.ok_or_else(|| Error::InvalidParameter("best-of needs at least one member".into()))
    }

    fn align_prepared(
        &self,
        reference: &Vec<AnyPrepared>,
        target: &Vec<AnyPrepared>,
        ws: &mut Vec<AnyWorkspace>,
    ) -> Result<Alignment> {
        self.check_prepared(reference, target, ws)?;
        let mut best = self.members[0].align_prepared(&reference[0], &target[0], &mut ws[0])?;
        let mut bounds = Vec::new();
        for (i, m) in self.members.iter().enumerate() {
            if i > 0 {
                let a = m.align_prepared(&reference[i], &target[i], &mut ws[i])?;
                if let Some(lb) = a.lower_bound.filter(|_| self.covers(m)) {
                    bounds.push((i, lb));
                }
                if a.distance < best.distance {
                    best = a;
                }
            } else if let Some(lb) = best.lower_bound.filter(|_| self.covers(m)) {
                bounds.push((0, lb));
            }
        }
        best.lower_bound = None;
        best.certified = false;
        if let Some(lower) = bounds.iter().map(|&(_, lb)| lb).max_by(f64::total_cmp) {
            let distance = best.distance;
            let lower = lower.min(distance);
            let certified = bounds.iter().any(|&(i, _)| {
                self.members[i]
                    .certificate_tolerance(distance)
                    .is_some_and(|tol| distance - lower <= tol)
            });
            best.lower_bound = Some(lower);
            best.certified = certified;
        }
        Ok(best)
    }
}

#[cfg(test)]
impl AnyKernel {
    pub fn align(&self, reference: &[Point], target: &[Point]) -> Result<Alignment> {
        let found = match self {
            AnyKernel::Iterative(m) => m.align(reference, target),
            AnyKernel::Spherical(m) => m.align(reference, target),
            AnyKernel::Frame(m) => m.align(reference, target),
            AnyKernel::BranchBound(m) => m.align(reference, target),
            AnyKernel::Periodic(m) => m.align(reference, target),
        };
        Ok(self.named(found?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::BranchBoundKernel;

    fn octahedron() -> Vec<Point> {
        vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    }

    #[test]
    fn members_returns_the_aligners_with_their_settings() {
        let best = BestOf::new(vec![
            IterativeAlign::new().with_max_iter(7).unwrap().into(),
            BranchBoundAlign::new().with_max_cubes(77).unwrap().into(),
        ])
        .unwrap();
        match best.members().as_slice() {
            [AnyAligner::Iterative(a), AnyAligner::BranchBound(b)] => {
                assert_eq!((a.max_iter(), b.max_cubes()), (7, 77));
            }
            other => panic!("unexpected members {other:?}"),
        }
    }

    #[test]
    fn periodic_bound_without_symmetries_is_ignored_next_to_a_symmetric_member() {
        use crate::methods::{PeriodicKernel, PeriodicMethod};
        let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
        let groups = Groups::single(4);
        let a = PeriodicKernel::new(cell, groups).unwrap();
        let plain = a.clone().with_method(PeriodicMethod::BranchBound);
        let sym = a
            .with_symmetries(true)
            .with_invert(false)
            .with_maps()
            .unwrap();
        let reference = vec![
            [1.0, 1.0, 1.0],
            [3.0, 1.5, 2.0],
            [5.0, 4.0, 1.0],
            [2.0, 6.0, 7.0],
        ];
        let target: Vec<Point> = reference
            .iter()
            .map(|p| [p[1], -p[0] + 9.0, p[2]])
            .collect();
        let alone = BestOfKernel::new(vec![plain.clone().into()]).unwrap();
        assert!(alone
            .align(&reference, &target)
            .unwrap()
            .lower_bound
            .is_some());
        let both = BestOfKernel::new(vec![plain.into(), sym.into()]).unwrap();
        assert_eq!(both.align(&reference, &target).unwrap().lower_bound, None);
    }

    #[test]
    fn periodic_bound_without_mirror_images_is_ignored_next_to_an_inverting_member() {
        use crate::methods::{PeriodicKernel, PeriodicMethod};
        let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
        let a = PeriodicKernel::new(cell, Groups::single(4))
            .unwrap()
            .with_symmetries(true);
        let proper = a
            .clone()
            .with_method(PeriodicMethod::BranchBound)
            .with_invert(false)
            .with_maps()
            .unwrap();
        let mirrored = a.with_invert(true).with_maps().unwrap();
        let reference = vec![
            [1.0, 1.0, 1.0],
            [3.0, 1.5, 2.0],
            [5.0, 4.0, 1.0],
            [2.0, 6.0, 7.0],
        ];
        let target: Vec<Point> = reference
            .iter()
            .map(|p| [p[1], -p[0] + 9.0, p[2]])
            .collect();
        let alone = BestOfKernel::new(vec![proper.clone().into()]).unwrap();
        assert!(alone
            .align(&reference, &target)
            .unwrap()
            .lower_bound
            .is_some());
        let both = BestOfKernel::new(vec![proper.into(), mirrored.into()]).unwrap();
        assert_eq!(both.align(&reference, &target).unwrap().lower_bound, None);
    }

    #[test]
    fn heuristic_member_keeps_the_certificate_of_branch_bound() {
        let reference = octahedron();
        let target: Vec<Point> = [3, 1, 5, 0, 2, 4]
            .iter()
            .map(|&i| {
                let p = reference[i];
                [p[1], -p[0], p[2]]
            })
            .collect();
        let groups = Groups::single(6);
        let members: Vec<AnyKernel> = vec![
            SphericalKernel::new(groups.clone(), 0.8, 8).unwrap().into(),
            BranchBoundKernel::new(groups).into(),
        ];
        let best = BestOfKernel::new(members).unwrap();
        let result = best.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-6);
        assert_ne!(result.source, crate::alignment::Source::BranchBound);
        assert!(result.certified);
        assert!(result.lower_bound.is_some_and(|lb| lb <= result.distance));
    }

    #[test]
    fn tied_heuristic_member_keeps_the_certificate_at_a_nonzero_distance() {
        let reference = octahedron();
        let target: Vec<Point> = [3, 1, 5, 0, 2, 4]
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let p = reference[i];
                let bump = if k == 2 { 0.15 } else { 0.0 };
                [p[1] + bump, -p[0], p[2]]
            })
            .collect();
        let groups = Groups::single(6);
        let bound = BranchBoundKernel::new(groups.clone())
            .with_rel_tol(0.1)
            .unwrap();
        let alone = bound.align(&reference, &target).unwrap();
        assert!(alone.distance > 1e-3 && alone.certified, "{alone:?}");
        let members: Vec<AnyKernel> = vec![
            SphericalKernel::new(groups, 0.8, 8).unwrap().into(),
            bound.into(),
        ];
        let result = BestOfKernel::new(members)
            .unwrap()
            .align(&reference, &target)
            .unwrap();
        assert_ne!(result.source, crate::alignment::Source::BranchBound);
        assert!((result.distance - alone.distance).abs() < 1e-9);
        assert!(result.certified);
        assert!(result.lower_bound.is_some_and(|lb| lb <= result.distance));
    }

    #[test]
    fn certificate_uses_the_combined_bound_against_each_members_tolerance() {
        use crate::methods::Seed;
        let a: Vec<Point> = (0..8)
            .map(|i| {
                let t = f64::from(i);
                [(t * 1.7).sin() * 2.0, (t * 0.9).cos() * 1.5, t * 0.3 - 1.0]
            })
            .collect();
        let b: Vec<Point> = (0..8)
            .map(|i| {
                let t = f64::from(i);
                [(t * 2.3).cos() * 1.8, (t * 1.1).sin() * 2.2, 1.0 - t * 0.25]
            })
            .collect();
        let groups = Groups::single(8);
        let make = |cubes: usize, abs_tol: f64| {
            BranchBoundKernel::new(groups.clone())
                .with_seed(Seed::Iterative)
                .with_max_cubes(cubes)
                .unwrap()
                .with_abs_tol(abs_tol)
                .unwrap()
                .with_rel_tol(0.0)
                .unwrap()
        };
        let tight = make(2000, 0.0).align(&a, &b).unwrap();
        let coarse = make(100, 0.0).align(&a, &b).unwrap();
        let distance = tight.distance.min(coarse.distance);
        let (gap_tight, gap_coarse) = (
            distance - tight.lower_bound.unwrap(),
            distance - coarse.lower_bound.unwrap(),
        );
        assert!(
            0.0 < gap_tight && gap_tight < gap_coarse,
            "{gap_tight} {gap_coarse}"
        );
        let loose = (gap_tight + gap_coarse) / 2.0;
        let best =
            BestOfKernel::new(vec![make(2000, 0.0).into(), make(100, loose).into()]).unwrap();
        let result = best.align(&a, &b).unwrap();
        assert_eq!(result.lower_bound, tight.lower_bound);
        assert!(result.certified);
        let neither =
            BestOfKernel::new(vec![make(2000, 0.0).into(), make(100, 0.0).into()]).unwrap();
        assert!(!neither.align(&a, &b).unwrap().certified);
    }

    #[test]
    fn bound_of_a_non_inverting_member_is_ignored_when_another_member_inverts() {
        let mut reference = octahedron();
        reference[0] = [2.0, 0.5, 0.3];
        reference[2] = [0.2, 1.0, 0.7];
        let target: Vec<Point> = reference.iter().map(|p| [-p[0], -p[1], -p[2]]).collect();
        let groups = Groups::single(6);
        let bound = BranchBoundKernel::new(groups.clone()).with_invert(false);
        let spherical = SphericalKernel::new(groups.clone(), 0.8, 8)
            .unwrap()
            .with_invert(true);
        let both: Vec<AnyKernel> = vec![bound.clone().into(), spherical.into()];
        let result = BestOfKernel::new(both)
            .unwrap()
            .align(&reference, &target)
            .unwrap();
        assert!(!result.certified);
        assert!(result.lower_bound.is_none());
        let plain = BestOfKernel::new(vec![
            bound.into(),
            SphericalKernel::new(groups, 0.8, 8)
                .unwrap()
                .with_invert(false)
                .into(),
        ])
        .unwrap()
        .align(&reference, &target)
        .unwrap();
        assert!(plain.lower_bound.is_some());
    }
}
