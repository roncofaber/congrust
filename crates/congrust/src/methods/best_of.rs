use crate::aligner::Aligner;
use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::blocks::refine;
use crate::methods::{
    BranchBoundAlign, BranchBoundPrepared, BranchBoundWorkspace, FrameAlign, FramePrepared,
    FrameWorkspace, HarmonicAlign, HarmonicPrepared, HarmonicWorkspace, IterativeAlign,
    IterativePrepared, PeriodicAlign, PeriodicMethod, PeriodicPrepared, PeriodicWorkspace,
    SphericalAlign, SphericalPrepared, SphericalWorkspace,
};
use crate::{Alignment, Error, Point, Result};

#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AnyAligner {
    Iterative(IterativeAlign),
    Spherical(SphericalAlign),
    Frame(FrameAlign),
    BranchBound(BranchBoundAlign),
    Harmonic(HarmonicAlign),
    Periodic(PeriodicAlign),
}

impl From<PeriodicAlign> for AnyAligner {
    fn from(m: PeriodicAlign) -> Self {
        AnyAligner::Periodic(m)
    }
}

impl From<HarmonicAlign> for AnyAligner {
    fn from(m: HarmonicAlign) -> Self {
        AnyAligner::Harmonic(m)
    }
}

impl From<BranchBoundAlign> for AnyAligner {
    fn from(m: BranchBoundAlign) -> Self {
        AnyAligner::BranchBound(m)
    }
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
    BranchBound(BranchBoundPrepared),
    Harmonic(HarmonicPrepared),
    Periodic(PeriodicPrepared),
}

#[derive(Debug)]
#[non_exhaustive]
pub enum AnyWorkspace {
    Iterative(Box<refine::Workspace>),
    Spherical(Box<SphericalWorkspace>),
    Frame(Box<FrameWorkspace>),
    BranchBound(Box<BranchBoundWorkspace>),
    Harmonic(Box<HarmonicWorkspace>),
    Periodic(Box<PeriodicWorkspace>),
}

impl AnyAligner {
    fn groups(&self) -> &Groups {
        match self {
            AnyAligner::Iterative(m) => m.groups(),
            AnyAligner::Spherical(m) => m.groups(),
            AnyAligner::Frame(m) => m.groups(),
            AnyAligner::BranchBound(m) => m.groups(),
            AnyAligner::Harmonic(m) => m.groups(),
            AnyAligner::Periodic(m) => m.groups(),
        }
    }

    fn cell(&self) -> Option<&Cell> {
        match self {
            AnyAligner::Periodic(m) => Some(m.cell()),
            _ => None,
        }
    }

    fn symmetric(&self) -> bool {
        match self {
            AnyAligner::Iterative(m) => m.symmetric(),
            AnyAligner::Spherical(m) => m.symmetric(),
            AnyAligner::Frame(m) => m.symmetric(),
            AnyAligner::BranchBound(m) => m.symmetric(),
            AnyAligner::Harmonic(m) => m.symmetric(),
            AnyAligner::Periodic(m) => m.symmetric(),
        }
    }

    fn prepare(&self, structure: &[Point]) -> Result<AnyPrepared> {
        Ok(match self {
            AnyAligner::Iterative(m) => AnyPrepared::Iterative(m.prepare(structure)?),
            AnyAligner::Spherical(m) => AnyPrepared::Spherical(m.prepare(structure)?),
            AnyAligner::Frame(m) => AnyPrepared::Frame(m.prepare(structure)?),
            AnyAligner::BranchBound(m) => AnyPrepared::BranchBound(m.prepare(structure)?),
            AnyAligner::Harmonic(m) => AnyPrepared::Harmonic(m.prepare(structure)?),
            AnyAligner::Periodic(m) => AnyPrepared::Periodic(m.prepare(structure)?),
        })
    }

    fn workspace(&self) -> AnyWorkspace {
        match self {
            AnyAligner::Iterative(m) => AnyWorkspace::Iterative(Box::new(m.workspace())),
            AnyAligner::Spherical(m) => AnyWorkspace::Spherical(Box::new(m.workspace())),
            AnyAligner::Frame(m) => AnyWorkspace::Frame(Box::new(m.workspace())),
            AnyAligner::BranchBound(m) => AnyWorkspace::BranchBound(Box::new(m.workspace())),
            AnyAligner::Harmonic(m) => AnyWorkspace::Harmonic(Box::new(m.workspace())),
            AnyAligner::Periodic(m) => AnyWorkspace::Periodic(Box::new(m.workspace())),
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
            (
                AnyAligner::BranchBound(m),
                AnyPrepared::BranchBound(r),
                AnyPrepared::BranchBound(t),
                AnyWorkspace::BranchBound(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyAligner::Harmonic(m),
                AnyPrepared::Harmonic(r),
                AnyPrepared::Harmonic(t),
                AnyWorkspace::Harmonic(w),
            ) => m.align_prepared(r, t, w),
            (
                AnyAligner::Periodic(m),
                AnyPrepared::Periodic(r),
                AnyPrepared::Periodic(t),
                AnyWorkspace::Periodic(w),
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
            AnyAligner::BranchBound(m) => m.align(reference, target),
            AnyAligner::Harmonic(m) => m.align(reference, target),
            AnyAligner::Periodic(m) => m.align(reference, target),
        }
    }

    fn inverts(&self) -> bool {
        match self {
            AnyAligner::Iterative(m) => m.invert,
            AnyAligner::Spherical(m) => m.invert(),
            AnyAligner::Frame(m) => m.invert(),
            AnyAligner::BranchBound(m) => m.invert(),
            AnyAligner::Harmonic(m) => m.invert(),
            AnyAligner::Periodic(m) => m.inverts(),
        }
    }

    /// Whether the member searches lattice symmetry operations; members without that notion count as searching them.
    fn symmetries(&self) -> bool {
        match self {
            AnyAligner::Periodic(m) => m.symmetries(),
            _ => true,
        }
    }

    /// The certificate tolerance `abs_tol + rel_tol * distance` of a member that proves lower bounds.
    fn certificate_tolerance(&self, distance: f64) -> Option<f64> {
        match self {
            AnyAligner::BranchBound(m) => Some(m.abs_tol() + m.rel_tol() * distance),
            AnyAligner::Periodic(m) => (m.method() == PeriodicMethod::BranchBound)
                .then(|| m.abs_tol() + m.rel_tol() * distance),
            _ => None,
        }
    }
}

/// Runs every member in order and keeps the lowest distance, the earlier member on exact ties. A lower bound proven by a member holds for every member's alignments only if its search covers them, so a bound of a member that does not search mirror images is ignored when any member inverts, and a periodic member that does not search lattice symmetry operations is ignored when another periodic member does. The result keeps the largest valid bound and is certified when that bound is within the tolerance of any member that proved a valid bound, measured at the winning distance. All members must partition the atoms into the same groups.
#[derive(Debug, Clone)]
pub struct BestOf {
    members: Vec<AnyAligner>,
}

impl BestOf {
    pub fn new(members: Vec<AnyAligner>) -> Result<BestOf> {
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

    fn symmetric(&self) -> bool {
        self.members.iter().all(AnyAligner::symmetric)
    }

    fn periodic_cell(&self) -> Option<&Cell> {
        self.members[0].cell()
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
        let mut best = self.members[0].align_prepared(&reference[0], &target[0], &mut ws[0])?;
        let mirrored = self.members.iter().any(AnyAligner::inverts);
        let rotated = self
            .members
            .iter()
            .any(|m| m.cell().is_some() && m.symmetries());
        let covers = |m: &AnyAligner| {
            (m.inverts() || !mirrored) && (m.cell().is_none() || m.symmetries() || !rotated)
        };
        let mut bounds = Vec::new();
        for (i, m) in self.members.iter().enumerate() {
            if i > 0 {
                let a = m.align_prepared(&reference[i], &target[i], &mut ws[i])?;
                if let Some(lb) = a.lower_bound.filter(|_| covers(m)) {
                    bounds.push((i, lb));
                }
                if a.distance < best.distance {
                    best = a;
                }
            } else if let Some(lb) = best.lower_bound.filter(|_| covers(m)) {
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
mod tests {
    use super::*;
    use crate::methods::BranchBoundAlign;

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
    fn periodic_bound_without_symmetries_is_ignored_next_to_a_symmetric_member() {
        use crate::methods::{PeriodicAlign, PeriodicMethod};
        let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
        let groups = Groups::single(4);
        let a = PeriodicAlign::new(cell, groups).unwrap();
        let plain = a.clone().with_method(PeriodicMethod::BranchBound);
        let sym = a.with_symmetries(true).with_invert(false);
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
        let alone = BestOf::new(vec![plain.clone().into()]).unwrap();
        assert!(alone
            .align(&reference, &target)
            .unwrap()
            .lower_bound
            .is_some());
        let both = BestOf::new(vec![plain.into(), sym.into()]).unwrap();
        assert_eq!(both.align(&reference, &target).unwrap().lower_bound, None);
    }

    #[test]
    fn periodic_bound_without_mirror_images_is_ignored_next_to_an_inverting_member() {
        use crate::methods::{PeriodicAlign, PeriodicMethod};
        let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
        let a = PeriodicAlign::new(cell, Groups::single(4))
            .unwrap()
            .with_symmetries(true);
        let proper = a
            .clone()
            .with_method(PeriodicMethod::BranchBound)
            .with_invert(false);
        let mirrored = a.with_invert(true);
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
        let alone = BestOf::new(vec![proper.clone().into()]).unwrap();
        assert!(alone
            .align(&reference, &target)
            .unwrap()
            .lower_bound
            .is_some());
        let both = BestOf::new(vec![proper.into(), mirrored.into()]).unwrap();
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
        let members: Vec<AnyAligner> = vec![
            SphericalAlign::new(groups.clone(), 0.8, 8).unwrap().into(),
            BranchBoundAlign::new(groups).into(),
        ];
        let best = BestOf::new(members).unwrap();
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
        let bound = BranchBoundAlign::new(groups.clone())
            .with_rel_tol(0.1)
            .unwrap();
        let alone = bound.align(&reference, &target).unwrap();
        assert!(alone.distance > 1e-3 && alone.certified, "{alone:?}");
        let members: Vec<AnyAligner> = vec![
            SphericalAlign::new(groups, 0.8, 8).unwrap().into(),
            bound.into(),
        ];
        let result = BestOf::new(members)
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
            BranchBoundAlign::new(groups.clone())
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
        let best = BestOf::new(vec![make(2000, 0.0).into(), make(100, loose).into()]).unwrap();
        let result = best.align(&a, &b).unwrap();
        assert_eq!(result.lower_bound, tight.lower_bound);
        assert!(result.certified);
        let neither = BestOf::new(vec![make(2000, 0.0).into(), make(100, 0.0).into()]).unwrap();
        assert!(!neither.align(&a, &b).unwrap().certified);
    }

    #[test]
    fn bound_of_a_non_inverting_member_is_ignored_when_another_member_inverts() {
        let mut reference = octahedron();
        reference[0] = [2.0, 0.5, 0.3];
        reference[2] = [0.2, 1.0, 0.7];
        let target: Vec<Point> = reference.iter().map(|p| [-p[0], -p[1], -p[2]]).collect();
        let groups = Groups::single(6);
        let bound = BranchBoundAlign::new(groups.clone()).with_invert(false);
        let spherical = SphericalAlign::new(groups.clone(), 0.8, 8).unwrap();
        let both: Vec<AnyAligner> = vec![bound.clone().into(), spherical.into()];
        let result = BestOf::new(both)
            .unwrap()
            .align(&reference, &target)
            .unwrap();
        assert!(!result.certified);
        assert!(result.lower_bound.is_none());
        let plain = BestOf::new(vec![
            bound.into(),
            SphericalAlign::new(groups, 0.8, 8)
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
