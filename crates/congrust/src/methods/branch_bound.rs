use crate::aligner::{builders, public_aligner, GroupAligner, Labeled, Recompose};
use crate::alignment::{Method, Source};
use crate::blocks::best_first::{self, Space};
use crate::blocks::bnb_bounds::{
    self, norms, pair_costs, reduce_costs, rotate, upper_bound_rotated, Problem,
};
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::blocks::groups::Groups;
use crate::blocks::refine;
use crate::blocks::rotation::Rotation;
use crate::blocks::rotation_cube::Cube;
use crate::methods::spherical::check_tolerance;
use crate::methods::{
    IterativeKernel, IterativePrepared, SphericalKernel, SphericalPrepared, SphericalWorkspace,
};
use crate::{Alignment, Error, Point, Result};

const SEED_LMAX: usize = 8;
const SEED_SCALE: f64 = 0.8;

/// A cube is pruned only when its bound exceeds the incumbent by more than this relative margin (absolute below a squared distance of 1), so that rounding in the bound cannot discard the cube holding an optimum equal to the incumbent.
const PRUNE_MARGIN: f64 = 1e-10;

/// Where the incumbent comes from before the search starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Seed {
    /// Principal-axes starts and the grid peaks of a spherical alignment.
    Spherical,
    /// Principal-axes starts only.
    Iterative,
    /// The search starts from the best upper bound of the root cubes.
    None,
}

public_aligner! {
    /// Global alignment with a certificate, by branch and bound over the rotation ball.
    BranchBoundAlign(BranchBoundKernel)
}

impl BranchBoundAlign {
    pub fn new() -> Self {
        Self(Labeled::from_kernel(BranchBoundKernel::new(
            Groups::single(0),
        )))
    }

    pub fn invert(&self) -> bool {
        self.0.template().invert()
    }

    pub fn seed(&self) -> Seed {
        self.0.template().seed()
    }

    pub fn strict(&self) -> bool {
        self.0.template().strict()
    }

    pub fn abs_tol(&self) -> f64 {
        self.0.template().abs_tol()
    }

    pub fn rel_tol(&self) -> f64 {
        self.0.template().rel_tol()
    }

    pub fn max_cubes(&self) -> usize {
        self.0.template().max_cubes()
    }

    pub fn max_iter(&self) -> usize {
        self.0.template().max_iter()
    }
}

impl Default for BranchBoundAlign {
    fn default() -> Self {
        Self::new()
    }
}

builders!(BranchBoundAlign;
    plain { with_invert(invert: bool), with_seed(seed: Seed), with_strict(strict: bool) }
    checked { with_abs_tol(abs_tol: f64), with_rel_tol(rel_tol: f64), with_max_cubes(max_cubes: usize), with_max_iter(max_iter: usize) });

impl Recompose for BranchBoundKernel {
    fn recompose(&self, groups: Groups, _cell: Option<&Cell>) -> Result<Self> {
        Ok(BranchBoundKernel {
            iterative: IterativeKernel {
                groups: groups.clone(),
                ..self.iterative.clone()
            },
            spherical: self
                .spherical
                .as_ref()
                .map(|s| s.with_groups(groups.clone()))
                .map_err(Clone::clone),
            groups,
            ..self.clone()
        })
    }
}

/// Global alignment by best-first branch and bound over the rotation ball, with a lower bound that stays valid for every rotation in a cube. The result carries a proven `lower_bound` on the best distance; it is `certified` when that bound is within `abs_tol + rel_tol * distance` of the distance found, and otherwise the search ran out of `max_cubes` bounds.
#[derive(Debug, Clone)]
pub(crate) struct BranchBoundKernel {
    groups: Groups,
    abs_tol: f64,
    rel_tol: f64,
    max_cubes: usize,
    seed: Seed,
    strict: bool,
    iterative: IterativeKernel,
    spherical: Result<SphericalKernel>,
}

impl BranchBoundKernel {
    pub fn new(groups: Groups) -> Self {
        BranchBoundKernel {
            abs_tol: 1e-6,
            rel_tol: 1e-2,
            max_cubes: 200_000,
            seed: Seed::Spherical,
            strict: false,
            iterative: IterativeKernel::new(groups.clone()),
            spherical: SphericalKernel::new(groups.clone(), SEED_SCALE, SEED_LMAX),
            groups,
        }
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.iterative.invert = invert;
        self.spherical = self.spherical.map(|s| s.with_invert(invert));
        self
    }

    pub fn with_abs_tol(mut self, abs_tol: f64) -> Result<Self> {
        check_tolerance("abs_tol", abs_tol)?;
        self.abs_tol = abs_tol;
        Ok(self)
    }

    pub fn with_rel_tol(mut self, rel_tol: f64) -> Result<Self> {
        check_tolerance("rel_tol", rel_tol)?;
        self.rel_tol = rel_tol;
        Ok(self)
    }

    /// The most cube bounds the search computes before it gives up; the root cubes count (two with `invert`, one without).
    pub fn with_max_cubes(mut self, max_cubes: usize) -> Result<Self> {
        if max_cubes == 0 {
            return Err(Error::InvalidParameter(
                "max_cubes must be at least 1".into(),
            ));
        }
        self.max_cubes = max_cubes;
        Ok(self)
    }

    pub fn with_seed(mut self, seed: Seed) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        if max_iter == 0 {
            return Err(Error::InvalidParameter(
                "max_iter must be at least 1".into(),
            ));
        }
        self.iterative.max_iter = max_iter;
        self.spherical = self.spherical.and_then(|s| s.with_max_iter(max_iter));
        Ok(self)
    }

    /// With `strict`, a search that ends without a certificate is an `Error::Incomplete` naming the gap instead of an uncertified result.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn invert(&self) -> bool {
        self.iterative.invert
    }

    pub fn abs_tol(&self) -> f64 {
        self.abs_tol
    }

    pub fn rel_tol(&self) -> f64 {
        self.rel_tol
    }

    pub fn max_cubes(&self) -> usize {
        self.max_cubes
    }

    pub fn seed(&self) -> Seed {
        self.seed
    }

    pub fn strict(&self) -> bool {
        self.strict
    }

    pub fn max_iter(&self) -> usize {
        self.iterative.max_iter
    }

    fn tolerance(&self, distance: f64) -> f64 {
        self.abs_tol + self.rel_tol * distance
    }

    /// Lower bound of `cube` on the squared distance, or `None` when it exceeds the incumbent. The cheap bound screens first; the exact one only runs for cubes that survive it. `ws` must hold the cube's rotation from `rotate`.
    fn bound(
        &self,
        problem: &Problem,
        cube: &Cube,
        incumbent: &Option<Alignment>,
        ws: &mut bnb_bounds::Workspace,
    ) -> Result<Option<f64>> {
        let best = incumbent.as_ref().map_or(f64::INFINITY, |a| a.distance);
        let squared = best * best;
        let threshold = squared + PRUNE_MARGIN * squared.max(1.0);
        pair_costs(problem, cube.delta(), ws);
        let cheap = reduce_costs(problem, false, ws)?;
        if cheap > threshold {
            return Ok(None);
        }
        let exact = reduce_costs(problem, true, ws)?;
        Ok((exact <= threshold).then_some(exact.max(cheap)))
    }

    /// Evaluates the cube center as a feasible alignment and polishes it when it beats the incumbent. Ties keep the incumbent. `ws.bounds` must hold the cube's rotation from `rotate`.
    fn improve(
        &self,
        problem: &Problem,
        rotation: Rotation,
        inverted: bool,
        incumbent: &mut Option<Alignment>,
        ws: &mut BranchBoundWorkspace,
    ) -> Result<()> {
        let value = upper_bound_rotated(problem, &mut ws.bounds)?.sqrt();
        if incumbent
            .as_ref()
            .is_some_and(|best| value >= best.distance)
        {
            return Ok(());
        }
        let polished = refine::iterate(
            problem.a,
            problem.b,
            &self.groups,
            rotation,
            inverted,
            self.iterative.max_iter,
            &mut ws.refine,
        )?;
        if incumbent
            .as_ref()
            .is_none_or(|best| polished.distance < best.distance)
        {
            *incumbent = Some(polished.with_source(Source::BranchBound));
        }
        Ok(())
    }
}

fn sign(inverted: bool) -> f64 {
    if inverted {
        -1.0
    } else {
        1.0
    }
}

struct CubeSpace<'a> {
    method: &'a BranchBoundKernel,
    problem: &'a Problem<'a>,
    incumbent: Option<Alignment>,
    ws: &'a mut BranchBoundWorkspace,
    rotation: Rotation,
}

impl Space for CubeSpace<'_> {
    type Cell = Cube;

    fn roots(&self) -> Vec<(u8, Cube)> {
        let domains = if self.method.iterative.invert { 2 } else { 1 };
        (0..domains).map(|d| (d, Cube::root())).collect()
    }

    fn children(&self, cell: &Cube) -> Vec<Cube> {
        cell.children()
            .into_iter()
            .filter(|child| !child.outside_ball())
            .collect()
    }

    fn enter(&mut self, domain: u8, cell: &Cube) {
        self.rotation = cell.rotation();
        rotate(
            self.problem,
            &self.rotation,
            sign(domain == 1),
            &mut self.ws.bounds,
        );
    }

    fn lower_bound(&mut self, cell: &Cube) -> Result<Option<f64>> {
        self.method
            .bound(self.problem, cell, &self.incumbent, &mut self.ws.bounds)
    }

    fn evaluate_upper(&mut self, domain: u8, _: &Cube) -> Result<()> {
        self.method.improve(
            self.problem,
            self.rotation,
            domain == 1,
            &mut self.incumbent,
            self.ws,
        )
    }

    fn incumbent_distance(&self) -> f64 {
        self.incumbent
            .as_ref()
            .map_or(f64::INFINITY, |a| a.distance)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BranchBoundPrepared {
    centered: Vec<Point>,
    centroid: Point,
    norms: Vec<f64>,
    iterative: Option<IterativePrepared>,
    spherical: Option<SphericalPrepared>,
}

#[derive(Debug)]
pub(crate) struct BranchBoundWorkspace {
    bounds: bnb_bounds::Workspace,
    refine: refine::Workspace,
    spherical: Option<SphericalWorkspace>,
}

impl GroupAligner for BranchBoundKernel {
    fn weights_unsupported(&self) -> Option<&'static str> {
        Some("BranchBoundAlign")
    }

    type Prepared = BranchBoundPrepared;
    type Workspace = BranchBoundWorkspace;

    fn producer(&self) -> Method {
        Method::BranchBoundAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<BranchBoundPrepared> {
        if structure.len() != self.groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: self.groups.n_atoms(),
                found: structure.len(),
            });
        }
        if structure.is_empty() {
            return Err(Error::Empty);
        }
        check_finite(structure)?;
        let (centered, centroid) = centered(structure);
        check_magnitude(&centered, &centroid)?;
        let spherical = match (self.seed, &self.spherical) {
            (Seed::Spherical, Ok(method)) => Some(method.prepare(structure)?),
            (Seed::Spherical, Err(e)) => return Err(e.clone()),
            _ => None,
        };
        Ok(BranchBoundPrepared {
            norms: norms(&centered),
            iterative: (self.seed != Seed::None)
                .then(|| self.iterative.prepare(structure))
                .transpose()?,
            spherical,
            centered,
            centroid,
        })
    }

    fn workspace(&self) -> BranchBoundWorkspace {
        BranchBoundWorkspace {
            bounds: bnb_bounds::Workspace::default(),
            refine: refine::Workspace::default(),
            spherical: self.spherical.as_ref().ok().map(|m| m.workspace()),
        }
    }

    fn align_prepared(
        &self,
        reference: &BranchBoundPrepared,
        target: &BranchBoundPrepared,
        ws: &mut BranchBoundWorkspace,
    ) -> Result<Alignment> {
        let problem = Problem::new(
            &reference.centered,
            &reference.norms,
            &target.centered,
            &target.norms,
            &self.groups,
        )?;
        let mut incumbent: Option<Alignment> = None;
        if self.seed != Seed::None {
            let (Some(r), Some(t)) = (&reference.iterative, &target.iterative) else {
                return Err(Error::InvalidParameter(
                    "structures were prepared for a different seed".into(),
                ));
            };
            incumbent = Some(self.iterative.align_prepared(r, t, &mut ws.refine)?);
        }
        if self.seed == Seed::Spherical {
            if let (Ok(method), Some(r), Some(t), Some(sws)) = (
                &self.spherical,
                &reference.spherical,
                &target.spherical,
                ws.spherical.as_mut(),
            ) {
                let candidate = method.align_prepared(r, t, sws)?;
                if incumbent
                    .as_ref()
                    .is_none_or(|best| candidate.distance < best.distance)
                {
                    incumbent = Some(candidate);
                }
            } else {
                return Err(Error::InvalidParameter(
                    "structures or workspace were prepared for a different seed".into(),
                ));
            }
        }

        let mut space = CubeSpace {
            method: self,
            problem: &problem,
            incumbent,
            ws,
            rotation: Cube::root().rotation(),
        };
        let outcome = best_first::search(
            &mut space,
            |distance| self.tolerance(distance),
            self.max_cubes,
        )?;
        let incumbent = space.incumbent;

        let best =
            incumbent.ok_or_else(|| Error::Degenerate("the search found no alignment".into()))?;
        let best = best.finish_centered(
            &reference.centered,
            &target.centered,
            reference.centroid,
            target.centroid,
        );
        let (lower, certified) = best_first::certify(
            &outcome,
            best.distance,
            self.tolerance(best.distance),
            self.strict,
        )?;
        Ok(best.with_certificate(lower, certified))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::kabsch::fit_centered;
    use crate::blocks::rotation_cube::from_angle_axis;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::f64::consts::PI;

    fn random_cluster(rng: &mut ChaCha8Rng, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-3.0..3.0)))
            .collect()
    }

    fn two_groups(n: usize) -> Groups {
        let half = (n / 2) as u32;
        Groups::new(vec![(0..half).collect(), (half..n as u32).collect()], n).unwrap()
    }

    fn scrambled_copy(rng: &mut ChaCha8Rng, reference: &[Point], s: f64) -> Vec<Point> {
        let n = reference.len();
        let rotation = from_angle_axis(std::array::from_fn(|_| rng.gen_range(-PI..PI)));
        let mut order: Vec<usize> = (0..n / 2).collect();
        order.shuffle(rng);
        let mut second: Vec<usize> = (n / 2..n).collect();
        second.shuffle(rng);
        order.extend(second);
        order
            .iter()
            .map(|&i| {
                let p = reference[i];
                std::array::from_fn(|k| {
                    s * (0..3).map(|m| rotation[k][m] * p[m]).sum::<f64>() + [4.0, -2.0, 7.0][k]
                })
            })
            .collect()
    }

    fn permutations(items: &mut Vec<u32>, k: usize, out: &mut Vec<Vec<u32>>) {
        if k == items.len() {
            out.push(items.clone());
            return;
        }
        for i in k..items.len() {
            items.swap(k, i);
            permutations(items, k + 1, out);
            items.swap(k, i);
        }
    }

    fn brute_force(a: &[Point], b: &[Point], groups: &Groups) -> f64 {
        let (a, _) = centered(a);
        let (b, _) = centered(b);
        let per_group: Vec<Vec<Vec<u32>>> = groups
            .iter()
            .map(|g| {
                let mut all = Vec::new();
                permutations(&mut g.to_vec(), 0, &mut all);
                all
            })
            .collect();
        let mut best = f64::INFINITY;
        let mut choice = vec![0usize; per_group.len()];
        loop {
            let mut perm = vec![0u32; a.len()];
            for (g, members) in groups.iter().enumerate() {
                for (&i, &j) in members.iter().zip(&per_group[g][choice[g]]) {
                    perm[i as usize] = j;
                }
            }
            let matched: Vec<Point> = perm.iter().map(|&j| b[j as usize]).collect();
            for inverted in [false, true] {
                best = best.min(fit_centered(&a, &matched, inverted).1);
            }
            let mut g = 0;
            while g < choice.len() {
                choice[g] += 1;
                if choice[g] < per_group[g].len() {
                    break;
                }
                choice[g] = 0;
                g += 1;
            }
            if g == choice.len() {
                return best;
            }
        }
    }

    #[test]
    fn public_aligner_reports_its_settings() {
        let aligner = BranchBoundAlign::new()
            .with_abs_tol(1e-4)
            .unwrap()
            .with_rel_tol(0.5)
            .unwrap()
            .with_max_cubes(77)
            .unwrap()
            .with_max_iter(9)
            .unwrap()
            .with_seed(Seed::None)
            .with_invert(true)
            .with_strict(true);
        assert_eq!(
            (
                aligner.abs_tol(),
                aligner.rel_tol(),
                aligner.max_cubes(),
                aligner.max_iter()
            ),
            (1e-4, 0.5, 77, 9)
        );
        assert_eq!(
            (aligner.seed(), aligner.invert(), aligner.strict()),
            (Seed::None, true, true)
        );
    }

    #[test]
    fn certifies_exact_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        for s in [1.0, -1.0] {
            let reference = random_cluster(&mut rng, 12);
            let target = scrambled_copy(&mut rng, &reference, s);
            let result = BranchBoundKernel::new(two_groups(12))
                .with_invert(true)
                .align(&reference, &target)
                .unwrap();
            assert!(result.certified);
            assert!(result.distance < 1e-8, "{}", result.distance);
            assert_eq!(result.inverted, s < 0.0);
        }
    }

    #[test]
    fn matches_brute_force_on_small_clusters() {
        for seed in 0..40 {
            let mut rng = ChaCha8Rng::seed_from_u64(1000 + seed);
            let n = rng.gen_range(4..=6);
            let a = random_cluster(&mut rng, n);
            let b = random_cluster(&mut rng, n);
            let groups = two_groups(n);
            let result = BranchBoundKernel::new(groups.clone())
                .with_invert(true)
                .with_rel_tol(2e-2)
                .unwrap()
                .align(&a, &b)
                .unwrap();
            let truth = brute_force(&a, &b, &groups);
            let tol = 1e-6 + 2e-2 * result.distance;
            assert!(result.certified, "seed {seed}: {result:?} truth {truth}");
            assert!(
                result.distance >= truth - 1e-9,
                "seed {seed}: {} truth {truth}",
                result.distance
            );
            assert!(
                result.distance <= truth + tol,
                "seed {seed}: {} vs {truth}",
                result.distance
            );
            assert!(result.lower_bound.unwrap() <= truth + 1e-9, "seed {seed}");
        }
    }

    #[test]
    fn never_worse_than_spherical() {
        let mut rng = ChaCha8Rng::seed_from_u64(62);
        let groups = two_groups(12);
        let spherical = SphericalKernel::new(groups.clone(), SEED_SCALE, SEED_LMAX).unwrap();
        let method = BranchBoundKernel::new(groups).with_max_cubes(2000).unwrap();
        for _ in 0..30 {
            let reference = random_cluster(&mut rng, 12);
            let mut target = scrambled_copy(&mut rng, &reference, 1.0);
            for p in &mut target {
                for x in p.iter_mut() {
                    *x += rng.gen_range(-0.3..0.3);
                }
            }
            let baseline = spherical.align(&reference, &target).unwrap();
            let result = method.align(&reference, &target).unwrap();
            assert!(result.distance <= baseline.distance);
        }
    }

    #[test]
    fn budget_exhaustion_is_visible() {
        let mut rng = ChaCha8Rng::seed_from_u64(63);
        let reference = random_cluster(&mut rng, 12);
        let target = random_cluster(&mut rng, 12);
        let method = BranchBoundKernel::new(two_groups(12))
            .with_max_cubes(3)
            .unwrap();
        let result = method.align(&reference, &target).unwrap();
        assert!(!result.certified);
        assert!(result.lower_bound.unwrap() < result.distance);
        let strict = method.with_strict(true).align(&reference, &target);
        assert!(matches!(strict, Err(Error::Incomplete(_))));
    }

    #[test]
    fn setters_and_inputs_are_validated() {
        let method = BranchBoundKernel::new(Groups::single(3));
        assert!(method.clone().with_abs_tol(-1.0).is_err());
        assert!(method.clone().with_rel_tol(f64::NAN).is_err());
        assert!(method.clone().with_max_cubes(0).is_err());
        assert!(method.clone().with_max_iter(0).is_err());
        let nan = [[0.0; 3], [f64::NAN, 0.0, 0.0], [1.0; 3]];
        assert!(matches!(method.prepare(&nan), Err(Error::NonFinite)));
    }
}
