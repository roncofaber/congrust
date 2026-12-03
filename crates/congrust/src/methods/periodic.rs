use std::sync::Arc;

use crate::aligner::Aligner;
use crate::alignment::{periodic_transposed, Alignment, Permutation, Source};
use crate::blocks::assignment;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{check_finite, dot, norm};
use crate::blocks::groups::Groups;
use crate::blocks::lattice::{lattice_ops, LatticeOp};
use crate::blocks::structure_factors::{
    overlap_grid, peaks, Factors, Grid3, Layout, Workspace as FftWorkspace,
};
use crate::methods::spherical::check_scale;
use crate::{Error, Point, Result};

const ORTHOGONAL_TOL: f64 = 1e-9;
const MAX_FRACTIONAL: f64 = 1e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeriodicMethod {
    /// Translation peaks of the Gaussian overlap on an FFT grid, each refined by alternating assignment and translation updates.
    Fourier,
    /// Certified search over fractional translations, seeded with the Fourier result.
    BranchBound,
}

/// Alignment of two configurations of one orthorhombic periodic system by a translation, optionally a lattice symmetry operation, and a permutation within groups, minimising the minimum-image distance. The result satisfies `aligned = wrap(s R target + t)[perm]` and is applied with [`PeriodicAlign::apply`], which needs the cell.
#[derive(Debug, Clone)]
pub struct PeriodicAlign {
    cell: Cell,
    groups: Groups,
    method: PeriodicMethod,
    scale: Option<f64>,
    symmetries: bool,
    invert: bool,
    n_peaks: usize,
    max_iter: usize,
    abs_tol: f64,
    rel_tol: f64,
    max_cubes: usize,
    strict: bool,
    ops: Vec<LatticeOp>,
    layout: Arc<Layout>,
}

fn check_orthogonal(cell: &Cell) -> Result<()> {
    let l = cell.lattice();
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        if dot(l[i], l[j]).abs() > ORTHOGONAL_TOL * norm(l[i]) * norm(l[j]) {
            return Err(Error::InvalidParameter(
                "periodic alignment supports orthorhombic cells only".into(),
            ));
        }
    }
    Ok(())
}

fn default_scale(cell: &Cell, n_atoms: usize) -> f64 {
    let volume: f64 = cell.widths().iter().product();
    (volume / n_atoms as f64).cbrt() / 3.0
}

fn check_tolerance(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

fn positive(name: &str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(Error::InvalidParameter(format!(
            "{name} must be at least 1"
        )));
    }
    Ok(())
}

impl PeriodicAlign {
    pub fn new(cell: Cell, groups: Groups) -> Result<Self> {
        check_orthogonal(&cell)?;
        if groups.n_atoms() == 0 {
            return Err(Error::Empty);
        }
        let layout = Layout::new(&cell, default_scale(&cell, groups.n_atoms()))?;
        let mut method = PeriodicAlign {
            ops: Vec::new(),
            cell,
            groups,
            method: PeriodicMethod::Fourier,
            scale: None,
            symmetries: false,
            invert: true,
            n_peaks: 8,
            max_iter: 50,
            abs_tol: 1e-6,
            rel_tol: 1e-3,
            max_cubes: 200_000,
            strict: false,
            layout,
        };
        method.rebuild_ops();
        Ok(method)
    }

    fn rebuild_ops(&mut self) {
        let mut ops = lattice_ops(&self.cell, self.symmetries && self.invert);
        if !self.symmetries {
            ops.truncate(1);
        }
        self.ops = ops;
    }

    pub fn with_method(mut self, method: PeriodicMethod) -> Self {
        self.method = method;
        self
    }

    /// The Gaussian width of the overlap; `None` restores `(V / N)^(1/3) / 3`.
    pub fn with_scale(mut self, scale: Option<f64>) -> Result<Self> {
        let effective = match scale {
            Some(s) => {
                check_scale(s)?;
                s
            }
            None => default_scale(&self.cell, self.groups.n_atoms()),
        };
        self.layout = Layout::new(&self.cell, effective)?;
        self.scale = scale;
        Ok(self)
    }

    pub fn with_symmetries(mut self, symmetries: bool) -> Self {
        self.symmetries = symmetries;
        self.rebuild_ops();
        self
    }

    /// Whether the symmetry operations include inversions; only used with symmetries.
    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self.rebuild_ops();
        self
    }

    /// The translation peaks refined, taken globally across all symmetry operations.
    pub fn with_n_peaks(mut self, n_peaks: usize) -> Result<Self> {
        positive("n_peaks", n_peaks)?;
        self.n_peaks = n_peaks;
        Ok(self)
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        positive("max_iter", max_iter)?;
        self.max_iter = max_iter;
        Ok(self)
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

    pub fn with_max_cubes(mut self, max_cubes: usize) -> Result<Self> {
        positive("max_cubes", max_cubes)?;
        self.max_cubes = max_cubes;
        Ok(self)
    }

    /// With `strict`, a branch-and-bound search that ends without a certificate is an error instead of an uncertified result.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    pub fn method(&self) -> PeriodicMethod {
        self.method
    }

    /// The scale as set; `None` means the default.
    pub fn scale(&self) -> Option<f64> {
        self.scale
    }

    pub fn symmetries(&self) -> bool {
        self.symmetries
    }

    pub fn invert(&self) -> bool {
        self.invert
    }

    pub fn n_peaks(&self) -> usize {
        self.n_peaks
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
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

    pub fn strict(&self) -> bool {
        self.strict
    }

    /// Whether the searched operations include inversions.
    pub(crate) fn inverts(&self) -> bool {
        self.symmetries && self.invert
    }

    /// The target moved into the reference frame by `alignment`: `wrap(s R target + t)[perm]`.
    pub fn apply(&self, alignment: &Alignment, target: &[Point]) -> Result<Vec<Point>> {
        if !alignment.periodic {
            return Err(Error::InvalidParameter(
                "not a periodic alignment; use Alignment::apply".into(),
            ));
        }
        let n = alignment.permutation.0.len();
        if target.len() != n {
            return Err(Error::ShapeMismatch {
                expected: n,
                found: target.len(),
            });
        }
        check_finite(target)?;
        let s = if alignment.inverted { -1.0 } else { 1.0 };
        let r = &alignment.rotation;
        alignment
            .permutation
            .0
            .iter()
            .map(|&j| {
                let Some(p) = target.get(j as usize) else {
                    return Err(Error::InvalidParameter(format!(
                        "permutation index {j} is outside the {} target atoms",
                        target.len()
                    )));
                };
                let moved: Point = std::array::from_fn(|k| {
                    s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2])
                        + alignment.translation[k]
                });
                Ok(self.cell.wrap(moved))
            })
            .collect()
    }

    fn check_range(&self, structure: &[Point]) -> Result<()> {
        let narrowest = self.cell.widths().into_iter().fold(f64::INFINITY, f64::min);
        if structure
            .iter()
            .flatten()
            .any(|x| x.abs() > MAX_FRACTIONAL * narrowest)
        {
            return Err(Error::OutOfRange);
        }
        Ok(())
    }

    /// Assigns each reference atom to a target atom of its group by minimum-image squared distance to the moved target shifted by `t`; fills `ws.perm` and returns the total squared distance.
    fn assign(
        &self,
        reference: &[Point],
        moved: &[Point],
        t: Point,
        ws: &mut PeriodicWorkspace,
    ) -> Result<f64> {
        ws.perm.clear();
        ws.perm.resize(reference.len(), 0);
        let mut total = 0.0;
        for group in self.groups.iter() {
            let k = group.len();
            ws.cost.clear();
            for &i in group {
                for &j in group {
                    let (a, b) = (reference[i as usize], moved[j as usize]);
                    let (d, _) = self.cell.min_image([
                        a[0] - b[0] - t[0],
                        a[1] - b[1] - t[1],
                        a[2] - b[2] - t[2],
                    ]);
                    ws.cost.push(dot(d, d));
                }
            }
            let (chosen, _) = assignment::solve_with(&mut ws.assign, &ws.cost, k, k)?;
            for (row, &col) in chosen.iter().enumerate() {
                ws.perm[group[row] as usize] = group[col as usize];
                total += ws.cost[row * k + col as usize];
            }
        }
        Ok(total)
    }

    /// Alternates assignment and the mean-residual translation update from `t0` until the permutation repeats or `max_iter`; returns the best distance seen with its translation and permutation.
    fn refine(
        &self,
        reference: &[Point],
        moved: &[Point],
        t0: Point,
        ws: &mut PeriodicWorkspace,
    ) -> Result<(f64, Point, Vec<u32>)> {
        let n = reference.len() as f64;
        let mut t = t0;
        let mut best: Option<(f64, Point, Vec<u32>)> = None;
        let mut previous: Vec<u32> = Vec::new();
        for iteration in 0..=self.max_iter {
            let distance = self.assign(reference, moved, t, ws)?.sqrt();
            if best.as_ref().is_none_or(|b| distance < b.0) {
                best = Some((distance, t, ws.perm.clone()));
            }
            if previous == ws.perm || iteration == self.max_iter {
                break;
            }
            let mut sum = [0.0; 3];
            for (i, &j) in ws.perm.iter().enumerate() {
                let (a, b) = (reference[i], moved[j as usize]);
                let (d, _) = self.cell.min_image([
                    a[0] - b[0] - t[0],
                    a[1] - b[1] - t[1],
                    a[2] - b[2] - t[2],
                ]);
                for k in 0..3 {
                    sum[k] += d[k];
                }
            }
            for k in 0..3 {
                t[k] += sum[k] / n;
            }
            std::mem::swap(&mut previous, &mut ws.perm);
        }
        best.ok_or_else(|| Error::Degenerate("the refinement produced no alignment".into()))
    }

    fn fourier(
        &self,
        reference: &PeriodicPrepared,
        target: &PeriodicPrepared,
        ws: &mut PeriodicWorkspace,
    ) -> Result<Alignment> {
        struct Candidate {
            value: f64,
            op: usize,
            index: [usize; 3],
        }
        let mut candidates = Vec::new();
        for (o, op) in self.ops.iter().enumerate() {
            let rotated = ws.rotated.get_or_insert_with(|| target.factors.clone());
            target.factors.rotated_into(&op.m, rotated);
            overlap_grid(&reference.factors, rotated, &mut ws.grid, &mut ws.fft)?;
            for (index, value) in peaks(&ws.grid, self.n_peaks) {
                candidates.push(Candidate {
                    value,
                    op: o,
                    index,
                });
            }
        }
        candidates.sort_by(|a, b| {
            b.value
                .total_cmp(&a.value)
                .then(a.op.cmp(&b.op))
                .then(a.index.cmp(&b.index))
        });
        candidates.truncate(self.n_peaks);

        let lattice = self.cell.lattice();
        let mut best: Option<(Alignment, (usize, usize))> = None;
        let mut moved: Vec<Point> = Vec::with_capacity(target.points.len());
        for (rank, c) in candidates.iter().enumerate() {
            let op = &self.ops[c.op];
            moved.clear();
            moved.extend(target.points.iter().map(|p| {
                std::array::from_fn(|k| {
                    op.s * (op.rotation[k][0] * p[0]
                        + op.rotation[k][1] * p[1]
                        + op.rotation[k][2] * p[2])
                })
            }));
            let f = ws.grid.fractional(c.index);
            let t0: Point = std::array::from_fn(|k| {
                f[0] * lattice[0][k] + f[1] * lattice[1][k] + f[2] * lattice[2][k]
            });
            let (distance, t, perm) = self.refine(&reference.points, &moved, t0, ws)?;
            let key = (c.op, rank);
            if best
                .as_ref()
                .is_none_or(|(b, k)| distance < b.distance || (distance == b.distance && key < *k))
            {
                best = Some((
                    Alignment::new(distance, op.rotation, t, op.s < 0.0, Permutation(perm))
                        .with_source(Source::TranslationPeak { rank: rank as u32 })
                        .with_periodic(true),
                    key,
                ));
            }
        }
        best.map(|(a, _)| a)
            .ok_or_else(|| Error::Degenerate("the overlap grid has no translation peak".into()))
    }
}

#[derive(Debug, Clone)]
pub struct PeriodicPrepared {
    points: Vec<Point>,
    factors: Factors,
}

#[derive(Debug)]
pub struct PeriodicWorkspace {
    fft: FftWorkspace,
    rotated: Option<Factors>,
    grid: Grid3,
    assign: assignment::Workspace,
    cost: Vec<f64>,
    perm: Vec<u32>,
}

impl Aligner for PeriodicAlign {
    type Prepared = PeriodicPrepared;
    type Workspace = PeriodicWorkspace;

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn periodic(&self) -> bool {
        true
    }

    fn prepare(&self, structure: &[Point]) -> Result<PeriodicPrepared> {
        if structure.len() != self.groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: self.groups.n_atoms(),
                found: structure.len(),
            });
        }
        check_finite(structure)?;
        self.check_range(structure)?;
        Ok(PeriodicPrepared {
            points: structure.to_vec(),
            factors: Factors::new(&self.layout, structure, &self.groups)?,
        })
    }

    fn workspace(&self) -> PeriodicWorkspace {
        PeriodicWorkspace {
            fft: FftWorkspace::new(&self.layout),
            rotated: None,
            grid: Grid3::new(&self.layout),
            assign: assignment::Workspace::default(),
            cost: Vec::new(),
            perm: Vec::new(),
        }
    }

    fn align_prepared(
        &self,
        reference: &PeriodicPrepared,
        target: &PeriodicPrepared,
        ws: &mut PeriodicWorkspace,
    ) -> Result<Alignment> {
        match self.method {
            PeriodicMethod::Fourier => self.fourier(reference, target, ws),
            PeriodicMethod::BranchBound => Err(Error::InvalidParameter(
                "branch and bound is not available for periodic alignment yet".into(),
            )),
        }
    }

    fn transposed(&self, forward: &Alignment, _reference: &[Point]) -> Result<Alignment> {
        periodic_transposed(forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{all_pairs, Output, StructureSet};
    use crate::methods::{AnyAligner, BestOf, IterativeAlign};
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn ortho(l: [f64; 3]) -> Cell {
        Cell::new([[l[0], 0.0, 0.0], [0.0, l[1], 0.0], [0.0, 0.0, l[2]]]).unwrap()
    }

    fn two_groups(n: usize) -> Groups {
        let split = (n * 5 / 8) as u32;
        Groups::new(vec![(0..split).collect(), (split..n as u32).collect()], n).unwrap()
    }

    fn random_box(rng: &mut ChaCha8Rng, n: usize, l: [f64; 3]) -> Vec<Point> {
        (0..n)
            .map(|_| std::array::from_fn(|k| rng.gen_range(0.0..l[k])))
            .collect()
    }

    fn shuffled_within_groups(rng: &mut ChaCha8Rng, groups: &Groups) -> Vec<u32> {
        let mut perm = vec![0u32; groups.n_atoms()];
        for group in groups.iter() {
            let mut shuffled = group.to_vec();
            shuffled.shuffle(rng);
            for (&i, &j) in group.iter().zip(&shuffled) {
                perm[i as usize] = j;
            }
        }
        perm
    }

    /// The target for which `wrap(s R target + t)[perm]` is the reference: `target[perm[i]] = s R^T (reference[i] - t)`.
    fn make_target(
        cell: &Cell,
        reference: &[Point],
        op: &LatticeOp,
        t: Point,
        perm: &[u32],
    ) -> Vec<Point> {
        let mut target = vec![[0.0; 3]; reference.len()];
        for (i, p) in reference.iter().enumerate() {
            let d = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
            let q = std::array::from_fn(|k| {
                op.s * (op.rotation[0][k] * d[0]
                    + op.rotation[1][k] * d[1]
                    + op.rotation[2][k] * d[2])
            });
            target[perm[i] as usize] = cell.wrap(q);
        }
        target
    }

    fn identity_op(cell: &Cell) -> LatticeOp {
        lattice_ops(cell, false)[0]
    }

    fn residual(cell: &Cell, a: &[Point], b: &[Point]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let (d, _) = cell.min_image([x[0] - y[0], x[1] - y[1], x[2] - y[2]]);
                dot(d, d)
            })
            .sum::<f64>()
            .sqrt()
    }

    fn recovers(l: [f64; 3], seed: u64, noise: f64) {
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let groups = two_groups(64);
        let reference = random_box(&mut rng, 64, l);
        let perm = shuffled_within_groups(&mut rng, &groups);
        let t = [0.37 * l[0], -0.21 * l[1], 0.44 * l[2]];
        let mut target = make_target(&cell, &reference, &identity_op(&cell), t, &perm);
        let mut noise_norm = 0.0;
        for p in target.iter_mut() {
            for x in p.iter_mut() {
                let e = rng.gen_range(-noise..=noise);
                *x += e;
                noise_norm += e * e;
            }
        }
        let method = PeriodicAlign::new(cell.clone(), groups).unwrap();
        let result = method.align(&reference, &target).unwrap();
        assert!(result.periodic);
        assert_eq!(result.permutation, Permutation(perm));
        assert!(
            result.distance <= noise_norm.sqrt() + 1e-9,
            "{}",
            result.distance
        );
        assert!(!result.inverted);
        let applied = method.apply(&result, &target).unwrap();
        assert!((residual(&cell, &reference, &applied) - result.distance).abs() < 1e-9);
        if noise == 0.0 {
            assert!(result.distance < 1e-9, "{}", result.distance);
        }
    }

    #[test]
    fn recovers_translated_permuted_copy_in_cubic_and_orthorhombic_cells() {
        recovers([10.0; 3], 1, 0.0);
        recovers([9.0, 11.0, 13.0], 2, 0.0);
    }

    #[test]
    fn recovers_noisy_copy() {
        recovers([10.0; 3], 3, 0.06);
        recovers([9.0, 11.0, 13.0], 4, 0.06);
    }

    #[test]
    fn recovers_atoms_on_cell_faces_and_half_cell_translation() {
        let l = [10.0, 12.0, 11.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let groups = two_groups(64);
        let mut reference = random_box(&mut rng, 64, l);
        for (i, p) in reference.iter_mut().take(12).enumerate() {
            p[i % 3] = if i % 2 == 0 { 0.0 } else { l[i % 3] };
        }
        let perm = shuffled_within_groups(&mut rng, &groups);
        let t = [0.5 * l[0] - 1e-3, 0.5 * l[1], -0.5 * l[2] + 1e-3];
        let target = make_target(&cell, &reference, &identity_op(&cell), t, &perm);
        let method = PeriodicAlign::new(cell.clone(), groups).unwrap();
        let result = method.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-9, "{}", result.distance);
        assert_eq!(result.permutation, Permutation(perm));
    }

    fn first_op(cell: &Cell, improper: bool) -> LatticeOp {
        let ops = lattice_ops(cell, true);
        *ops.iter()
            .skip(1)
            .find(|op| (op.s < 0.0) == improper)
            .unwrap()
    }

    fn first_asymmetric_op(cell: &Cell, improper: bool) -> LatticeOp {
        *lattice_ops(cell, true)
            .iter()
            .find(|op| {
                let r = op.rotation;
                (op.s < 0.0) == improper && (0..3).any(|i| (0..3).any(|j| r[i][j] != r[j][i]))
            })
            .unwrap()
    }

    #[test]
    fn symmetry_images_are_recovered_only_with_symmetries() {
        for l in [[10.0; 3], [9.0, 11.0, 13.0]] {
            for improper in [false, true] {
                let cell = ortho(l);
                let op = first_op(&cell, improper);
                let mut rng = ChaCha8Rng::seed_from_u64(6);
                let groups = two_groups(64);
                let reference = random_box(&mut rng, 64, l);
                let perm = shuffled_within_groups(&mut rng, &groups);
                let target = make_target(&cell, &reference, &op, [1.3, 2.1, -0.7], &perm);
                let off = PeriodicAlign::new(cell.clone(), groups.clone()).unwrap();
                let found_off = off.align(&reference, &target).unwrap();
                assert!(found_off.distance > 1.0, "{}", found_off.distance);
                let on = off.clone().with_symmetries(true);
                let found = on.align(&reference, &target).unwrap();
                assert!(found.distance < 1e-9, "{}", found.distance);
                assert_eq!(found.rotation, op.rotation);
                assert_eq!(found.inverted, improper);
                assert_eq!(found.permutation, Permutation(perm));
                let no_mirror = on.with_invert(false).align(&reference, &target).unwrap();
                assert_eq!(no_mirror.distance < 1e-9, !improper);
            }
        }
    }

    fn batch(seed: u64) -> (PeriodicAlign, Vec<Point>) {
        batch_with(seed, false)
    }

    fn batch_with(seed: u64, symmetric: bool) -> (PeriodicAlign, Vec<Point>) {
        let l = if symmetric {
            [10.0; 3]
        } else {
            [9.0, 11.0, 13.0]
        };
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let groups = two_groups(32);
        let base = random_box(&mut rng, 32, l);
        let mut all = Vec::new();
        for k in 0..4 {
            let perm = shuffled_within_groups(&mut rng, &groups);
            let t = [
                rng.gen_range(0.0..l[0]),
                rng.gen_range(0.0..l[1]),
                rng.gen_range(0.0..l[2]),
            ];
            let op = match (symmetric, k) {
                (true, 1) => first_asymmetric_op(&cell, true),
                (true, 2) => first_asymmetric_op(&cell, false),
                _ => identity_op(&cell),
            };
            let mut s = make_target(&cell, &base, &op, t, &perm);
            for p in s.iter_mut() {
                for x in p.iter_mut() {
                    *x += 0.01 * f64::from(k) * rng.gen_range(-1.0..1.0);
                }
            }
            all.extend(s);
        }
        let method = PeriodicAlign::new(cell, groups)
            .unwrap()
            .with_symmetries(symmetric);
        (method, all)
    }

    fn check_all_pairs<A: Aligner>(m: &A, method: &PeriodicAlign, all: &[Point]) {
        let set = StructureSet::new(all, 32).unwrap();
        let one = all_pairs(m, &set, Output::Full, Some(1)).unwrap();
        let many = all_pairs(m, &set, Output::Full, Some(4)).unwrap();
        assert_eq!(one, many);
        assert!(one.periodic);
        let n = set.len();
        for i in 0..n {
            assert_eq!(one.translation[i * n + i], [0.0; 3]);
            for j in 0..n {
                let k = i * n + j;
                let alignment = Alignment::new(
                    one.distance[k],
                    one.rotation[k],
                    one.translation[k],
                    one.inverted[k],
                    Permutation(one.permutation[k * 32..(k + 1) * 32].to_vec()),
                )
                .with_periodic(one.periodic);
                let applied = method.apply(&alignment, set.get(j)).unwrap();
                let direct = residual(method.cell(), set.get(i), &applied);
                assert!((direct - one.distance[k]).abs() < 1e-8, "{i} {j}");
                assert!(one.distance[k] < 0.5, "{i} {j} {}", one.distance[k]);
                assert!((one.distance[k] - one.distance[j * n + i]).abs() < 1e-12);
            }
        }
        assert!(one.inverted.iter().any(|&x| x));
    }

    #[test]
    fn all_pairs_transposes_consistently_and_is_thread_independent() {
        let (method, all) = batch_with(8, true);
        check_all_pairs(&method, &method, &all);
    }

    #[test]
    fn best_of_periodic_members_transposes_in_all_pairs() {
        let (method, all) = batch_with(8, true);
        let members: Vec<AnyAligner> = vec![
            method.clone().into(),
            method.clone().with_n_peaks(4).unwrap().into(),
        ];
        let best = BestOf::new(members).unwrap();
        check_all_pairs(&best, &method, &all);
    }

    #[test]
    fn generic_apply_on_a_periodic_result_errors() {
        let (method, all) = batch(9);
        let result = method.align(&all[..32], &all[32..64]).unwrap();
        assert!(matches!(
            result.apply(&all[32..64]),
            Err(Error::InvalidParameter(_))
        ));
        let plain = Alignment::new(
            0.0,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            false,
            Permutation::identity(32),
        );
        assert!(matches!(
            method.apply(&plain, &all[..32]),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn best_of_rejects_mixed_and_unequal_cells() {
        let (method, _) = batch(10);
        let groups = method.groups().clone();
        let cluster: AnyAligner = IterativeAlign::new(groups.clone()).into();
        let periodic: AnyAligner = method.clone().into();
        assert!(matches!(
            BestOf::new(vec![periodic.clone(), cluster]),
            Err(Error::InvalidParameter(_))
        ));
        let other = PeriodicAlign::new(ortho([9.0, 11.0, 14.0]), groups).unwrap();
        assert!(matches!(
            BestOf::new(vec![periodic.clone(), other.into()]),
            Err(Error::InvalidParameter(_))
        ));
        let both = BestOf::new(vec![periodic, method.with_symmetries(true).into()]).unwrap();
        assert!(both.periodic());
    }

    #[test]
    fn non_orthogonal_cells_are_rejected() {
        let skew = Cell::new([[5.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
        assert!(matches!(
            PeriodicAlign::new(skew, Groups::single(8)),
            Err(Error::InvalidParameter(_))
        ));
    }
}
