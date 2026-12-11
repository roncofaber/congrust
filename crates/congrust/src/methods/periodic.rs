use std::sync::Arc;

use crate::aligner::{builders, public_aligner, GroupAligner, Labelled, Recompose};
use crate::alignment::{Alignment, Method, Permutation, Source};
use crate::blocks::assignment;
use crate::blocks::best_first::{self, Space};
use crate::blocks::bnb_bounds;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{check_finite, dot, norm};
use crate::blocks::groups::Groups;
use crate::blocks::lattice::{lattice_ops, LatticeOp, IDENTITY};
use crate::blocks::structure_factors::{
    overlap_grid, peaks, Factors, Grid3, Layout, PeakWorkspace, Workspace as FftWorkspace,
};
use crate::methods::spherical::{check_scale, check_tolerance};
use crate::{Error, Point, Result};

const ORTHOGONAL_TOL: f64 = 1e-9;
const MAX_FRACTIONAL: f64 = 1e9;

public_aligner! {
    /// Alignment of two configurations of one orthorhombic periodic system; the cell comes from the structures.
    PeriodicAlign(PeriodicKernel)
}

impl PeriodicAlign {
    pub fn new() -> Self {
        let cell = Cell::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            .expect("the unit cube is a valid cell");
        let template = PeriodicKernel::new(cell, Groups::single(1))
            .expect("the unit cube is orthorhombic and one atom is not empty");
        Self(Labelled::from_kernel(template))
    }

    pub fn method(&self) -> PeriodicMethod {
        self.0.template().method
    }

    pub fn scale(&self) -> Option<f64> {
        self.0.template().scale
    }

    pub fn symmetries(&self) -> bool {
        self.0.template().symmetries
    }

    pub fn invert(&self) -> bool {
        self.0.template().invert
    }

    pub fn strict(&self) -> bool {
        self.0.template().strict
    }

    pub fn n_peaks(&self) -> usize {
        self.0.template().n_peaks
    }

    pub fn max_iter(&self) -> usize {
        self.0.template().max_iter
    }

    pub fn abs_tol(&self) -> f64 {
        self.0.template().abs_tol
    }

    pub fn rel_tol(&self) -> f64 {
        self.0.template().rel_tol
    }

    pub fn max_cubes(&self) -> usize {
        self.0.template().max_cubes
    }

    /// The Gaussian width of the overlap; `None` restores `(V / N)^(1/3) / 3`.
    pub fn with_scale(self, scale: Option<f64>) -> Result<Self> {
        if let Some(s) = scale {
            check_scale(s)?;
        }
        Ok(Self(self.0.map(|mut kernel| {
            kernel.scale = scale;
            kernel
        })))
    }
}

impl Default for PeriodicAlign {
    fn default() -> Self {
        Self::new()
    }
}

builders!(PeriodicAlign;
    plain { with_method(method: PeriodicMethod), with_symmetries(symmetries: bool), with_invert(invert: bool), with_strict(strict: bool) }
    checked { with_n_peaks(n_peaks: usize), with_max_iter(max_iter: usize), with_abs_tol(abs_tol: f64), with_rel_tol(rel_tol: f64), with_max_cubes(max_cubes: usize) });

impl Recompose for PeriodicKernel {
    fn recompose(&self, groups: Groups, cell: Option<&Cell>) -> Result<Self> {
        let cell = cell.ok_or_else(|| {
            Error::InvalidParameter("a periodic method needs a cell on both structures".into())
        })?;
        check_orthogonal(cell)?;
        let n_atoms = groups.n_atoms();
        if n_atoms == 0 {
            return Err(Error::Empty);
        }
        let layout = match self.scale {
            Some(s) => Layout::new(cell, s)?,
            None => Layout::for_default_scale(cell, default_scale(cell, n_atoms))?,
        };
        if self.invert && !self.symmetries {
            return Err(Error::InvalidParameter(
                "invert needs symmetries: mirror images are lattice operations".into(),
            ));
        }
        let mut kernel = PeriodicKernel {
            cell: cell.clone(),
            groups,
            layout,
            maps: Vec::new(),
            ..self.clone()
        };
        kernel.rebuild_ops();
        kernel.with_maps()
    }
}

/// A cube is pruned only when its bound exceeds the incumbent by more than this relative margin (absolute below a squared distance of 1), so that rounding in the bound cannot discard the cube holding an optimum equal to the incumbent.
const PRUNE_MARGIN: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PeriodicMethod {
    /// Translation peaks of the Gaussian overlap on an FFT grid, each refined by alternating assignment and translation updates.
    Fourier,
    /// Certified search over fractional translations, seeded with the Fourier result.
    BranchBound,
}

/// Alignment of two configurations of one orthorhombic periodic system by a translation, optionally a lattice symmetry operation, and a permutation within labels, minimising the minimum-image distance. The result satisfies `aligned = wrap(s R target[perm] + t)` and is applied with [`Alignment::apply`], which wraps into the stored cell. The reported translation is wrapped to [-L/2, L/2) along each cell vector.
///
/// Memory: each prepared structure keeps its structure factors, about 577 bytes per atom per label at the default scale (see [`Factors`]), and a batch keeps every structure prepared at once. Each worker also holds an FFT grid of 16 bytes per grid point. With symmetries, the aligner keeps an index map of 4 bytes per mode (about 144 bytes per atom at the default scale) for each lattice operation other than the identity, and builds them when a structure is prepared. Allocation failures are reported as [`Error::OutOfMemory`].
///
/// `Fourier` can miss the global optimum on unrelated configurations; use `BranchBound` or a best-of with it there. Branch and bound costs about 1 s per pair at 64 atoms and about 19 s at 256, and over 10 minutes at 256 atoms with symmetries at the default `max_cubes`.
#[derive(Debug, Clone)]
pub(crate) struct PeriodicKernel {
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
    /// Index maps of `ops` on `layout`; empty on a template, built by `recompose`.
    maps: Vec<Vec<u32>>,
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

fn positive(name: &str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(Error::InvalidParameter(format!(
            "{name} must be at least 1"
        )));
    }
    Ok(())
}

impl PeriodicKernel {
    pub fn new(cell: Cell, groups: Groups) -> Result<Self> {
        check_orthogonal(&cell)?;
        if groups.n_atoms() == 0 {
            return Err(Error::Empty);
        }
        let layout = Layout::for_default_scale(&cell, default_scale(&cell, groups.n_atoms()))?;
        let mut method = PeriodicKernel {
            ops: Vec::new(),
            maps: Vec::new(),
            cell,
            groups,
            method: PeriodicMethod::Fourier,
            scale: None,
            symmetries: false,
            invert: false,
            n_peaks: 8,
            max_iter: 50,
            abs_tol: 1e-6,
            rel_tol: 1e-2,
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
        self.maps = Vec::new();
        self.ops = ops;
    }

    pub(crate) fn with_maps(mut self) -> Result<Self> {
        self.maps = self.layout.index_maps(self.ops.iter().map(|op| &op.m))?;
        Ok(self)
    }

    pub fn with_method(mut self, method: PeriodicMethod) -> Self {
        self.method = method;
        self
    }

    pub fn with_symmetries(mut self, symmetries: bool) -> Self {
        self.symmetries = symmetries;
        self.rebuild_ops();
        self
    }

    /// Whether the symmetry operations include inversions; aligning without symmetries then fails with `Error::InvalidParameter`.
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

    pub fn symmetries(&self) -> bool {
        self.symmetries
    }

    pub fn abs_tol(&self) -> f64 {
        self.abs_tol
    }

    pub fn rel_tol(&self) -> f64 {
        self.rel_tol
    }

    /// Whether the searched operations include inversions.
    pub(crate) fn inverts(&self) -> bool {
        self.symmetries && self.invert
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

    /// Assigns each reference atom to a target atom of its group by minimum-image squared distance to the moved target shifted by `t`; fills `ws.perm` and returns the total squared distance, weighted per reference atom when `weights` is given. Weights are constant within a group, so they do not change the assignment.
    fn assign(
        &self,
        reference: &[Point],
        moved: &[Point],
        t: Point,
        weights: Option<&[f64]>,
        ws: &mut PeriodicWorkspace,
    ) -> Result<f64> {
        self.squared_distances(reference, moved, t, &mut ws.cost);
        self.assign_squared(reference.len(), weights, ws)
    }

    /// Minimum-image squared distances of every within-group pair at translation `t`, one row-major block per group in group order.
    fn squared_distances(
        &self,
        reference: &[Point],
        moved: &[Point],
        t: Point,
        out: &mut Vec<f64>,
    ) {
        out.clear();
        for group in self.groups.iter() {
            for &i in group {
                for &j in group {
                    let (a, b) = (reference[i as usize], moved[j as usize]);
                    let (d, _) = self.cell.min_image([
                        a[0] - b[0] - t[0],
                        a[1] - b[1] - t[1],
                        a[2] - b[2] - t[2],
                    ]);
                    out.push(dot(d, d));
                }
            }
        }
    }

    /// The assignment of `assign` from the distances already in `ws.cost`.
    fn assign_squared(
        &self,
        n: usize,
        weights: Option<&[f64]>,
        ws: &mut PeriodicWorkspace,
    ) -> Result<f64> {
        ws.perm.clear();
        ws.perm.resize(n, 0);
        let mut total = 0.0;
        let mut offset = 0;
        for group in self.groups.iter() {
            let k = group.len();
            let block = &ws.cost[offset..offset + k * k];
            offset += k * k;
            let (chosen, _) = assignment::solve_with(&mut ws.assign, block, k, k)?;
            for (row, &col) in chosen.iter().enumerate() {
                ws.perm[group[row] as usize] = group[col as usize];
                let cost = block[row * k + col as usize];
                total += weights.map_or(cost, |w| w[group[row] as usize] * cost);
            }
        }
        Ok(total)
    }

    /// Alternates assignment and the mean-residual translation update from `t0` until the permutation and the minimum-image shifts of the assigned pairs both repeat, or `max_iter`; returns the best distance seen with its translation and permutation. With `weights` the distance and the translation update are weighted.
    fn refine(
        &self,
        reference: &[Point],
        moved: &[Point],
        t0: Point,
        weights: Option<&[f64]>,
        ws: &mut PeriodicWorkspace,
    ) -> Result<(f64, Point, Vec<u32>)> {
        let n = weights.map_or(reference.len() as f64, |w| w.iter().sum());
        let mut t = t0;
        let mut best: Option<(f64, Point, Vec<u32>)> = None;
        let mut previous: Vec<u32> = Vec::new();
        ws.previous_images.clear();
        for iteration in 0..=self.max_iter {
            let distance = self.assign(reference, moved, t, weights, ws)?.sqrt();
            if best.as_ref().is_none_or(|b| distance < b.0) {
                best = Some((distance, t, ws.perm.clone()));
            }
            if iteration == self.max_iter {
                break;
            }
            let mut sum = [0.0; 3];
            ws.images.clear();
            for (i, &j) in ws.perm.iter().enumerate() {
                let (a, b) = (reference[i], moved[j as usize]);
                let (d, image) = self.cell.min_image([
                    a[0] - b[0] - t[0],
                    a[1] - b[1] - t[1],
                    a[2] - b[2] - t[2],
                ]);
                ws.images.push(image);
                let w = weights.map_or(1.0, |w| w[i]);
                for k in 0..3 {
                    sum[k] += w * d[k];
                }
            }
            if previous == ws.perm && ws.previous_images == ws.images {
                break;
            }
            for k in 0..3 {
                t[k] += sum[k] / n;
            }
            std::mem::swap(&mut previous, &mut ws.perm);
            std::mem::swap(&mut ws.previous_images, &mut ws.images);
        }
        best.ok_or_else(|| Error::Degenerate("the refinement produced no alignment".into()))
    }

    /// Refits `found` under per-atom `weights`: the lattice operation is kept, and the translation and permutation are re-refined against the weighted minimum-image objective.
    fn refit_periodic_weighted(
        &self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
        found: Alignment,
    ) -> Result<Alignment> {
        let s = if found.inverted { -1.0 } else { 1.0 };
        let r = &found.rotation;
        let moved: Vec<Point> = target
            .iter()
            .map(|p| {
                std::array::from_fn(|k| s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]))
            })
            .collect();
        let mut ws = self.workspace();
        let (_, t, perm) =
            self.refine(reference, &moved, found.translation, Some(weights), &mut ws)?;
        Ok(
            Alignment::new(0.0, found.rotation, t, found.inverted, Permutation(perm))
                .with_source(found.source)
                .finish_periodic(&self.cell, reference, target)
                .weighted(reference, target, weights),
        )
    }

    fn tolerance(&self, distance: f64) -> f64 {
        self.abs_tol + self.rel_tol * distance
    }

    /// The target moved by symmetry operation `op`: `s R target`.
    fn move_target(&self, op: usize, target: &[Point], out: &mut Vec<Point>) {
        let op = &self.ops[op];
        out.clear();
        out.extend(target.iter().map(|p| {
            std::array::from_fn(|k| {
                op.s * (op.rotation[k][0] * p[0]
                    + op.rotation[k][1] * p[1]
                    + op.rotation[k][2] * p[2])
            })
        }));
    }

    /// Lower bound on the squared distance over every translation within `radius` of `centre`, or `None` when it exceeds the incumbent distance `best`. The minimum-image distance of a pair changes by at most the translation, so each pair costs `max(0, d - radius)^2`; the cheap bound screens before the exact assignment.
    fn bound(
        &self,
        reference: &[Point],
        moved: &[Point],
        centre: Point,
        radius: f64,
        best: f64,
        ws: &mut PeriodicWorkspace,
    ) -> Result<Option<f64>> {
        let limit = best * best;
        let threshold = limit + PRUNE_MARGIN * limit.max(1.0);
        self.squared_distances(reference, moved, centre, &mut ws.cost);
        let cost = ws.bounds.costs_mut();
        cost.clear();
        cost.extend(ws.cost.iter().map(|&d2| {
            let gap = (d2.sqrt() - radius).max(0.0);
            gap * gap
        }));
        let cheap = bnb_bounds::reduce_matrix(&self.groups, false, &mut ws.bounds)?;
        if cheap > threshold {
            return Ok(None);
        }
        let exact = bnb_bounds::reduce_matrix(&self.groups, true, &mut ws.bounds)?;
        Ok((exact <= threshold).then_some(exact.max(cheap)))
    }

    /// Best-first search over the fractional translations of every operation from `seed`; the result carries the proven lower bound and whether it is within tolerance.
    fn search(
        &self,
        reference: &PeriodicPrepared,
        target: &PeriodicPrepared,
        seed: Alignment,
        ws: &mut PeriodicWorkspace,
    ) -> Result<Alignment> {
        let mut space = TranslationSpace {
            method: self,
            reference: &reference.points,
            target: &target.points,
            incumbent: seed,
            ws,
            moved: Vec::with_capacity(target.points.len()),
            domain: None,
            centre: [0.0; 3],
            radius: 0.0,
            distances_ready: false,
        };
        let outcome = best_first::search(&mut space, |d| self.tolerance(d), self.max_cubes)?;
        let best = space.incumbent;
        let (lower, certified) = best_first::certify(
            &outcome,
            best.distance,
            self.tolerance(best.distance),
            self.strict,
        )?;
        Ok(best.with_certificate(lower, certified))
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
            fractional: [f64; 3],
        }
        let buffers = match &mut ws.fourier {
            Some(buffers) => buffers,
            slot => slot.insert(FourierBuffers {
                fft: FftWorkspace::new(&self.layout)?,
                grid: Grid3::new(&self.layout)?,
                peaks: PeakWorkspace::default(),
            }),
        };
        let mut candidates = Vec::new();
        for (o, op) in self.ops.iter().enumerate() {
            let rotated = ws.rotated.get_or_insert_with(|| target.factors.clone());
            if op.m == IDENTITY {
                target.factors.copy_into(rotated);
            } else {
                target.factors.mapped_into(&self.maps[o], rotated);
            }
            overlap_grid(
                &reference.factors,
                rotated,
                &mut buffers.grid,
                &mut buffers.fft,
            )?;
            for (index, value) in peaks(&buffers.grid, self.n_peaks, &mut buffers.peaks) {
                candidates.push(Candidate {
                    value,
                    op: o,
                    index,
                    fractional: buffers.grid.fractional(index),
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
            self.move_target(c.op, &target.points, &mut moved);
            let f = c.fractional;
            let t0: Point = std::array::from_fn(|k| {
                f[0] * lattice[0][k] + f[1] * lattice[1][k] + f[2] * lattice[2][k]
            });
            let (distance, t, perm) = self.refine(&reference.points, &moved, t0, None, ws)?;
            let key = (c.op, rank);
            if best
                .as_ref()
                .is_none_or(|(b, k)| distance < b.distance || (distance == b.distance && key < *k))
            {
                best = Some((
                    Alignment::new(distance, op.rotation, t, op.s < 0.0, Permutation(perm))
                        .with_source(Source::TranslationPeak { rank: rank as u32 }),
                    key,
                ));
            }
        }
        best.map(|(a, _)| a)
            .ok_or_else(|| Error::Degenerate("the overlap grid has no translation peak".into()))
    }
}

/// A box of fractional translations.
#[derive(Debug, Clone, Copy)]
struct TranslationCube {
    centre: Point,
    half: Point,
}

struct TranslationSpace<'a> {
    method: &'a PeriodicKernel,
    reference: &'a [Point],
    target: &'a [Point],
    incumbent: Alignment,
    ws: &'a mut PeriodicWorkspace,
    moved: Vec<Point>,
    domain: Option<u8>,
    centre: Point,
    radius: f64,
    distances_ready: bool,
}

impl Space for TranslationSpace<'_> {
    type Cell = TranslationCube;

    fn roots(&self) -> Vec<(u8, TranslationCube)> {
        (0..self.method.ops.len() as u8)
            .map(|d| {
                (
                    d,
                    TranslationCube {
                        centre: [0.5; 3],
                        half: [0.5; 3],
                    },
                )
            })
            .collect()
    }

    fn children(&self, cell: &TranslationCube) -> Vec<TranslationCube> {
        let widths = self.method.cell.widths();
        let mut axis = 0;
        for k in 1..3 {
            if cell.half[k] * widths[k] > cell.half[axis] * widths[axis] {
                axis = k;
            }
        }
        let quarter = 0.5 * cell.half[axis];
        [-quarter, quarter]
            .into_iter()
            .map(|shift| {
                let mut child = *cell;
                child.centre[axis] += shift;
                child.half[axis] = quarter;
                child
            })
            .collect()
    }

    fn enter(&mut self, domain: u8, cell: &TranslationCube) {
        if self.domain != Some(domain) {
            self.method
                .move_target(usize::from(domain), self.target, &mut self.moved);
            self.domain = Some(domain);
        }
        let lattice = self.method.cell.lattice();
        let widths = self.method.cell.widths();
        self.centre =
            std::array::from_fn(|k| (0..3).map(|a| cell.centre[a] * lattice[a][k]).sum::<f64>());
        self.radius = (0..3)
            .map(|a| (cell.half[a] * widths[a]).powi(2))
            .sum::<f64>()
            .sqrt();
        self.distances_ready = false;
    }

    fn lower_bound(&mut self, _: &TranslationCube) -> Result<Option<f64>> {
        self.distances_ready = true;
        self.method.bound(
            self.reference,
            &self.moved,
            self.centre,
            self.radius,
            self.incumbent.distance,
            self.ws,
        )
    }

    /// The centre is refined only when its assignment alone beats the incumbent.
    fn evaluate_upper(&mut self, domain: u8, _: &TranslationCube) -> Result<()> {
        let value = if self.distances_ready {
            self.method
                .assign_squared(self.reference.len(), None, self.ws)?
        } else {
            self.method
                .assign(self.reference, &self.moved, self.centre, None, self.ws)?
        }
        .sqrt();
        if value >= self.incumbent.distance {
            return Ok(());
        }
        let (distance, t, perm) =
            self.method
                .refine(self.reference, &self.moved, self.centre, None, self.ws)?;
        if distance < self.incumbent.distance {
            let op = &self.method.ops[usize::from(domain)];
            self.incumbent =
                Alignment::new(distance, op.rotation, t, op.s < 0.0, Permutation(perm))
                    .with_source(Source::BranchBound);
        }
        Ok(())
    }

    fn incumbent_distance(&self) -> f64 {
        self.incumbent.distance
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PeriodicPrepared {
    points: Vec<Point>,
    factors: Factors,
}

#[derive(Debug)]
struct FourierBuffers {
    fft: FftWorkspace,
    grid: Grid3,
    peaks: PeakWorkspace,
}

#[derive(Debug)]
pub(crate) struct PeriodicWorkspace {
    fourier: Option<FourierBuffers>,
    rotated: Option<Factors>,
    assign: assignment::Workspace,
    bounds: bnb_bounds::Workspace,
    cost: Vec<f64>,
    perm: Vec<u32>,
    images: Vec<[i32; 3]>,
    previous_images: Vec<[i32; 3]>,
}

impl GroupAligner for PeriodicKernel {
    type Prepared = PeriodicPrepared;
    type Workspace = PeriodicWorkspace;

    fn producer(&self) -> Method {
        Method::PeriodicAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn periodic_cell(&self) -> Option<&Cell> {
        Some(&self.cell)
    }

    fn weights_unsupported(&self) -> Option<&'static str> {
        (self.method == PeriodicMethod::BranchBound)
            .then_some("PeriodicAlign with the BranchBound method")
    }

    fn refit_weighted(
        &self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
        found: Alignment,
    ) -> Result<Alignment> {
        self.refit_periodic_weighted(reference, target, weights, found)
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
            fourier: None,
            rotated: None,
            assign: assignment::Workspace::default(),
            bounds: bnb_bounds::Workspace::default(),
            cost: Vec::new(),
            perm: Vec::new(),
            images: Vec::new(),
            previous_images: Vec::new(),
        }
    }

    fn align_prepared(
        &self,
        reference: &PeriodicPrepared,
        target: &PeriodicPrepared,
        ws: &mut PeriodicWorkspace,
    ) -> Result<Alignment> {
        let alignment = match self.method {
            PeriodicMethod::Fourier => self.fourier(reference, target, ws)?,
            PeriodicMethod::BranchBound => {
                let seed = self.fourier(reference, target, ws)?;
                self.search(reference, target, seed, ws)?
            }
        };
        Ok(alignment.finish_periodic(&self.cell, &reference.points, &target.points))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{all_pairs, Output, StructureSet};
    use crate::methods::{AnyKernel, BestOfKernel, IterativeKernel};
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
        let method = PeriodicKernel::new(cell.clone(), groups).unwrap();
        let result = method.align(&reference, &target).unwrap();
        assert!(result.cell().is_some());
        assert_eq!(result.permutation, Permutation(perm));
        assert!(
            result.distance <= noise_norm.sqrt() + 1e-9,
            "{}",
            result.distance
        );
        assert!(!result.inverted);
        let applied = result.apply(&target).unwrap();
        assert!((residual(&cell, &reference, &applied) - result.distance).abs() < 1e-9);
        if noise == 0.0 {
            assert!(result.distance < 1e-9, "{}", result.distance);
        }
    }

    #[test]
    fn public_aligner_reports_its_settings() {
        let defaults = PeriodicAlign::default();
        assert_eq!(
            (
                defaults.method(),
                defaults.n_peaks(),
                defaults.max_iter(),
                defaults.max_cubes()
            ),
            (PeriodicMethod::Fourier, 8, 50, 200_000)
        );
        let aligner = PeriodicAlign::new()
            .with_method(PeriodicMethod::BranchBound)
            .with_scale(Some(0.4))
            .unwrap()
            .with_symmetries(true)
            .with_invert(true)
            .with_strict(true)
            .with_n_peaks(3)
            .unwrap()
            .with_max_iter(9)
            .unwrap()
            .with_abs_tol(1e-4)
            .unwrap()
            .with_rel_tol(0.5)
            .unwrap()
            .with_max_cubes(77)
            .unwrap();
        assert_eq!(
            (
                aligner.method(),
                aligner.scale(),
                aligner.symmetries(),
                aligner.invert()
            ),
            (PeriodicMethod::BranchBound, Some(0.4), true, true)
        );
        assert_eq!(
            (
                aligner.strict(),
                aligner.n_peaks(),
                aligner.max_iter(),
                aligner.max_cubes()
            ),
            (true, 3, 9, 77)
        );
        assert_eq!((aligner.abs_tol(), aligner.rel_tol()), (1e-4, 0.5));
    }

    #[test]
    fn translations_are_wrapped_to_the_centred_cell_for_both_methods_and_transposed() {
        let l = [9.0, 11.0, 13.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let groups = two_groups(32);
        let reference = random_box(&mut rng, 32, l);
        let perm = shuffled_within_groups(&mut rng, &groups);
        let t = [0.9 * l[0], -0.8 * l[1], 0.44 * l[2]];
        let target = make_target(&cell, &reference, &identity_op(&cell), t, &perm);
        let expected = [-0.1 * l[0], 0.2 * l[1], 0.44 * l[2]];
        let fourier = PeriodicKernel::new(cell.clone(), groups).unwrap();
        let exact = fourier.clone().with_method(PeriodicMethod::BranchBound);
        for method in [&fourier, &exact] {
            let result = method.align(&reference, &target).unwrap();
            let back = result.inverse().unwrap();
            for k in 0..3 {
                assert!((result.translation[k] - expected[k]).abs() < 1e-6, "{k}");
                assert!(back.translation[k] >= -0.5 * l[k] && back.translation[k] < 0.5 * l[k]);
            }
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
        let method = PeriodicKernel::new(cell.clone(), groups).unwrap();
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
                let off = PeriodicKernel::new(cell.clone(), groups.clone())
                    .unwrap()
                    .with_invert(true);
                let found_off = off.align(&reference, &target).unwrap();
                assert!(found_off.distance > 1.0, "{}", found_off.distance);
                let on = off.clone().with_symmetries(true).with_maps().unwrap();
                let found = on.align(&reference, &target).unwrap();
                assert!(found.distance < 1e-9, "{}", found.distance);
                assert_eq!(found.rotation, op.rotation);
                assert_eq!(found.inverted, improper);
                assert_eq!(found.permutation, Permutation(perm));
                let no_mirror = on
                    .with_invert(false)
                    .with_maps()
                    .unwrap()
                    .align(&reference, &target)
                    .unwrap();
                assert_eq!(no_mirror.distance < 1e-9, !improper);
            }
        }
    }

    fn batch(seed: u64) -> (PeriodicKernel, Vec<Point>) {
        batch_with(seed, false)
    }

    fn batch_with(seed: u64, symmetric: bool) -> (PeriodicKernel, Vec<Point>) {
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
        let method = PeriodicKernel::new(cell, groups)
            .unwrap()
            .with_invert(true)
            .with_symmetries(symmetric)
            .with_maps()
            .unwrap();
        (method, all)
    }

    fn check_all_pairs<A: GroupAligner>(m: &A, method: &PeriodicKernel, all: &[Point]) {
        let set = StructureSet::new(all, 32).unwrap();
        let one = all_pairs(m, &set, Output::Full, Some(1)).unwrap();
        let many = all_pairs(m, &set, Output::Full, Some(4)).unwrap();
        assert_eq!(one, many);
        assert!(one.periodic());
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
                .with_cell(method.cell().clone());
                let applied = alignment.apply(set.get(j)).unwrap();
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
        let members: Vec<AnyKernel> = vec![
            method.clone().into(),
            method.clone().with_n_peaks(4).unwrap().into(),
        ];
        let best = BestOfKernel::new(members).unwrap();
        check_all_pairs(&best, &method, &all);
    }

    #[test]
    fn apply_matches_reported_metrics_and_inverse_round_trips_modulo_the_cell() {
        let (method, all) = batch_with(8, true);
        let set = StructureSet::new(&all, 32).unwrap();
        let cell = method.cell();
        let mut inverted = [false; 2];
        for i in 0..set.len() {
            for j in 0..set.len() {
                if i == j {
                    continue;
                }
                let (reference, target) = (set.get(i), set.get(j));
                let a = method.align(reference, target).unwrap();
                inverted[usize::from(a.inverted())] = true;
                let moved = a.apply(target).unwrap();
                let norms: Vec<f64> = reference
                    .iter()
                    .zip(&moved)
                    .map(|(r, m)| {
                        let (d, _) = cell.min_image([r[0] - m[0], r[1] - m[1], r[2] - m[2]]);
                        dot(d, d).sqrt()
                    })
                    .collect();
                let distance = norms.iter().map(|d| d * d).sum::<f64>().sqrt();
                let max = norms.iter().copied().fold(0.0, f64::max);
                assert!((distance - a.distance()).abs() < 1e-12, "{i} {j}");
                assert!((a.rmsd() - distance / 32f64.sqrt()).abs() < 1e-12);
                assert!((a.max_deviation() - max).abs() < 1e-12, "{i} {j}");
                let back = a.inverse().unwrap().apply(&moved).unwrap();
                for (b, t) in back.iter().zip(target) {
                    let (d, _) = cell.min_image([b[0] - t[0], b[1] - t[1], b[2] - t[2]]);
                    assert!(dot(d, d).sqrt() < 1e-12, "{i} {j}");
                }
            }
        }
        assert_eq!(inverted, [true, true]);
    }

    #[test]
    fn best_of_rejects_mixed_and_unequal_cells() {
        let (method, _) = batch(10);
        let groups = method.groups().clone();
        let cluster: AnyKernel = IterativeKernel::new(groups.clone()).into();
        let periodic: AnyKernel = method.clone().into();
        assert!(matches!(
            BestOfKernel::new(vec![periodic.clone(), cluster]),
            Err(Error::InvalidParameter(_))
        ));
        let other = PeriodicKernel::new(ortho([9.0, 11.0, 14.0]), groups).unwrap();
        assert!(matches!(
            BestOfKernel::new(vec![periodic.clone(), other.into()]),
            Err(Error::InvalidParameter(_))
        ));
        let both = BestOfKernel::new(vec![periodic, method.with_symmetries(true).into()]).unwrap();
        assert!(both.periodic());
    }

    fn bb(cell: &Cell, groups: Groups) -> PeriodicKernel {
        PeriodicKernel::new(cell.clone(), groups)
            .unwrap()
            .with_method(PeriodicMethod::BranchBound)
    }

    #[test]
    fn translation_bound_is_valid_against_sampling() {
        let l = [9.0, 11.0, 13.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let method = PeriodicKernel::new(cell.clone(), two_groups(8)).unwrap();
        let mut ws = method.workspace();
        let mut truth_ws = method.workspace();
        let mut informative = 0;
        for _ in 0..300 {
            let reference = random_box(&mut rng, 8, l);
            let target = random_box(&mut rng, 8, l);
            let seed = Alignment::new(
                f64::INFINITY,
                identity_op(&cell).rotation,
                [0.0; 3],
                false,
                Permutation::identity(8),
            );
            let mut space = TranslationSpace {
                method: &method,
                reference: &reference,
                target: &target,
                incumbent: seed,
                ws: &mut ws,
                moved: Vec::new(),
                domain: None,
                centre: [0.0; 3],
                radius: 0.0,
                distances_ready: false,
            };
            let mut cube = space.roots()[0].1;
            for _ in 0..rng.gen_range(0..12) {
                let children = space.children(&cube);
                cube = children[rng.gen_range(0..children.len())];
            }
            space.enter(0, &cube);
            let lb = space.lower_bound(&cube).unwrap().unwrap();
            let at = |f: Point| -> Point { std::array::from_fn(|k| f[k] * l[k]) };
            let moved = space.moved.clone();
            for sample in 0..60 {
                let f: Point = std::array::from_fn(|k| {
                    let u = if sample < 8 {
                        if (sample >> k) & 1 == 0 {
                            -1.0
                        } else {
                            1.0
                        }
                    } else {
                        rng.gen_range(-1.0..=1.0)
                    };
                    cube.centre[k] + u * cube.half[k]
                });
                let truth = method
                    .assign(&reference, &moved, at(f), None, &mut truth_ws)
                    .unwrap();
                assert!(lb <= truth * (1.0 + 1e-12) + 1e-12, "{lb} > {truth}");
            }
            informative += usize::from(lb > 0.0);
            let centre = space.centre;
            let at_centre = method
                .assign(&reference, &moved, centre, None, &mut truth_ws)
                .unwrap();
            let point_bound = method
                .bound(
                    &reference,
                    &moved,
                    centre,
                    0.0,
                    f64::INFINITY,
                    &mut truth_ws,
                )
                .unwrap()
                .unwrap();
            assert!((point_bound - at_centre).abs() <= 1e-9 * at_centre.max(1.0));
            let perm = truth_ws.perm.clone();
            let reused = method
                .assign_squared(reference.len(), None, &mut truth_ws)
                .unwrap();
            assert_eq!(reused.to_bits(), at_centre.to_bits());
            assert_eq!(truth_ws.perm, perm);
        }
        assert!(informative > 100, "only {informative} informative boxes");
    }

    #[test]
    fn refine_continues_after_half_box_crossing() {
        let cell = ortho([10.0; 3]);
        let groups = Groups::new(vec![vec![0], vec![1], vec![2]], 3).unwrap();
        let method = bb(&cell, groups);
        let reference = [[1.0, 5.0, 5.0], [9.5, 5.0, 5.0], [9.5, 5.0, 5.0]];
        let moved = [[5.0, 5.0, 5.0]; 3];
        let mut ws = method.workspace();
        let (distance, _, _) = method
            .refine(&reference, &moved, [0.0; 3], None, &mut ws)
            .unwrap();
        assert!(distance < 1.3, "{distance}");
    }

    #[test]
    fn branch_bound_finds_and_certifies_an_exact_copy_from_a_poor_seed() {
        let l = [9.0, 11.0, 13.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(32);
        let groups = two_groups(32);
        let reference = random_box(&mut rng, 32, l);
        let perm = shuffled_within_groups(&mut rng, &groups);
        let target = make_target(
            &cell,
            &reference,
            &identity_op(&cell),
            [3.1, 7.7, 1.9],
            &perm,
        );
        let method = bb(&cell, groups);
        let (r, t) = (
            method.prepare(&reference).unwrap(),
            method.prepare(&target).unwrap(),
        );
        let mut ws = method.workspace();
        let mut moved = Vec::new();
        method.move_target(0, &t.points, &mut moved);
        let (distance, translation, permutation) = method
            .refine(&r.points, &moved, [0.0; 3], None, &mut ws)
            .unwrap();
        assert!(distance > 1.0);
        let seed = Alignment::new(
            distance,
            identity_op(&cell).rotation,
            translation,
            false,
            Permutation(permutation),
        );
        let found = method.search(&r, &t, seed, &mut ws).unwrap();
        assert!(found.certified);
        assert!(found.distance < 1e-8, "{}", found.distance);
        assert_eq!(found.permutation, Permutation(perm));
        assert_eq!(found.source, Source::BranchBound);
    }

    #[test]
    fn branch_bound_is_never_worse_than_fourier_and_reports_a_bound() {
        let l = [10.0; 3];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(33);
        let groups = two_groups(24);
        let fourier = PeriodicKernel::new(cell.clone(), groups.clone()).unwrap();
        let method = bb(&cell, groups).with_max_cubes(300).unwrap();
        for _ in 0..5 {
            let reference = random_box(&mut rng, 24, l);
            let target = random_box(&mut rng, 24, l);
            let base = fourier.align(&reference, &target).unwrap();
            let result = method.align(&reference, &target).unwrap();
            assert!(result.distance <= base.distance);
            assert!(result.cell().is_some());
            assert!(result.lower_bound.unwrap() <= result.distance);
        }
    }

    #[test]
    fn branch_bound_budget_exhaustion_is_visible() {
        let l = [10.0; 3];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(34);
        let reference = random_box(&mut rng, 24, l);
        let target = random_box(&mut rng, 24, l);
        let method = bb(&cell, two_groups(24)).with_max_cubes(3).unwrap();
        let result = method.align(&reference, &target).unwrap();
        assert!(!result.certified);
        assert!(result.lower_bound.unwrap() < result.distance);
        assert!(matches!(
            method.with_strict(true).align(&reference, &target),
            Err(Error::Incomplete(_))
        ));
    }

    #[test]
    fn branch_bound_batches_are_thread_independent() {
        let (method, all) = batch_with(8, true);
        let method = method
            .with_method(PeriodicMethod::BranchBound)
            .with_max_cubes(120)
            .unwrap();
        check_all_pairs(&method, &method, &all);
    }

    #[test]
    fn invert_without_symmetries_is_an_error_at_align_time() {
        use crate::{Aligner, Structure};
        let cell = ortho([9.0, 9.0, 9.0]);
        let points = [[1.0, 1.0, 1.0], [3.0, 1.5, 2.0], [5.0, 4.0, 1.0]];
        let s = Structure::new(&points).with_cell(cell);
        let inverting = PeriodicAlign::new().with_invert(true);
        let error = inverting.align(&s, &s).unwrap_err();
        assert!(
            matches!(&error, Error::InvalidParameter(m) if m.contains("symmetries")),
            "{error}"
        );
        assert!(inverting.with_symmetries(true).align(&s, &s).is_ok());
    }

    #[test]
    fn non_orthogonal_cells_are_rejected() {
        let skew = Cell::new([[5.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
        assert!(matches!(
            PeriodicKernel::new(skew, Groups::single(8)),
            Err(Error::InvalidParameter(_))
        ));
    }
}
