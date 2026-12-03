use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use crate::batch::zeroed;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{check_finite, norm};
use crate::blocks::groups::Groups;
use crate::blocks::lattice::{inverse, IntMatrix};
use crate::{Error, Point, Result};

/// Smallest overlap weight `exp(-k^2 sigma^2)` kept.
pub const MIN_WEIGHT: f64 = 1e-8;
const MAX_GRID: usize = 1 << 24;
const NO_MODE: u32 = u32::MAX;

struct Mode {
    n: [i32; 3],
    wrapped: usize,
    weight: f64,
}

/// Reciprocal vectors with weight at least `MIN_WEIGHT`, shared by every structure of a cell.
pub struct Layout {
    sigma: f64,
    volume: f64,
    inverse: [[f64; 3]; 3],
    nmax: [usize; 3],
    dims: [usize; 3],
    modes: Vec<Mode>,
    lookup: Vec<u32>,
}

impl std::fmt::Debug for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layout")
            .field("sigma", &self.sigma)
            .field("dims", &self.dims)
            .field("modes", &self.modes.len())
            .finish()
    }
}

impl Layout {
    pub fn new(cell: &Cell, sigma: f64) -> Result<Arc<Layout>> {
        Self::build(cell, sigma, false)
    }

    /// Like `new` for a width the caller did not choose, so a grid beyond the cap reports a structure too large for the default rather than a scale too small.
    pub fn for_default_scale(cell: &Cell, sigma: f64) -> Result<Arc<Layout>> {
        Self::build(cell, sigma, true)
    }

    fn build(cell: &Cell, sigma: f64, default_scale: bool) -> Result<Arc<Layout>> {
        let too_large = || {
            Error::InvalidParameter(if default_scale {
                "the structure is too large for the default grid; give a larger scale".into()
            } else {
                "scale is too small for the cell".into()
            })
        };
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(Error::InvalidParameter(
                "scale must be positive and finite".into(),
            ));
        }
        let l = cell.lattice();
        let kmax = (-MIN_WEIGHT.ln()).sqrt() / sigma;
        let mut nmax = [0usize; 3];
        let mut total = 1usize;
        for a in 0..3 {
            let n = (norm(l[a]) * kmax / (2.0 * PI) + 1e-9).floor();
            if !n.is_finite() || n > MAX_GRID as f64 {
                return Err(too_large());
            }
            nmax[a] = n as usize;
            total = total
                .checked_mul(2 * nmax[a] + 1)
                .filter(|t| *t <= MAX_GRID)
                .ok_or_else(too_large)?;
        }
        let dims = nmax.map(|n| 2 * n + 1);
        let inv = inverse(l);
        let mut modes = Vec::new();
        let mut lookup = zeroed(total, NO_MODE)?;
        let wrap = |n: i32, d: usize| n.rem_euclid(d as i32) as usize;
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    let n = [
                        i0 as i32 - nmax[0] as i32,
                        i1 as i32 - nmax[1] as i32,
                        i2 as i32 - nmax[2] as i32,
                    ];
                    let mut k2 = 0.0;
                    for row in &inv {
                        let kc = 2.0
                            * PI
                            * (row[0] * f64::from(n[0])
                                + row[1] * f64::from(n[1])
                                + row[2] * f64::from(n[2]));
                        k2 += kc * kc;
                    }
                    let weight = (-k2 * sigma * sigma).exp();
                    if weight >= MIN_WEIGHT {
                        let dense = (i0 * dims[1] + i1) * dims[2] + i2;
                        lookup[dense] = modes.len() as u32;
                        let wrapped = (wrap(n[0], dims[0]) * dims[1] + wrap(n[1], dims[1]))
                            * dims[2]
                            + wrap(n[2], dims[2]);
                        modes.push(Mode { n, wrapped, weight });
                    }
                }
            }
        }
        let [a, b, c] = *l;
        let volume = crate::blocks::geometry::dot(a, crate::blocks::geometry::cross(b, c)).abs();
        Ok(Arc::new(Layout {
            sigma,
            volume,
            inverse: inv,
            nmax,
            dims,
            modes,
            lookup,
        }))
    }

    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    pub fn n_modes(&self) -> usize {
        self.modes.len()
    }

    fn dense(&self, n: [i32; 3]) -> Option<usize> {
        let mut idx = [0usize; 3];
        for a in 0..3 {
            let v = n[a] + self.nmax[a] as i32;
            if v < 0 || v as usize >= self.dims[a] {
                return None;
            }
            idx[a] = v as usize;
        }
        Some((idx[0] * self.dims[1] + idx[1]) * self.dims[2] + idx[2])
    }

    fn compatible(&self, other: &Layout) -> bool {
        self.dims == other.dims
            && self.sigma == other.sigma
            && self.volume == other.volume
            && self.inverse == other.inverse
            && self.modes.len() == other.modes.len()
    }
}

/// Structure factors `S_g(k) = sum_j exp(-i k . x_j)` of each group on the layout's modes.
///
/// Memory: 16 bytes per mode per group, about 36 modes per atom at the default scale (about 577 bytes per atom per group, 36,041 modes at 1000 atoms), held for as long as the structure stays prepared; a batch prepares every structure up front. Allocation failure is reported as `Error::OutOfMemory`.
#[derive(Debug, Clone)]
pub struct Factors {
    layout: Arc<Layout>,
    s: Vec<Vec<Complex64>>,
}

impl Factors {
    pub fn new(layout: &Arc<Layout>, points: &[Point], groups: &Groups) -> Result<Factors> {
        if points.len() != groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: groups.n_atoms(),
                found: points.len(),
            });
        }
        check_finite(points)?;
        let nmax = layout.nmax;
        let mut tables = [
            vec![Complex64::new(0.0, 0.0); layout.dims[0]],
            vec![Complex64::new(0.0, 0.0); layout.dims[1]],
            vec![Complex64::new(0.0, 0.0); layout.dims[2]],
        ];
        let mut s = Vec::new();
        for group in groups.iter() {
            let mut acc = zeroed(layout.modes.len(), Complex64::new(0.0, 0.0))?;
            for &j in group {
                let p = points[j as usize];
                for a in 0..3 {
                    let f: f64 = (0..3).map(|c| p[c] * layout.inverse[c][a]).sum();
                    let f = f - f.floor();
                    for (i, t) in tables[a].iter_mut().enumerate() {
                        let n = i as f64 - nmax[a] as f64;
                        let phase = (n * f).fract();
                        let (sin, cos) = (-2.0 * PI * phase).sin_cos();
                        *t = Complex64::new(cos, sin);
                    }
                }
                for (m, mode) in layout.modes.iter().enumerate() {
                    let i = |a: usize| (mode.n[a] + nmax[a] as i32) as usize;
                    acc[m] += tables[0][i(0)] * tables[1][i(1)] * tables[2][i(2)];
                }
            }
            s.push(acc);
        }
        Ok(Factors {
            layout: Arc::clone(layout),
            s,
        })
    }

    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// Factors of the structure transformed by the lattice operation with fractional integer
    /// matrix `m` (`f' = f M`): `S'(n) = S(M n)`, a signed permutation of the indices for
    /// orthorhombic cells.
    pub fn rotated(&self, m: &IntMatrix) -> Factors {
        let mut out = self.clone();
        self.rotated_into(m, &mut out);
        out
    }

    /// Like `rotated`, writing into `out` so its buffers are reused.
    pub fn rotated_into(&self, m: &IntMatrix, out: &mut Factors) {
        let layout = &self.layout;
        let zero = Complex64::new(0.0, 0.0);
        out.layout = Arc::clone(layout);
        out.s.resize_with(self.s.len(), Vec::new);
        for (src, dst) in self.s.iter().zip(out.s.iter_mut()) {
            dst.clear();
            dst.extend(layout.modes.iter().map(|mode| {
                let n = mode.n;
                let mn = [0, 1, 2].map(|i| (0..3).map(|j| m[i][j] * n[j]).sum::<i32>());
                layout
                    .dense(mn)
                    .map(|d| layout.lookup[d])
                    .filter(|&k| k != NO_MODE)
                    .map_or(zero, |k| src[k as usize])
            }));
        }
    }
}

/// Real overlap on the grid of fractional translations `m / dims`.
#[derive(Debug, Clone)]
pub struct Grid3 {
    dims: [usize; 3],
    values: Vec<f64>,
}

impl Grid3 {
    pub fn new(layout: &Layout) -> Result<Grid3> {
        let dims = layout.dims;
        Ok(Grid3 {
            dims,
            values: zeroed(dims[0] * dims[1] * dims[2], 0.0)?,
        })
    }

    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn get(&self, index: [usize; 3]) -> f64 {
        self.values[(index[0] * self.dims[1] + index[1]) * self.dims[2] + index[2]]
    }

    /// Fractional translation of a grid index, wrapped to [-1/2, 1/2).
    pub fn fractional(&self, index: [usize; 3]) -> [f64; 3] {
        [0, 1, 2].map(|a| {
            let f = index[a] as f64 / self.dims[a] as f64;
            if f >= 0.5 {
                f - 1.0
            } else {
                f
            }
        })
    }
}

/// Plans and buffers for the 3D transform of one grid shape.
pub struct Workspace {
    dims: [usize; 3],
    plans: [Arc<dyn Fft<f64>>; 3],
    buf: Vec<Complex64>,
    line: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl std::fmt::Debug for Workspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Workspace")
            .field("dims", &self.dims)
            .finish()
    }
}

impl Workspace {
    /// Allocates the transform buffer, 16 bytes per grid point (up to about 400 MB per worker at the largest grid).
    pub fn new(layout: &Layout) -> Result<Workspace> {
        let dims = layout.dims;
        let mut planner = FftPlanner::new();
        let plans = dims.map(|n| planner.plan_fft_forward(n));
        let zero = Complex64::new(0.0, 0.0);
        let scratch_len = plans
            .iter()
            .map(|p| p.get_inplace_scratch_len())
            .max()
            .unwrap_or(0);
        Ok(Workspace {
            dims,
            plans,
            buf: zeroed(dims[0] * dims[1] * dims[2], zero)?,
            line: zeroed(dims.into_iter().max().unwrap_or(1), zero)?,
            scratch: zeroed(scratch_len, zero)?,
        })
    }

    fn transform(&mut self) {
        let [n0, n1, n2] = self.dims;
        self.plans[2].process_with_scratch(&mut self.buf, &mut self.scratch);
        for (axis, stride, n) in [(1usize, n2, n1), (0usize, n1 * n2, n0)] {
            let plan = &self.plans[axis];
            let total = self.buf.len();
            for base in 0..total {
                if (base / stride) % n != 0 {
                    continue;
                }
                for k in 0..n {
                    self.line[k] = self.buf[base + k * stride];
                }
                plan.process_with_scratch(&mut self.line[..n], &mut self.scratch);
                for k in 0..n {
                    self.buf[base + k * stride] = self.line[k];
                }
            }
        }
    }
}

/// Overlap of `a` with `b_rotated` translated by every grid translation:
/// `(1/V) sum_k exp(-k^2 sigma^2) conj(S_a(k)) S_b(k) exp(-i k . t)`, equal to the periodic sum of
/// normalised Gaussians of variance `2 sigma^2` over all atom pairs of equal group.
pub fn overlap_grid(
    a: &Factors,
    b_rotated: &Factors,
    grid: &mut Grid3,
    ws: &mut Workspace,
) -> Result<()> {
    let layout = &a.layout;
    if !layout.compatible(&b_rotated.layout) || a.s.len() != b_rotated.s.len() {
        return Err(Error::InvalidParameter(
            "structure factors come from different layouts or groups".into(),
        ));
    }
    if grid.dims != layout.dims || ws.dims != layout.dims {
        return Err(Error::InvalidParameter(
            "grid or workspace does not match the layout".into(),
        ));
    }
    ws.buf.fill(Complex64::new(0.0, 0.0));
    let scale = 1.0 / layout.volume;
    for (m, mode) in layout.modes.iter().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);
        for (sa, sb) in a.s.iter().zip(&b_rotated.s) {
            acc += sa[m].conj() * sb[m];
        }
        ws.buf[mode.wrapped] = acc * (mode.weight * scale);
    }
    ws.transform();
    for (v, c) in grid.values.iter_mut().zip(&ws.buf) {
        *v = c.re;
    }
    Ok(())
}

/// Periodic 3D local maxima of the grid, largest first. Ties are broken towards the lower flat
/// index: of two equal neighbouring values only the lower-index one is a peak.
pub fn peaks(grid: &Grid3, n: usize) -> Vec<([usize; 3], f64)> {
    let [n0, n1, n2] = grid.dims;
    let v = &grid.values;
    let beats = |a: usize, b: usize| v[a].total_cmp(&v[b]).then(b.cmp(&a)).is_gt();
    let mut found: Vec<usize> = Vec::new();
    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let idx = (i0 * n1 + i1) * n2 + i2;
                let mut is_peak = true;
                'scan: for d0 in [n0 - 1, 0, 1] {
                    for d1 in [n1 - 1, 0, 1] {
                        for d2 in [n2 - 1, 0, 1] {
                            let nb = (((i0 + d0) % n0) * n1 + (i1 + d1) % n1) * n2 + (i2 + d2) % n2;
                            if nb != idx && !beats(idx, nb) {
                                is_peak = false;
                                break 'scan;
                            }
                        }
                    }
                }
                if is_peak {
                    found.push(idx);
                }
            }
        }
    }
    found.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    found.truncate(n);
    found
        .into_iter()
        .map(|idx| ([idx / (n1 * n2), (idx / n2) % n1, idx % n2], v[idx]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::lattice::lattice_ops;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_points(rng: &mut ChaCha8Rng, n: usize, l: [f64; 3]) -> Vec<Point> {
        (0..n)
            .map(|_| [0, 1, 2].map(|a| rng.gen_range(0.0..l[a])))
            .collect()
    }

    fn ortho(l: [f64; 3]) -> Cell {
        Cell::new([[l[0], 0.0, 0.0], [0.0, l[1], 0.0], [0.0, 0.0, l[2]]]).unwrap()
    }

    #[test]
    fn overlap_grid_matches_direct_sum() {
        let l = [11.0, 12.0, 13.0];
        let cell = ortho(l);
        let sigma = 0.6;
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let groups = Groups::new(vec![(0..9).collect(), (9..16).collect()], 16).unwrap();
        let a = random_points(&mut rng, 16, l);
        let b = random_points(&mut rng, 16, l);
        let layout = Layout::new(&cell, sigma).unwrap();
        let (fa, fb) = (
            Factors::new(&layout, &a, &groups).unwrap(),
            Factors::new(&layout, &b, &groups).unwrap(),
        );
        let mut grid = Grid3::new(&layout).unwrap();
        let mut ws = Workspace::new(&layout).unwrap();
        overlap_grid(&fa, &fb, &mut grid, &mut ws).unwrap();
        let norm = (4.0 * PI * sigma * sigma).powf(-1.5);
        let dims = grid.dims();
        let mut peak: f64 = 0.0;
        let mut worst: f64 = 0.0;
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    let idx = [i0, i1, i2];
                    let f = grid.fractional(idx);
                    let t = [f[0] * l[0], f[1] * l[1], f[2] * l[2]];
                    let mut direct = 0.0;
                    for group in groups.iter() {
                        for &i in group {
                            for &j in group {
                                let (ai, bj) = (a[i as usize], b[j as usize]);
                                let d = [
                                    ai[0] - bj[0] - t[0],
                                    ai[1] - bj[1] - t[1],
                                    ai[2] - bj[2] - t[2],
                                ];
                                let (d, _) = cell.min_image(d);
                                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                                direct += norm * (-r2 / (4.0 * sigma * sigma)).exp();
                            }
                        }
                    }
                    peak = peak.max(direct);
                    worst = worst.max((grid.get(idx) - direct).abs());
                }
            }
        }
        assert!(worst <= 1e-7 * peak, "worst {worst:e} peak {peak:e}");
    }

    #[test]
    fn rotated_factors_match_transformed_structure() {
        let h = 3f64.sqrt() / 2.0;
        let hex = Cell::new([[6.0, 0.0, 0.0], [-3.0, 6.0 * h, 0.0], [0.0, 0.0, 7.0]]).unwrap();
        for cell in [ortho([6.0; 3]), hex] {
            check_rotated(&cell);
        }
    }

    fn check_rotated(cell: &Cell) {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let groups = Groups::new(vec![(0..5).collect(), (5..9).collect()], 9).unwrap();
        let lat = cell.lattice();
        let b: Vec<Point> = random_points(&mut rng, 9, [1.0; 3])
            .iter()
            .map(|f| [0, 1, 2].map(|c| (0..3).map(|a| f[a] * lat[a][c]).sum()))
            .collect();
        let layout = Layout::new(cell, 0.8).unwrap();
        let fb = Factors::new(&layout, &b, &groups).unwrap();
        for op in lattice_ops(cell, true) {
            let moved: Vec<Point> = b
                .iter()
                .map(|p| {
                    [0, 1, 2].map(|i| {
                        op.s * (op.rotation[i][0] * p[0]
                            + op.rotation[i][1] * p[1]
                            + op.rotation[i][2] * p[2])
                    })
                })
                .collect();
            let direct = Factors::new(&layout, &moved, &groups).unwrap();
            let rotated = fb.rotated(&op.m);
            for (x, y) in direct.s.iter().flatten().zip(rotated.s.iter().flatten()) {
                assert!((x - y).norm() < 1e-9, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn oversized_allocation_is_an_error() {
        assert!(matches!(
            zeroed(usize::MAX / 16, Complex64::new(0.0, 0.0)),
            Err(Error::OutOfMemory { .. })
        ));
    }

    #[test]
    fn peak_ties_go_to_the_lower_index() {
        let layout = Layout::new(&ortho([11.0; 3]), 1.5).unwrap();
        let mut grid = Grid3::new(&layout).unwrap();
        let [n0, n1, n2] = grid.dims();
        let at = |i: usize, j: usize, k: usize| (i * n1 + j) * n2 + k;
        assert!(n0 > 3 && n1 > 3 && n2 > 3);
        grid.values[at(1, 1, 1)] = 1.0;
        grid.values[at(1, 1, 2)] = 1.0;
        grid.values[at(3, 3, 3)] = 0.5;
        let found = peaks(&grid, 5);
        assert_eq!(found, vec![([1, 1, 1], 1.0), ([3, 3, 3], 0.5)]);
    }

    #[test]
    fn peak_at_true_translation() {
        let l = [7.0, 8.0, 9.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let groups = Groups::new(vec![(0..9).collect(), (9..16).collect()], 16).unwrap();
        let a = random_points(&mut rng, 16, l);
        let layout = Layout::new(&cell, 0.6).unwrap();
        let dims = layout.dims();
        let fa = Factors::new(&layout, &a, &groups).unwrap();
        let mut grid = Grid3::new(&layout).unwrap();
        let mut ws = Workspace::new(&layout).unwrap();
        let target = [3usize, 5, 11];
        let offset = [0.2, -0.15, 0.1];
        let t: Point = [0, 1, 2].map(|k| (target[k] as f64 + offset[k]) / dims[k] as f64 * l[k]);
        let b: Vec<Point> = a
            .iter()
            .map(|p| [p[0] - t[0], p[1] - t[1], p[2] - t[2]])
            .collect();
        let fb = Factors::new(&layout, &b, &groups).unwrap();
        overlap_grid(&fa, &fb, &mut grid, &mut ws).unwrap();
        let found = peaks(&grid, 4);
        assert_eq!(found[0].0, target);
        assert!(found.windows(2).all(|w| w[0].1 >= w[1].1));
    }
}
