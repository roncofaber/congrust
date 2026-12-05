use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use crate::batch::zeroed;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{check_finite, norm};
use crate::blocks::groups::Groups;
use crate::blocks::lattice::{inverse, IntMatrix, IDENTITY};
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

    #[cfg(test)]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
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

    /// For each matrix, the source mode of every mode under `Factors::rotated` (`u32::MAX` where it falls outside the layout), empty for the identity; allocation failure is `Error::OutOfMemory`.
    pub fn index_maps<'m>(
        &self,
        ms: impl IntoIterator<Item = &'m IntMatrix>,
    ) -> Result<Vec<Vec<u32>>> {
        let mut maps = Vec::new();
        for m in ms {
            let mut map = Vec::new();
            if *m == IDENTITY {
                maps.push(map);
                continue;
            }
            let bytes = self.modes.len() * std::mem::size_of::<u32>();
            map.try_reserve_exact(self.modes.len())
                .map_err(|_| Error::OutOfMemory { bytes })?;
            map.extend(self.modes.iter().map(|mode| {
                let n = mode.n;
                let mn = [0, 1, 2].map(|i| (0..3).map(|j| m[i][j] * n[j]).sum::<i32>());
                self.dense(mn).map_or(NO_MODE, |d| self.lookup[d])
            }));
            maps.push(map);
        }
        Ok(maps)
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
        let zero = Complex64::new(0.0, 0.0);
        let mut tables = [
            vec![zero; layout.dims[0]],
            vec![zero; layout.dims[1]],
            vec![zero; layout.dims[2]],
        ];
        let len = layout.modes.len();
        let centre = len / 2;
        let mut s = Vec::new();
        for group in groups.iter() {
            let mut acc = zeroed(len, zero)?;
            for &j in group {
                let p = points[j as usize];
                for (a, table) in tables.iter_mut().enumerate() {
                    let f: f64 = (0..3).map(|c| p[c] * layout.inverse[c][a]).sum();
                    let f = f - f.floor();
                    let (negative, positive) = table.split_at_mut(nmax[a]);
                    for (n, t) in positive.iter_mut().enumerate() {
                        let phase = (n as f64 * f).fract();
                        let (sin, cos) = (-2.0 * PI * phase).sin_cos();
                        *t = Complex64::new(cos, sin);
                    }
                    for (k, t) in negative.iter_mut().enumerate() {
                        *t = positive[nmax[a] - k].conj();
                    }
                }
                let mut last = None;
                let mut t01 = zero;
                for (mode, v) in layout.modes[..=centre].iter().zip(&mut acc[..=centre]) {
                    let i = |a: usize| (mode.n[a] + nmax[a] as i32) as usize;
                    if last != Some((i(0), i(1))) {
                        last = Some((i(0), i(1)));
                        t01 = tables[0][i(0)] * tables[1][i(1)];
                    }
                    *v += t01 * tables[2][i(2)];
                }
            }
            let (low, high) = acc.split_at_mut(centre + 1);
            for (dst, src) in high.iter_mut().zip(low[..centre].iter().rev()) {
                *dst = Complex64::new(src.re, 0.0 - src.im);
            }
            s.push(acc);
        }
        Ok(Factors {
            layout: Arc::clone(layout),
            s,
        })
    }

    /// Factors of the structure transformed by the lattice operation with fractional integer
    /// matrix `m` (`f' = f M`): `S'(n) = S(M n)`, a signed permutation of the indices for
    /// orthorhombic cells.
    #[cfg(test)]
    pub fn rotated(&self, m: &IntMatrix) -> Factors {
        let layout = &self.layout;
        let zero = Complex64::new(0.0, 0.0);
        let mut out = self.clone();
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
        out
    }

    /// Copies the factors into `out`, reusing its buffers.
    pub fn copy_into(&self, out: &mut Factors) {
        out.layout = Arc::clone(&self.layout);
        out.s.clone_from(&self.s);
    }

    /// Writes into `out` the factors that `rotated` gives for the matrix of a map from `Layout::index_maps`, reusing its buffers.
    pub fn mapped_into(&self, map: &[u32], out: &mut Factors) {
        let zero = Complex64::new(0.0, 0.0);
        out.layout = Arc::clone(&self.layout);
        out.s.resize_with(self.s.len(), Vec::new);
        for (src, dst) in self.s.iter().zip(out.s.iter_mut()) {
            dst.clear();
            dst.extend(
                map.iter()
                    .map(|&k| src.get(k as usize).copied().unwrap_or(zero)),
            );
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

    #[cfg(test)]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    #[cfg(test)]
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

/// Scratch planes for `peaks`.
#[derive(Debug, Default, Clone)]
pub struct PeakWorkspace {
    row_max: Vec<i64>,
    first: Vec<i64>,
    prev: Vec<i64>,
    cur: Vec<i64>,
    next: Vec<i64>,
}

/// Integer key ordered as `f64::total_cmp` orders the values.
#[inline(always)]
fn key(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    b ^ (((b >> 63) as u64) >> 1) as i64
}

/// Writes into `out` the largest key of each point's 3x3 neighbourhood within one periodic plane of `n1` rows of `n2`.
fn plane_max(vals: &[f64], n1: usize, n2: usize, row_max: &mut Vec<i64>, out: &mut Vec<i64>) {
    row_max.resize(n1 * n2, 0);
    out.resize(n1 * n2, 0);
    for (src, dst) in vals.chunks_exact(n2).zip(row_max.chunks_exact_mut(n2)) {
        if n2 == 1 {
            dst[0] = key(src[0]);
            continue;
        }
        dst[0] = key(src[n2 - 1]).max(key(src[0])).max(key(src[1]));
        for p in 1..n2 - 1 {
            dst[p] = key(src[p - 1]).max(key(src[p])).max(key(src[p + 1]));
        }
        dst[n2 - 1] = key(src[n2 - 2]).max(key(src[n2 - 1])).max(key(src[0]));
    }
    for (i1, dst) in out.chunks_exact_mut(n2).enumerate() {
        let row = |i: usize| &row_max[i * n2..(i + 1) * n2];
        let (a, b, c) = (row((i1 + n1 - 1) % n1), row(i1), row((i1 + 1) % n1));
        for (k, d) in dst.iter_mut().enumerate() {
            *d = a[k].max(b[k]).max(c[k]);
        }
    }
}

/// Periodic 3D local maxima of the grid, largest first. Ties are broken towards the lower flat
/// index: of two equal neighbouring values only the lower-index one is a peak. The 3x3x3
/// neighbourhood maximum, built from separable passes, selects the candidates, which are then
/// checked against their 26 neighbours.
pub fn peaks(grid: &Grid3, n: usize, ws: &mut PeakWorkspace) -> Vec<([usize; 3], f64)> {
    let [n0, n1, n2] = grid.dims;
    let v = &grid.values;
    let plane = n1 * n2;
    let beats = |a: usize, b: usize| v[a].total_cmp(&v[b]).then(b.cmp(&a)).is_gt();
    let is_peak = |idx: usize| {
        let (i0, i1, i2) = (idx / plane, (idx / n2) % n1, idx % n2);
        for d0 in [n0 - 1, 0, 1] {
            for d1 in [n1 - 1, 0, 1] {
                for d2 in [n2 - 1, 0, 1] {
                    let nb = (((i0 + d0) % n0) * n1 + (i1 + d1) % n1) * n2 + (i2 + d2) % n2;
                    if nb != idx && !beats(idx, nb) {
                        return false;
                    }
                }
            }
        }
        true
    };
    let PeakWorkspace {
        row_max,
        first,
        prev,
        cur,
        next,
    } = ws;
    let at = |i0: usize| &v[i0 * plane..(i0 + 1) * plane];
    plane_max(at(0), n1, n2, row_max, first);
    plane_max(at(n0 - 1), n1, n2, row_max, prev);
    cur.clone_from(first);
    let mut found: Vec<usize> = Vec::new();
    for i0 in 0..n0 {
        if i0 + 1 < n0 {
            plane_max(at(i0 + 1), n1, n2, row_max, next);
        } else {
            next.clone_from(first);
        }
        let base = i0 * plane;
        for (i, &x) in at(i0).iter().enumerate() {
            if key(x) >= prev[i].max(cur[i]).max(next[i]) && is_peak(base + i) {
                found.push(base + i);
            }
        }
        std::mem::swap(prev, cur);
        std::mem::swap(cur, next);
    }
    let order = |&a: &usize, &b: &usize| v[b].total_cmp(&v[a]).then(a.cmp(&b));
    if found.len() > n {
        if n > 0 {
            found.select_nth_unstable_by(n - 1, order);
        }
        found.truncate(n);
    }
    found.sort_unstable_by(order);
    found
        .into_iter()
        .map(|idx| ([idx / plane, (idx / n2) % n1, idx % n2], v[idx]))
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
        let modes = &layout.modes;
        for (m, mirror) in modes.iter().zip(modes.iter().rev()) {
            assert_eq!(m.n, mirror.n.map(|x| -x));
        }
        let fb = Factors::new(&layout, &b, &groups).unwrap();
        let ops = lattice_ops(cell, true);
        let maps = layout.index_maps(ops.iter().map(|op| &op.m)).unwrap();
        let mut mapped = fb.clone();
        for (op, map) in ops.iter().zip(&maps).skip(1) {
            fb.mapped_into(map, &mut mapped);
            assert_eq!(mapped.s, fb.rotated(&op.m).s);
        }
        for op in ops {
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
    fn mirrored_modes_equal_the_direct_sum_bit_for_bit() {
        let l = [6.0, 7.0, 8.0];
        let cell = ortho(l);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut points = random_points(&mut rng, 6, l);
        points.extend([
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 4.0],
            [6.0, 7.0, 8.0],
            [0.0, 3.5, 0.0],
        ]);
        points.push([0.0, 0.0, 0.0]);
        let groups = Groups::new(vec![(0..5).collect(), (5..10).collect(), vec![10]], 11).unwrap();
        let layout = Layout::new(&cell, 0.8).unwrap();
        let factors = Factors::new(&layout, &points, &groups).unwrap();
        for (group, acc) in groups.iter().zip(&factors.s) {
            for (mode, got) in layout.modes.iter().zip(acc) {
                let mut want = Complex64::new(0.0, 0.0);
                for &j in group {
                    let p = points[j as usize];
                    let mut term = Complex64::new(1.0, 0.0);
                    for a in 0..3 {
                        let f: f64 = (0..3).map(|c| p[c] * layout.inverse[c][a]).sum();
                        let f = f - f.floor();
                        let phase = (f64::from(mode.n[a]) * f).fract();
                        let (sin, cos) = (-2.0 * PI * phase).sin_cos();
                        term *= Complex64::new(cos, sin);
                    }
                    want += term;
                }
                assert_eq!(
                    (got.re.to_bits(), got.im.to_bits()),
                    (want.re.to_bits(), want.im.to_bits()),
                    "mode {:?}: {got} vs {want}",
                    mode.n
                );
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

    /// The 27-neighbour scan that `peaks` replaces.
    fn peaks_reference(grid: &Grid3, n: usize) -> Vec<([usize; 3], f64)> {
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
                                let nb =
                                    (((i0 + d0) % n0) * n1 + (i1 + d1) % n1) * n2 + (i2 + d2) % n2;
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

    #[test]
    fn peaks_match_reference() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let mut ws = PeakWorkspace::default();
        for dims in [
            [1, 1, 1],
            [1, 3, 5],
            [2, 2, 3],
            [5, 7, 3],
            [4, 4, 4],
            [9, 7, 11],
        ] {
            for case in 0..200 {
                let levels = [0u32, 2, 4][case % 3];
                let values = (0..dims.iter().product::<usize>())
                    .map(|_| match rng.gen_range(0..40) {
                        0 if case % 4 == 3 => f64::NAN,
                        1 if case % 4 == 3 => -f64::NAN,
                        2 => -0.0,
                        _ if levels == 0 => rng.gen_range(-1.0..1.0),
                        _ => f64::from(rng.gen_range(0..levels)),
                    })
                    .collect();
                let grid = Grid3 { dims, values };
                for n in [1, 4, 1000] {
                    let want = peaks_reference(&grid, n);
                    let got = peaks(&grid, n, &mut ws);
                    assert_eq!(got.len(), want.len(), "dims {dims:?} case {case}");
                    for (g, w) in got.iter().zip(&want) {
                        assert!(
                            g.0 == w.0 && g.1.to_bits() == w.1.to_bits(),
                            "dims {dims:?} case {case}"
                        );
                    }
                }
            }
        }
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
        let found = peaks(&grid, 5, &mut PeakWorkspace::default());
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
        let found = peaks(&grid, 4, &mut PeakWorkspace::default());
        assert_eq!(found[0].0, target);
        assert!(found.windows(2).all(|w| w[0].1 >= w[1].1));
    }
}
