use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use crate::blocks::overlap::Coefficients;
use crate::blocks::rotation::{from_euler_zyz, Rotation};
use crate::blocks::wigner::SmallD;

/// Rotation-group grid of the overlap, sampled at `a_j = 2 pi j / N`, `b_k = pi (2k + 1) / (4B)`, `g_j' = 2 pi j' / N` with `B = lmax + 1` and `N = 2B`.
pub struct Grid {
    lmax: usize,
    n: usize,
    small_d: Vec<SmallD>,
    fft: Arc<dyn Fft<f64>>,
}

#[derive(Debug)]
pub struct GridWorkspace {
    spectrum: Vec<Complex64>,
    odd: Vec<Complex64>,
    transposed: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl std::fmt::Debug for Grid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grid")
            .field("lmax", &self.lmax)
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl Grid {
    pub fn new(lmax: usize) -> Grid {
        let n = 2 * (lmax + 1);
        let small_d = (0..n)
            .map(|k| SmallD::new(lmax, PI * (2 * k + 1) as f64 / (2 * n) as f64))
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(n);
        Grid {
            lmax,
            n,
            small_d,
            fft,
        }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn workspace(&self) -> GridWorkspace {
        let zero = Complex64::new(0.0, 0.0);
        GridWorkspace {
            spectrum: vec![zero; self.n * self.n],
            odd: vec![zero; self.n * self.n],
            transposed: vec![zero; self.n * self.n],
            scratch: vec![zero; self.fft.get_inplace_scratch_len()],
        }
    }

    pub fn rotation(&self, index: usize) -> Rotation {
        let n = self.n;
        let (j, k, jp) = (index / (n * n), index / n % n, index % n);
        let step = 2.0 * PI / n as f64;
        from_euler_zyz(
            step * j as f64,
            PI * (2 * k + 1) as f64 / (2 * n) as f64,
            step * jp as f64,
        )
    }

    /// Adds the `l` block of the spectrum, scaled by `sign`, into `target` at the FFT layout.
    fn accumulate(
        &self,
        cl: &[Complex64],
        dl: &[f64],
        l: usize,
        sign: f64,
        target: &mut [Complex64],
    ) {
        let n = self.n;
        let w = 2 * l + 1;
        for (m, (c, d)) in cl.chunks_exact(w).zip(dl.chunks_exact(w)).enumerate() {
            let row = if m < l { m + n - l } else { m - l } * n;
            let t = &mut target[row..row + n];
            for (x, (c, d)) in t[n - l..].iter_mut().zip(c[..l].iter().zip(&d[..l])) {
                *x += c * (d * sign);
            }
            for (x, (c, d)) in t[..=l].iter_mut().zip(c[l..].iter().zip(&d[l..])) {
                *x += c * (d * sign);
            }
        }
    }

    /// Column FFT of `ws.spectrum` (already row-transformed), left in `ws.transposed` indexed `[j'][j]`.
    fn columns(&self, ws: &mut GridWorkspace) {
        let n = self.n;
        for (i, row) in ws.spectrum.chunks_exact(n).enumerate() {
            for (jp, v) in row.iter().enumerate() {
                ws.transposed[jp * n + i] = *v;
            }
        }
        self.fft
            .process_with_scratch(&mut ws.transposed, &mut ws.scratch);
    }

    fn scatter(
        &self,
        ws: &GridWorkspace,
        k: usize,
        out: &mut [f64],
        pick: impl Fn(Complex64) -> f64,
    ) {
        let n = self.n;
        for jp in 0..n {
            for j in 0..n {
                out[(j * n + k) * n + jp] = pick(ws.transposed[jp * n + j]);
            }
        }
    }

    /// Writes the grid for the proper target into `proper` and for the inverted target into `mirrored`; equal to `Grid::evaluate` with `flip_odd` false and true. The even-`l` and odd-`l` spectra are built once; as both outputs are real, one column FFT of `(E + O) + i (E - O)` yields them as real and imaginary parts. This requires every `l` block of `c` to be Hermitian, as the blocks from `overlap::coefficients` are; only then are both 2D transforms real.
    pub(crate) fn evaluate_pair(
        &self,
        c: &Coefficients,
        ws: &mut GridWorkspace,
        proper: &mut Vec<f64>,
        mirrored: &mut Vec<f64>,
    ) {
        assert!(
            c.lmax() >= self.lmax,
            "coefficients below the grid bandlimit"
        );
        let n = self.n;
        proper.resize(n * n * n, 0.0);
        mirrored.resize(n * n * n, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        ws.odd.resize(n * n, zero);
        for (k, d) in self.small_d.iter().enumerate() {
            ws.spectrum.fill(zero);
            ws.odd.fill(zero);
            for l in 0..=self.lmax {
                let target = if l % 2 == 1 {
                    &mut ws.odd
                } else {
                    &mut ws.spectrum
                };
                self.accumulate(c.block(l), d.block(l), l, 1.0, target);
            }
            self.fft
                .process_with_scratch(&mut ws.spectrum, &mut ws.scratch);
            self.fft.process_with_scratch(&mut ws.odd, &mut ws.scratch);
            for (e, o) in ws.spectrum.iter_mut().zip(&ws.odd) {
                let (sum, diff) = (*e + *o, *e - *o);
                *e = sum + Complex64::new(-diff.im, diff.re);
            }
            self.columns(ws);
            self.scatter(ws, k, proper, |v| v.re);
            self.scatter(ws, k, mirrored, |v| v.im);
        }
    }

    /// Writes `Re sum_{l,m,m'} C^l_{mm'} D^l_{mm'}` at every grid point into `out`, with odd `l` negated when `flip_odd` (the inverted target).
    pub(crate) fn evaluate(
        &self,
        c: &Coefficients,
        flip_odd: bool,
        ws: &mut GridWorkspace,
        out: &mut Vec<f64>,
    ) {
        assert!(
            c.lmax() >= self.lmax,
            "coefficients below the grid bandlimit"
        );
        let n = self.n;
        out.resize(n * n * n, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        for (k, d) in self.small_d.iter().enumerate() {
            ws.spectrum.fill(zero);
            for l in 0..=self.lmax {
                let sign = if flip_odd && l % 2 == 1 { -1.0 } else { 1.0 };
                self.accumulate(c.block(l), d.block(l), l, sign, &mut ws.spectrum);
            }
            self.fft
                .process_with_scratch(&mut ws.spectrum, &mut ws.scratch);
            self.columns(ws);
            self.scatter(ws, k, out, |v| v.re);
        }
    }
}

/// Scratch buffers for `peaks_with`.
#[derive(Debug, Default, Clone)]
pub(crate) struct PeakWorkspace {
    first: Vec<f64>,
    second: Vec<f64>,
}

impl PeakWorkspace {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            first: vec![0.0; n * n * n],
            second: vec![0.0; n * n * n],
        }
    }
}

/// Maximum that is NaN when either input is, so a NaN cell blocks every neighbour from being a peak.
#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() {
        a
    } else {
        b
    }
}

/// Fills `out` with the flat indices of the grid points not below any of their 26 neighbours (periodic in `j` and `j'`, not in `k`), best first, ties by ascending index, at most `max_peaks`. The 3x3x3 neighbourhood maximum is built from three 1D passes instead of 26 comparisons per point.
pub(crate) fn peaks_with(
    values: &[f64],
    n: usize,
    max_peaks: usize,
    ws: &mut PeakWorkspace,
    out: &mut Vec<usize>,
) {
    out.clear();
    let len = n * n * n;
    if len == 0 {
        return;
    }
    ws.first.resize(len, 0.0);
    ws.second.resize(len, 0.0);
    let (first, second) = (&mut ws.first, &mut ws.second);

    for (src, dst) in values[..len].chunks_exact(n).zip(first.chunks_exact_mut(n)) {
        dst[0] = max_nan(max_nan(src[n - 1], src[0]), src[1 % n]);
        for p in 1..n.saturating_sub(1) {
            dst[p] = max_nan(max_nan(src[p - 1], src[p]), src[p + 1]);
        }
        if n > 1 {
            dst[n - 1] = max_nan(max_nan(src[n - 2], src[n - 1]), src[0]);
        }
    }

    for (src, dst) in first
        .chunks_exact(n * n)
        .zip(second.chunks_exact_mut(n * n))
    {
        dst.copy_from_slice(src);
        for k in 0..n {
            if k > 0 {
                for (d, &s) in dst[k * n..(k + 1) * n]
                    .iter_mut()
                    .zip(&src[(k - 1) * n..k * n])
                {
                    *d = max_nan(*d, s);
                }
            }
            if k + 1 < n {
                for (d, &s) in dst[k * n..(k + 1) * n]
                    .iter_mut()
                    .zip(&src[(k + 1) * n..(k + 2) * n])
                {
                    *d = max_nan(*d, s);
                }
            }
        }
    }

    let plane = n * n;
    for j in 0..n {
        let at = j * plane;
        let prev = &second[((j + n - 1) % n) * plane..][..plane];
        let mid = &second[at..at + plane];
        let next = &second[((j + 1) % n) * plane..][..plane];
        let vals = &values[at..at + plane];
        for i in 0..plane {
            if vals[i] >= max_nan(max_nan(prev[i], mid[i]), next[i]) {
                out.push(at + i);
            }
        }
    }

    let order = |&a: &usize, &b: &usize| values[b].total_cmp(&values[a]).then(a.cmp(&b));
    if out.len() > max_peaks {
        if max_peaks > 0 {
            out.select_nth_unstable_by(max_peaks - 1, order);
        }
        out.truncate(max_peaks);
    }
    out.sort_unstable_by(order);
}

/// Whether the grid is constant up to rounding, as for a single atom, coincident atoms or radii far beyond the kernel width, so that no point is a meaningful peak.
pub(crate) fn is_flat(values: &[f64]) -> bool {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in values {
        if !v.is_finite() {
            return false;
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    hi - lo <= FLAT_TOLERANCE * hi.abs().max(1.0)
}

const FLAT_TOLERANCE: f64 = 1e-12;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::groups::Groups;
    use crate::blocks::overlap::{coefficients, Harmonics, OverlapScratch};
    use crate::Point;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn peaks(values: &[f64], n: usize, max_peaks: usize, out: &mut Vec<usize>) {
        peaks_with(values, n, max_peaks, &mut PeakWorkspace::new(n), out);
    }

    fn cluster(rng: &mut ChaCha8Rng, n: usize, spread: f64) -> Vec<Point> {
        let h = spread * 3f64.sqrt();
        let mut pts: Vec<Point> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(-h..h),
                    rng.gen_range(-h..h),
                    rng.gen_range(-h..h),
                ]
            })
            .collect();
        pts[0] = [0.0; 3];
        pts
    }

    fn build(a: &[Point], b: &[Point], groups: &Groups, lmax: usize, scale: f64) -> Coefficients {
        let mut c = Coefficients::new(lmax);
        coefficients(
            &Harmonics::new(a, lmax),
            &Harmonics::new(b, lmax),
            groups,
            scale,
            &mut c,
            &mut OverlapScratch::default(),
        );
        c
    }

    fn direct(a: &[Point], b: &[Point], groups: &Groups, r: &Rotation, scale: f64) -> f64 {
        let mut total = 0.0;
        for g in groups.iter() {
            for &i in g {
                for &j in g {
                    let p = b[j as usize];
                    let d2: f64 = (0..3)
                        .map(|c| {
                            let q: f64 = (0..3).map(|k| r[c][k] * p[k]).sum();
                            (a[i as usize][c] - q).powi(2)
                        })
                        .sum();
                    total += (-d2 / (4.0 * scale * scale)).exp();
                }
            }
        }
        total
    }

    #[test]
    fn grid_matches_direct_overlap() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let a = cluster(&mut rng, 12, 1.5);
        let b = cluster(&mut rng, 12, 1.5);
        let groups = Groups::new(vec![(0..5).collect(), (5..12).collect()], 12).unwrap();
        let scale = 0.8;
        let lmax = 24;
        let c = build(&a, &b, &groups, lmax, scale);
        let grid = Grid::new(lmax);
        let n = grid.size();
        let mut ws = grid.workspace();
        let mut out = Vec::new();
        grid.evaluate(&c, false, &mut ws, &mut out);
        assert_eq!(out.len(), n * n * n);
        let mut indices = vec![0, (n - 1) * n, n * n * n - 1, (3 * n + n - 1) * n + 5];
        indices.extend((0..6).map(|_| rng.gen_range(0..n * n * n)));
        for idx in indices {
            let want = direct(&a, &b, &groups, &grid.rotation(idx), scale);
            assert!(
                (out[idx] - want).abs() <= 1e-8 * want,
                "idx {idx}: {} vs {want}",
                out[idx]
            );
        }
    }

    #[test]
    fn grid_flip_equals_inverted_target() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let a = cluster(&mut rng, 9, 1.5);
        let b = cluster(&mut rng, 9, 1.5);
        let inverted: Vec<Point> = b.iter().map(|p| [-p[0], -p[1], -p[2]]).collect();
        let groups = Groups::single(9);
        let lmax = 10;
        let grid = Grid::new(lmax);
        let mut ws = grid.workspace();
        let (mut flipped, mut direct_out) = (Vec::new(), Vec::new());
        grid.evaluate(
            &build(&a, &b, &groups, lmax, 0.8),
            true,
            &mut ws,
            &mut flipped,
        );
        grid.evaluate(
            &build(&a, &inverted, &groups, lmax, 0.8),
            false,
            &mut ws,
            &mut direct_out,
        );
        let top = flipped.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (x, y) in flipped.iter().zip(&direct_out) {
            assert!((x - y).abs() < 1e-12 * top);
        }
    }

    #[test]
    fn evaluate_pair_matches_two_evaluates() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        for lmax in [1, 6, 10] {
            let a = cluster(&mut rng, 9, 1.5);
            let b = cluster(&mut rng, 9, 1.5);
            let c = build(&a, &b, &Groups::single(9), lmax, 0.8);
            let grid = Grid::new(lmax);
            let mut ws = grid.workspace();
            let (mut p0, mut m0) = (Vec::new(), Vec::new());
            grid.evaluate(&c, false, &mut ws, &mut p0);
            grid.evaluate(&c, true, &mut ws, &mut m0);
            let (mut p, mut m) = (Vec::new(), Vec::new());
            grid.evaluate_pair(&c, &mut ws, &mut p, &mut m);
            let top = p0.iter().chain(&m0).fold(0.0_f64, |t, v| t.max(v.abs()));
            for (want, got) in [(&p0, &p), (&m0, &m)] {
                assert_eq!(want.len(), got.len());
                for (x, y) in want.iter().zip(got) {
                    assert!((x - y).abs() <= 1e-12 * top, "lmax {lmax}: {x} vs {y}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn evaluate_timing() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let a = cluster(&mut rng, 28, 1.5);
        let b = cluster(&mut rng, 28, 1.5);
        let lmax = 10;
        let c = build(&a, &b, &Groups::single(28), lmax, 0.8);
        let grid = Grid::new(lmax);
        let mut ws = grid.workspace();
        let (mut p, mut m) = (Vec::new(), Vec::new());
        let reps = 2000;
        let time = |f: &mut dyn FnMut()| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        };
        let old = time(&mut || {
            grid.evaluate(&c, false, &mut ws, &mut p);
            grid.evaluate(&c, true, &mut ws, &mut m);
        });
        let new = time(&mut || grid.evaluate_pair(&c, &mut ws, &mut p, &mut m));
        println!("evaluate us/pair: two evaluates {old:.1}, evaluate_pair {new:.1}");
    }

    #[test]
    fn evaluate_reuses_buffers() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let a = cluster(&mut rng, 6, 1.5);
        let b = cluster(&mut rng, 6, 1.5);
        let c = build(&a, &b, &Groups::single(6), 6, 0.8);
        let grid = Grid::new(6);
        let mut ws = grid.workspace();
        let mut out = Vec::new();
        grid.evaluate(&c, false, &mut ws, &mut out);
        let (ptr, first) = (out.as_ptr(), out.clone());
        grid.evaluate(&c, false, &mut ws, &mut out);
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out, first);
    }

    #[test]
    fn grid_is_shareable() {
        fn check<T: Send + Sync>() {}
        check::<Grid>();
    }

    fn plant(values: &mut [f64], n: usize, j: usize, k: usize, jp: usize, v: f64) {
        values[(j * n + k) * n + jp] = v;
    }

    fn peaks_reference(values: &[f64], n: usize, max_peaks: usize, out: &mut Vec<usize>) {
        out.clear();
        for j in 0..n {
            for k in 0..n {
                for jp in 0..n {
                    let v = values[(j * n + k) * n + jp];
                    let is_peak = (0..3).all(|dj| {
                        let jj = (j + n + dj - 1) % n;
                        (0..3).all(|dk| {
                            let Some(kk) = (k + dk).checked_sub(1).filter(|&kk| kk < n) else {
                                return true;
                            };
                            (0..3).all(|dp| {
                                let pp = (jp + n + dp - 1) % n;
                                values[(jj * n + kk) * n + pp] <= v
                            })
                        })
                    });
                    if is_peak {
                        out.push((j * n + k) * n + jp);
                    }
                }
            }
        }
        out.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
        out.truncate(max_peaks);
    }

    #[test]
    fn peaks_with_matches_reference() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut want = Vec::new();
        let mut got = Vec::new();
        for n in [4, 8, 22] {
            let mut ws = PeakWorkspace::new(n);
            for case in 0..300 {
                let levels = [0u32, 2, 5][case % 3];
                let nan_rate = if case % 4 == 3 { 0.03 } else { 0.0 };
                let values: Vec<f64> = (0..n * n * n)
                    .map(|_| {
                        if rng.gen_bool(nan_rate) {
                            f64::NAN
                        } else if levels == 0 {
                            rng.gen_range(-1.0..1.0)
                        } else {
                            f64::from(rng.gen_range(0..levels)) - 0.0
                        }
                    })
                    .collect();
                let max_peaks = [1, 3, 10, 5000][case % 4];
                peaks_reference(&values, n, max_peaks, &mut want);
                peaks_with(&values, n, max_peaks, &mut ws, &mut got);
                assert_eq!(got, want, "n {n} case {case}");
                peaks(&values, n, max_peaks, &mut got);
                assert_eq!(got, want, "n {n} case {case} (wrapper)");
            }
        }
    }

    #[test]
    #[ignore]
    fn peaks_timing() {
        let n = 22;
        let values: Vec<f64> = (0..n * n * n)
            .map(|i| {
                let (j, k, p) = (i / (n * n), i / n % n, i % n);
                let t = |x: usize| x as f64 * std::f64::consts::TAU / n as f64;
                (2.0 * t(j)).sin() * t(k).sin()
                    + (3.0 * t(p)).cos()
                    + 0.01 * ((i * 7919) % 101) as f64
            })
            .collect();
        let mut out = Vec::new();
        let mut ws = PeakWorkspace::new(n);
        let reps = 2000;
        let time = |f: &mut dyn FnMut()| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        };
        let old = time(&mut || peaks_reference(&values, n, 10, &mut out));
        let new = time(&mut || peaks_with(&values, n, 10, &mut ws, &mut out));
        println!("peaks us/call: reference {old:.1}, separable {new:.1}");
    }

    #[test]
    fn peaks_finds_known_maxima() {
        let n = 8;
        let mut values = vec![0.0; n * n * n];
        plant(&mut values, n, 0, 3, 4, 5.0);
        plant(&mut values, n, 7, 3, 4, 4.5);
        plant(&mut values, n, 3, 0, 2, 3.0);
        plant(&mut values, n, 5, 6, 7, 6.0);
        plant(&mut values, n, 5, 6, 0, 5.5);
        let mut out = Vec::new();
        peaks(&values, n, 3, &mut out);
        let at = |j, k, jp| (j * n + k) * n + jp;
        assert_eq!(out, vec![at(5, 6, 7), at(0, 3, 4), at(3, 0, 2)]);
    }

    #[test]
    fn peaks_ties_are_deterministic() {
        let n = 4;
        let values = vec![1.0; n * n * n];
        let mut out = Vec::new();
        peaks(&values, n, 5, &mut out);
        assert_eq!(out, vec![0, 1, 2, 3, 4]);
    }
}
