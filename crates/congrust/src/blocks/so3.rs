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

    /// Writes `Re sum_{l,m,m'} C^l_{mm'} D^l_{mm'}` at every grid point into `out`, with odd `l` negated when `flip_odd` (the inverted target).
    pub fn evaluate(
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
                let w = 2 * l + 1;
                let sign = if flip_odd && l % 2 == 1 { -1.0 } else { 1.0 };
                let (cl, dl) = (c.block(l), d.block(l));
                for m in 0..w {
                    let row = (m + n - l) % n * n;
                    for mp in 0..w {
                        ws.spectrum[row + (mp + n - l) % n] +=
                            cl[m * w + mp] * (dl[m * w + mp] * sign);
                    }
                }
            }
            self.fft
                .process_with_scratch(&mut ws.spectrum, &mut ws.scratch);
            for (i, row) in ws.spectrum.chunks_exact(n).enumerate() {
                for (jp, v) in row.iter().enumerate() {
                    ws.transposed[jp * n + i] = *v;
                }
            }
            self.fft
                .process_with_scratch(&mut ws.transposed, &mut ws.scratch);
            for jp in 0..n {
                for j in 0..n {
                    out[(j * n + k) * n + jp] = ws.transposed[jp * n + j].re;
                }
            }
        }
    }
}

/// Fills `out` with the flat indices of the grid points not below any of their 26 neighbours (periodic in `j` and `j'`, not in `k`), best first, ties by ascending index, at most `max_peaks`.
pub fn peaks(values: &[f64], n: usize, max_peaks: usize, out: &mut Vec<usize>) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::groups::Groups;
    use crate::blocks::overlap::{coefficients, Harmonics, OverlapScratch};
    use crate::Point;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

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
