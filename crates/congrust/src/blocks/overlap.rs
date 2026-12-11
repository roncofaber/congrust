use std::f64::consts::PI;

use num_complex::Complex64;

use crate::blocks::groups::Groups;
use crate::Point;

const PAIR_CUTOFF: f64 = 40.0;
const MILLER_EXTRA: usize = 30;
const RESCALE: f64 = 1e100;

/// Fills `out[0..=lmax]` with `exp(-z) i_l(z)`, the exponentially scaled modified spherical Bessel functions of the first kind, for `z >= 0`.
pub fn scaled_spherical_in(lmax: usize, z: f64, out: &mut [f64]) {
    let out = &mut out[..=lmax];
    if z <= 0.0 {
        out.fill(0.0);
        out[0] = 1.0;
        return;
    }
    if z < 1.0 {
        series(z, out);
        return;
    }
    let si0 = -(-2.0 * z).exp_m1() / (2.0 * z);
    if (lmax * (lmax + 1)) as f64 <= 4.0 * z {
        out[0] = si0;
        if lmax >= 1 {
            let e2 = (-2.0 * z).exp();
            out[1] = (0.5 * (1.0 + e2) - si0) / z;
        }
        for l in 1..lmax {
            out[l + 1] = out[l - 1] - (2 * l + 1) as f64 / z * out[l];
        }
    } else {
        miller(z, si0, out);
    }
}

fn series(z: f64, out: &mut [f64]) {
    let h = 0.5 * z * z;
    let mut lead = (-z).exp();
    for (l, slot) in out.iter_mut().enumerate() {
        if l > 0 {
            lead *= z / (2 * l + 1) as f64;
        }
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut k = 1.0;
        while term > 1e-17 * sum {
            term *= h / (k * (2.0 * k + (2 * l) as f64 + 1.0));
            sum += term;
            k += 1.0;
        }
        *slot = lead * sum;
    }
}

fn miller(z: f64, si0: f64, out: &mut [f64]) {
    let lmax = out.len() - 1;
    let top = (lmax + MILLER_EXTRA).max(((lmax * lmax) as f64 + 40.0 * z).sqrt().ceil() as usize);
    let mut next = 0.0;
    let mut cur = 1.0;
    for l in (1..=top).rev() {
        if l <= lmax {
            out[l] = cur;
        }
        let prev = next + (2 * l + 1) as f64 / z * cur;
        next = cur;
        cur = prev;
        if cur > RESCALE {
            cur /= RESCALE;
            next /= RESCALE;
            for v in out.iter_mut().skip(l.min(lmax + 1)) {
                *v /= RESCALE;
            }
        }
    }
    out[0] = cur;
    let norm = si0 / cur;
    for v in out.iter_mut() {
        *v *= norm;
    }
}

/// Fills `out[l * l + (m + l)]` with the complex orthonormal `Y_lm` (Condon-Shortley phase) in the direction of `point`, with `theta` the polar angle. The origin uses the direction `(0, 0, 1)`.
pub fn spherical_harmonics(lmax: usize, point: Point, out: &mut [Complex64]) {
    let rho = point[0].hypot(point[1]);
    let r = rho.hypot(point[2]);
    let (x, s, phi) = if r == 0.0 {
        (1.0, 0.0, 0.0)
    } else if rho == 0.0 {
        (point[2].signum(), 0.0, 0.0)
    } else {
        (point[2] / r, rho / r, point[1].atan2(point[0]))
    };
    let out = &mut out[..(lmax + 1) * (lmax + 1)];
    let mut diag = (1.0 / (4.0 * PI)).sqrt();
    for m in 0..=lmax {
        if m > 0 {
            diag *= -s * ((2 * m + 1) as f64 / (2 * m) as f64).sqrt();
        }
        let (sin, cos) = (m as f64 * phi).sin_cos();
        let phase = Complex64::new(cos, sin);
        let mut put = |l: usize, p: f64| {
            let y = phase * p;
            out[l * l + l + m] = y;
            out[l * l + l - m] = if m % 2 == 0 { y.conj() } else { -y.conj() };
        };
        put(m, diag);
        if m == lmax {
            break;
        }
        let mut p_prev = diag;
        let mut p_cur = ((2 * m + 3) as f64).sqrt() * x * diag;
        put(m + 1, p_cur);
        for l in m + 2..=lmax {
            let (lf, mf) = (l as f64, m as f64);
            let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
            let b = (((lf - 1.0).powi(2) - mf * mf) / (4.0 * (lf - 1.0).powi(2) - 1.0)).sqrt();
            let p_next = a * (x * p_cur - b * p_prev);
            put(l, p_next);
            p_prev = p_cur;
            p_cur = p_next;
        }
    }
}

/// Per-atom radii and spherical harmonics of a centered structure; row `i` of `values` has length `(lmax + 1)^2`.
#[derive(Debug, Clone)]
pub struct Harmonics {
    pub lmax: usize,
    pub radii: Vec<f64>,
    pub values: Vec<Complex64>,
}

impl Harmonics {
    pub fn new(centered: &[Point], lmax: usize) -> Harmonics {
        let width = (lmax + 1) * (lmax + 1);
        let mut radii = Vec::with_capacity(centered.len());
        let mut values = vec![Complex64::new(0.0, 0.0); centered.len() * width];
        for (p, row) in centered.iter().zip(values.chunks_exact_mut(width)) {
            radii.push(p[0].hypot(p[1]).hypot(p[2]));
            spherical_harmonics(lmax, *p, row);
        }
        Harmonics {
            lmax,
            radii,
            values,
        }
    }

    fn row(&self, i: usize) -> &[Complex64] {
        let width = (self.lmax + 1) * (self.lmax + 1);
        &self.values[i * width..(i + 1) * width]
    }
}

/// Overlap coefficients `C^l_{mm'}`, stored as row-major `(2l+1)^2` blocks indexed `(m + l, m' + l)`.
#[derive(Debug, Clone)]
pub struct Coefficients {
    lmax: usize,
    data: Vec<Complex64>,
}

impl Coefficients {
    pub fn new(lmax: usize) -> Coefficients {
        Coefficients {
            lmax,
            data: vec![Complex64::new(0.0, 0.0); Self::offset(lmax + 1)],
        }
    }

    fn offset(l: usize) -> usize {
        l * (4 * l * l).saturating_sub(1) / 3
    }

    pub fn lmax(&self) -> usize {
        self.lmax
    }

    pub(crate) fn block(&self, l: usize) -> &[Complex64] {
        &self.data[Self::offset(l)..Self::offset(l + 1)]
    }

    pub(crate) fn block_mut(&mut self, l: usize) -> &mut [Complex64] {
        &mut self.data[Self::offset(l)..Self::offset(l + 1)]
    }
}

#[derive(Debug, Default)]
pub struct OverlapScratch {
    order: Vec<u32>,
    radii: Vec<f64>,
    si: Vec<f64>,
    row: Vec<Complex64>,
}

/// Fills `out` (up to `out.lmax()`) with the coefficients of the Gaussian overlap of `a` with `b` of width `scale`, summed over same-group pairs.
pub(crate) fn coefficients(
    a: &Harmonics,
    b: &Harmonics,
    groups: &Groups,
    scale: f64,
    out: &mut Coefficients,
    scratch: &mut OverlapScratch,
) {
    let lmax = out.lmax;
    debug_assert!(a.lmax >= lmax && b.lmax >= lmax);
    let width = (lmax + 1) * (lmax + 1);
    let quarter = 1.0 / (4.0 * scale * scale);
    let half = 1.0 / (2.0 * scale * scale);
    let reach = 2.0 * scale * PAIR_CUTOFF.sqrt();
    out.data.fill(Complex64::new(0.0, 0.0));
    scratch.si.resize(lmax + 1, 0.0);
    scratch.row.resize(width, Complex64::new(0.0, 0.0));
    for members in groups.iter() {
        scratch.order.clear();
        scratch.order.extend_from_slice(members);
        scratch
            .order
            .sort_unstable_by(|&i, &j| b.radii[i as usize].total_cmp(&b.radii[j as usize]));
        scratch.radii.clear();
        scratch
            .radii
            .extend(scratch.order.iter().map(|&j| b.radii[j as usize]));
        for &i in members {
            let ra = a.radii[i as usize];
            scratch.row.fill(Complex64::new(0.0, 0.0));
            let start = scratch.radii.partition_point(|&r| r < ra - reach);
            for (k, &rb) in scratch.radii.iter().enumerate().skip(start) {
                if rb > ra + reach {
                    break;
                }
                scaled_spherical_in(lmax, ra * rb * half, &mut scratch.si);
                let gauss = 4.0 * PI * (-(ra - rb) * (ra - rb) * quarter).exp();
                let yb = b.row(scratch.order[k] as usize);
                for l in 0..=lmax {
                    let w = gauss * scratch.si[l];
                    let range = l * l..(l + 1) * (l + 1);
                    for (t, y) in scratch.row[range.clone()].iter_mut().zip(&yb[range]) {
                        *t += y.conj() * w;
                    }
                }
            }
            let ya = a.row(i as usize);
            for l in 0..=lmax {
                let n = 2 * l + 1;
                let t = &scratch.row[l * l..l * l + n];
                let block = out.block_mut(l);
                for (m, y) in ya[l * l..l * l + n].iter().enumerate() {
                    for (c, tv) in block[m * n..(m + 1) * n].iter_mut().zip(t) {
                        *c += y * tv;
                    }
                }
            }
        }
    }
}

/// Permutation-invariant overlap of `a` with the already rotated target `b_rotated`, summed within groups, and its gradient with respect to a small left rotation of `b_rotated`.
pub fn direct_overlap(
    a: &[Point],
    b_rotated: &[Point],
    groups: &Groups,
    scale: f64,
) -> (f64, [f64; 3]) {
    let inv = 1.0 / (4.0 * scale * scale);
    let mut value = 0.0;
    let mut grad = [0.0; 3];
    for group in groups.iter() {
        for &i in group {
            let p = a[i as usize];
            for &j in group {
                let c = b_rotated[j as usize];
                let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let e = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * inv;
                if e > PAIR_CUTOFF {
                    continue;
                }
                let w = (-e).exp();
                value += w;
                let h = 2.0 * w * inv;
                grad[0] += h * (c[1] * p[2] - c[2] * p[1]);
                grad[1] += h * (c[2] * p[0] - c[0] * p[2]);
                grad[2] += h * (c[0] * p[1] - c[1] * p[0]);
            }
        }
    }
    (value, grad)
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;
    use crate::blocks::rotation::from_euler_zyz;
    use crate::blocks::wigner::big_d;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::f64::consts::PI;

    #[test]
    fn direct_overlap_gradient_matches_finite_difference() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut cloud = |n: usize| -> Vec<Point> {
            (0..n)
                .map(|_| std::array::from_fn(|_| rng.gen_range(-2.0..2.0)))
                .collect()
        };
        let a = cloud(12);
        let b = cloud(12);
        let groups = Groups::new(vec![(0..5).collect(), (5..12).collect()], 12).unwrap();
        let scale = 1.3;
        let (value, grad) = direct_overlap(&a, &b, &groups, scale);
        assert!(value > 0.0);
        let h = 1e-6;
        for (axis, &analytic) in grad.iter().enumerate() {
            let moved = |sign: f64| -> f64 {
                let w = h * sign;
                let (c, s) = (w.cos(), w.sin());
                let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
                let rotated: Vec<Point> = b
                    .iter()
                    .map(|p| {
                        let mut q = *p;
                        q[i] = c * p[i] - s * p[j];
                        q[j] = s * p[i] + c * p[j];
                        q
                    })
                    .collect();
                direct_overlap(&a, &rotated, &groups, scale).0
            };
            let numeric = (moved(1.0) - moved(-1.0)) / (2.0 * h);
            let err = (numeric - analytic).abs() / analytic.abs().max(1e-3);
            assert!(err < 1e-6, "axis {axis}: {numeric} vs {analytic}");
        }
    }

    const SCALED_I: [(usize, f64, f64); 73] = [
        (0, 0.0, 1.0),
        (1, 0.0, 0.0),
        (2, 0.0, 0.0),
        (5, 0.0, 0.0),
        (10, 0.0, 0.0),
        (20, 0.0, 0.0),
        (0, 1e-8, 0.99999999000000007),
        (1, 1e-8, 3.3333333000000002e-9),
        (2, 1e-8, 6.6666666000000004e-18),
        (5, 1e-8, 9.6200095238095243e-45),
        (10, 1e-8, 7.2730918728265039e-91),
        (20, 1e-8, 7.6259789286323529e-186),
        (0, 1e-3, 0.99900066633346662),
        (1, 1e-3, 0.00033300019991114285),
        (2, 1e-3, 6.6600038079370369e-8),
        (5, 1e-3, 9.6103947884220469e-20),
        (10, 1e-3, 7.2658226468986237e-41),
        (20, 1e-3, 7.6183569261916192e-86),
        (0, 0.5, 0.63212055882855768),
        (1, 0.5, 0.10363832351432696),
        (2, 0.5, 0.01029061774259589),
        (5, 0.5, 1.8409903951734993e-6),
        (10, 0.5, 4.3314336243215914e-14),
        (20, 0.5, 4.4239565559456591e-32),
        (0, 1.0, 0.43233235838169365),
        (1, 1.0, 0.13533528323661269),
        (2, 1.0, 0.026326508671855578),
        (5, 1.0, 3.6774102726997156e-5),
        (10, 1.0, 2.7343719371837065e-11),
        (20, 1.0, 2.8382441747915586e-26),
        (0, 5.0, 0.099995460007023752),
        (1, 5.0, 0.080005447991571498),
        (2, 5.0, 0.051992191212080853),
        (5, 5.0, 0.0050207196820615377),
        (10, 5.0, 8.14896542424302e-6),
        (20, 5.0, 6.5413784733448609e-14),
        (0, 10.0, 0.049999999896942319),
        (1, 10.0, 0.045000000113363449),
        (2, 10.0, 0.036499999862933284),
        (5, 10.0, 0.01075250041985184),
        (10, 10.0, 0.00024808980724992776),
        (20, 10.0, 1.0766791183609912e-9),
        (0, 30.0, 0.016666666666666667),
        (1, 30.0, 0.016111111111111111),
        (2, 30.0, 0.015055555555555556),
        (5, 30.0, 0.010037314814814815),
        (10, 30.0, 0.0026336406797553727),
        (20, 30.0, 1.7523542994802165e-5),
        (0, 100.0, 0.005),
        (1, 100.0, 0.00495),
        (2, 100.0, 0.0048515),
        (5, 100.0, 0.0043004467775),
        (10, 100.0, 0.0028782369842365036),
        (20, 100.0, 0.00061037055456988204),
        (0, 700.0, 0.00071428571428571429),
        (1, 700.0, 0.00071326530612244898),
        (2, 700.0, 0.00071122886297376093),
        (5, 700.0, 0.00069913178123296841),
        (10, 700.0, 0.00066027531177275356),
        (20, 700.0, 0.0005290537138024333),
        (0, 2000.0, 0.00025),
        (1, 2000.0, 0.000249875),
        (2, 2000.0, 0.0002496251875),
        (5, 2000.0, 0.00024813154938975824),
        (10, 2000.0, 0.00024321701302970001),
        (20, 2000.0, 0.00022507542648013817),
        (30, 60.0, 3.9550628003766038e-6),
        (50, 100.0, 1.7636697767907211e-8),
        (64, 130.0, 5.5629246889909449e-10),
        (64, 2000.0, 8.8348659698204569e-5),
        (30, 1000.0, 0.00031400581390920875),
        (64, 40.0, 2.375074884444022e-22),
        (64, 8.0, 1.2643968886914729e-55),
    ];

    fn ylm_ref(l: usize, m: i32, theta: f64, phi: f64) -> Complex64 {
        let mut out = vec![Complex64::new(0.0, 0.0); (l + 1) * (l + 1)];
        let p = [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ];
        spherical_harmonics(l, p, &mut out);
        out[l * l + (m + l as i32) as usize]
    }

    #[test]
    fn scaled_bessel_matches_reference() {
        for &(l, z, want) in SCALED_I.iter() {
            for lmax in [l, 64] {
                let mut out = vec![0.0; lmax + 1];
                scaled_spherical_in(lmax, z, &mut out);
                let got = out[l];
                if want == 0.0 {
                    assert_eq!(got, 0.0, "l={l} z={z}");
                } else {
                    assert!(
                        ((got - want) / want).abs() <= 1e-12,
                        "l={l} z={z} lmax={lmax}: got {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn scaled_bessel_is_independent_of_lmax() {
        for z in [0.3, 1.0, 7.5, 25.0, 60.0, 200.0, 400.0] {
            let mut short = vec![0.0; 41];
            let mut long = vec![0.0; 101];
            scaled_spherical_in(40, z, &mut short);
            scaled_spherical_in(100, z, &mut long);
            for l in 0..=40 {
                assert!(
                    ((short[l] - long[l]) / long[l]).abs() < 1e-12,
                    "l={l} z={z}"
                );
            }
        }
    }

    #[test]
    fn harmonics_match_reference() {
        let cases = [
            (
                10,
                3,
                0.9,
                -2.1,
                Complex64::new(0.15307707619656089, -0.00257418662193497),
            ),
            (
                7,
                -5,
                2.2,
                0.4,
                Complex64::new(-0.18474667141639245, -0.4036788416496949),
            ),
            (
                15,
                15,
                1.1,
                0.3,
                Complex64::new(0.02236144301827981, 0.10369743649468875),
            ),
        ];
        for (l, m, theta, phi, want) in cases {
            let got = ylm_ref(l, m, theta, phi);
            assert!((got - want).norm() < 1e-13, "l={l} m={m}: {got} vs {want}");
        }
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let p = [
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
        ];
        let mut out = vec![Complex64::new(0.0, 0.0); 21 * 21];
        spherical_harmonics(20, p, &mut out);
        for l in 0..=20 {
            let s: f64 = out[l * l..(l + 1) * (l + 1)]
                .iter()
                .map(|y| y.norm_sqr())
                .sum();
            let want = (2 * l + 1) as f64 / (4.0 * std::f64::consts::PI);
            assert!((s - want).abs() < 1e-12 * want, "l={l}");
        }
    }

    #[test]
    fn harmonics_at_origin_use_the_z_axis() {
        let mut out = vec![Complex64::new(0.0, 0.0); 9];
        spherical_harmonics(2, [0.0; 3], &mut out);
        let mut z = vec![Complex64::new(0.0, 0.0); 9];
        spherical_harmonics(2, [0.0, 0.0, 1.0], &mut z);
        assert_eq!(out, z);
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

    fn rotate(r: &[[f64; 3]; 3], p: Point) -> Point {
        let mut o = [0.0; 3];
        for i in 0..3 {
            o[i] = (0..3).map(|k| r[i][k] * p[k]).sum();
        }
        o
    }

    fn direct(a: &[Point], b: &[Point], groups: &Groups, r: &[[f64; 3]; 3], scale: f64) -> f64 {
        let mut total = 0.0;
        for g in groups.iter() {
            for &i in g {
                for &j in g {
                    let q = rotate(r, b[j as usize]);
                    let d2: f64 = (0..3).map(|c| (a[i as usize][c] - q[c]).powi(2)).sum();
                    total += (-d2 / (4.0 * scale * scale)).exp();
                }
            }
        }
        total
    }

    fn expand(c: &Coefficients, r: &[[f64; 3]; 3]) -> Complex64 {
        let d = big_d(c.lmax(), r);
        let mut total = Complex64::new(0.0, 0.0);
        for (l, dl) in d.iter().enumerate() {
            for (x, y) in c.block(l).iter().zip(dl) {
                total += x * y;
            }
        }
        total
    }

    fn build(a: &[Point], b: &[Point], groups: &Groups, lmax: usize, scale: f64) -> Coefficients {
        let ha = Harmonics::new(a, lmax);
        let hb = Harmonics::new(b, lmax);
        let mut c = Coefficients::new(lmax);
        coefficients(
            &ha,
            &hb,
            groups,
            scale,
            &mut c,
            &mut OverlapScratch::default(),
        );
        c
    }

    #[test]
    fn expansion_equals_direct_overlap() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let a = cluster(&mut rng, 12, 1.5);
        let b = cluster(&mut rng, 12, 1.5);
        let groups = Groups::new(vec![(0..5).collect(), (5..12).collect()], 12).unwrap();
        let scale = 0.8;
        let c = build(&a, &b, &groups, 30, scale);
        for _ in 0..5 {
            let r = from_euler_zyz(
                rng.gen_range(0.0..std::f64::consts::TAU),
                rng.gen_range(0.0..PI),
                rng.gen_range(0.0..std::f64::consts::TAU),
            );
            let want = direct(&a, &b, &groups, &r, scale);
            let got = expand(&c, &r);
            assert!((got.re - want).abs() < 1e-9 * want, "{} vs {want}", got.re);
            assert!(got.im.abs() < 1e-12 * want, "imag {}", got.im);
        }
    }

    #[test]
    fn inversion_flips_odd_l() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let a = cluster(&mut rng, 9, 1.5);
        let b = cluster(&mut rng, 9, 1.5);
        let flipped: Vec<Point> = b.iter().map(|p| [-p[0], -p[1], -p[2]]).collect();
        let groups = Groups::single(9);
        let c = build(&a, &b, &groups, 12, 0.8);
        let ci = build(&a, &flipped, &groups, 12, 0.8);
        let top = c.block(0)[0].norm();
        for l in 0..=12 {
            let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
            for (x, y) in c.block(l).iter().zip(ci.block(l)) {
                assert!((x * sign - y).norm() <= 1e-14 * top, "l={l}");
            }
        }
    }

    #[test]
    fn large_cluster_weights_finite() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let a = cluster(&mut rng, 40, 20.0 / 3.0);
        let b = cluster(&mut rng, 40, 20.0 / 3.0);
        let groups = Groups::single(40);
        let scale = 0.3;
        let lmax = 30;
        let c = build(&a, &b, &groups, lmax, scale);
        for l in 0..=lmax {
            assert!(c
                .block(l)
                .iter()
                .all(|x| x.re.is_finite() && x.im.is_finite()));
        }
        let id = from_euler_zyz(0.0, 0.0, 0.0);
        let got = expand(&c, &id).re;
        let mut want = 0.0;
        let mut si = vec![0.0; lmax + 1];
        for p in &a {
            for q in &b {
                let (ra, rb) = (norm(*p), norm(*q));
                let dot: f64 = (0..3).map(|k| p[k] * q[k]).sum();
                let cosg = if ra * rb > 0.0 { dot / (ra * rb) } else { 1.0 };
                scaled_spherical_in(lmax, ra * rb / (2.0 * scale * scale), &mut si);
                let (mut p0, mut p1) = (1.0, cosg);
                let mut s = si[0] + 3.0 * si[1] * p1;
                for (l, &sl) in si.iter().enumerate().skip(2) {
                    let p2 = ((2 * l - 1) as f64 * cosg * p1 - (l - 1) as f64 * p0) / l as f64;
                    s += (2 * l + 1) as f64 * sl * p2;
                    p0 = p1;
                    p1 = p2;
                }
                want += (-(ra - rb).powi(2) / (4.0 * scale * scale)).exp() * s;
            }
        }
        assert!((got - want).abs() < 1e-9 * want.abs(), "{got} vs {want}");
    }

    fn norm(p: Point) -> f64 {
        p.iter().map(|x| x * x).sum::<f64>().sqrt()
    }
}
