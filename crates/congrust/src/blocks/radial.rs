use num_complex::Complex64;
use std::f64::consts::PI;

use crate::blocks::groups::Groups;
use crate::blocks::overlap::{scaled_spherical_in, Coefficients, Harmonics};
use crate::Point;

/// Gauss-Legendre points per panel of width sigma used when the caller does not choose one.
pub const DEFAULT_POINTS_PER_SIGMA: usize = 6;

const TAIL_SIGMAS: f64 = 7.0;
const EXPONENT_CUTOFF: f64 = 42.0;

/// The largest distance of a centred structure's atoms from the origin.
pub fn radius(centred: &[Point]) -> f64 {
    centred
        .iter()
        .map(|p| p[0].hypot(p[1]).hypot(p[2]))
        .fold(0.0_f64, f64::max)
}

/// Number of panels of width `scale` that cover a structure of radius `radius`, saturating for absurd ratios.
pub fn panel_count(radius: f64, scale: f64) -> usize {
    (((radius + TAIL_SIGMAS * scale) / scale).ceil() as usize).max(1)
}

/// Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1], ascending.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for k in 0..n.div_ceil(2) {
        let mut x = (PI * (k as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for j in 2..=n {
                let jf = j as f64;
                (p0, p1) = (p1, ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf);
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / dp;
            x -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[k] = -x;
        nodes[n - 1 - k] = x;
        weights[k] = w;
        weights[n - 1 - k] = w;
    }
    (nodes, weights)
}

/// A Gauss-Legendre rule on [-1, 1] with `points` nodes, to build once and share between projections.
#[derive(Debug, Clone)]
pub struct Rule {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl Rule {
    pub fn new(points: usize) -> Rule {
        let (nodes, weights) = gauss_legendre(points.max(1));
        Rule { nodes, weights }
    }
}

/// Radial projection of a centred structure's Gaussian density: per group and radial node, the coefficients `f_lm(r)` of `sum_i exp(-|x - a_i|^2 / (2 sigma^2))` in spherical harmonics.
///
/// Nodes are the Gauss-Legendre points of consecutive panels of width sigma starting at 0, so the nodes of a shorter structure are a prefix of a longer one's.
#[derive(Debug, Clone)]
pub struct Projection {
    lmax: usize,
    scale: f64,
    n_groups: usize,
    points: usize,
    panels: usize,
    weights: Vec<f64>,
    values: Vec<Complex64>,
}

impl Projection {
    pub fn new(
        centred: &[Point],
        groups: &Groups,
        scale: f64,
        lmax: usize,
        points_per_sigma: usize,
    ) -> Projection {
        Self::with_rule(centred, groups, scale, lmax, &Rule::new(points_per_sigma))
    }

    /// As `new`, reusing a quadrature rule built once for many structures.
    pub fn with_rule(
        centred: &[Point],
        groups: &Groups,
        scale: f64,
        lmax: usize,
        rule: &Rule,
    ) -> Projection {
        let p = rule.nodes.len();
        let (xs, ws) = (&rule.nodes, &rule.weights);
        let harmonics = Harmonics::new(centred, lmax);
        let radius = radius(centred);
        let panels = panel_count(radius, scale);
        let nodes = panels * p;
        let width = (lmax + 1) * (lmax + 1);
        let n_groups = groups.iter().count();
        let mut radial = Vec::with_capacity(nodes);
        let mut weights = Vec::with_capacity(nodes);
        for panel in 0..panels {
            for (x, w) in xs.iter().zip(ws) {
                let r = (panel as f64 + 0.5 * (x + 1.0)) * scale;
                radial.push(r);
                weights.push(0.5 * scale * w * r * r);
            }
        }
        let mut values = vec![Complex64::new(0.0, 0.0); n_groups * nodes * width];
        let mut si = vec![0.0; lmax + 1];
        let inv_two = 1.0 / (2.0 * scale * scale);
        let inv_one = 1.0 / (scale * scale);
        for (g, members) in groups.iter().enumerate() {
            for (q, &r) in radial.iter().enumerate() {
                let row = &mut values[(g * nodes + q) * width..(g * nodes + q + 1) * width];
                for &i in members {
                    let ri = harmonics.radii[i as usize];
                    let e = (r - ri) * (r - ri) * inv_two;
                    if e > EXPONENT_CUTOFF {
                        continue;
                    }
                    scaled_spherical_in(lmax, r * ri * inv_one, &mut si);
                    let gauss = 4.0 * PI * (-e).exp();
                    let y = &harmonics.values[i as usize * width..(i as usize + 1) * width];
                    for (l, s) in si.iter().enumerate() {
                        let w = gauss * s;
                        for k in l * l..(l + 1) * (l + 1) {
                            row[k] += y[k].conj() * w;
                        }
                    }
                }
            }
        }
        Projection {
            lmax,
            scale,
            n_groups,
            points: p,
            panels,
            weights,
            values,
        }
    }

    pub fn lmax(&self) -> usize {
        self.lmax
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    pub fn points_per_sigma(&self) -> usize {
        self.points
    }

    pub fn n_nodes(&self) -> usize {
        self.panels * self.points
    }
}

/// Fills `out` (up to `out.lmax()`) with the overlap coefficients of `a` with `b`, in the convention of the pairwise Gaussian-sum coefficients, integrating over the radial panels both projections cover. Both must come from the same scale, group partition and points per sigma.
pub fn coefficients(a: &Projection, b: &Projection, out: &mut Coefficients) {
    let lmax = out.lmax();
    assert!(a.lmax >= lmax && b.lmax >= lmax);
    assert!(a.n_groups == b.n_groups && a.points == b.points && a.scale == b.scale);
    let (na, nb) = (a.n_nodes(), b.n_nodes());
    let nodes = na.min(nb);
    let (wa, wb) = ((a.lmax + 1) * (a.lmax + 1), (b.lmax + 1) * (b.lmax + 1));
    let inverse_constant = 1.0 / (PI * a.scale * a.scale).powf(1.5);
    for l in 0..=lmax {
        out.block_mut(l).fill(Complex64::new(0.0, 0.0));
    }
    for g in 0..a.n_groups {
        for q in 0..nodes {
            let weight = a.weights[q] * inverse_constant;
            let fa = &a.values[(g * na + q) * wa..(g * na + q + 1) * wa];
            let fb = &b.values[(g * nb + q) * wb..(g * nb + q + 1) * wb];
            for l in 0..=lmax {
                let n = 2 * l + 1;
                let (fa, fb) = (&fa[l * l..l * l + n], &fb[l * l..l * l + n]);
                let block = out.block_mut(l);
                for (m, x) in fa.iter().enumerate() {
                    let x = x.conj() * weight;
                    for (c, y) in block[m * n..(m + 1) * n].iter_mut().zip(fb) {
                        *c += x * y;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::overlap::{self, OverlapScratch};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn cloud(rng: &mut ChaCha8Rng, n: usize, spread: f64) -> Vec<Point> {
        let half = spread * (n as f64).cbrt();
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-half..half)))
            .collect()
    }

    fn partition(n: usize, k: usize) -> Groups {
        Groups::new(
            (0..k)
                .map(|g| (g..n).step_by(k).map(|i| i as u32).collect())
                .collect(),
            n,
        )
        .unwrap()
    }

    fn worst_error(
        a: &[Point],
        b: &[Point],
        groups: &Groups,
        scale: f64,
        lmax: usize,
        p: usize,
    ) -> f64 {
        let (ha, hb) = (Harmonics::new(a, lmax), Harmonics::new(b, lmax));
        let mut reference = Coefficients::new(lmax);
        overlap::coefficients(
            &ha,
            &hb,
            groups,
            scale,
            &mut reference,
            &mut OverlapScratch::default(),
        );
        let mut got = Coefficients::new(lmax);
        coefficients(
            &Projection::new(a, groups, scale, lmax, p),
            &Projection::new(b, groups, scale, lmax, p),
            &mut got,
        );
        let norm = reference.block(0)[0].norm();
        assert!(norm > 0.0);
        (0..=lmax)
            .flat_map(|l| reference.block(l).iter().zip(got.block(l)))
            .map(|(x, y)| (x - y).norm())
            .fold(0.0_f64, f64::max)
            / norm
    }

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        for n in [1, 2, 3, 8, 13, 24] {
            let (x, w) = gauss_legendre(n);
            for k in 0..2 * n {
                let got: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k as i32)).sum();
                let exact = if k % 2 == 1 {
                    0.0
                } else {
                    2.0 / (k + 1) as f64
                };
                assert!((got - exact).abs() < 1e-13, "n={n} k={k}");
            }
        }
    }

    #[test]
    fn coefficients_match_pair_coefficients() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let lmax = 10;
        for (n, k) in [(12, 1), (40, 2), (120, 3)] {
            for scale in [0.5, 0.8, 1.5] {
                let a = cloud(&mut rng, n, 1.2);
                let b = cloud(&mut rng, n, 1.2);
                let groups = partition(n, k);
                let err = worst_error(&a, &b, &groups, scale, lmax, DEFAULT_POINTS_PER_SIGMA);
                assert!(err <= 1e-8, "n={n} groups={k} scale={scale}: {err:e}");
            }
        }
    }

    #[test]
    fn different_radii_pairs() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let groups = partition(30, 2);
        let a = cloud(&mut rng, 30, 0.6);
        let b = cloud(&mut rng, 30, 2.0);
        for scale in [0.5, 0.8, 1.5] {
            let nodes = |c: &[Point]| Projection::new(c, &groups, scale, 2, 4).n_nodes();
            assert_ne!(nodes(&a), nodes(&b));
            for (x, y) in [(&a, &b), (&b, &a)] {
                let err = worst_error(x, y, &groups, scale, 10, DEFAULT_POINTS_PER_SIGMA);
                assert!(err <= 1e-8, "scale={scale}: {err:e}");
            }
        }
    }

    fn icosahedron(radius: f64) -> Vec<Point> {
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let norm = radius / (1.0 + phi * phi).sqrt();
        let mut out = Vec::new();
        for (a, b) in [(1.0, phi), (1.0, -phi), (-1.0, phi), (-1.0, -phi)] {
            out.push([0.0, a * norm, b * norm]);
            out.push([a * norm, b * norm, 0.0]);
            out.push([b * norm, 0.0, a * norm]);
        }
        out
    }

    fn symmetric_worst(p: usize) -> f64 {
        let mut shell = icosahedron(2.0);
        shell.push([0.0; 3]);
        let mut worst = 0.0_f64;
        for scale in [0.5, 0.8, 1.5] {
            for cloud in [vec![[0.0; 3]], shell.clone()] {
                let groups = partition(cloud.len(), 1);
                worst = worst.max(worst_error(&cloud, &cloud, &groups, scale, 10, p));
            }
        }
        worst
    }

    #[test]
    fn centre_atom_and_symmetric_shell() {
        let ok = symmetric_worst(DEFAULT_POINTS_PER_SIGMA);
        assert!(ok <= 1e-8, "{ok:e}");
        let coarse = symmetric_worst(5);
        assert!(coarse > 1e-8, "p=5 should violate the bound: {coarse:e}");
    }
}
