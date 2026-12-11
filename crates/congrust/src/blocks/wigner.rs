use crate::blocks::rotation::{to_euler_zyz, Rotation};
use num_complex::Complex64;

/// Wigner small-d matrices `d^l_{m m'}(beta)` for `l <= lmax`, in the Condon-Shortley convention.
pub struct SmallD {
    blocks: Vec<Vec<f64>>,
}

impl SmallD {
    pub fn new(lmax: usize, beta: f64) -> SmallD {
        let mut blocks: Vec<Vec<f64>> = (0..=lmax)
            .map(|l| vec![0.0; (2 * l + 1) * (2 * l + 1)])
            .collect();
        let (s, c) = (beta / 2.0).sin_cos();
        let cb = beta.cos();
        let li = lmax as i32;
        for m in -li..=li {
            for mp in -li..=li {
                let l0 = m.abs().max(mp.abs()) as usize;
                let mut prev = 0.0;
                let mut cur = seed(l0 as i32, m, mp, c, s);
                for l in l0..=lmax {
                    let w = 2 * l + 1;
                    blocks[l][(m + l as i32) as usize * w + (mp + l as i32) as usize] = cur;
                    if l == lmax {
                        break;
                    }
                    let lf = l as f64;
                    let (mf, mpf) = (m as f64, mp as f64);
                    let l1 = lf + 1.0;
                    let mut bracket = cb * cur;
                    if l > 0 {
                        bracket -= mf * mpf / (lf * l1) * cur;
                    }
                    if l > l0 {
                        bracket -= ((lf * lf - mf * mf) * (lf * lf - mpf * mpf)).sqrt()
                            / (lf * (2.0 * lf + 1.0))
                            * prev;
                    }
                    let next = l1 * (2.0 * lf + 1.0)
                        / ((l1 * l1 - mf * mf) * (l1 * l1 - mpf * mpf)).sqrt()
                        * bracket;
                    prev = cur;
                    cur = next;
                }
            }
        }
        SmallD { blocks }
    }

    pub(crate) fn get(&self, l: usize, m: i32, mp: i32) -> f64 {
        let w = 2 * l + 1;
        self.blocks[l][(m + l as i32) as usize * w + (mp + l as i32) as usize]
    }

    pub fn block(&self, l: usize) -> &[f64] {
        &self.blocks[l]
    }
}

/// `d^{l0}_{m m'}` at the first degree where it is nonzero, `l0 = max(|m|, |m'|)`.
fn seed(l0: i32, m: i32, mp: i32, c: f64, s: f64) -> f64 {
    let sign = |k: i32| if k % 2 == 0 { 1.0 } else { -1.0 };
    if m == l0 {
        top(l0, mp, c, s)
    } else if mp == l0 {
        sign(m - l0) * top(l0, m, c, s)
    } else if mp == -l0 {
        top(l0, -m, c, s)
    } else {
        sign(mp + l0) * top(l0, -mp, c, s)
    }
}

/// `d^l_{l,m'}(beta)` from the half-angle cosine and sine.
fn top(l: i32, mp: i32, c: f64, s: f64) -> f64 {
    let n = (2 * l) as u32;
    let k = (l + mp) as u32;
    let k = k.min(n - k);
    let mut binom = 1.0_f64;
    for i in 1..=k {
        binom *= f64::from(n - k + i) / f64::from(i);
    }
    binom.sqrt() * c.powi(l + mp) * (-s).powi(l - mp)
}

/// Wigner D matrices `D^l(R)` for `l <= lmax`, each a row-major `(2l+1)^2` block indexed by `(m + l, m' + l)`.
pub fn big_d(lmax: usize, r: &Rotation) -> Vec<Vec<Complex64>> {
    let (a, b, g) = to_euler_zyz(r);
    let d = SmallD::new(lmax, b);
    (0..=lmax).map(|l| block(&d, l, a, g)).collect()
}

/// Block `l` of [`big_d`], without building the other blocks' complex entries.
pub fn big_d_block(l: usize, r: &Rotation) -> Vec<Complex64> {
    let (a, b, g) = to_euler_zyz(r);
    block(&SmallD::new(l, b), l, a, g)
}

fn block(d: &SmallD, l: usize, a: f64, g: f64) -> Vec<Complex64> {
    let li = l as i32;
    let w = 2 * l + 1;
    let mut out = Vec::with_capacity(w * w);
    for m in -li..=li {
        for mp in -li..=li {
            let phase = -(f64::from(m) * a + f64::from(mp) * g);
            out.push(Complex64::from_polar(d.get(l, m, mp), phase));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::rotation::{from_euler_zyz, matmul};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::f64::consts::PI;

    fn fact(n: i32) -> f64 {
        (1..=n).map(f64::from).product()
    }

    fn explicit(l: i32, mp: i32, m: i32, b: f64) -> f64 {
        let (s, c) = (b / 2.0).sin_cos();
        let pref = (fact(l + mp) * fact(l - mp) * fact(l + m) * fact(l - m)).sqrt();
        let mut sum = 0.0;
        for k in 0..=(2 * l) {
            if l + m - k < 0 || mp - m + k < 0 || l - mp - k < 0 {
                continue;
            }
            let sign = if (mp - m + k) % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * c.powi(2 * l + m - mp - 2 * k) * s.powi(mp - m + 2 * k)
                / (fact(l + m - k) * fact(k) * fact(mp - m + k) * fact(l - mp - k));
        }
        pref * sum
    }

    #[test]
    fn small_d_l1_closed_form() {
        let b = 0.7;
        let d = SmallD::new(1, b);
        assert!((d.get(1, 1, 0) + 0.45553069520608563).abs() < 1e-14);
        assert!((d.get(1, 0, 1) - 0.45553069520608563).abs() < 1e-14);
        assert!((d.get(1, 1, 1) - 0.88242109).abs() < 1e-8);
        assert!((d.get(1, 1, -1) - 0.11757891).abs() < 1e-8);
        assert!((d.get(1, 0, 0) - b.cos()).abs() < 1e-14);
    }

    #[test]
    fn small_d_l5_values() {
        let d = SmallD::new(5, 0.7);
        assert!((d.get(5, 2, -3) + 0.10336698794752529).abs() < 1e-13);
        assert!((d.get(5, -1, 4) - 0.08687069552770402).abs() < 1e-13);
    }

    #[test]
    fn small_d_matches_explicit_sum() {
        for b in [0.0, 0.3, 1.2, 2.5, PI] {
            let d = SmallD::new(10, b);
            for l in 0..=10_i32 {
                for m in -l..=l {
                    for mp in -l..=l {
                        let e = explicit(l, m, mp, b);
                        assert!(
                            (d.get(l as usize, m, mp) - e).abs() < 1e-12,
                            "l={l} m={m} mp={mp} b={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn small_d_is_orthogonal() {
        for b in [0.3, 1.9, 3.0] {
            let d = SmallD::new(40, b);
            for l in 0..=40 {
                let w = 2 * l + 1;
                let blk = d.block(l);
                for i in 0..w {
                    for j in 0..w {
                        let dot: f64 = (0..w).map(|k| blk[i * w + k] * blk[j * w + k]).sum();
                        let want = if i == j { 1.0 } else { 0.0 };
                        assert!((dot - want).abs() < 1e-10, "l={l} b={b}");
                    }
                }
            }
        }
    }

    #[test]
    fn big_d_block_is_bit_identical_to_the_matching_block_of_big_d() {
        let r = from_euler_zyz(0.4, 1.1, -2.3);
        let all = big_d(12, &r);
        for (l, want) in all.iter().enumerate() {
            let got = big_d_block(l, &r);
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(x, y)| x.re.to_bits() == y.re.to_bits()
                        && x.im.to_bits() == y.im.to_bits())
            );
        }
    }

    #[test]
    fn big_d_composes() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut rand_rot = || {
            from_euler_zyz(
                rng.gen_range(-PI..PI),
                rng.gen_range(0.0..PI),
                rng.gen_range(-PI..PI),
            )
        };
        for _ in 0..5 {
            let (r1, r2) = (rand_rot(), rand_rot());
            let (d1, d2, d12) = (big_d(6, &r1), big_d(6, &r2), big_d(6, &matmul(&r1, &r2)));
            for l in 0..=6 {
                let w = 2 * l + 1;
                for i in 0..w {
                    for j in 0..w {
                        let p: Complex64 =
                            (0..w).map(|k| d1[l][i * w + k] * d2[l][k * w + j]).sum();
                        assert!((p - d12[l][i * w + j]).norm() < 1e-12, "l={l}");
                    }
                }
            }
        }
    }
}
