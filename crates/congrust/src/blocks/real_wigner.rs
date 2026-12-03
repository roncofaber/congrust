use crate::blocks::rotation::Rotation;
use crate::blocks::wigner::big_d;
use crate::{Error, Result};
use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

/// Order of the real spherical harmonics within an l block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealOrder {
    /// `m = -l..l`.
    Standard,
    /// Equal to `Standard` except for `l = 1`, which is `(x, y, z)`.
    Pyscf,
    /// Quantum ESPRESSO projwfc order, defined for `l <= 3`.
    Qe,
}

/// Standard index `m + l` of the function at each position of an l block.
pub fn order_indices(order: RealOrder, l: usize) -> Result<Vec<usize>> {
    let m_at = |ms: &[i32]| ms.iter().map(|&m| (m + l as i32) as usize).collect();
    Ok(match (order, l) {
        (RealOrder::Standard, _) | (RealOrder::Pyscf, 0 | 2..) => (0..2 * l + 1).collect(),
        (RealOrder::Pyscf, 1) => m_at(&[1, -1, 0]),
        (RealOrder::Qe, 0) => m_at(&[0]),
        (RealOrder::Qe, 1) => m_at(&[0, 1, -1]),
        (RealOrder::Qe, 2) => m_at(&[0, 1, -1, 2, -2]),
        (RealOrder::Qe, 3) => m_at(&[0, 1, -1, 2, -2, 3, -3]),
        (RealOrder::Qe, _) => {
            return Err(Error::InvalidParameter(format!(
                "the qe order is defined for l <= 3, got l = {l}"
            )))
        }
    })
}

/// Unitary `A` with `O_m = sum_k A[m, k] Y_k`, rows and columns indexed by `m + l`.
fn real_from_complex(l: usize) -> Vec<Complex64> {
    let w = 2 * l + 1;
    let mut a = vec![Complex64::new(0.0, 0.0); w * w];
    a[l * w + l] = Complex64::new(1.0, 0.0);
    for m in 1..=l {
        let s = if m % 2 == 0 { 1.0 } else { -1.0 };
        let (mp, mn) = (l + m, l - m);
        a[mp * w + mn] = Complex64::new(FRAC_1_SQRT_2, 0.0);
        a[mp * w + mp] = Complex64::new(s * FRAC_1_SQRT_2, 0.0);
        a[mn * w + mn] = Complex64::new(0.0, FRAC_1_SQRT_2);
        a[mn * w + mp] = Complex64::new(0.0, -s * FRAC_1_SQRT_2);
    }
    a
}

/// Real harmonics `O_m` (Condon-Shortley, `m = -l..l`) from the complex `Y_lm` of a direction, filled as `out[l * l + m + l]`.
pub fn real_harmonics_from_complex(lmax: usize, y: &[Complex64], out: &mut [f64]) {
    for l in 0..=lmax {
        let w = 2 * l + 1;
        let a = real_from_complex(l);
        for i in 0..w {
            let v: Complex64 = (0..w).map(|k| a[i * w + k] * y[l * l + k]).sum();
            out[l * l + i] = v.re;
        }
    }
}

/// Wigner D blocks in the standard real basis, row-major `(2l+1)^2` per degree `l <= lmax`.
///
/// For `f(r) = sum_m c_m O_m(r)`, the function `f(R^T r)` has coefficients `D c`.
pub fn real_d(lmax: usize, r: &Rotation) -> Vec<Vec<f64>> {
    big_d(lmax, r)
        .into_iter()
        .enumerate()
        .map(|(l, dc)| {
            let w = 2 * l + 1;
            let a = real_from_complex(l);
            // conj(A) D A^T
            let mut ad = vec![Complex64::new(0.0, 0.0); w * w];
            for i in 0..w {
                for j in 0..w {
                    ad[i * w + j] = (0..w).map(|k| a[i * w + k].conj() * dc[k * w + j]).sum();
                }
            }
            let mut out = vec![0.0; w * w];
            for i in 0..w {
                for j in 0..w {
                    let v: Complex64 = (0..w).map(|k| ad[i * w + k] * a[j * w + k]).sum();
                    out[i * w + j] = v.re;
                }
            }
            out
        })
        .collect()
}

/// Like [`real_d`], with rows and columns permuted into `order`.
pub fn real_d_ordered(lmax: usize, r: &Rotation, order: RealOrder) -> Result<Vec<Vec<f64>>> {
    let std = real_d(lmax, r);
    if order == RealOrder::Standard {
        return Ok(std);
    }
    std.into_iter()
        .enumerate()
        .map(|(l, blk)| {
            let w = 2 * l + 1;
            let idx = order_indices(order, l)?;
            let mut out = vec![0.0; w * w];
            for (i, &si) in idx.iter().enumerate() {
                for (j, &sj) in idx.iter().enumerate() {
                    out[i * w + j] = blk[si * w + sj];
                }
            }
            Ok(out)
        })
        .collect()
}

/// Rotates, in place, a vector made of consecutive l blocks (`layout` lists the l of each block) by the block-diagonal D, multiplying each block by `(-1)^l` when `inverted`.
pub fn rotate_l_blocks(
    data: &mut [f64],
    layout: &[usize],
    r: &Rotation,
    inverted: bool,
    order: RealOrder,
) -> Result<()> {
    let total: usize = layout.iter().map(|&l| 2 * l + 1).sum();
    if total != data.len() {
        return Err(Error::InvalidParameter(format!(
            "the l layout covers {total} values but the data has {}",
            data.len()
        )));
    }
    let lmax = layout.iter().copied().max().unwrap_or(0);
    let d = real_d_ordered(lmax, r, order)?;
    let mut start = 0;
    let mut tmp = Vec::new();
    for &l in layout {
        let w = 2 * l + 1;
        let sign = if inverted && l % 2 == 1 { -1.0 } else { 1.0 };
        let block = &mut data[start..start + w];
        tmp.clear();
        tmp.extend_from_slice(block);
        for (i, v) in block.iter_mut().enumerate() {
            let s: f64 = (0..w).map(|j| d[l][i * w + j] * tmp[j]).sum();
            *v = sign * s;
        }
        start += w;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::overlap::spherical_harmonics;
    use crate::blocks::rotation::{from_euler_zyz, matmul};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::f64::consts::PI;

    type Cart = fn([f64; 3]) -> f64;

    fn rand_rot(rng: &mut ChaCha8Rng) -> Rotation {
        from_euler_zyz(
            rng.gen_range(-PI..PI),
            rng.gen_range(0.0..PI),
            rng.gen_range(-PI..PI),
        )
    }

    fn rand_dir(rng: &mut ChaCha8Rng) -> [f64; 3] {
        loop {
            let p: [f64; 3] = [
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            ];
            let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if n > 0.1 && n <= 1.0 {
                return p.map(|x| x / n);
            }
        }
    }

    fn real_values(lmax: usize, p: [f64; 3]) -> Vec<f64> {
        let mut y = vec![Complex64::new(0.0, 0.0); (lmax + 1) * (lmax + 1)];
        spherical_harmonics(lmax, p, &mut y);
        let mut out = vec![0.0; y.len()];
        real_harmonics_from_complex(lmax, &y, &mut out);
        for l in 0..=lmax {
            let a = real_from_complex(l);
            let w = 2 * l + 1;
            for i in 0..w {
                let v: Complex64 = (0..w).map(|k| a[i * w + k] * y[l * l + k]).sum();
                assert!(v.im.abs() < 1e-13, "O_m not real at l={l} m-index={i}");
            }
        }
        out
    }

    fn transpose_apply(r: &Rotation, p: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|j| (0..3).map(|i| r[i][j] * p[i]).sum())
    }

    #[test]
    fn real_d_satisfies_defining_property() {
        let lmax = 8;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for order in [RealOrder::Standard, RealOrder::Pyscf, RealOrder::Qe] {
            let top = if order == RealOrder::Qe { 3 } else { lmax };
            for _ in 0..50 {
                let r = rand_rot(&mut rng);
                let d = real_d_ordered(top, &r, order).unwrap();
                let dirs: Vec<[f64; 3]> = (0..20).map(|_| rand_dir(&mut rng)).collect();
                for l in 0..=top {
                    let w = 2 * l + 1;
                    let idx = order_indices(order, l).unwrap();
                    let c: Vec<f64> = (0..w).map(|_| rng.gen_range(-1.0..1.0)).collect();
                    let dc: Vec<f64> = (0..w)
                        .map(|i| (0..w).map(|j| d[l][i * w + j] * c[j]).sum())
                        .collect();
                    for p in &dirs {
                        let o = real_values(top, *p);
                        let o_rot = real_values(top, transpose_apply(&r, *p));
                        let lhs: f64 = (0..w).map(|k| c[k] * o_rot[l * l + idx[k]]).sum();
                        let rhs: f64 = (0..w).map(|k| dc[k] * o[l * l + idx[k]]).sum();
                        assert!((lhs - rhs).abs() < 1e-12, "order={order:?} l={l}");
                    }
                }
            }
        }
    }

    #[test]
    fn real_d_is_orthogonal_and_composes() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for _ in 0..5 {
            let (r1, r2) = (rand_rot(&mut rng), rand_rot(&mut rng));
            let (d1, d2, d12) = (real_d(8, &r1), real_d(8, &r2), real_d(8, &matmul(&r1, &r2)));
            for l in 0..=8 {
                let w = 2 * l + 1;
                for i in 0..w {
                    for j in 0..w {
                        let orth: f64 = (0..w).map(|k| d1[l][i * w + k] * d1[l][j * w + k]).sum();
                        let want = if i == j { 1.0 } else { 0.0 };
                        assert!((orth - want).abs() < 1e-12, "l={l}");
                        let p: f64 = (0..w).map(|k| d1[l][i * w + k] * d2[l][k * w + j]).sum();
                        assert!((p - d12[l][i * w + j]).abs() < 1e-12, "l={l}");
                    }
                }
            }
        }
    }

    #[test]
    fn qe_and_pyscf_orders_match_cartesian_names() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let cart: [&[Cart]; 4] = [
            &[|_| 1.0],
            &[|p| p[2], |p| p[0], |p| p[1]],
            &[
                |p| 3.0 * p[2] * p[2] - 1.0,
                |p| p[0] * p[2],
                |p| p[1] * p[2],
                |p| p[0] * p[0] - p[1] * p[1],
                |p| p[0] * p[1],
            ],
            &[
                |p| p[2] * (5.0 * p[2] * p[2] - 3.0),
                |p| p[0] * (5.0 * p[2] * p[2] - 1.0),
                |p| p[1] * (5.0 * p[2] * p[2] - 1.0),
                |p| p[2] * (p[0] * p[0] - p[1] * p[1]),
                |p| p[0] * p[1] * p[2],
                |p| p[0] * (p[0] * p[0] - 3.0 * p[1] * p[1]),
                |p| p[1] * (3.0 * p[0] * p[0] - p[1] * p[1]),
            ],
        ];
        for (l, fns) in cart.iter().enumerate() {
            let idx = order_indices(RealOrder::Qe, l).unwrap();
            let mut ratios = vec![Vec::new(); fns.len()];
            for _ in 0..10 {
                let p = rand_dir(&mut rng);
                let o = real_values(3, p);
                for (k, f) in fns.iter().enumerate() {
                    ratios[k].push(o[l * l + idx[k]] / f(p));
                }
            }
            for (k, rs) in ratios.iter().enumerate() {
                assert!(rs[0] > 0.0, "l={l} k={k}");
                assert!(rs.iter().all(|x| (x - rs[0]).abs() < 1e-10), "l={l} k={k}");
            }
        }
        let idx = order_indices(RealOrder::Pyscf, 1).unwrap();
        let fns: [fn([f64; 3]) -> f64; 3] = [|p| p[0], |p| p[1], |p| p[2]];
        let p = rand_dir(&mut rng);
        let o = real_values(1, p);
        for k in 0..3 {
            assert!(o[1 + idx[k]] / fns[k](p) > 0.0);
        }
    }

    #[test]
    fn rotate_l_blocks_matches_block_diagonal() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let layout = [0, 2, 1, 3, 1, 0];
        let n: usize = layout.iter().map(|&l| 2 * l + 1).sum();
        for order in [RealOrder::Standard, RealOrder::Pyscf, RealOrder::Qe] {
            for inverted in [false, true] {
                let r = rand_rot(&mut rng);
                let data: Vec<f64> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let d = real_d_ordered(3, &r, order).unwrap();
                let mut want = Vec::new();
                let mut s = 0;
                for &l in &layout {
                    let w = 2 * l + 1;
                    let sign = if inverted && l % 2 == 1 { -1.0 } else { 1.0 };
                    for i in 0..w {
                        let v: f64 = (0..w).map(|j| d[l][i * w + j] * data[s + j]).sum();
                        want.push(sign * v);
                    }
                    s += w;
                }
                let mut got = data.clone();
                rotate_l_blocks(&mut got, &layout, &r, inverted, order).unwrap();
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn rotate_l_blocks_rejects_bad_layout() {
        let r = from_euler_zyz(0.1, 0.2, 0.3);
        let mut data = vec![0.0; 5];
        assert!(matches!(
            rotate_l_blocks(&mut data, &[1, 1], &r, false, RealOrder::Standard),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn qe_order_rejects_l_above_3() {
        let r = from_euler_zyz(0.1, 0.2, 0.3);
        assert!(matches!(
            real_d_ordered(4, &r, RealOrder::Qe),
            Err(Error::InvalidParameter(_))
        ));
        let mut data = vec![0.0; 9];
        assert!(matches!(
            rotate_l_blocks(&mut data, &[4], &r, false, RealOrder::Qe),
            Err(Error::InvalidParameter(_))
        ));
    }
}
