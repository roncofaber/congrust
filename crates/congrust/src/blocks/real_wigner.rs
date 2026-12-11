use crate::blocks::geometry::check_proper_rotation;
use crate::blocks::rotation::Rotation;
use crate::blocks::wigner::{big_d, big_d_block};
use crate::{Error, Result};
use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

/// Order of the real spherical harmonics within an l block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RealOrder {
    /// `m = -l..l`.
    Standard,
    /// Equal to `Standard` except for `l = 1`, which is `(x, y, z)`.
    Pyscf,
    /// Quantum ESPRESSO projwfc order and sign convention, defined for `l <= 3`: s; p: z, x, y; d: z2, xz, yz, x2-y2, xy; f: z3, xz2, yz2, z(x2-y2), xyz, x(x2-3y2), y(3x2-y2).
    /// QE's real harmonics carry a factor `(-1)^|m|` relative to the standard ones, so the functions of odd `|m|` (p: x, y; d: xz, yz; f: xz2, yz2, x(x2-3y2), y(3x2-y2)) are the negatives of the positive Cartesian forms, and z, z2, x2-y2, xy, z3, z(x2-y2), xyz keep their positive signs.
    Qe,
}

/// Largest degree accepted from user data, as in the spherical aligner.
pub const MAX_L: usize = 64;

/// Fails when any degree exceeds [`MAX_L`].
pub fn check_degrees(ls: &[usize]) -> Result<()> {
    match ls.iter().copied().find(|&l| l > MAX_L) {
        Some(l) => Err(Error::InvalidParameter(format!(
            "l must be at most {MAX_L}, got {l}"
        ))),
        None => Ok(()),
    }
}

/// Standard index `m + l` of the function at each position of an l block.
pub(crate) fn order_indices(order: RealOrder, l: usize) -> Result<Vec<usize>> {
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

/// Sign of the function at each position of an l block relative to the standard real harmonic at the same index: `-1` for odd `m` in the Qe order, `+1` otherwise.
pub(crate) fn order_signs(order: RealOrder, l: usize) -> Result<Vec<f64>> {
    let idx = order_indices(order, l)?;
    Ok(idx
        .iter()
        .map(|&i| {
            let m = i as i32 - l as i32;
            if order == RealOrder::Qe && m % 2 != 0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect())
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

#[cfg(test)]
/// Real harmonics `O_m` (Condon-Shortley, `m = -l..l`) from the complex `Y_lm` of a direction, filled as `out[l * l + m + l]`.
fn real_harmonics_from_complex(lmax: usize, y: &[Complex64], out: &mut [f64]) {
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
        .map(|(l, dc)| real_block(l, &dc))
        .collect()
}

/// `conj(A) D A^T` for the complex block `dc` of degree `l`. Each row of `A` has at most two nonzero entries; they are summed in ascending column order, as in the dense product, so the values are the same up to the sign of zeros.
fn real_block(l: usize, dc: &[Complex64]) -> Vec<f64> {
    let w = 2 * l + 1;
    let a = real_from_complex(l);
    let support = |i: usize| {
        let m = i.abs_diff(l);
        if m == 0 { l..=l } else { l - m..=l + m }.step_by(2 * m.max(1))
    };
    let mut ad = vec![Complex64::new(0.0, 0.0); w * w];
    for i in 0..w {
        for j in 0..w {
            ad[i * w + j] = support(i)
                .map(|k| a[i * w + k].conj() * dc[k * w + j])
                .sum();
        }
    }
    let mut out = vec![0.0; w * w];
    for i in 0..w {
        for j in 0..w {
            let v: Complex64 = support(j).map(|k| ad[i * w + k] * a[j * w + k]).sum();
            out[i * w + j] = v.re;
        }
    }
    out
}

/// The standard-order block `blk` of degree `l` in the basis `order`.
fn reorder(l: usize, blk: Vec<f64>, order: RealOrder) -> Result<Vec<f64>> {
    if order == RealOrder::Standard {
        return Ok(blk);
    }
    let w = 2 * l + 1;
    let idx = order_indices(order, l)?;
    let sg = order_signs(order, l)?;
    let mut out = vec![0.0; w * w];
    for (i, &si) in idx.iter().enumerate() {
        for (j, &sj) in idx.iter().enumerate() {
            out[i * w + j] = sg[i] * sg[j] * blk[si * w + sj];
        }
    }
    Ok(out)
}

/// Real Wigner D blocks for `l <= lmax`, row-major `(2l+1)^2` per degree, in the basis `order`. For `f(r) = sum_m c_m O_m(r)`, the function `f(R^T r)` has coefficients `D c`. Fails when `lmax` exceeds [`MAX_L`] or `r` is not a proper rotation.
pub fn real_d_ordered(lmax: usize, r: &Rotation, order: RealOrder) -> Result<Vec<Vec<f64>>> {
    check_degrees(&[lmax])?;
    check_proper_rotation(r)?;
    real_d(lmax, r)
        .into_iter()
        .enumerate()
        .map(|(l, blk)| reorder(l, blk, order))
        .collect()
}

/// The real Wigner D block of degree `l` alone, row-major `(2l+1)^2`, in the basis `order`; equal to block `l` of [`real_d_ordered`] without converting the lower degrees. Fails when `l` exceeds [`MAX_L`] or `r` is not a proper rotation.
pub fn real_d_block(l: usize, r: &Rotation, order: RealOrder) -> Result<Vec<f64>> {
    check_degrees(&[l])?;
    check_proper_rotation(r)?;
    let dc = big_d_block(l, r);
    reorder(l, real_block(l, &dc), order)
}

/// Rotates, in place, a vector made of consecutive l blocks (`layout` lists the l of each block) by the block-diagonal D, multiplying each block by `(-1)^l` when `inverted`.
#[cfg(test)]
pub fn rotate_l_blocks(
    data: &mut [f64],
    layout: &[usize],
    r: &Rotation,
    inverted: bool,
    order: RealOrder,
) -> Result<()> {
    check_degrees(layout)?;
    let total: usize = layout.iter().map(|&l| 2 * l + 1).sum();
    if total != data.len() {
        return Err(Error::InvalidParameter(format!(
            "the l layout covers {total} values but the data has {}",
            data.len()
        )));
    }
    rotate_l_rows(data, layout, r, inverted, order)
}

/// Rotates, in place, several vectors stored one after another, each made of consecutive l blocks (`layout` lists the l of each block), by the block-diagonal real D of `r` in the basis `order`, multiplying each block by `(-1)^l` when `inverted`. D is computed once. Fails when a degree exceeds [`MAX_L`], `r` is not a proper rotation or `data.len()` is not a multiple of the row length.
pub fn rotate_l_rows(
    data: &mut [f64],
    layout: &[usize],
    r: &Rotation,
    inverted: bool,
    order: RealOrder,
) -> Result<()> {
    check_degrees(layout)?;
    check_proper_rotation(r)?;
    let total: usize = layout.iter().map(|&l| 2 * l + 1).sum();
    if total == 0 || !data.len().is_multiple_of(total) {
        if total == 0 && data.is_empty() {
            return Ok(());
        }
        return Err(Error::InvalidParameter(format!(
            "the l layout covers {total} values per row but the data has {}",
            data.len()
        )));
    }
    let lmax = layout.iter().copied().max().unwrap_or(0);
    let d = real_d_ordered(lmax, r, order)?;
    let mut tmp = Vec::new();
    for row in data.chunks_exact_mut(total) {
        let mut start = 0;
        for &l in layout {
            let w = 2 * l + 1;
            let sign = if inverted && l % 2 == 1 { -1.0 } else { 1.0 };
            let block = &mut row[start..start + w];
            tmp.clear();
            tmp.extend_from_slice(block);
            for (i, v) in block.iter_mut().enumerate() {
                let s: f64 = (0..w).map(|j| d[l][i * w + j] * tmp[j]).sum();
                *v = sign * s;
            }
            start += w;
        }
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
    const ORDERS: [RealOrder; 3] = [RealOrder::Standard, RealOrder::Pyscf, RealOrder::Qe];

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

    /// Values at `p` of the basis functions of block `l` in `order`, from the values `o` of the standard ones.
    fn ordered(o: &[f64], l: usize, order: RealOrder) -> Vec<f64> {
        let idx = order_indices(order, l).unwrap();
        let sg = order_signs(order, l).unwrap();
        (0..idx.len()).map(|k| sg[k] * o[l * l + idx[k]]).collect()
    }

    fn transpose_apply(r: &Rotation, p: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|j| (0..3).map(|i| r[i][j] * p[i]).sum())
    }

    fn matvec(d: &[f64], c: &[f64]) -> Vec<f64> {
        let w = c.len();
        (0..w)
            .map(|i| (0..w).map(|j| d[i * w + j] * c[j]).sum())
            .collect()
    }

    #[test]
    fn real_d_satisfies_defining_property() {
        let lmax = 8;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for order in ORDERS {
            let top = if order == RealOrder::Qe { 3 } else { lmax };
            for _ in 0..50 {
                let r = rand_rot(&mut rng);
                let d = real_d_ordered(top, &r, order).unwrap();
                let cs: Vec<Vec<f64>> = (0..=top)
                    .map(|l| (0..2 * l + 1).map(|_| rng.gen_range(-1.0..1.0)).collect())
                    .collect();
                for _ in 0..20 {
                    let p = rand_dir(&mut rng);
                    let o = real_values(top, p);
                    let o_rot = real_values(top, transpose_apply(&r, p));
                    for (l, c) in cs.iter().enumerate() {
                        let dc = matvec(&d[l], c);
                        let lhs: f64 = ordered(&o_rot, l, order)
                            .iter()
                            .zip(c)
                            .map(|(a, b)| a * b)
                            .sum();
                        let rhs: f64 = ordered(&o, l, order)
                            .iter()
                            .zip(&dc)
                            .map(|(a, b)| a * b)
                            .sum();
                        assert!((lhs - rhs).abs() < 1e-12, "order={order:?} l={l}");
                    }
                }
            }
        }
    }

    fn dense_real_d(lmax: usize, r: &Rotation) -> Vec<Vec<f64>> {
        big_d(lmax, r)
            .into_iter()
            .enumerate()
            .map(|(l, dc)| {
                let w = 2 * l + 1;
                let a = real_from_complex(l);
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

    #[test]
    fn real_d_block_matches_dense_conversion() {
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        for _ in 0..4 {
            let r = rand_rot(&mut rng);
            let dense = dense_real_d(12, &r);
            assert_eq!(real_d(12, &r), dense);
            for order in ORDERS {
                let top = if order == RealOrder::Qe { 3 } else { 12 };
                let all = real_d_ordered(top, &r, order).unwrap();
                for l in 0..=top {
                    let block = real_d_block(l, &r, order).unwrap();
                    assert_eq!(block, all[l], "order={order:?} l={l}");
                    let idx = order_indices(order, l).unwrap();
                    let sg = order_signs(order, l).unwrap();
                    let w = 2 * l + 1;
                    for (i, &si) in idx.iter().enumerate() {
                        for (j, &sj) in idx.iter().enumerate() {
                            assert_eq!(block[i * w + j], sg[i] * sg[j] * dense[l][si * w + sj]);
                        }
                    }
                }
            }
        }
        assert!(real_d_block(MAX_L + 1, &rand_rot(&mut rng), RealOrder::Standard).is_err());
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
    fn orders_match_cartesian_names_and_signs() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        // (function, sign of the QE function relative to the positive Cartesian form)
        let cart: [&[(Cart, f64)]; 4] = [
            &[(|_| 1.0, 1.0)],
            &[(|p| p[2], 1.0), (|p| p[0], -1.0), (|p| p[1], -1.0)],
            &[
                (|p| 3.0 * p[2] * p[2] - 1.0, 1.0),
                (|p| p[0] * p[2], -1.0),
                (|p| p[1] * p[2], -1.0),
                (|p| p[0] * p[0] - p[1] * p[1], 1.0),
                (|p| p[0] * p[1], 1.0),
            ],
            &[
                (|p| p[2] * (5.0 * p[2] * p[2] - 3.0), 1.0),
                (|p| p[0] * (5.0 * p[2] * p[2] - 1.0), -1.0),
                (|p| p[1] * (5.0 * p[2] * p[2] - 1.0), -1.0),
                (|p| p[2] * (p[0] * p[0] - p[1] * p[1]), 1.0),
                (|p| p[0] * p[1] * p[2], 1.0),
                (|p| p[0] * (p[0] * p[0] - 3.0 * p[1] * p[1]), -1.0),
                (|p| p[1] * (3.0 * p[0] * p[0] - p[1] * p[1]), -1.0),
            ],
        ];
        let pyscf_p: [Cart; 3] = [|p| p[0], |p| p[1], |p| p[2]];
        let dirs: Vec<[f64; 3]> = (0..40).map(|_| rand_dir(&mut rng)).collect();
        let vals: Vec<Vec<f64>> = dirs.iter().map(|&p| real_values(3, p)).collect();
        let check = |order: RealOrder, l: usize, k: usize, f: Cart, sign: f64| {
            let mut ratios = Vec::new();
            for (p, o) in dirs.iter().zip(&vals) {
                let fp = f(*p);
                if fp.abs() > 0.1 {
                    ratios.push(ordered(o, l, order)[k] / fp);
                }
            }
            assert!(ratios.len() >= 5, "too few usable points");
            assert!(ratios[0] * sign > 0.0, "order={order:?} l={l} k={k}");
            assert!(
                ratios.iter().all(|x| (x - ratios[0]).abs() < 1e-10),
                "order={order:?} l={l} k={k}"
            );
        };
        for (l, fns) in cart.iter().enumerate() {
            for (k, &(f, sign)) in fns.iter().enumerate() {
                check(RealOrder::Qe, l, k, f, sign);
            }
        }
        for (k, f) in pyscf_p.iter().enumerate() {
            check(RealOrder::Pyscf, 1, k, *f, 1.0);
        }
        let std_p: [Cart; 3] = [|p| p[1], |p| p[2], |p| p[0]];
        for (k, f) in std_p.iter().enumerate() {
            check(RealOrder::Standard, 1, k, *f, 1.0);
        }
    }

    #[test]
    fn rotate_l_blocks_matches_block_diagonal() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let layout = [0, 2, 1, 3, 1, 0];
        let n: usize = layout.iter().map(|&l| 2 * l + 1).sum();
        for order in ORDERS {
            for inverted in [false, true] {
                let r = rand_rot(&mut rng);
                let data: Vec<f64> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let d = real_d_ordered(3, &r, order).unwrap();
                let mut want = Vec::new();
                let mut s = 0;
                for &l in &layout {
                    let w = 2 * l + 1;
                    let sign = if inverted && l % 2 == 1 { -1.0 } else { 1.0 };
                    want.extend(matvec(&d[l], &data[s..s + w]).iter().map(|v| sign * v));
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
    fn inverted_matches_function_evaluated_at_minus_rotated_point() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let layout = [0, 1, 2, 3];
        let n: usize = layout.iter().map(|&l| 2 * l + 1).sum();
        for order in ORDERS {
            let r = rand_rot(&mut rng);
            let c: Vec<f64> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut rc = c.clone();
            rotate_l_blocks(&mut rc, &layout, &r, true, order).unwrap();
            let eval = |coef: &[f64], p: [f64; 3]| {
                let o = real_values(3, p);
                let mut s = 0;
                let mut t = 0.0;
                for &l in &layout {
                    let w = 2 * l + 1;
                    t += ordered(&o, l, order)
                        .iter()
                        .zip(&coef[s..s + w])
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                    s += w;
                }
                t
            };
            for _ in 0..20 {
                let p = rand_dir(&mut rng);
                let q = transpose_apply(&r, p).map(|x| -x);
                assert!(
                    (eval(&c, q) - eval(&rc, p)).abs() < 1e-12,
                    "order={order:?}"
                );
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
    fn degrees_above_the_cap_are_rejected() {
        let r = from_euler_zyz(0.1, 0.2, 0.3);
        assert!(real_d_ordered(MAX_L, &r, RealOrder::Standard).is_ok());
        assert!(real_d_ordered(MAX_L + 1, &r, RealOrder::Standard).is_err());
        let mut data = vec![0.0; 3];
        assert!(rotate_l_rows(&mut data, &[usize::MAX], &r, false, RealOrder::Standard).is_err());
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
