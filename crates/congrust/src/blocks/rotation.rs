use crate::blocks::geometry::norm;
use crate::Point;

/// A 3x3 rotation matrix, row-major, acting on column vectors.
pub type Rotation = [[f64; 3]; 3];

/// The rotation `Rz(a) Ry(b) Rz(g)` of the ZYZ Euler angles, in radians.
pub fn from_euler_zyz(a: f64, b: f64, g: f64) -> Rotation {
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let (sg, cg) = g.sin_cos();
    [
        [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
        [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
        [-sb * cg, sb * sg, cb],
    ]
}

/// Returns `(a, b, g)` with `b` in `[0, pi]`. At the gimbal poles (`sin b` ~ 0) only
/// `a + g` (or `a - g`) is defined, so `g = 0` and `a` carries the whole angle.
pub fn to_euler_zyz(r: &Rotation) -> (f64, f64, f64) {
    let sb = r[0][2].hypot(r[1][2]);
    let b = sb.atan2(r[2][2]);
    let north = r[2][2] > 0.0;
    // Angle of the 2x2 block, which fixes a + g near b = 0 and a - g near b = pi.
    let pole = if north {
        r[1][0].atan2(r[0][0])
    } else {
        (-r[1][0]).atan2(r[1][1])
    };
    if sb <= 1e-12 {
        return (pole, b, 0.0);
    }
    let a = r[1][2].atan2(r[0][2]);
    if sb < 1e-6 {
        // a is ill-conditioned here but only enters the matrix through the pole angle.
        let g = if north { pole - a } else { a - pole };
        return (a, b, wrap(g));
    }
    let g = r[2][1].atan2(-r[2][0]);
    (a, b, g)
}

fn wrap(x: f64) -> f64 {
    let t = std::f64::consts::TAU;
    x - t * (x / t).round()
}

pub fn matmul(a: &Rotation, b: &Rotation) -> Rotation {
    let mut c = [[0.0; 3]; 3];
    for (i, row) in c.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

/// Minimal rotation taking the direction of `u` onto the direction of `v`, built as a product of two reflections so it is orthogonal to rounding for every angle.
pub fn rotation_between(u: Point, v: Point) -> Rotation {
    let (nu, nv) = (norm(u), norm(v));
    let (u, v) = (u.map(|x| x / nu), v.map(|x| x / nv));
    let d = [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
    let nd = norm(d);
    let m = if nd > 1e-8 {
        d.map(|x| x / nd)
    } else {
        let e = if u[0].abs() <= u[1].abs() && u[0].abs() <= u[2].abs() {
            [1.0, 0.0, 0.0]
        } else if u[1].abs() <= u[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let w = [
            u[1] * e[2] - u[2] * e[1],
            u[2] * e[0] - u[0] * e[2],
            u[0] * e[1] - u[1] * e[0],
        ];
        let nw = norm(w);
        return std::array::from_fn(|i| {
            std::array::from_fn(|j| 2.0 * w[i] * w[j] / (nw * nw) - if i == j { 1.0 } else { 0.0 })
        });
    };
    let reflect = |a: Point| -> Rotation {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 } - 2.0 * a[i] * a[j])
        })
    };
    let (hm, hv) = (reflect(m), reflect(v));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| hv[i][k] * hm[k][j]).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::f64::consts::PI;

    fn assert_close(a: &Rotation, b: &Rotation, tol: f64) {
        for i in 0..3 {
            for j in 0..3 {
                assert!((a[i][j] - b[i][j]).abs() < tol, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn euler_round_trip() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut cases: Vec<(f64, f64, f64)> = (0..50)
            .map(|_| {
                (
                    rng.gen_range(-PI..PI),
                    rng.gen_range(0.0..PI),
                    rng.gen_range(-PI..PI),
                )
            })
            .collect();
        cases.extend([
            (0.4, 0.0, 1.1),
            (0.4, PI, 1.1),
            (0.4, 1e-9, 1.1),
            (0.4, PI - 1e-9, 1.1),
        ]);
        for (a, b, g) in cases {
            let r = from_euler_zyz(a, b, g);
            let (a2, b2, g2) = to_euler_zyz(&r);
            assert!((0.0..=PI).contains(&b2));
            assert_close(&r, &from_euler_zyz(a2, b2, g2), 1e-12);
        }
    }

    #[test]
    fn rotation_between_is_orthogonal_near_antiparallel() {
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        for trial in 0..4000 {
            let u: Point = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
            let delta = match trial % 4 {
                0 => 1.0,
                1 => 1e-4,
                2 => 1e-6,
                _ => 1e-9,
            };
            let sign = if trial % 8 < 4 { 1.0 } else { -1.0 };
            let v: Point = std::array::from_fn(|i| sign * u[i] + delta * rng.gen_range(-1.0..1.0));
            let r = rotation_between(u, v);
            for i in 0..3 {
                for j in 0..3 {
                    let dot: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
                    assert!((dot - f64::from(i == j)).abs() < 1e-12, "trial {trial}");
                }
            }
            let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
            assert!((det - 1.0).abs() < 1e-12, "trial {trial}");
            let (nu, nv) = (norm(u), norm(v));
            let image: Point =
                std::array::from_fn(|i| (0..3).map(|k| r[i][k] * u[k]).sum::<f64>() / nu);
            for i in 0..3 {
                assert!((image[i] - v[i] / nv).abs() < 1e-7, "trial {trial}");
            }
        }
    }
}
