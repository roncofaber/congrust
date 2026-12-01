use crate::alignment::{Alignment, Permutation};
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::{Error, Point, Result};
use nalgebra::{Matrix4, SymmetricEigen};

pub fn fit_centered(reference: &[Point], target: &[Point], inverted: bool) -> ([[f64; 3]; 3], f64) {
    debug_assert_eq!(reference.len(), target.len());
    let s = if inverted { -1.0 } else { 1.0 };
    let mut c = [[0.0; 3]; 3];
    for (r, t) in reference.iter().zip(target) {
        for a in 0..3 {
            for b in 0..3 {
                c[a][b] += s * t[a] * r[b];
            }
        }
    }
    let key = Matrix4::new(
        c[0][0] + c[1][1] + c[2][2],
        c[1][2] - c[2][1],
        c[2][0] - c[0][2],
        c[0][1] - c[1][0],
        c[1][2] - c[2][1],
        c[0][0] - c[1][1] - c[2][2],
        c[0][1] + c[1][0],
        c[2][0] + c[0][2],
        c[2][0] - c[0][2],
        c[0][1] + c[1][0],
        -c[0][0] + c[1][1] - c[2][2],
        c[1][2] + c[2][1],
        c[0][1] - c[1][0],
        c[2][0] + c[0][2],
        c[1][2] + c[2][1],
        -c[0][0] - c[1][1] + c[2][2],
    );
    let eig = SymmetricEigen::new(key);
    let best = (0..4)
        .max_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]))
        .unwrap_or(0);
    let q = eig.eigenvectors.column(best);
    let norm = q.norm();
    let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    let rotation = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let mut sq = 0.0;
    for (r, t) in reference.iter().zip(target) {
        for k in 0..3 {
            let v = s * (rotation[k][0] * t[0] + rotation[k][1] * t[1] + rotation[k][2] * t[2]);
            sq += (v - r[k]) * (v - r[k]);
        }
    }
    (rotation, sq.sqrt())
}

pub fn fit(reference: &[Point], target: &[Point], inverted: bool) -> Result<Alignment> {
    if reference.len() != target.len() {
        return Err(Error::ShapeMismatch {
            expected: reference.len(),
            found: target.len(),
        });
    }
    if reference.is_empty() {
        return Err(Error::Empty);
    }
    check_finite(reference)?;
    check_finite(target)?;
    let (ref_centred, ref_centroid) = centered(reference);
    let (target_centred, target_centroid) = centered(target);
    check_magnitude(&ref_centred, &ref_centroid)?;
    check_magnitude(&target_centred, &target_centroid)?;
    let (rotation, distance) = fit_centered(&ref_centred, &target_centred, inverted);
    Ok(Alignment::new(
        distance,
        rotation,
        ref_centroid,
        inverted,
        Permutation::identity(reference.len()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use rand::{Rng, SeedableRng};

    fn rotation_from_quaternion(q: [f64; 4]) -> [[f64; 3]; 3] {
        let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        let [w, x, y, z] = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    fn mul(r: &[[f64; 3]; 3], p: &Point) -> Point {
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            *o = r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2];
        }
        out
    }

    fn det(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    fn random_points(rng: &mut rand_chacha::ChaCha8Rng, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| {
                [
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-3.0..3.0),
                ]
            })
            .collect()
    }

    fn random_rotation(rng: &mut rand_chacha::ChaCha8Rng) -> [[f64; 3]; 3] {
        rotation_from_quaternion([
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
        ])
    }

    fn transformed(points: &[Point], r: &[[f64; 3]; 3], s: f64, shift: Point) -> Vec<Point> {
        points
            .iter()
            .map(|p| {
                let q = mul(r, p);
                [
                    s * q[0] + shift[0],
                    s * q[1] + shift[1],
                    s * q[2] + shift[2],
                ]
            })
            .collect()
    }

    fn recomputed_distance(reference: &[Point], target: &[Point], a: &Alignment) -> f64 {
        a.apply(target)
            .iter()
            .zip(reference)
            .map(|(x, y)| (0..3).map(|k| (x[k] - y[k]).powi(2)).sum::<f64>())
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn recovers_random_rotation() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let target = random_points(&mut rng, 20);
        let q = random_rotation(&mut rng);
        let reference = transformed(&target, &q, 1.0, [1.5, -2.0, 0.5]);
        let a = fit(&reference, &target, false).unwrap();
        assert!(a.distance < 1e-10, "distance {}", a.distance);
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(a.rotation[i][j], q[i][j], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn recovers_inverted_copy() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2);
        let reference = random_points(&mut rng, 20);
        let q = random_rotation(&mut rng);
        let target = transformed(&reference, &q, -1.0, [0.3, 4.0, -1.0]);
        let inverted = fit(&reference, &target, true).unwrap();
        assert!(inverted.distance < 1e-10, "distance {}", inverted.distance);
        assert!(inverted.inverted);
        let plain = fit(&reference, &target, false).unwrap();
        assert!(plain.distance > 1e-3, "distance {}", plain.distance);
    }

    #[test]
    fn rotation_is_proper_for_degenerate_inputs() {
        let cases: Vec<(Vec<Point>, Vec<Point>)> = vec![
            (vec![[1.0, 2.0, 3.0]], vec![[-4.0, 0.5, 2.0]]),
            (
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                vec![[0.0, 1.0, 0.0], [0.0, 2.0, 1.0]],
            ),
            (
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    [2.0, 2.0, 2.0],
                    [-1.0, -1.0, -1.0],
                ],
                vec![
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, -1.0, 0.0],
                ],
            ),
            (
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                ],
                vec![
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
            ),
            (vec![[1.0, 1.0, 1.0]; 5], vec![[2.0, -1.0, 0.0]; 5]),
        ];
        for (reference, target) in &cases {
            for inverted in [false, true] {
                let a = fit(reference, target, inverted).unwrap();
                assert_abs_diff_eq!(det(&a.rotation), 1.0, epsilon = 1e-12);
                assert!(a.rotation.iter().flatten().all(|x| x.is_finite()));
                assert!(a.distance.is_finite());
                assert_abs_diff_eq!(
                    a.distance,
                    recomputed_distance(reference, target, &a),
                    epsilon = 1e-10
                );
            }
        }
    }

    #[test]
    fn rejects_length_mismatch() {
        let r = [[0.0; 3]; 3];
        assert_eq!(
            fit(&r, &r[..2], false),
            Err(Error::ShapeMismatch {
                expected: 3,
                found: 2
            })
        );
    }

    #[test]
    fn rejects_out_of_range_coordinates() {
        let big = [[1e160, 0.0, 0.0], [-1e160, 1e160, 0.0], [0.0, 0.0, 1e160]];
        assert_eq!(fit(&big, &big, false), Err(Error::OutOfRange));
    }

    #[test]
    fn large_coordinates_within_range_give_finite_results() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let target: Vec<Point> = random_points(&mut rng, 10)
            .iter()
            .map(|p| p.map(|x| x * 1e149))
            .collect();
        let q = random_rotation(&mut rng);
        let reference = transformed(&target, &q, 1.0, [0.0; 3]);
        let a = fit(&reference, &target, false).unwrap();
        assert!(a.rotation.iter().flatten().all(|x| x.is_finite()));
        assert!(a.distance.is_finite());
    }

    #[test]
    fn rejects_empty() {
        assert_eq!(fit(&[], &[], false), Err(Error::Empty));
    }
}
