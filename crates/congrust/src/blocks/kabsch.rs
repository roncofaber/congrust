use crate::alignment::{Alignment, Permutation, Source};
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::{Error, Point, Result};

type Rot = [[f64; 3]; 3];
type Key = [[f64; 4]; 4];

const NEWTON_MAX_ITER: usize = 50;
const NEWTON_TOL: f64 = 1e-14;
const GAP_MIN: f64 = 1e-2;
const ADJUGATE_MIN: f64 = 1e-6;
const JACOBI_MAX_SWEEPS: usize = 30;

fn correlation(reference: &[Point], target: &[Point], s: f64) -> Rot {
    let mut c = [[0.0; 3]; 3];
    for (r, t) in reference.iter().zip(target) {
        for a in 0..3 {
            for b in 0..3 {
                c[a][b] += s * t[a] * r[b];
            }
        }
    }
    c
}

fn key_matrix(c: &Rot) -> Key {
    [
        [
            c[0][0] + c[1][1] + c[2][2],
            c[1][2] - c[2][1],
            c[2][0] - c[0][2],
            c[0][1] - c[1][0],
        ],
        [
            c[1][2] - c[2][1],
            c[0][0] - c[1][1] - c[2][2],
            c[0][1] + c[1][0],
            c[2][0] + c[0][2],
        ],
        [
            c[2][0] - c[0][2],
            c[0][1] + c[1][0],
            -c[0][0] + c[1][1] - c[2][2],
            c[1][2] + c[2][1],
        ],
        [
            c[0][1] - c[1][0],
            c[2][0] + c[0][2],
            c[1][2] + c[2][1],
            -c[0][0] - c[1][1] + c[2][2],
        ],
    ]
}

fn rotation_from_quaternion(q: [f64; 4]) -> Rot {
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / norm);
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

fn direct_distance(reference: &[Point], target: &[Point], rotation: &Rot, s: f64) -> f64 {
    let mut sq = 0.0;
    for (r, t) in reference.iter().zip(target) {
        for k in 0..3 {
            let v = s * (rotation[k][0] * t[0] + rotation[k][1] * t[1] + rotation[k][2] * t[2]);
            sq += (v - r[k]) * (v - r[k]);
        }
    }
    sq.sqrt()
}

/// Eigenvector of the largest eigenvalue by cyclic Jacobi rotations. The QR iteration of nalgebra's `SymmetricEigen` can return vectors that are not eigenvectors when eigenvalues coincide to rounding, as they do for collinear points.
fn top_eigenvector(mut a: Key) -> [f64; 4] {
    let mut v: Key = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    let largest = a.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    let negligible = 0.1 * f64::EPSILON * largest;
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q].abs() <= negligible {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = 1f64.copysign(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
                for k in 0..4 {
                    (a[p][k], a[q][k]) = (c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]);
                }
                a[p][q] = 0.0;
                a[q][p] = 0.0;
            }
        }
        if !rotated {
            break;
        }
    }
    let best = (0..4)
        .max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    v.map(|row| row[best])
}

pub(crate) fn fit_centered(reference: &[Point], target: &[Point], inverted: bool) -> (Rot, f64) {
    fit_centered_qcp(reference, target, inverted)
        .unwrap_or_else(|| fit_centered_eigen(reference, target, inverted))
}

pub(crate) fn fit_centered_eigen(
    reference: &[Point],
    target: &[Point],
    inverted: bool,
) -> (Rot, f64) {
    debug_assert_eq!(reference.len(), target.len());
    let s = if inverted { -1.0 } else { 1.0 };
    let key = key_matrix(&correlation(reference, target, s));
    let rotation = rotation_from_quaternion(top_eigenvector(key));
    (rotation, direct_distance(reference, target, &rotation, s))
}

/// The error of the adjugate eigenvector grows roughly as 1/gap, so a top eigenvalue closer than
/// GAP_MIN (relative to itself, the spectral radius of the traceless key matrix) to the second
/// one is left to the eigen solver. Newton on the deflated cubic from the right decreases
/// monotonically towards the second root.
fn has_gap(lambda: f64, c2: f64, c1: f64) -> bool {
    let q1 = lambda;
    let q0 = lambda * lambda + c2;
    let qm = lambda * (lambda * lambda + c2) + c1;
    let mut mu = lambda;
    for _ in 0..NEWTON_MAX_ITER {
        let value = ((mu + q1) * mu + q0) * mu + qm;
        let slope = (3.0 * mu + 2.0 * q1) * mu + q0;
        let next = mu - value / slope;
        if next.is_nan() || next >= mu {
            return false;
        }
        if next < lambda * (1.0 - GAP_MIN) {
            return true;
        }
        mu = next;
    }
    false
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn minor(a: &Key, row: usize, col: usize) -> f64 {
    let skip = |k: usize, gap: usize| if k < gap { k } else { k + 1 };
    det3(std::array::from_fn(|i| {
        std::array::from_fn(|j| a[skip(i, row)][skip(j, col)])
    }))
}

fn det4(a: &Key) -> f64 {
    (0..4)
        .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 } * a[0][j] * minor(a, 0, j))
        .sum()
}

pub(crate) fn fit_centered_qcp(
    reference: &[Point],
    target: &[Point],
    inverted: bool,
) -> Option<(Rot, f64)> {
    debug_assert_eq!(reference.len(), target.len());
    let s = if inverted { -1.0 } else { 1.0 };
    let norms = |p: &[Point]| p.iter().flatten().map(|v| v * v).sum::<f64>();
    let scale = 0.5 * (norms(reference) + norms(target));
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let mut c = correlation(reference, target, s);
    c.iter_mut().flatten().for_each(|v| *v /= scale);
    let key = key_matrix(&c);

    // Characteristic polynomial of the traceless key matrix (Theobald 2005).
    let c2 = -2.0 * c.iter().flatten().map(|v| v * v).sum::<f64>();
    let c1 = -8.0 * det3(c);
    let c0 = det4(&key);
    let mut lambda = 1.0;
    let mut converged = false;
    for _ in 0..NEWTON_MAX_ITER {
        let l2 = lambda * lambda;
        let p = (l2 + c2) * l2 + c1 * lambda + c0;
        let dp = 4.0 * l2 * lambda + 2.0 * c2 * lambda + c1;
        let step = p / dp;
        lambda -= step;
        if step.abs() < NEWTON_TOL * lambda.abs() {
            converged = true;
            break;
        }
        if !step.is_finite() {
            return None;
        }
    }
    if !converged || !has_gap(lambda, c2, c1) {
        return None;
    }

    // Any nonzero column of adj(K - lambda I) is proportional to the top eigenvector (Liu et al. 2010).
    let mut shifted = key;
    for (i, row) in shifted.iter_mut().enumerate() {
        row[i] -= lambda;
    }
    let mut best: Option<([f64; 4], f64)> = None;
    for j in 0..4 {
        let column: [f64; 4] = std::array::from_fn(|i| {
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            sign * minor(&shifted, i, j)
        });
        let norm2 = column.iter().map(|v| v * v).sum::<f64>();
        if best.is_none_or(|(_, b)| norm2 > b) {
            best = Some((column, norm2));
        }
    }
    let (q, norm2) = best?;
    if norm2.is_nan() || norm2.sqrt() <= ADJUGATE_MIN {
        return None;
    }
    let rotation = rotation_from_quaternion(q);
    Some((rotation, direct_distance(reference, target, &rotation, s)))
}

/// Best rigid fit of `target` onto `reference`, atoms already in matching order (the permutation is the identity). The rotation is proper unless `inverted`, which forces the fit with inversion without comparing the two orientations. Fails when the lengths differ, a set is empty, or a coordinate is not finite or is too large.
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
    let (ref_centered, ref_centroid) = centered(reference);
    let (target_centered, target_centroid) = centered(target);
    check_magnitude(&ref_centered, &ref_centroid)?;
    check_magnitude(&target_centered, &target_centroid)?;
    let (rotation, distance) = fit_centered(&ref_centered, &target_centered, inverted);
    Ok(Alignment::new(
        distance,
        rotation,
        ref_centroid,
        inverted,
        Permutation::identity(reference.len()),
    )
    .with_source(Source::Direct)
    .finish_centered(
        &ref_centered,
        &target_centered,
        ref_centroid,
        target_centroid,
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
            .unwrap()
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

    fn assert_qcp_matches_eigen(
        reference: &[Point],
        target: &[Point],
        inverted: bool,
        unique: bool,
    ) {
        let (rr, _) = centered(reference);
        let (tt, _) = centered(target);
        let (er, ed) = fit_centered_eigen(&rr, &tt, inverted);
        let (qr, qd) = fit_centered_qcp(&rr, &tt, inverted).unwrap_or_else(|| {
            panic!(
                "qcp converges n={} inv={inverted} unique={unique}",
                rr.len()
            )
        });
        assert!(
            (qd - ed).abs() <= 1e-12 * (1.0 + ed),
            "distance {qd} vs {ed}"
        );
        assert_abs_diff_eq!(det(&qr), 1.0, epsilon = 1e-12);
        if unique {
            for i in 0..3 {
                for j in 0..3 {
                    assert_abs_diff_eq!(qr[i][j], er[i][j], epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn qcp_matches_eigen() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        for case in 0..600 {
            let inverted = case % 2 == 1;
            let s = if inverted { -1.0 } else { 1.0 };
            let n = rng.gen_range(4..=60);
            match case % 6 {
                0 | 1 => {
                    let reference = random_points(&mut rng, n);
                    let target = random_points(&mut rng, n);
                    assert_qcp_matches_eigen(&reference, &target, inverted, true);
                }
                2 => {
                    let target = random_points(&mut rng, n);
                    let q = random_rotation(&mut rng);
                    let reference = transformed(&target, &q, s, [1.0, -2.0, 3.0]);
                    assert_qcp_matches_eigen(&reference, &target, inverted, true);
                }
                3 => {
                    let planar: Vec<Point> = random_points(&mut rng, n)
                        .iter()
                        .map(|p| [p[0], p[1], 0.0])
                        .collect();
                    let q = random_rotation(&mut rng);
                    let reference = transformed(&planar, &q, s, [0.5, 0.0, 1.0]);
                    assert_qcp_matches_eigen(&reference, &planar, inverted, true);
                }
                5 => {
                    let sigma = 10f64.powf(rng.gen_range(-4.0..-2.0));
                    let line: Vec<Point> = (0..10)
                        .map(|_| {
                            let t: f64 = rng.gen_range(-3.0..3.0);
                            [
                                t,
                                sigma * rng.gen_range(-1.0..1.0),
                                sigma * rng.gen_range(-1.0..1.0),
                            ]
                        })
                        .collect();
                    let q = random_rotation(&mut rng);
                    let mut reference = transformed(&line, &q, s, [0.0; 3]);
                    for p in &mut reference {
                        for c in p.iter_mut() {
                            *c += 1e-3 * sigma * rng.gen_range(-1.0..1.0);
                        }
                    }
                    let (rr, _) = centered(&reference);
                    let (tt, _) = centered(&line);
                    if fit_centered_qcp(&rr, &tt, inverted).is_some() {
                        assert_qcp_matches_eigen(&reference, &line, inverted, true);
                    }
                }
                _ => {
                    let m = rng.gen_range(1..=60);
                    let line: Vec<Point> = (0..m)
                        .map(|_| {
                            let t: f64 = rng.gen_range(-3.0..3.0);
                            [t, 2.0 * t, -t]
                        })
                        .collect();
                    let q = random_rotation(&mut rng);
                    let reference = transformed(&line, &q, s, [0.0; 3]);
                    let (rr, _) = centered(&reference);
                    let (tt, _) = centered(&line);
                    let (_, ed) = fit_centered_eigen(&rr, &tt, inverted);
                    let (fr, fd) = fit_centered(&rr, &tt, inverted);
                    assert!((fd - ed).abs() <= 1e-12 * (1.0 + ed));
                    assert_abs_diff_eq!(det(&fr), 1.0, epsilon = 1e-12);
                }
            }
        }
    }

    #[test]
    fn qcp_falls_back_on_degenerate() {
        let single = [[0.0; 3]];
        let coincident = [[0.0; 3]; 4];
        let line = [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let line_y = [[0.0, -2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let cases: [(&[Point], &[Point]); 3] = [
            (&single, &single),
            (&coincident, &coincident),
            (&line, &line_y),
        ];
        for (reference, target) in cases {
            for inverted in [false, true] {
                assert!(fit_centered_qcp(reference, target, inverted).is_none());
                let (rotation, distance) = fit_centered(reference, target, inverted);
                let (er, ed) = fit_centered_eigen(reference, target, inverted);
                assert_eq!(rotation, er);
                assert_eq!(distance, ed);
                assert_abs_diff_eq!(det(&rotation), 1.0, epsilon = 1e-12);
            }
        }
    }

    /// The top eigenvalue of the key matrix is double for a line, up to rounding.
    #[test]
    fn exact_copies_of_a_line_fit_exactly() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        for trial in 0..20000 {
            let [r, q] = [(); 2].map(|_| random_rotation(&mut rng));
            let line: Vec<Point> = (0..6).map(|k| [1.28 * f64::from(k), 0.0, 0.0]).collect();
            let reference = transformed(&line, &r, 1.0, [1.0, -2.0, 0.5]);
            let target = transformed(&line, &q, 1.0, [-0.3, 0.7, 2.0]);
            let distance = fit(&reference, &target, false).unwrap().distance();
            assert!(distance < 1e-10, "trial {trial}: {distance}");
        }
    }

    #[test]
    fn rejects_empty() {
        assert_eq!(fit(&[], &[], false), Err(Error::Empty));
    }
}
