use crate::blocks::assignment::{solve_with, Workspace as AssignmentWorkspace};
use crate::blocks::geometry::{cross, dot, norm};
use crate::blocks::groups::{assign_into, Groups};
use crate::blocks::refine::rotate_into;
use crate::blocks::rotation::Rotation;
use crate::{Error, Point, Result};
use std::f64::consts::PI;

#[derive(Debug, Default, Clone)]
pub struct Workspace {
    assignment: AssignmentWorkspace,
    rotated: Vec<Point>,
    cost: Vec<f64>,
    column_min: Vec<f64>,
    perm: Vec<u32>,
}

impl Workspace {
    /// The assignment found by the last `upper_bound` call: `permutation()[i]` is the atom of `b` matched to atom `i` of `a`.
    #[cfg(test)]
    pub fn permutation(&self) -> &[u32] {
        &self.perm
    }

    /// The pairwise bound blocks that `reduce_matrix` reads.
    pub fn costs_mut(&mut self) -> &mut Vec<f64> {
        &mut self.cost
    }
}

pub fn norms(points: &[Point]) -> Vec<f64> {
    points.iter().map(|&p| norm(p)).collect()
}

/// Two structures of the same size with their atom norms, which do not change from cube to cube.
#[derive(Debug, Clone, Copy)]
pub struct Problem<'a> {
    pub a: &'a [Point],
    pub b: &'a [Point],
    norm_a: &'a [f64],
    norm_b: &'a [f64],
    groups: &'a Groups,
}

impl<'a> Problem<'a> {
    /// `norm_a` and `norm_b` are `norms(a)` and `norms(b)`.
    pub fn new(
        a: &'a [Point],
        norm_a: &'a [f64],
        b: &'a [Point],
        norm_b: &'a [f64],
        groups: &'a Groups,
    ) -> Result<Self> {
        for len in [a.len(), b.len(), norm_a.len(), norm_b.len()] {
            if len != groups.n_atoms() {
                return Err(Error::ShapeMismatch {
                    expected: groups.n_atoms(),
                    found: len,
                });
            }
        }
        Ok(Problem {
            a,
            b,
            norm_a,
            norm_b,
            groups,
        })
    }
}

/// Lower bound on `|a - s R b|^2` over every rotation `R` whose angle to `rotation` is at most `delta`, minimized over the within-group assignments. The angle between `a_i` and `s R b_j` shrinks by at most `delta`, and the distance of two vectors of fixed lengths grows with their angle; a zero-length atom has no angle, so its distance is exact.
///
/// With `exact` false the bound per group is the larger of the row-minimum sum and the column-minimum sum, which is cheaper and weaker; with `exact` true it is the optimal assignment of the pairwise bounds.
#[cfg(test)]
pub fn lower_bound(
    problem: &Problem,
    rotation: &Rotation,
    s: f64,
    delta: f64,
    exact: bool,
    ws: &mut Workspace,
) -> Result<f64> {
    rotate(problem, rotation, s, ws);
    pair_costs(problem, delta, ws);
    reduce_costs(problem, exact, ws)
}

/// Rotates `b` by `s R` into the workspace, where `pair_costs`, `reduce_costs` and `upper_bound_rotated` read it; one call serves every bound of a cube.
pub fn rotate(problem: &Problem, rotation: &Rotation, s: f64, ws: &mut Workspace) {
    rotate_into(&mut ws.rotated, rotation, s, problem.b);
}

/// Fills the pairwise bounds for a cube of half-angle `delta` around the rotation given to `rotate`: one `m x m` block per group, concatenated.
pub fn pair_costs(problem: &Problem, delta: f64, ws: &mut Workspace) {
    let Problem {
        a,
        norm_a,
        norm_b,
        groups,
        ..
    } = *problem;
    ws.cost.clear();
    let sin_cos = delta.sin_cos();
    for group in groups.iter() {
        for &i in group {
            let i = i as usize;
            for &j in group {
                let j = j as usize;
                ws.cost.push(pair_bound(
                    a[i],
                    ws.rotated[j],
                    norm_a[i],
                    norm_b[j],
                    delta,
                    sin_cos,
                ));
            }
        }
    }
}

/// Lower bound from the matrix of `pair_costs`; `exact` as in `lower_bound`.
pub fn reduce_costs(problem: &Problem, exact: bool, ws: &mut Workspace) -> Result<f64> {
    reduce_matrix(problem.groups, exact, ws)
}

/// `reduce_costs` for blocks written into `ws.costs_mut()`, one `m x m` block per group in the order of `groups`.
pub fn reduce_matrix(groups: &Groups, exact: bool, ws: &mut Workspace) -> Result<f64> {
    debug_assert_eq!(
        ws.cost.len(),
        groups.iter().map(|g| g.len() * g.len()).sum::<usize>()
    );
    let mut total = 0.0;
    let mut offset = 0;
    for group in groups.iter() {
        let m = group.len();
        let cost = &ws.cost[offset..offset + m * m];
        offset += m * m;
        total += if exact {
            solve_with(&mut ws.assignment, cost, m, m)?.1
        } else {
            let mut rows = 0.0;
            ws.column_min.clear();
            ws.column_min.resize(m, f64::INFINITY);
            for row in cost.chunks_exact(m) {
                rows += row.iter().copied().fold(f64::INFINITY, f64::min);
                for (c, &v) in ws.column_min.iter_mut().zip(row) {
                    *c = c.min(v);
                }
            }
            rows.max(ws.column_min.iter().sum())
        };
    }
    Ok(total)
}

/// Squared-distance lower bound of one pair, `b` already rotated and signed, for a cube of half-angle `delta` in `[0, pi]` with `sin_cos = delta.sin_cos()`. With `phi` the angle between `a` and `b`, the bound is `na^2 + nb^2 - 2 na nb cos(max(phi - delta, 0))`. On `[0, pi]`, `phi <= delta` exactly when `cos phi >= cos delta`; otherwise `na nb cos(phi - delta) = dot(a, b) cos delta + |a x b| sin delta`, which needs no angle.
fn pair_bound(a: Point, b: Point, na: f64, nb: f64, delta: f64, sin_cos: (f64, f64)) -> f64 {
    if na == 0.0 || nb == 0.0 {
        return na * na + nb * nb;
    }
    let (sin_delta, cos_delta) = sin_cos;
    let d = dot(a, b);
    let closest = if delta >= PI || d >= na * nb * cos_delta {
        na * nb
    } else {
        d * cos_delta + norm(cross(a, b)) * sin_delta
    };
    (na * na + nb * nb - 2.0 * closest).max(0.0)
}

/// Optimal within-group assignment of the squared distances after rotating `b` by `s R`: the cost of a feasible alignment, hence an upper bound on the minimum. The assignment itself is left in `ws.permutation()`.
#[cfg(test)]
pub fn upper_bound(
    problem: &Problem,
    rotation: &Rotation,
    s: f64,
    ws: &mut Workspace,
) -> Result<f64> {
    rotate(problem, rotation, s, ws);
    upper_bound_rotated(problem, ws)
}

/// `upper_bound` for the rotation last given to `rotate`.
pub fn upper_bound_rotated(problem: &Problem, ws: &mut Workspace) -> Result<f64> {
    assign_into(
        problem.a,
        &ws.rotated,
        problem.groups,
        &mut ws.assignment,
        &mut ws.perm,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::rotation_cube::{from_angle_axis, Cube};
    use crate::Permutation;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn apply(rotation: &Rotation, s: f64, p: Point) -> Point {
        let mut out = Vec::new();
        rotate_into(&mut out, rotation, s, &[p]);
        out[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn lower(
        a: &[Point],
        b: &[Point],
        groups: &Groups,
        rotation: &Rotation,
        s: f64,
        delta: f64,
        exact: bool,
        ws: &mut Workspace,
    ) -> Result<f64> {
        let (na, nb) = (norms(a), norms(b));
        lower_bound(
            &Problem::new(a, &na, b, &nb, groups)?,
            rotation,
            s,
            delta,
            exact,
            ws,
        )
    }

    fn upper(
        a: &[Point],
        b: &[Point],
        groups: &Groups,
        rotation: &Rotation,
        s: f64,
        ws: &mut Workspace,
    ) -> Result<(f64, Permutation)> {
        let (na, nb) = (norms(a), norms(b));
        let cost = upper_bound(&Problem::new(a, &na, b, &nb, groups)?, rotation, s, ws)?;
        Ok((cost, Permutation(ws.permutation().to_vec())))
    }

    fn random_cube(rng: &mut ChaCha8Rng) -> Cube {
        let half = match rng.gen_range(0..3) {
            0 => rng.gen_range(1e-3..0.05),
            1 => rng.gen_range(0.05..1.0),
            _ => rng.gen_range(1.0..PI),
        };
        Cube {
            center: std::array::from_fn(|_| rng.gen_range(-PI..PI)),
            half,
        }
    }

    fn point_in(cube: &Cube, rng: &mut ChaCha8Rng) -> [f64; 3] {
        std::array::from_fn(|a| cube.center[a] + rng.gen_range(-cube.half..=cube.half))
    }

    fn random_point(rng: &mut ChaCha8Rng) -> Point {
        if rng.gen_range(0..20) == 0 {
            [0.0; 3]
        } else {
            let scale = rng.gen_range(0.1..5.0);
            std::array::from_fn(|_| rng.gen_range(-1.0..1.0) * scale)
        }
    }

    fn sq_dist(a: Point, b: Point) -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
    }

    #[test]
    fn pairwise_bound_is_valid() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let groups = Groups::single(1);
        let mut ws = Workspace::default();
        for trial in 0..300_000 {
            let cube = random_cube(&mut rng);
            let r = from_angle_axis(point_in(&cube, &mut rng));
            let (a, b) = ([random_point(&mut rng)], [random_point(&mut rng)]);
            let s = if trial % 2 == 0 { 1.0 } else { -1.0 };
            let truth = sq_dist(a[0], apply(&r, s, b[0]));
            for exact in [false, true] {
                let lb = lower(
                    &a,
                    &b,
                    &groups,
                    &cube.rotation(),
                    s,
                    cube.delta(),
                    exact,
                    &mut ws,
                )
                .unwrap();
                assert!(lb <= truth + 1e-9, "trial {trial}: {lb} > {truth}");
            }
        }
    }

    #[test]
    fn pair_bound_matches_the_angle_form() {
        let mut rng = ChaCha8Rng::seed_from_u64(22);
        for trial in 0..200_000 {
            let (a, b) = (random_point(&mut rng), random_point(&mut rng));
            let (na, nb) = (norm(a), norm(b));
            let delta = match trial % 4 {
                0 => PI,
                1 => rng.gen_range(0.5 * PI..PI),
                _ => rng.gen_range(1e-6..=PI),
            };
            let phi = norm(cross(a, b)).atan2(dot(a, b));
            let cos = (phi - delta).max(0.0).cos();
            let angle_form = (na * na + nb * nb - 2.0 * na * nb * cos).max(0.0);
            let bound = pair_bound(a, b, na, nb, delta, delta.sin_cos());
            let tol = 1e-12 * (na * na + nb * nb);
            assert!(
                (bound - angle_form).abs() <= tol,
                "trial {trial}: {bound} vs {angle_form}"
            );
        }
    }

    fn permutations(items: &mut Vec<u32>, k: usize, out: &mut Vec<Vec<u32>>) {
        if k == items.len() {
            out.push(items.clone());
            return;
        }
        for i in k..items.len() {
            items.swap(k, i);
            permutations(items, k + 1, out);
            items.swap(k, i);
        }
    }

    fn brute_force(a: &[Point], b: &[Point], groups: &Groups, r: &Rotation, s: f64) -> f64 {
        let rotated: Vec<Point> = b.iter().map(|&p| apply(r, s, p)).collect();
        groups
            .iter()
            .map(|g| {
                let mut all = Vec::new();
                permutations(&mut g.to_vec(), 0, &mut all);
                all.iter()
                    .map(|p| {
                        g.iter()
                            .zip(p)
                            .map(|(&i, &j)| sq_dist(a[i as usize], rotated[j as usize]))
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .sum()
    }

    fn small_pair(rng: &mut ChaCha8Rng) -> (Vec<Point>, Vec<Point>, Groups) {
        let n = rng.gen_range(2..=6);
        let split = rng.gen_range(1..n);
        let a: Vec<Point> = (0..n).map(|_| random_point(rng)).collect();
        let b: Vec<Point> = (0..n).map(|_| random_point(rng)).collect();
        let groups = Groups::new(
            vec![
                (0..split as u32).collect(),
                (split as u32..n as u32).collect(),
            ],
            n,
        )
        .unwrap();
        (a, b, groups)
    }

    #[test]
    fn upper_bound_is_the_brute_force_optimum() {
        let mut rng = ChaCha8Rng::seed_from_u64(33);
        let mut ws = Workspace::default();
        for _ in 0..300 {
            let (a, b, groups) = small_pair(&mut rng);
            let r = from_angle_axis(std::array::from_fn(|_| rng.gen_range(-PI..PI)));
            let s = if rng.gen_range(0..2) == 0 { 1.0 } else { -1.0 };
            let (value, perm) = upper(&a, &b, &groups, &r, s, &mut ws).unwrap();
            assert!((value - brute_force(&a, &b, &groups, &r, s)).abs() < 1e-9);
            let again: f64 = (0..a.len())
                .map(|i| sq_dist(a[i], apply(&r, s, b[perm.0[i] as usize])))
                .sum();
            assert!((again - value).abs() < 1e-9);
        }
    }

    #[test]
    fn lower_bound_below_true_optimum() {
        let mut rng = ChaCha8Rng::seed_from_u64(44);
        let mut ws = Workspace::default();
        for trial in 0..2000 {
            let (a, b, groups) = small_pair(&mut rng);
            let cube = random_cube(&mut rng);
            let s = if trial % 2 == 0 { 1.0 } else { -1.0 };
            let mut best = f64::INFINITY;
            for _ in 0..2000 {
                let r = from_angle_axis(point_in(&cube, &mut rng));
                best = best.min(upper(&a, &b, &groups, &r, s, &mut ws).unwrap().0);
            }
            let rotation = cube.rotation();
            let cheap = lower(&a, &b, &groups, &rotation, s, cube.delta(), false, &mut ws).unwrap();
            let tight = lower(&a, &b, &groups, &rotation, s, cube.delta(), true, &mut ws).unwrap();
            assert!(cheap <= tight + 1e-9, "trial {trial}");
            assert!(tight <= best + 1e-9, "trial {trial}: {tight} > {best}");
        }
    }

    #[test]
    fn zero_delta_bound_is_the_center_cost() {
        let mut rng = ChaCha8Rng::seed_from_u64(55);
        let mut ws = Workspace::default();
        for _ in 0..100 {
            let (a, b, groups) = small_pair(&mut rng);
            let r = from_angle_axis(std::array::from_fn(|_| rng.gen_range(-PI..PI)));
            let exact = lower(&a, &b, &groups, &r, 1.0, 0.0, true, &mut ws).unwrap();
            let truth = upper(&a, &b, &groups, &r, 1.0, &mut ws).unwrap().0;
            assert!((exact - truth).abs() < 1e-9);
        }
    }

    #[test]
    fn original_counterexample_rejected() {
        let v = [-0.25 * PI, 0.25 * PI, 0.25 * PI];
        let r = [-0.48 * PI, 0.02 * PI, 0.0];
        let x = [0.12 * PI, -0.14 * PI, 0.0];
        let cube = Cube {
            center: v,
            half: 0.25 * PI,
        };
        assert!((0..3).all(|k| (r[k] - v[k]).abs() <= cube.half));
        let (rv, rr) = (from_angle_axis(v), from_angle_axis(r));
        let (vx, rx) = (apply(&rv, 1.0, x), apply(&rr, 1.0, x));
        let true_cos = dot(vx, rx) / (norm(vx) * norm(rx));

        let (theta_b, theta_1) = (0.5 * PI, norm(v));
        let cos2 = theta_1 / (theta_1 * theta_1 + 0.75 * theta_b * theta_b).sqrt();
        let (cb, sb) = ((theta_b / 2.0).cos(), (theta_b / 2.0).sin());
        let original = cb.min(
            (theta_1.cos().powi(2) + cos2 * theta_1.sin().powi(2)) * cb
                - (1.0 - cos2) * (theta_1.sin() * theta_1.cos()).abs() * sb,
        );
        assert!(
            original > true_cos,
            "the printed bound should be invalid here"
        );

        let groups = Groups::single(1);
        let mut ws = Workspace::default();
        let lb = lower(
            &[rx],
            &[x],
            &groups,
            &cube.rotation(),
            1.0,
            cube.delta(),
            true,
            &mut ws,
        )
        .unwrap();
        assert!(lb <= 1e-12, "{lb}");
    }
}
