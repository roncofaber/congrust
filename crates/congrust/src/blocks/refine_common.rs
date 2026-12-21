use crate::alignment::Source;
use crate::blocks::geometry::{centroid, cross, dot, norm, rotate_point, sub};
use crate::blocks::groups::Groups;
use crate::blocks::kabsch::fit_centered;
use crate::blocks::partial::{self, assign};
use crate::blocks::refine::Start;
use crate::blocks::rotation::{matmul, rotation_between, Rotation};
use crate::{Point, Result};

const COLLINEAR: f64 = 1e-3;
const MIN_AXIS: f64 = 1e-12;
/// The assignment first settles within this multiple of the tolerance, which keeps noisy starts from freezing in a smaller set.
const LOOSE: f64 = 2.0;
/// Most deviation-weighted refits of a set whose least-squares fit lost some of its pairs.
const REWEIGHT_ROUNDS: usize = 16;

#[derive(Debug, Default)]
pub struct CommonWorkspace {
    partial: partial::Workspace,
    rotated: Vec<Point>,
    a_centered: Vec<Point>,
    b_centered: Vec<Point>,
}

/// A rigid fit of the common part of two structures: `s * rotation * (b - matched_centroid) + a_centroid` maps the matched target atoms onto the matched reference atoms, with `s = -1` when `inverted`.
#[derive(Debug, Clone, PartialEq)]
pub struct CommonFit {
    /// (reference index, target index), sorted by reference index.
    pub pairs: Vec<(u32, u32)>,
    /// Euclidean norm of the residuals over the matched pairs after the fit.
    pub distance: f64,
    pub rotation: Rotation,
    pub inverted: bool,
    pub matched_centroid: Point,
    pub a_centroid: Point,
    /// Pairs held before the deviation-weighted refits, which only raise the count.
    pub unweighted_len: usize,
}

fn sign(inverted: bool) -> f64 {
    if inverted {
        -1.0
    } else {
        1.0
    }
}

fn apply(rotation: &Rotation, s: f64, p: Point) -> Point {
    rotate_point(rotation, s, p)
}

fn is_collinear(points: &[Point]) -> bool {
    let (u, n) = points
        .iter()
        .map(|&p| sub(p, points[0]))
        .map(|d| (d, norm(d)))
        .fold(
            ([0.0; 3], 0.0),
            |best, x| if x.1 > best.1 { x } else { best },
        );
    n <= MIN_AXIS
        || points
            .iter()
            .all(|&p| norm(cross(sub(p, points[0]), u)) <= COLLINEAR * n * n)
}

#[derive(Clone, Copy)]
struct Placed {
    rotation: Rotation,
    a_centroid: Point,
    matched_centroid: Point,
}

/// Minimal change of `current` that fits centered points best when one of the sets is a line, which leaves the turn about it free: the dominant pair of directions of the correlation, by power iteration from the line. `None` when the sets define no direction.
fn fit_axis(
    ac: &[Point],
    bc: &[Point],
    b_is_line: bool,
    current: &Rotation,
    s: f64,
) -> Option<Rotation> {
    let unit = |v: Point| {
        let n = norm(v);
        (n > MIN_AXIS).then(|| v.map(|x| x / n))
    };
    let farthest = |points: &[Point]| {
        unit(points.iter().fold(
            [0.0; 3],
            |best, &p| {
                if norm(p) > norm(best) {
                    p
                } else {
                    best
                }
            },
        ))
    };
    let image = |axis: Point, from: &[Point], to: &[Point]| {
        let mut sum = [0.0; 3];
        for (p, q) in from.iter().zip(to) {
            let along = dot(*p, axis);
            for (x, y) in sum.iter_mut().zip(q) {
                *x += along * y;
            }
        }
        unit(sum)
    };
    let v = if b_is_line {
        image(farthest(bc)?, bc, ac)?
    } else {
        farthest(ac)?
    };
    let u = image(v, ac, bc)?;
    let v = image(u, bc, ac)?;
    Some(matmul(&rotation_between(apply(current, s, u), v), current))
}

/// Fits the pairs, weighted by `weights` when given: Kabsch for three or more non-collinear pairs, the best rotation of the pair axis (keeping the turn about it of `current`) for two pairs or a line, translation only for one pair or coincident atoms.
fn place(
    a: &[Point],
    b: &[Point],
    pairs: &[(u32, u32)],
    weights: Option<&[f64]>,
    current: &Rotation,
    inverted: bool,
    bufs: (&mut Vec<Point>, &mut Vec<Point>),
) -> Placed {
    let (ac, bc) = bufs;
    ac.clear();
    ac.extend(pairs.iter().map(|&(i, _)| a[i as usize]));
    bc.clear();
    bc.extend(pairs.iter().map(|&(_, j)| b[j as usize]));
    let b_is_line = is_collinear(bc);
    let line = pairs.len() < 3 || b_is_line || is_collinear(ac);
    let mean = |points: &[Point]| match weights {
        None => centroid(points),
        Some(weights) => {
            let total: f64 = weights.iter().sum();
            std::array::from_fn(|k| {
                points
                    .iter()
                    .zip(weights)
                    .map(|(p, w)| w * p[k])
                    .sum::<f64>()
                    / total
            })
        }
    };
    let (a_centroid, matched_centroid) = (mean(ac), mean(bc));
    for p in ac.iter_mut() {
        *p = sub(*p, a_centroid);
    }
    for p in bc.iter_mut() {
        *p = sub(*p, matched_centroid);
    }
    if let Some(weights) = weights {
        for ((p, q), w) in ac.iter_mut().zip(bc.iter_mut()).zip(weights) {
            let root = w.sqrt();
            *p = p.map(|x| root * x);
            *q = q.map(|x| root * x);
        }
    }
    let rotation = if line {
        fit_axis(ac, bc, b_is_line, current, sign(inverted)).unwrap_or(*current)
    } else {
        fit_centered(ac, bc, inverted).0
    };
    Placed {
        rotation,
        a_centroid,
        matched_centroid,
    }
}

fn residual2(a: &[Point], b: &[Point], pair: (u32, u32), placed: &Placed, s: f64) -> f64 {
    let moved = apply(
        &placed.rotation,
        s,
        sub(b[pair.1 as usize], placed.matched_centroid),
    );
    (0..3)
        .map(|k| (moved[k] + placed.a_centroid[k] - a[pair.0 as usize][k]).powi(2))
        .sum()
}

/// Keeps the largest set whose least-squares fit was followed by an assignment within the tolerance that held `held` pairs, fewer than the set.
fn note_lost(lost: &mut Vec<(u32, u32)>, pairs: &[(u32, u32)], held: usize) {
    if held < pairs.len() && pairs.len() > lost.len() {
        *lost = pairs.to_vec();
    }
}

fn keep_widest(
    widest: &mut Option<(Vec<(u32, u32)>, Placed)>,
    pairs: &[(u32, u32)],
    placed: &Placed,
) {
    if widest
        .as_ref()
        .is_none_or(|(held, _)| pairs.len() > held.len())
    {
        *widest = Some((pairs.to_vec(), *placed));
    }
}

/// Truncated least-squares refinement of a start rotation. The start acts about `pivot`, the point of `b` that is mapped onto the origin of `a`'s frame for the first assignment; afterwards the rotation acts about the centroid of the matched target atoms and the matched reference centroid takes the place of the origin. Pairs are re-assigned, first within twice the tolerance and then within `tolerance`, until the matched set repeats or `max_iter` fits were made, then pairs beyond the tolerance are dropped and the fit redone until none lies beyond, so every returned pair is within the tolerance. Each round drops at least one pair, so it ends. A least-squares fit can push pairs that were within the tolerance beyond it, so when an assignment within `tolerance` along the way, or under the start with `keep_start`, held more pairs than this result, that assignment is returned instead, with its least-squares fit when that keeps every pair within the tolerance and otherwise the transform it was made under, and `distance` measured there. When a set whose least-squares fit was followed by an assignment within `tolerance` holding fewer of its pairs, the set from the pass within twice the tolerance included, is larger than both, up to `REWEIGHT_ROUNDS` fits of it weighted by each pair's deviation under the previous fit (iteratively reweighted least squares towards the smallest largest deviation) are tried, and the assignment within `tolerance` under one of them is taken the same way when it holds more pairs. `unweighted_len` is the count before these fits.
#[allow(clippy::too_many_arguments)]
pub fn iterate(
    a: &[Point],
    b: &[Point],
    a_groups: &Groups,
    b_groups: &Groups,
    tolerance: f64,
    start: Rotation,
    inverted: bool,
    pivot: Point,
    max_iter: usize,
    keep_start: bool,
    ws: &mut CommonWorkspace,
) -> Result<CommonFit> {
    let CommonWorkspace {
        partial,
        rotated,
        a_centered,
        b_centered,
    } = ws;
    let s = sign(inverted);
    let mut placed = Placed {
        rotation: start,
        a_centroid: [0.0; 3],
        matched_centroid: pivot,
    };
    let transform = |placed: &Placed, out: &mut Vec<Point>| {
        out.clear();
        out.extend(b.iter().map(|&p| {
            let q = apply(&placed.rotation, s, sub(p, placed.matched_centroid));
            [0, 1, 2].map(|k| q[k] + placed.a_centroid[k])
        }));
    };

    let mut pairs = Vec::new();
    let mut widest = None;
    let mut lost = Vec::new();
    if keep_start {
        transform(&placed, rotated);
        let at_start = assign(a, rotated, a_groups, b_groups, tolerance, partial)?.0;
        widest = Some((at_start, placed));
    }
    for tol_k in [LOOSE * tolerance, tolerance] {
        transform(&placed, rotated);
        let held = assign(a, rotated, a_groups, b_groups, tol_k, partial)?.0;
        if tol_k == tolerance {
            keep_widest(&mut widest, &held, &placed);
            note_lost(&mut lost, &pairs, held.len());
        }
        pairs = held;
        let mut iteration = 0;
        while !pairs.is_empty() {
            placed = place(
                a,
                b,
                &pairs,
                None,
                &placed.rotation,
                inverted,
                (a_centered, b_centered),
            );
            iteration += 1;
            transform(&placed, rotated);
            let next = assign(a, rotated, a_groups, b_groups, tol_k, partial)?.0;
            if tol_k == tolerance {
                keep_widest(&mut widest, &next, &placed);
                note_lost(&mut lost, &pairs, next.len());
            }
            if next == pairs || iteration >= max_iter {
                break;
            }
            pairs = next;
        }
        if pairs.is_empty() {
            break;
        }
    }
    let tol2 = tolerance * tolerance;
    let mut distance = loop {
        let d2: Vec<f64> = pairs
            .iter()
            .map(|&pair| residual2(a, b, pair, &placed, s))
            .collect();
        if d2.iter().all(|&d| d <= tol2) {
            break d2.iter().sum::<f64>().sqrt();
        }
        let mut keep = d2.iter().map(|&d| d <= tol2);
        pairs.retain(|_| keep.next().unwrap_or(false));
        if pairs.is_empty() {
            break 0.0;
        }
        placed = place(
            a,
            b,
            &pairs,
            None,
            &placed.rotation,
            inverted,
            (a_centered, b_centered),
        );
    };
    let most = widest
        .as_ref()
        .map_or(0, |(wide, _): &(Vec<_>, _)| wide.len())
        .max(pairs.len());
    if lost.len() > most && lost.len() >= 3 {
        let mut weights = vec![1.0; lost.len()];
        let mut best = most;
        for _ in 0..REWEIGHT_ROUNDS {
            let trial = place(
                a,
                b,
                &lost,
                Some(&weights),
                &placed.rotation,
                inverted,
                (a_centered, b_centered),
            );
            let d: Vec<f64> = lost
                .iter()
                .map(|&pair| residual2(a, b, pair, &trial, s).sqrt())
                .collect();
            if d.iter().filter(|&&x| x <= tolerance).count() > best {
                transform(&trial, rotated);
                let held = assign(a, rotated, a_groups, b_groups, tolerance, partial)?.0;
                if held.len() > best {
                    best = held.len();
                    widest = Some((held, trial));
                }
            }
            if best == lost.len() {
                break;
            }
            for (w, x) in weights.iter_mut().zip(&d) {
                *w *= x;
            }
            let total: f64 = weights.iter().sum();
            if !(total > 0.0 && total.is_finite()) {
                break;
            }
            for w in &mut weights {
                *w /= total;
            }
        }
    }
    if let Some((wide, at)) = widest.filter(|(wide, _)| wide.len() > pairs.len()) {
        let fitted = place(
            a,
            b,
            &wide,
            None,
            &at.rotation,
            inverted,
            (a_centered, b_centered),
        );
        let d2_fitted: Vec<f64> = wide
            .iter()
            .map(|&pair| residual2(a, b, pair, &fitted, s))
            .collect();
        placed = if d2_fitted.iter().all(|&d| d <= tol2) {
            fitted
        } else {
            at
        };
        distance = wide
            .iter()
            .map(|&pair| residual2(a, b, pair, &placed, s))
            .sum::<f64>()
            .sqrt();
        pairs = wide;
    }
    Ok(CommonFit {
        pairs,
        distance,
        rotation: placed.rotation,
        inverted,
        matched_centroid: placed.matched_centroid,
        a_centroid: placed.a_centroid,
        unweighted_len: most,
    })
}

/// Refines every start (with its pivot) and keeps the fit with the most pairs, then the lowest distance; on exact ties the earlier start wins. `None` when there are no starts or none matches any pair.
#[allow(clippy::too_many_arguments)]
pub fn best_of(
    a: &[Point],
    b: &[Point],
    a_groups: &Groups,
    b_groups: &Groups,
    tolerance: f64,
    starts: &[(Start, Point)],
    max_iter: usize,
    ws: &mut CommonWorkspace,
) -> Result<Option<(CommonFit, Source)>> {
    let mut best: Option<(CommonFit, Source)> = None;
    for (start, pivot) in starts {
        let fit = iterate(
            a,
            b,
            a_groups,
            b_groups,
            tolerance,
            start.rotation,
            start.inverted,
            *pivot,
            max_iter,
            true,
            ws,
        )?;
        let better = best.as_ref().is_none_or(|(held, _)| {
            fit.pairs.len() > held.pairs.len()
                || (fit.pairs.len() == held.pairs.len() && fit.distance < held.distance)
        });
        if better && !fit.pairs.is_empty() {
            best = Some((fit, start.source));
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn rot(axis: usize, degrees: f64) -> Rotation {
        let (s, c) = degrees.to_radians().sin_cos();
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut r = IDENTITY;
        r[i][i] = c;
        r[i][j] = -s;
        r[j][i] = s;
        r[j][j] = c;
        r
    }

    fn transpose(a: &Rotation) -> Rotation {
        std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
    }

    fn dist(a: Point, b: Point) -> f64 {
        norm(sub(a, b))
    }

    fn separated(
        rng: &mut ChaCha8Rng,
        n: usize,
        radius: (f64, f64),
        gap: f64,
        taken: &mut Vec<Point>,
    ) -> Vec<Point> {
        let mut out = Vec::new();
        while out.len() < n {
            let p: Point = std::array::from_fn(|_| rng.gen_range(-radius.1..radius.1));
            let r = norm(p);
            if r >= radius.0 && r <= radius.1 && taken.iter().all(|&q| dist(p, q) >= gap) {
                taken.push(p);
                out.push(p);
            }
        }
        out
    }

    /// Reference frame coordinates are the truth; the target is `pivot + s * R^T x` plus noise.
    fn to_target(x: Point, truth: &Rotation, s: f64, pivot: Point) -> Point {
        let back = apply(&transpose(truth), s, x);
        [0, 1, 2].map(|k| back[k] + pivot[k])
    }

    #[test]
    fn recovers_planted_common_part() {
        let pivot = [1.0, -2.0, 0.5];
        let tolerance = 0.3;
        for (seed, inverted) in [(1u64, false), (2, true), (3, false), (4, true)] {
            let s = sign(inverted);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let truth = matmul(&rot(2, 40.0 + 50.0 * seed as f64), &rot(0, 70.0));
            let mut taken = Vec::new();
            let common = separated(&mut rng, 12, (0.0, 2.2), 1.0, &mut taken);
            let extras_a = separated(&mut rng, 6, (3.2, 5.0), 1.0, &mut taken);
            let extras_b = separated(&mut rng, 6, (3.2, 5.0), 1.0, &mut taken);
            let labels = |i: usize| i % 2;

            let mut a: Vec<(usize, Point, Option<usize>)> = common
                .iter()
                .enumerate()
                .map(|(k, &p)| (labels(k), p, Some(k)))
                .collect();
            a.extend(
                extras_a
                    .iter()
                    .enumerate()
                    .map(|(k, &p)| (labels(k), p, None)),
            );
            let mut b: Vec<(usize, Point, Option<usize>)> = common
                .iter()
                .enumerate()
                .map(|(k, &p)| {
                    let mut q = to_target(p, &truth, s, pivot);
                    for c in &mut q {
                        *c += rng.gen_range(-0.05..0.05);
                    }
                    (labels(k), q, Some(k))
                })
                .collect();
            b.extend(
                extras_b
                    .iter()
                    .enumerate()
                    .map(|(k, &p)| (labels(k), to_target(p, &truth, s, pivot), None)),
            );
            a.shuffle(&mut rng);
            b.shuffle(&mut rng);
            let pa: Vec<Point> = a.iter().map(|e| e.1).collect();
            let pb: Vec<Point> = b.iter().map(|e| e.1).collect();
            let la: Vec<usize> = a.iter().map(|e| e.0).collect();
            let lb: Vec<usize> = b.iter().map(|e| e.0).collect();
            let (ga, gb) = crate::blocks::labels::paired(&la, &lb).unwrap();

            let mut expected: Vec<(u32, u32)> = Vec::new();
            for (i, ea) in a.iter().enumerate() {
                if let Some(k) = ea.2 {
                    let j = b.iter().position(|eb| eb.2 == Some(k)).unwrap();
                    expected.push((i as u32, j as u32));
                }
            }
            expected.sort_unstable();

            let start = matmul(&rot(1, 15.0), &truth);
            let fit = iterate(
                &pa,
                &pb,
                &ga,
                &gb,
                tolerance,
                start,
                inverted,
                pivot,
                50,
                false,
                &mut CommonWorkspace::default(),
            )
            .unwrap();
            assert_eq!(fit.pairs, expected, "seed {seed}");
            assert!(
                fit.distance < 0.05 * (12f64).sqrt() * 1.8,
                "{}",
                fit.distance
            );
        }
    }

    /// The exact common-part search certifies 11 as the most atoms any rigid motion matches here: moving the target by 0.06 or more would bring atom 8 within the tolerance, but then atoms 9 to 11 leave it.
    #[test]
    fn atom_beyond_tolerance_is_left_out_of_the_largest_common_set() {
        let mut a: Vec<Point> = Vec::new();
        for sx in [-1.5, 1.5] {
            for sy in [-1.5, 1.5] {
                for sz in [-1.5, 1.5] {
                    a.push([sx, sy, sz]);
                }
            }
        }
        a.extend([
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, -3.0, 0.0],
        ]);
        let mut b = a.clone();
        b[8][0] += 0.259;
        for p in &mut b[9..12] {
            p[0] -= 0.371;
        }
        let g = Groups::single(12);
        let tolerance = 0.3;
        let fit = iterate(
            &a,
            &b,
            &g,
            &g,
            tolerance,
            IDENTITY,
            false,
            [0.0; 3],
            50,
            false,
            &mut CommonWorkspace::default(),
        )
        .unwrap();
        let residual = |i: usize| {
            let moved = apply(&fit.rotation, 1.0, sub(b[i], fit.matched_centroid));
            norm(sub(moved, sub(a[i], fit.a_centroid)))
        };
        assert!(residual(8) > tolerance + 0.02, "{}", residual(8));
        for i in 9..12 {
            assert!(residual(i) < tolerance - 0.02, "{}", residual(i));
        }
        let expected: Vec<_> = (0..12).filter(|&i| i != 8).map(|i| (i, i)).collect();
        assert_eq!(fit.pairs, expected);
    }

    /// Seven pairs lie within 0.29 of each other at the identity start, but their least-squares fit leaves three beyond the tolerance and the refits shrink the set to four; the assignment under the start is kept.
    #[test]
    fn keeps_the_widest_assignment_within_tolerance() {
        let b: Vec<Point> = vec![
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 2.0, 0.0],
            [-1.0, -2.0, 0.0],
            [-1.0, 0.0, 2.0],
        ];
        let a: Vec<Point> = b.iter().map(|p| [p[0] * 1.29, p[1], p[2]]).collect();
        let g = Groups::single(7);
        let tolerance = 0.3;
        let fit = iterate(
            &a,
            &b,
            &g,
            &g,
            tolerance,
            IDENTITY,
            false,
            [0.0; 3],
            50,
            true,
            &mut CommonWorkspace::default(),
        )
        .unwrap();
        assert_eq!(fit.pairs.len(), 7, "{:?}", fit.pairs);
        let mut sum = 0.0;
        for &(i, j) in &fit.pairs {
            let moved = apply(&fit.rotation, 1.0, sub(b[j as usize], fit.matched_centroid));
            let r = norm(sub(moved, sub(a[i as usize], fit.a_centroid)));
            assert!(r <= tolerance, "{r}");
            sum += r * r;
        }
        assert!((sum.sqrt() - fit.distance).abs() < 1e-12);
    }

    #[test]
    fn collinear_pairs_are_fitted_by_least_squares() {
        let line: Vec<Point> = [0.0, 1.0, 2.5, 3.5].map(|x| [x, 0.0, 0.0]).to_vec();
        let bent = vec![
            [0.0, 0.12, 0.0],
            [1.0, -0.1, 0.05],
            [2.5, 0.0, -0.1],
            [3.5, 0.15, 0.0],
        ];
        let g = Groups::single(4);
        for (a, b) in [(&line, &bent), (&bent, &line)] {
            let fit = iterate(
                a,
                b,
                &g,
                &g,
                0.3,
                rot(2, 5.0),
                false,
                [0.0; 3],
                50,
                false,
                &mut CommonWorkspace::default(),
            )
            .unwrap();
            assert_eq!(fit.pairs.len(), 4);
            let best = crate::blocks::kabsch::fit(a, b, false).unwrap().distance();
            assert!(
                (fit.distance - best).abs() < 1e-9,
                "{} vs {best}",
                fit.distance
            );
        }
    }

    #[test]
    fn two_and_one_pair_fits() {
        let g2 = Groups::single(2);
        let a = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let truth = matmul(&rot(0, 70.0), &rot(2, 30.0));
        let pivot = [2.0, 1.0, -1.0];
        for inverted in [false, true] {
            let s = sign(inverted);
            let b = a.map(|p| to_target(p, &truth, s, pivot));
            let start = matmul(&rot(0, 10.0), &truth);
            let fit = iterate(
                &a,
                &b,
                &g2,
                &g2,
                0.3,
                start,
                inverted,
                pivot,
                20,
                false,
                &mut CommonWorkspace::default(),
            )
            .unwrap();
            assert_eq!(fit.pairs, vec![(0, 0), (1, 1)]);
            assert!(fit.distance < 1e-9, "{}", fit.distance);
            for (p, q) in a.iter().zip(&b) {
                let moved = apply(&fit.rotation, s, sub(*q, fit.matched_centroid));
                let moved = [0, 1, 2].map(|k| moved[k] + fit.a_centroid[k]);
                assert!(dist(moved, *p) < 1e-9);
            }
            let det = fit.rotation[0][0]
                * (fit.rotation[1][1] * fit.rotation[2][2]
                    - fit.rotation[1][2] * fit.rotation[2][1])
                - fit.rotation[0][1]
                    * (fit.rotation[1][0] * fit.rotation[2][2]
                        - fit.rotation[1][2] * fit.rotation[2][0])
                + fit.rotation[0][2]
                    * (fit.rotation[1][0] * fit.rotation[2][1]
                        - fit.rotation[1][1] * fit.rotation[2][0]);
            assert!((det - 1.0).abs() < 1e-12);
        }

        let line = [[0.0, 0.0, -2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 2.0]];
        let g3 = Groups::single(3);
        let b3 = line.map(|p| to_target(p, &truth, 1.0, pivot));
        let fit = iterate(
            &line,
            &b3,
            &g3,
            &g3,
            0.3,
            matmul(&rot(1, 8.0), &truth),
            false,
            pivot,
            20,
            false,
            &mut CommonWorkspace::default(),
        )
        .unwrap();
        assert_eq!(fit.pairs.len(), 3);
        assert!(fit.distance < 1e-9, "{}", fit.distance);

        let a1 = [[1.0, 2.0, 3.0]];
        let b1 = [[-4.0, 5.0, 6.0]];
        let start = rot(1, 33.0);
        let one = Groups::single(1);
        let fit = iterate(
            &a1,
            &b1,
            &one,
            &one,
            0.05,
            start,
            false,
            sub(b1[0], apply(&transpose(&start), 1.0, a1[0])),
            20,
            false,
            &mut CommonWorkspace::default(),
        )
        .unwrap();
        assert_eq!(fit.pairs, vec![(0, 0)]);
        assert_eq!(fit.rotation, start);
        assert_eq!(fit.distance, 0.0);
        assert_eq!(fit.a_centroid, a1[0]);
        assert_eq!(fit.matched_centroid, b1[0]);
    }

    #[test]
    fn best_of_prefers_more_pairs_then_lower_distance() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let truth = matmul(&rot(2, 100.0), &rot(1, 50.0));
        let pivot = [0.5, 0.5, 0.5];
        let a = separated(&mut rng, 10, (0.0, 2.5), 1.0, &mut Vec::new());
        let b: Vec<Point> = a
            .iter()
            .map(|&p| {
                let mut q = to_target(p, &truth, 1.0, pivot);
                for c in &mut q {
                    *c += rng.gen_range(-0.04..0.04);
                }
                q
            })
            .collect();
        let g = Groups::single(10);
        let make = |rotation: Rotation, source| {
            (
                Start {
                    rotation,
                    inverted: false,
                    source,
                },
                pivot,
            )
        };
        let good = make(matmul(&rot(0, 5.0), &truth), Source::PrincipalAxes);
        let good_twin = make(good.0.rotation, Source::Identity);
        let bad = make(matmul(&rot(0, 180.0), &truth), Source::Fallback);
        let mut ws = CommonWorkspace::default();
        let run = |starts: &[(Start, Point)], ws: &mut CommonWorkspace| {
            best_of(&a, &b, &g, &g, 0.3, starts, 30, ws)
                .unwrap()
                .unwrap()
        };
        let worse = iterate(
            &a,
            &b,
            &g,
            &g,
            0.3,
            bad.0.rotation,
            false,
            pivot,
            30,
            false,
            &mut ws,
        )
        .unwrap();
        assert!(worse.pairs.len() < 10);
        for order in [[bad, good], [good, bad]] {
            let (fit, source) = run(&order, &mut ws);
            assert_eq!(fit.pairs.len(), 10);
            assert_eq!(source, Source::PrincipalAxes);
        }
        assert_eq!(run(&[good, good_twin], &mut ws).1, Source::PrincipalAxes);
        assert_eq!(run(&[good_twin, good], &mut ws).1, Source::Identity);
        assert!(best_of(&a, &b, &g, &g, 0.3, &[], 30, &mut ws)
            .unwrap()
            .is_none());
    }
}
