use crate::alignment::Permutation;
use crate::alignment::{Alignment, Source};
use crate::blocks::assignment;
use crate::blocks::groups::{assign_into, Groups};
use crate::blocks::kabsch::fit_centered;
use crate::blocks::rotation::Rotation;
use crate::{Error, Point, Result};

pub(crate) fn rotate_into(
    out: &mut Vec<Point>,
    rotation: &[[f64; 3]; 3],
    s: f64,
    points: &[Point],
) {
    out.clear();
    out.extend(points.iter().map(|p| {
        let mut v = [0.0; 3];
        for (k, o) in v.iter_mut().enumerate() {
            *o = s * (rotation[k][0] * p[0] + rotation[k][1] * p[1] + rotation[k][2] * p[2]);
        }
        v
    }));
}

#[derive(Debug, Default)]
pub struct Workspace {
    assignment: assignment::Workspace,
    rotated: Vec<Point>,
    matched: Vec<Point>,
    perm: Vec<u32>,
    next: Vec<u32>,
    best: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    pub rotation: Rotation,
    pub inverted: bool,
    pub source: Source,
}

/// Refines every start in order and keeps the lowest distance; on exact ties the earlier start wins. `translation` of the result is left at zero.
pub fn best_of_starts(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    starts: &[Start],
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<Alignment> {
    let mut best: Option<(f64, Rotation, bool, Source)> = None;
    for start in starts {
        let (rotation, distance) = iterate_core(
            reference,
            target,
            groups,
            start.rotation,
            start.inverted,
            max_iter,
            ws,
        )?;
        if best.as_ref().is_none_or(|b| distance < b.0) {
            best = Some((distance, rotation, start.inverted, start.source));
            ws.best.clear();
            ws.best.extend_from_slice(&ws.perm);
        }
    }
    let (distance, rotation, inverted, source) =
        best.ok_or_else(|| Error::InvalidParameter("at least one start is required".into()))?;
    Ok(Alignment::new(
        distance,
        rotation,
        [0.0; 3],
        inverted,
        Permutation(ws.best.clone()),
    )
    .with_source(source))
}

/// Inputs must be centred, finite, and match `groups`; `translation` of the result is left at zero.
pub fn iterate(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    start: [[f64; 3]; 3],
    inverted: bool,
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<Alignment> {
    let (rotation, distance) =
        iterate_core(reference, target, groups, start, inverted, max_iter, ws)?;
    Ok(Alignment::new(
        distance,
        rotation,
        [0.0; 3],
        inverted,
        Permutation(ws.perm.clone()),
    ))
}

const WEIGHTED_MAX_ITER: usize = 100;

/// Refits `found`, a result on the raw coordinates, under per-atom `weights` (reference order, constant within each group): the rotation is the weighted Kabsch fit about the weighted centroids and the permutation is reassigned until it repeats. Weights are constant within a group and atoms pair within groups, so the weighted target centroid does not depend on the permutation and assignment costs only scale per group. The result carries absolute transforms and weighted metrics.
pub(crate) fn refit_weighted(
    reference: &[Point],
    target: &[Point],
    weights: &[f64],
    groups: &Groups,
    found: Alignment,
) -> Result<Alignment> {
    let inverted = found.inverted;
    let s = if inverted { -1.0 } else { 1.0 };
    let mut perm = found.permutation.0.clone();
    let mass: f64 = weights.iter().sum();
    let weighted_centroid = |points: &mut dyn Iterator<Item = (f64, Point)>| -> Point {
        let mut sum = [0.0; 3];
        for (w, p) in points {
            for k in 0..3 {
                sum[k] += w * p[k];
            }
        }
        sum.map(|x| x / mass)
    };
    let centroid_r = weighted_centroid(&mut weights.iter().copied().zip(reference.iter().copied()));
    let centroid_t = weighted_centroid(
        &mut weights
            .iter()
            .copied()
            .zip(perm.iter().map(|&j| target[j as usize])),
    );
    let shift = |p: &Point, c: &Point| -> Point { std::array::from_fn(|k| p[k] - c[k]) };
    let reference_centred: Vec<Point> = reference.iter().map(|p| shift(p, &centroid_r)).collect();
    let target_centred: Vec<Point> = target.iter().map(|p| shift(p, &centroid_t)).collect();
    let roots: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
    let scaled_reference: Vec<Point> = reference_centred
        .iter()
        .zip(&roots)
        .map(|(p, &w)| p.map(|x| w * x))
        .collect();

    let mut assignment = assignment::Workspace::default();
    let mut rotated = Vec::new();
    let mut matched: Vec<Point> = Vec::with_capacity(perm.len());
    let mut next = Vec::new();
    let mut iteration = 0;
    let rotation = loop {
        matched.clear();
        matched.extend(
            perm.iter()
                .zip(&roots)
                .map(|(&j, &w)| target_centred[j as usize].map(|x| w * x)),
        );
        let (rotation, _) = fit_centered(&scaled_reference, &matched, inverted);
        iteration += 1;
        if iteration >= WEIGHTED_MAX_ITER {
            break rotation;
        }
        rotate_into(&mut rotated, &rotation, s, &target_centred);
        assign_into(
            &reference_centred,
            &rotated,
            groups,
            &mut assignment,
            &mut next,
            iteration > 1,
        )?;
        if next == perm {
            break rotation;
        }
        std::mem::swap(&mut perm, &mut next);
    };
    let turned = rotated_point(&rotation, s, centroid_t);
    let translation = std::array::from_fn(|k| centroid_r[k] - turned[k]);
    Ok(
        Alignment::new(0.0, rotation, translation, inverted, Permutation(perm))
            .with_source(found.source)
            .weighted(reference, target, weights),
    )
}

fn rotated_point(rotation: &[[f64; 3]; 3], s: f64, p: Point) -> Point {
    std::array::from_fn(|k| {
        s * (rotation[k][0] * p[0] + rotation[k][1] * p[1] + rotation[k][2] * p[2])
    })
}

/// As `iterate`, leaving the permutation in `ws.perm`.
fn iterate_core(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    start: [[f64; 3]; 3],
    inverted: bool,
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<(Rotation, f64)> {
    let s = if inverted { -1.0 } else { 1.0 };
    let Workspace {
        assignment,
        rotated,
        matched,
        perm,
        next,
        ..
    } = ws;

    rotate_into(rotated, &start, s, target);
    assign_into(reference, rotated, groups, assignment, perm, false)?;
    let mut iteration = 0;
    loop {
        matched.clear();
        matched.extend(perm.iter().map(|&j| target[j as usize]));
        let (rotation, distance) = fit_centered(reference, matched, inverted);
        iteration += 1;
        if iteration >= max_iter {
            return Ok((rotation, distance));
        }
        rotate_into(rotated, &rotation, s, target);
        assign_into(reference, rotated, groups, assignment, next, true)?;
        if next == perm {
            return Ok((rotation, distance));
        }
        std::mem::swap(perm, next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alignment::Permutation;
    use crate::blocks::geometry::centered;
    use crate::blocks::refine::{best_of_starts, Start};
    use crate::Error;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};

    #[test]
    fn converges_from_identity_to_permuted_rotated_copy() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
        let raw: Vec<Point> = (0..12)
            .map(|_| {
                [
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-1.0..1.0),
                ]
            })
            .collect();
        let (reference, _) = centered(&raw);
        let groups = Groups::new(vec![(0..6).collect(), (6..12).collect()], 12).unwrap();

        let (sin, cos) = 10f64.to_radians().sin_cos();
        let rz = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
        let mut q: Vec<u32> = (0..6).collect();
        q.shuffle(&mut rng);
        let mut second: Vec<u32> = (6..12).collect();
        second.shuffle(&mut rng);
        q.extend(second);
        let mut moved = Vec::new();
        rotate_into(&mut moved, &rz, 1.0, &reference);
        let target: Vec<Point> = q.iter().map(|&i| moved[i as usize]).collect();

        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let result = iterate(
            &reference,
            &target,
            &groups,
            identity,
            false,
            50,
            &mut Workspace::default(),
        )
        .unwrap();

        assert!(result.distance < 1e-8, "{}", result.distance);
        assert_eq!(result.permutation, Permutation(q).inverse().unwrap());
        let applied = result.apply(&target).unwrap();
        let direct: f64 = applied
            .iter()
            .zip(&reference)
            .flat_map(|(a, r)| (0..3).map(move |k| (a[k] - r[k]).powi(2)))
            .sum::<f64>()
            .sqrt();
        assert!((direct - result.distance).abs() < 1e-9);
    }

    const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn start(source: Source) -> Start {
        Start {
            rotation: IDENTITY,
            inverted: false,
            source,
        }
    }

    #[test]
    fn best_of_starts_keeps_earlier_on_ties() {
        let reference = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let groups = Groups::single(2);
        let first = start(Source::PrincipalAxes);
        let second = start(Source::GridPeak {
            rank: 3,
            refined: true,
        });
        let mut ws = Workspace::default();
        let a = best_of_starts(
            &reference,
            &reference,
            &groups,
            &[first, second],
            5,
            &mut ws,
        )
        .unwrap();
        let b = best_of_starts(
            &reference,
            &reference,
            &groups,
            &[second, first],
            5,
            &mut ws,
        )
        .unwrap();
        assert_eq!(a.source, Source::PrincipalAxes);
        assert_eq!(b.source, second.source);
    }

    #[test]
    fn best_of_starts_reports_fallback_start() {
        let pts = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let result = best_of_starts(
            &pts,
            &pts,
            &Groups::single(2),
            &[start(Source::Fallback)],
            5,
            &mut Workspace::default(),
        )
        .unwrap();
        assert_eq!(result.source, Source::Fallback);
    }

    #[test]
    fn best_of_starts_rejects_empty() {
        let pts = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let result = best_of_starts(
            &pts,
            &pts,
            &Groups::single(2),
            &[],
            5,
            &mut Workspace::default(),
        );
        assert!(matches!(result, Err(Error::InvalidParameter(_))));
    }
}
