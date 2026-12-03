use crate::alignment::Source;
use crate::blocks::assignment;
use crate::blocks::geometry::centroid;
use crate::blocks::groups::{assign_rect_into, Groups};
use crate::blocks::kabsch::fit_centered;
use crate::blocks::refine::{rotate_into, Start};
use crate::blocks::rotation::Rotation;
use crate::{Error, Point, Result};

#[derive(Debug, Default)]
pub struct SubWorkspace {
    assignment: assignment::Workspace,
    rotated: Vec<Point>,
    matched: Vec<Point>,
    perm: Vec<u32>,
    next: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubFit {
    pub distance: f64,
    pub rotation: Rotation,
    pub inverted: bool,
    /// Target index for each reference atom.
    pub permutation: Vec<u32>,
    /// Centroid of the matched target atoms, the point the rotation acts about.
    pub matched_centroid: Point,
}

fn rotate_about_into(
    out: &mut Vec<Point>,
    rotation: &Rotation,
    s: f64,
    points: &[Point],
    about: &Point,
) {
    rotate_into(out, rotation, s, points);
    let shift: Point = [0, 1, 2].map(|k| {
        s * (rotation[k][0] * about[0] + rotation[k][1] * about[1] + rotation[k][2] * about[2])
    });
    for p in out.iter_mut() {
        for k in 0..3 {
            p[k] -= shift[k];
        }
    }
}

fn check_groups(
    reference: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
) -> Result<()> {
    if reference.is_empty() {
        return Err(Error::InvalidParameter("the reference is empty".into()));
    }
    if reference_groups.iter().count() > target_groups.iter().count() {
        return Err(Error::InvalidGroups(
            "the reference has more groups than the target".into(),
        ));
    }
    for (g, (r, t)) in reference_groups
        .iter()
        .zip(target_groups.iter())
        .enumerate()
    {
        if r.len() > t.len() {
            return Err(Error::InvalidGroups(format!(
                "group {g} has {} reference atoms but only {} target atoms",
                r.len(),
                t.len()
            )));
        }
    }
    Ok(())
}

/// Refines a rotation of `target` onto `reference`, matching every reference atom to a distinct target atom of its label. `reference` must be centred; `target` may be in any frame and the rotation acts about the centroid of the currently matched target atoms.
#[allow(clippy::too_many_arguments)]
pub fn iterate_sub(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    start: Rotation,
    inverted: bool,
    max_iter: usize,
    ws: &mut SubWorkspace,
) -> Result<SubFit> {
    iterate_sub_about(
        reference,
        target,
        reference_groups,
        target_groups,
        start,
        inverted,
        None,
        max_iter,
        ws,
    )
}

/// As `iterate_sub`, but the start rotation of the first assignment acts about `pivot` instead of the centroid of `target`, for starts that are defined about a known point.
#[allow(clippy::too_many_arguments)]
pub fn iterate_sub_about(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    start: Rotation,
    inverted: bool,
    pivot: Option<Point>,
    max_iter: usize,
    ws: &mut SubWorkspace,
) -> Result<SubFit> {
    check_groups(reference, reference_groups, target_groups)?;
    let s = if inverted { -1.0 } else { 1.0 };
    let SubWorkspace {
        assignment,
        rotated,
        matched,
        perm,
        next,
    } = ws;

    let mut about = pivot.unwrap_or_else(|| centroid(target));
    rotate_about_into(rotated, &start, s, target, &about);
    assign_rect_into(
        reference,
        rotated,
        reference_groups,
        target_groups,
        assignment,
        perm,
        false,
    )?;
    let mut iteration = 0;
    loop {
        matched.clear();
        matched.extend(perm.iter().map(|&j| target[j as usize]));
        about = centroid(matched);
        for p in matched.iter_mut() {
            *p = [p[0] - about[0], p[1] - about[1], p[2] - about[2]];
        }
        let (rotation, distance) = fit_centered(reference, matched, inverted);
        iteration += 1;
        let done = |perm: &[u32]| SubFit {
            distance,
            rotation,
            inverted,
            permutation: perm.to_vec(),
            matched_centroid: about,
        };
        if iteration >= max_iter {
            return Ok(done(perm));
        }
        rotate_about_into(rotated, &rotation, s, target, &about);
        assign_rect_into(
            reference,
            rotated,
            reference_groups,
            target_groups,
            assignment,
            next,
            true,
        )?;
        if next == perm {
            return Ok(done(perm));
        }
        std::mem::swap(perm, next);
    }
}

/// Refines every start in order and keeps the lowest distance; on exact ties the earlier start wins.
pub fn best_of_sub_starts(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    starts: &[Start],
    max_iter: usize,
    ws: &mut SubWorkspace,
) -> Result<(SubFit, Source)> {
    let mut best: Option<(SubFit, Source)> = None;
    for start in starts {
        let candidate = iterate_sub(
            reference,
            target,
            reference_groups,
            target_groups,
            start.rotation,
            start.inverted,
            max_iter,
            ws,
        )?;
        if best
            .as_ref()
            .is_none_or(|(b, _)| candidate.distance < b.distance)
        {
            best = Some((candidate, start.source));
        }
    }
    best.ok_or_else(|| Error::InvalidParameter("at least one start is required".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::geometry::centered;
    use crate::blocks::labels::paired;
    use crate::blocks::refine::{iterate, Workspace};
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};

    const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn matmul(a: &Rotation, b: &Rotation) -> Rotation {
        let mut c = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        c
    }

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
        let mut t = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] = a[j][i];
            }
        }
        t
    }

    fn apply(r: &Rotation, p: &Point) -> Point {
        [0, 1, 2].map(|k| r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2])
    }

    #[test]
    fn iterate_sub_recovers_planted_motif_with_missing_positions() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let labels = ["o", "o", "o", "x", "o", "o", "o", "o", "x", "o"];
        let raw: Vec<Point> = (0..10)
            .map(|_| {
                [
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                ]
            })
            .collect();
        let (reference, _) = centered(&raw);

        let planted = matmul(&rot(0, 70.0), &rot(2, 130.0));
        let shift = [1.5, -2.0, 0.7];
        let place = |p: &Point| {
            let q = apply(&planted, p);
            [q[0] + shift[0], q[1] + shift[1], q[2] + shift[2]]
        };
        let mut entries: Vec<(&str, Point, Option<usize>)> = reference
            .iter()
            .enumerate()
            .map(|(i, p)| (labels[i], place(p), Some(i)))
            .collect();
        for (label, dir) in [
            ("o", [5.0, 1.0, 0.5]),
            ("o", [-1.0, 4.5, 2.0]),
            ("x", [0.5, -1.0, 5.5]),
        ] {
            for sign in [1.0, -1.0] {
                entries.push((
                    label,
                    [
                        shift[0] + sign * dir[0],
                        shift[1] + sign * dir[1],
                        shift[2] + sign * dir[2],
                    ],
                    None,
                ));
            }
        }
        entries.shuffle(&mut rng);
        let target: Vec<Point> = entries.iter().map(|e| e.1).collect();
        let target_labels: Vec<&str> = entries.iter().map(|e| e.0).collect();
        let mut expected = vec![0u32; 10];
        for (j, e) in entries.iter().enumerate() {
            if let Some(i) = e.2 {
                expected[i] = j as u32;
            }
        }

        let (rg, tg) = paired(&labels, &target_labels).unwrap();
        let start = matmul(&rot(2, 15.0), &transpose(&planted));
        let fit = iterate_sub(
            &reference,
            &target,
            &rg,
            &tg,
            start,
            false,
            50,
            &mut SubWorkspace::default(),
        )
        .unwrap();
        assert!(fit.distance < 1e-8, "{}", fit.distance);
        assert_eq!(fit.permutation, expected);
    }

    #[test]
    fn iterate_sub_recovers_with_one_sided_extras_and_rejects_empty() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let raw: Vec<Point> = (0..8)
            .map(|_| {
                [
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-2.0..2.0),
                ]
            })
            .collect();
        let (reference, _) = centered(&raw);
        let planted = matmul(&rot(1, 50.0), &rot(2, 100.0));
        let mut target: Vec<Point> = reference.iter().map(|p| apply(&planted, p)).collect();
        target.extend([[7.0, 6.0, 5.0], [6.5, 7.5, 5.5], [7.5, 6.5, 6.5]]);
        let (rg, tg) = (Groups::single(8), Groups::single(11));
        let start = matmul(&rot(2, 10.0), &transpose(&planted));
        let fit = iterate_sub(
            &reference,
            &target,
            &rg,
            &tg,
            start,
            false,
            50,
            &mut SubWorkspace::default(),
        )
        .unwrap();
        assert!(fit.distance < 1e-8, "{}", fit.distance);
        assert_eq!(fit.permutation, (0..8).collect::<Vec<u32>>());

        let empty = iterate_sub(
            &[],
            &target,
            &Groups::single(0),
            &tg,
            IDENTITY,
            false,
            5,
            &mut SubWorkspace::default(),
        );
        assert!(matches!(empty, Err(Error::InvalidParameter(_))));
    }

    #[test]
    fn best_of_sub_starts_keeps_earlier_on_ties() {
        let reference = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let target = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 6.0, 0.0]];
        let rg = Groups::single(2);
        let tg = Groups::single(3);
        let first = Start {
            rotation: IDENTITY,
            inverted: false,
            source: Source::PrincipalAxes,
        };
        let second = Start {
            source: Source::Fallback,
            ..first
        };
        let mut ws = SubWorkspace::default();
        let a = best_of_sub_starts(&reference, &target, &rg, &tg, &[first, second], 5, &mut ws)
            .unwrap();
        let b = best_of_sub_starts(&reference, &target, &rg, &tg, &[second, first], 5, &mut ws)
            .unwrap();
        assert_eq!(a.1, Source::PrincipalAxes);
        assert_eq!(b.1, Source::Fallback);
        let empty = best_of_sub_starts(&reference, &target, &rg, &tg, &[], 5, &mut ws);
        assert!(matches!(empty, Err(Error::InvalidParameter(_))));
    }

    #[test]
    fn iterate_sub_equal_sizes_matches_iterate() {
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
        let rz = rot(2, 10.0);
        let mut order: Vec<usize> = (0..12).collect();
        order.shuffle(&mut rng);
        let (target, _) = centered(
            &order
                .iter()
                .map(|&i| apply(&rz, &reference[i]))
                .collect::<Vec<_>>(),
        );
        for inverted in [false, true] {
            let a = iterate(
                &reference,
                &target,
                &groups,
                IDENTITY,
                inverted,
                50,
                &mut Workspace::default(),
            )
            .unwrap();
            let b = iterate_sub(
                &reference,
                &target,
                &groups,
                &groups,
                IDENTITY,
                inverted,
                50,
                &mut SubWorkspace::default(),
            )
            .unwrap();
            assert!((a.distance - b.distance).abs() < 1e-12, "{inverted}");
        }
    }
}
