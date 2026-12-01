use crate::alignment::Alignment;
use crate::alignment::Permutation;
use crate::blocks::assignment;
use crate::blocks::groups::{assign_into, Groups};
use crate::blocks::kabsch::fit_centered;
use crate::{Point, Result};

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
    let s = if inverted { -1.0 } else { 1.0 };
    let Workspace {
        assignment,
        rotated,
        matched,
        perm,
        next,
    } = ws;

    rotate_into(rotated, &start, s, target);
    assign_into(reference, rotated, groups, assignment, perm)?;
    let mut iteration = 0;
    loop {
        matched.clear();
        matched.extend(perm.iter().map(|&j| target[j as usize]));
        let (rotation, distance) = fit_centered(reference, matched, inverted);
        iteration += 1;
        rotate_into(rotated, &rotation, s, target);
        assign_into(reference, rotated, groups, assignment, next)?;
        if next == perm || iteration >= max_iter {
            return Ok(Alignment::new(
                distance,
                rotation,
                [0.0; 3],
                inverted,
                Permutation(perm.clone()),
            ));
        }
        std::mem::swap(perm, next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alignment::Permutation;
    use crate::blocks::geometry::centered;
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
        assert_eq!(result.permutation, Permutation(q).inverse());
        let applied = result.apply(&target);
        let direct: f64 = applied
            .iter()
            .zip(&reference)
            .flat_map(|(a, r)| (0..3).map(move |k| (a[k] - r[k]).powi(2)))
            .sum::<f64>()
            .sqrt();
        assert!((direct - result.distance).abs() < 1e-9);
    }
}
