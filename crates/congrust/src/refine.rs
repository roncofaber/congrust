use crate::alignment::Alignment;
use crate::assignment::Workspace;
use crate::groups::{assign, Groups};
use crate::kabsch::fit_centered;
use crate::Point;

fn rotate_into(out: &mut Vec<Point>, rotation: &[[f64; 3]; 3], s: f64, points: &[Point]) {
    out.clear();
    out.extend(points.iter().map(|p| {
        let mut v = [0.0; 3];
        for (k, o) in v.iter_mut().enumerate() {
            *o = s * (rotation[k][0] * p[0] + rotation[k][1] * p[1] + rotation[k][2] * p[2]);
        }
        v
    }));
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
) -> Alignment {
    let s = if inverted { -1.0 } else { 1.0 };
    let mut rotated = Vec::with_capacity(target.len());
    let mut matched = Vec::with_capacity(target.len());

    rotate_into(&mut rotated, &start, s, target);
    let (mut perm, _) = assign(reference, &rotated, groups, ws).expect("inputs are finite");
    let mut iteration = 0;
    loop {
        matched.clear();
        matched.extend(perm.0.iter().map(|&j| target[j as usize]));
        let (rotation, distance) = fit_centered(reference, &matched, inverted);
        iteration += 1;
        rotate_into(&mut rotated, &rotation, s, target);
        let (next, _) = assign(reference, &rotated, groups, ws).expect("inputs are finite");
        if next == perm || iteration >= max_iter {
            return Alignment {
                distance,
                rotation,
                translation: [0.0; 3],
                inverted,
                permutation: perm,
            };
        }
        perm = next;
    }
}
