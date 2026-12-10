use crate::blocks::geometry::{cross, dot, norm};
use crate::blocks::rotation::Rotation;
use crate::Point;

const MIN_PRIMARY: f64 = 1e-8;
const MIN_ORTHOGONAL: f64 = 1e-6;
/// Least sine of the angle at the centre between two basis atoms for the pair to count as conditioned (an angle of 30 to 150 degrees).
const MIN_SIN: f64 = 0.5;
/// Conditioned pairs a frame basis must hold, capped at the pairs `k_ref` atoms can form.
const MIN_CONDITIONED_PAIRS: usize = 3;
/// Relative margin by which a result of the extended basis must beat that of the `k_ref` basis, so that equal fits keep the `k_ref` result.
const EXTENDED_MARGIN: f64 = 1e-9;

/// Whether the angle between `u` and `v` has a sine of at least `MIN_SIN`.
fn conditioned(u: Point, v: Point) -> bool {
    norm(cross(u, v)) >= MIN_SIN * norm(u) * norm(v)
}

/// The length of the extended frame basis taken from `order` (no longer than `k_ref` when there is none), atom indices sorted by distance to the centre with `relative` their positions from it: the shortest prefix at least `k_ref` long holding `min(MIN_CONDITIONED_PAIRS, k_ref (k_ref - 1) / 2)` conditioned unordered pairs, or `k_ref` (at most `order.len()`) when no prefix holds them.
pub fn basis_len(order: &[u32], relative: &[Point], k_ref: usize) -> usize {
    let base = k_ref.min(order.len());
    let needed = MIN_CONDITIONED_PAIRS.min(k_ref * k_ref.saturating_sub(1) / 2);
    let mut count = 0;
    for (m, &j) in order.iter().enumerate() {
        let v = relative[j as usize];
        count += order[..m]
            .iter()
            .filter(|&&i| conditioned(relative[i as usize], v))
            .count();
        if m + 1 >= base && count >= needed {
            return m + 1;
        }
    }
    base
}

/// Whether a distance found from the extended basis replaces `plain`, the one from the `k_ref` basis.
pub fn improves(extended: f64, plain: f64) -> bool {
    extended < plain - EXTENDED_MARGIN * plain.max(1.0)
}

pub fn frame(u: Point, v: Point) -> Option<Rotation> {
    let nu = norm(u);
    if nu.is_nan() || nu < MIN_PRIMARY {
        return None;
    }
    let e1 = u.map(|x| x / nu);
    let along = dot(v, e1);
    let w = [
        v[0] - along * e1[0],
        v[1] - along * e1[1],
        v[2] - along * e1[2],
    ];
    let nw = norm(w);
    if nw.is_nan() || nw == 0.0 || nw < MIN_ORTHOGONAL * norm(v) {
        return None;
    }
    let e2 = w.map(|x| x / nw);
    Some([e1, e2, cross(e1, e2)])
}

pub fn mirrored(f: &Rotation) -> Rotation {
    [f[0], f[1], f[2].map(|x| -x)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(m: &Rotation) -> f64 {
        dot(m[0], cross(m[1], m[2]))
    }

    #[test]
    fn frame_is_orthonormal_and_right_handed() {
        let f = frame([1.0, 2.0, -0.5], [0.3, -1.0, 2.0]).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                let expect = if a == b { 1.0 } else { 0.0 };
                assert!((dot(f[a], f[b]) - expect).abs() < 1e-14);
            }
        }
        assert!((det(&f) - 1.0).abs() < 1e-14);
        assert!((det(&mirrored(&f)) + 1.0).abs() < 1e-14);
    }

    #[test]
    fn frame_rejects_collinear_and_zero() {
        assert!(frame([0.0; 3], [1.0, 0.0, 0.0]).is_none());
        assert!(frame([1.0, 0.0, 0.0], [0.0; 3]).is_none());
        assert!(frame([1.0, 1.0, 0.0], [-2.0, -2.0, 0.0]).is_none());
        assert!(frame([1.0, 1.0, 0.0], [2.0, 2.0 + 1e-8, 0.0]).is_none());
        assert!(frame([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).is_some());
    }

    #[test]
    fn basis_widens_only_for_ill_conditioned_nearest_atoms() {
        let all: Vec<u32> = (0..7).collect();
        let generic = [
            [1.0, 0.0, 0.0],
            [0.0, 1.1, 0.0],
            [0.0, 0.0, 1.2],
            [1.0, 1.0, 1.5],
            [-2.0, 1.0, 0.5],
            [0.5, -2.2, 0.3],
            [0.2, 0.4, -2.5],
        ];
        for k_ref in 2..=4 {
            assert_eq!(basis_len(&all, &generic, k_ref), k_ref);
        }
        let axis = [
            [0.0, 0.0, 0.4],
            [0.0, 0.0, -0.4],
            [0.0, 0.0, 0.9],
            [0.0, 0.0, -0.9],
            [2.5, 0.3, 0.1],
            [-0.7, 2.4, 0.5],
            [0.5, -0.6, 2.6],
        ];
        assert_eq!(basis_len(&all, &axis, 4), 5);
        let line: Vec<Point> = (1..8).map(|i| [0.0, 0.0, i as f64]).collect();
        assert_eq!(basis_len(&all, &line, 4), 4);
        assert_eq!(basis_len(&all[..2], &axis, 4), 2);
        assert_eq!(basis_len(&[], &axis, 4), 0);
    }
}
