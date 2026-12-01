use crate::blocks::rotation::Rotation;
use crate::Point;

const MIN_PRIMARY: f64 = 1e-8;
const MIN_ORTHOGONAL: f64 = 1e-6;

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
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
}
