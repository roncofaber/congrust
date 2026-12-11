use crate::{Error, Point, Result};

pub fn centroid(points: &[Point]) -> Point {
    let n = points.len() as f64;
    let mut sum = [0.0; 3];
    for p in points {
        for k in 0..3 {
            sum[k] += p[k];
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

pub fn centered(points: &[Point]) -> (Vec<Point>, Point) {
    let c = centroid(points);
    let shifted = points
        .iter()
        .map(|p| [p[0] - c[0], p[1] - c[1], p[2] - c[2]])
        .collect();
    (shifted, c)
}

/// `s * R p`, the rotation (and optional mirror) applied to one point.
pub(crate) fn rotate_point(rotation: &[[f64; 3]; 3], s: f64, p: Point) -> Point {
    std::array::from_fn(|k| {
        s * (rotation[k][0] * p[0] + rotation[k][1] * p[1] + rotation[k][2] * p[2])
    })
}

/// `s * R p + t`, the full rigid transform of one point.
pub(crate) fn transform_point(
    rotation: &[[f64; 3]; 3],
    s: f64,
    p: Point,
    translation: &Point,
) -> Point {
    let r = rotate_point(rotation, s, p);
    std::array::from_fn(|k| r[k] + translation[k])
}

pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn norm(a: Point) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

pub(crate) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

const ROTATION_TOLERANCE: f64 = 1e-6;

/// Fails unless `r` is finite, orthogonal within 1e-6 and has a positive determinant.
pub(crate) fn check_proper_rotation(r: &crate::blocks::rotation::Rotation) -> Result<()> {
    let mut deviation = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
            deviation = deviation.max((dot - f64::from(u8::from(i == j))).abs());
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if deviation <= ROTATION_TOLERANCE && det > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(
            "rotation must be a proper rotation matrix (orthogonal, determinant 1)".into(),
        ))
    }
}

pub(crate) const MAX_SQUARED_NORM: f64 = 1e300;

pub(crate) fn check_magnitude(centered: &[Point], centroid: &Point) -> Result<()> {
    let squared_norm: f64 = centered.iter().flatten().map(|x| x * x).sum();
    if !squared_norm.is_finite()
        || squared_norm >= MAX_SQUARED_NORM
        || !centroid.iter().all(|x| x.is_finite())
    {
        return Err(Error::OutOfRange);
    }
    Ok(())
}

pub(crate) fn check_labeled(points: &[Point], n_labels: usize) -> Result<()> {
    if points.len() != n_labels {
        return Err(Error::ShapeMismatch {
            expected: points.len(),
            found: n_labels,
        });
    }
    if points.is_empty() {
        return Err(Error::Empty);
    }
    check_finite(points)?;
    let (centered, centroid) = centered(points);
    check_magnitude(&centered, &centroid)
}

pub fn check_finite(points: &[Point]) -> Result<()> {
    if points.iter().all(|p| p.iter().all(|x| x.is_finite())) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_finite_rejects_nan_and_inf() {
        assert_eq!(check_finite(&[[0.0, f64::NAN, 0.0]]), Err(Error::NonFinite));
        assert_eq!(
            check_finite(&[[0.0, 0.0, 0.0], [f64::INFINITY, 0.0, 0.0]]),
            Err(Error::NonFinite)
        );
        assert_eq!(check_finite(&[[1.0, 2.0, 3.0]]), Ok(()));
    }

    #[test]
    fn centroid_of_single_point_is_the_point() {
        assert_eq!(centroid(&[[1.5, -2.0, 3.25]]), [1.5, -2.0, 3.25]);
    }
}
