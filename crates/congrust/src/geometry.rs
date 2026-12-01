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
