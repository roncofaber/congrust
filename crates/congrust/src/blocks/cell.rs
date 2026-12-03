use crate::blocks::geometry::{cross, dot, norm};
use crate::{Error, Point, Result};

const SINGULAR_TOL: f64 = 1e-9;

/// Periodic cell whose rows are the lattice vectors, so that `pos = frac @ lattice`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "[[f64; 3]; 3]", try_from = "[[f64; 3]; 3]")
)]
pub struct Cell {
    lattice: [[f64; 3]; 3],
    inverse: [[f64; 3]; 3],
    widths: [f64; 3],
}

#[cfg(feature = "serde")]
impl From<Cell> for [[f64; 3]; 3] {
    fn from(cell: Cell) -> Self {
        cell.lattice
    }
}

#[cfg(feature = "serde")]
impl TryFrom<[[f64; 3]; 3]> for Cell {
    type Error = Error;

    fn try_from(lattice: [[f64; 3]; 3]) -> Result<Self> {
        Cell::new(lattice)
    }
}

impl Cell {
    pub fn new(lattice: [[f64; 3]; 3]) -> Result<Self> {
        if lattice.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(
                "cell contains NaN or infinity".into(),
            ));
        }
        let [a, b, c] = &lattice;
        let norms = [norm(*a), norm(*b), norm(*c)];
        if norms.iter().any(|n| !n.is_finite() || *n == 0.0) {
            return Err(Error::InvalidParameter(
                "cell has a lattice vector of zero or non-finite length".into(),
            ));
        }
        let unit = |v: &Point, n: f64| [v[0] / n, v[1] / n, v[2] / n];
        let (ua, ub, uc) = (unit(a, norms[0]), unit(b, norms[1]), unit(c, norms[2]));
        let ubc = cross(ub, uc);
        let unit_det = dot(ua, ubc);
        if !unit_det.is_finite() || unit_det.abs() <= SINGULAR_TOL {
            return Err(Error::InvalidParameter(
                "cell is singular or nearly singular".into(),
            ));
        }
        let (bc, ca, ab) = (cross(*b, *c), cross(*c, *a), cross(*a, *b));
        let det = dot(*a, bc);
        // Columns of the inverse are the cross products divided by the determinant.
        let mut inverse = [[0.0; 3]; 3];
        for k in 0..3 {
            inverse[k] = [bc[k] / det, ca[k] / det, ab[k] / det];
        }
        let volume = det.abs();
        let widths = [volume / norm(bc), volume / norm(ca), volume / norm(ab)];
        if !det.is_finite()
            || widths.iter().any(|w| !w.is_finite() || *w <= 0.0)
            || inverse.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidParameter(
                "cell is too large or too small to represent".into(),
            ));
        }
        Ok(Self {
            lattice,
            inverse,
            widths,
        })
    }

    pub fn lattice(&self) -> &[[f64; 3]; 3] {
        &self.lattice
    }

    /// Perpendicular width of the cell along each lattice vector.
    pub fn widths(&self) -> [f64; 3] {
        self.widths
    }

    /// Half the shortest perpendicular width; the largest radius for which `min_image` is exact.
    pub fn max_radius(&self) -> f64 {
        0.5 * self.widths.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// The point moved by lattice vectors into the cell spanned by the lattice vectors from the origin.
    pub fn wrap(&self, p: Point) -> Point {
        let mut out = [0.0; 3];
        for a in 0..3 {
            let f =
                p[0] * self.inverse[0][a] + p[1] * self.inverse[1][a] + p[2] * self.inverse[2][a];
            let f = f - f.floor();
            let f = if f >= 1.0 { 0.0 } else { f };
            for (k, o) in out.iter_mut().enumerate() {
                *o += f * self.lattice[a][k];
            }
        }
        out
    }

    /// The translation moved by lattice vectors so that each fractional coordinate lies in [-1/2, 1/2).
    pub fn wrap_centered(&self, t: Point) -> Point {
        let mut out = [0.0; 3];
        for a in 0..3 {
            let f =
                t[0] * self.inverse[0][a] + t[1] * self.inverse[1][a] + t[2] * self.inverse[2][a];
            let f = f - (f + 0.5).floor();
            let f = if f >= 0.5 { f - 1.0 } else { f };
            for (k, o) in out.iter_mut().enumerate() {
                *o += f * self.lattice[a][k];
            }
        }
        out
    }

    /// Minimum-image displacement and the integer image `n` with `result = d + n @ lattice`.
    pub fn min_image(&self, d: Point) -> (Point, [i32; 3]) {
        let mut image = [0i32; 3];
        let mut out = d;
        for (a, im) in image.iter_mut().enumerate() {
            let f =
                d[0] * self.inverse[0][a] + d[1] * self.inverse[1][a] + d[2] * self.inverse[2][a];
            let shift = f.round().clamp(-f64::from(i32::MAX), f64::from(i32::MAX));
            *im = -(shift as i32);
            for (k, o) in out.iter_mut().enumerate() {
                *o += f64::from(*im) * self.lattice[a][k];
            }
        }
        (out, image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn min_image_saturates_instead_of_overflowing() {
        let cell = Cell::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
        for sign in [-1.0, 1.0] {
            let (out, image) = cell.min_image([sign * 3e10, 0.0, 0.0]);
            assert_eq!(image[0], -(sign as i32) * i32::MAX);
            assert!(out[0].is_finite() && out[0].abs() > 1e9);
        }
    }

    fn brute(cell: &Cell, d: Point) -> f64 {
        let l = cell.lattice();
        let mut best = f64::INFINITY;
        let mut base = [0i32; 3];
        for i in -3..=3 {
            for j in -3..=3 {
                for k in -3..=3 {
                    base = [i, j, k];
                    let mut v = d;
                    for (a, &n) in base.iter().enumerate() {
                        for (c, vc) in v.iter_mut().enumerate() {
                            *vc += f64::from(n) * l[a][c];
                        }
                    }
                    best = best.min(norm(v));
                }
            }
        }
        let _ = base;
        best
    }

    #[test]
    fn min_image_orthorhombic_and_triclinic() {
        let cells = [
            [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
            [[5.0, 0.0, 0.0], [1.5, 4.5, 0.0], [-1.0, 2.0, 5.5]],
        ];
        for lattice in cells {
            let cell = Cell::new(lattice).unwrap();
            let r = cell.max_radius();
            let mut state = 12345u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            for _ in 0..500 {
                let d = [next() * 15.0, next() * 15.0, next() * 15.0];
                let (m, image) = cell.min_image(d);
                let mut back = d;
                for (a, &n) in image.iter().enumerate() {
                    for (c, bc) in back.iter_mut().enumerate() {
                        *bc += f64::from(n) * lattice[a][c];
                    }
                }
                for c in 0..3 {
                    assert_abs_diff_eq!(m[c], back[c], epsilon = 1e-12);
                }
                let b = brute(&cell, d);
                if b <= r {
                    assert_abs_diff_eq!(norm(m), b, epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn cell_rejects_singular() {
        let flat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        assert!(matches!(Cell::new(flat), Err(Error::InvalidParameter(_))));
        let nan = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(Cell::new(nan), Err(Error::InvalidParameter(_))));
        let zero = [[0.0; 3]; 3];
        assert!(matches!(Cell::new(zero), Err(Error::InvalidParameter(_))));
        let flat_huge = [[1e200, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        assert!(matches!(
            Cell::new(flat_huge),
            Err(Error::InvalidParameter(_))
        ));
        let tiny = [[1e-100, 0.0, 0.0], [0.0, 1e-100, 0.0], [0.0, 0.0, 1e-100]];
        assert!(matches!(Cell::new(tiny), Err(Error::InvalidParameter(_))));
    }

    #[test]
    fn max_radius_triclinic_is_half_shortest_width() {
        let cell = Cell::new([[4.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
        assert_abs_diff_eq!(cell.max_radius(), 1.5, epsilon = 1e-12);
    }
}
