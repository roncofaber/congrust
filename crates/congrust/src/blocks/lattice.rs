use crate::blocks::cell::Cell;
use crate::blocks::geometry::{cross, dot};
use crate::blocks::rotation::Rotation;

pub(crate) type IntMatrix = [[i32; 3]; 3];

const METRIC_TOL: f64 = 1e-8;
pub(crate) const IDENTITY: IntMatrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// A lattice point-group operation. In fractional row vectors `f' = f M`; on Cartesian column
/// vectors it acts as `s * rotation`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LatticeOp {
    pub m: IntMatrix,
    pub rotation: Rotation,
    pub s: f64,
}

pub(crate) fn inverse(lattice: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [a, b, c] = *lattice;
    let (bc, ca, ab) = (cross(b, c), cross(c, a), cross(a, b));
    let det = dot(a, bc);
    let mut inv = [[0.0; 3]; 3];
    for k in 0..3 {
        inv[k] = [bc[k] / det, ca[k] / det, ab[k] / det];
    }
    inv
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn determinant(m: &IntMatrix) -> i32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Integer matrices with entries in {-1, 0, 1} (a skewed non-reduced basis of a high-symmetry lattice silently gets a subset) that preserve the row metric, identity first,
/// then in increasing base-3 code of the entries (digits 0, 1, -1; the first entry varies fastest). Inversions (s = -1) only if `invert`.
pub(crate) fn lattice_ops(cell: &Cell, invert: bool) -> Vec<LatticeOp> {
    let l = *cell.lattice();
    let linv = inverse(&l);
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] = dot(l[i], l[j]);
        }
    }
    // Relative to the two axes compared, so that a long axis does not loosen the test of the short ones.
    let tol: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| METRIC_TOL * (g[i][i] * g[j][j]).sqrt()));
    const DIGITS: [i32; 3] = [0, 1, -1];
    let mut ops = Vec::new();
    for code in 0..3usize.pow(9) {
        let mut m = [[0i32; 3]; 3];
        let mut c = code;
        for row in m.iter_mut() {
            for e in row.iter_mut() {
                *e = DIGITS[c % 3];
                c /= 3;
            }
        }
        let det = determinant(&m);
        if det.abs() != 1 || (!invert && det < 0) {
            continue;
        }
        let mf = m.map(|r| r.map(f64::from));
        let mt = [
            [mf[0][0], mf[1][0], mf[2][0]],
            [mf[0][1], mf[1][1], mf[2][1]],
            [mf[0][2], mf[1][2], mf[2][2]],
        ];
        let p = mat_mul(&mat_mul(&mf, &g), &mt);
        let preserved = (0..3).all(|i| (0..3).all(|j| (p[i][j] - g[i][j]).abs() <= tol[i][j]));
        if !preserved {
            continue;
        }
        // M L = L Q with Q orthogonal; positions transform as x' = Q^T x.
        let q = mat_mul(&mat_mul(&linv, &mf), &l);
        let s = f64::from(det);
        let mut rotation = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rotation[i][j] = s * q[j][i];
            }
        }
        ops.push(LatticeOp { m, rotation, s });
    }
    ops.sort_by_key(|op| op.m != IDENTITY);
    ops
}

/// Lattice symmetry operations as a proper rotation `R` and a sign `s`; the operation maps
/// `x` to `s R x`. The identity comes first. Only matrix entries in {-1, 0, 1} are tried, so a skewed non-reduced basis of a high-symmetry lattice silently yields a subset of its operations.
#[cfg(test)]
pub(crate) fn symmetry_ops(cell: &Cell, invert: bool) -> Vec<(Rotation, f64)> {
    lattice_ops(cell, invert)
        .into_iter()
        .map(|op| (op.rotation, op.s))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(l: [f64; 3]) -> Cell {
        Cell::new([[l[0], 0.0, 0.0], [0.0, l[1], 0.0], [0.0, 0.0, l[2]]]).unwrap()
    }

    #[test]
    fn cubic_cell_has_48_ops() {
        let c = cell([4.0; 3]);
        assert_eq!(symmetry_ops(&c, true).len(), 48);
        assert_eq!(symmetry_ops(&c, false).len(), 24);
        let ops = symmetry_ops(&c, true);
        assert_eq!(ops[0].1, 1.0);
        assert_eq!(
            ops[0].0,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
        let signs: f64 = ops.iter().map(|o| o.1).sum();
        assert_eq!(signs, 0.0);
        for (r, s) in &ops {
            let rrt = mat_mul(
                r,
                &[
                    [r[0][0], r[1][0], r[2][0]],
                    [r[0][1], r[1][1], r[2][1]],
                    [r[0][2], r[1][2], r[2][2]],
                ],
            );
            for (i, row) in rrt.iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    assert!((x - f64::from(i == j)).abs() < 1e-12);
                }
            }
            assert!(s.abs() == 1.0);
        }
    }

    #[test]
    fn hexagonal_has_24_ops() {
        let h = 3f64.sqrt() / 2.0;
        let c = Cell::new([[4.0, 0.0, 0.0], [-2.0, 4.0 * h, 0.0], [0.0, 0.0, 6.0]]).unwrap();
        assert_eq!(symmetry_ops(&c, true).len(), 24);
        assert_eq!(symmetry_ops(&c, false).len(), 12);
    }

    #[test]
    fn long_axis_does_not_equate_unequal_short_axes() {
        assert_eq!(symmetry_ops(&cell([5.0, 5.0001, 500.0]), true).len(), 8);
        assert_eq!(symmetry_ops(&cell([5.0, 5.0, 500.0]), true).len(), 16);
    }

    #[test]
    fn orthorhombic_has_8() {
        let c = cell([4.0, 5.0, 6.0]);
        assert_eq!(symmetry_ops(&c, true).len(), 8);
        assert_eq!(symmetry_ops(&c, false).len(), 4);
    }
}
