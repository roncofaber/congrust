use nalgebra::{Matrix3, SymmetricEigen};

use crate::alignment::Source;
use crate::blocks::refine::Start;
use crate::blocks::rotation::Rotation;
use crate::Point;

const SIGNS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
const REPEATED_EIGENVALUE_TOLERANCE: f64 = 1e-6;
const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Right-handed principal axes of a centered structure, largest variance first, and whether two eigenvalues coincide so that the axes are not unique.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Axes {
    pub axes: Rotation,
    pub repeated: bool,
}

impl Axes {
    pub fn new(centered: &[Point]) -> Axes {
        compute(centered)
    }
}

fn compute(centered: &[Point]) -> Axes {
    let mut cov = Matrix3::<f64>::zeros();
    for p in centered {
        for a in 0..3 {
            for b in 0..3 {
                cov[(a, b)] += p[a] * p[b];
            }
        }
    }
    let eig = SymmetricEigen::new(cov);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| eig.eigenvalues[j].total_cmp(&eig.eigenvalues[i]));
    let values = order.map(|i| eig.eigenvalues[i]);
    let scale = values[0].abs().max(f64::MIN_POSITIVE);
    let repeated =
        (0..2).any(|k| (values[k] - values[k + 1]).abs() <= REPEATED_EIGENVALUE_TOLERANCE * scale);
    let mut axes = [[0.0; 3]; 3];
    for (k, &i) in order.iter().enumerate() {
        for c in 0..3 {
            axes[k][c] = eig.eigenvectors[(c, i)];
        }
    }
    let a = axes;
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det < 0.0 {
        for x in &mut axes[2] {
            *x = -*x;
        }
    }
    Axes { axes, repeated }
}

fn axis_rotation(reference: &Rotation, target: &Rotation, signs: &[f64; 3]) -> Rotation {
    let mut r = [[0.0; 3]; 3];
    for k in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                r[a][b] += signs[k] * reference[k][a] * target[k][b];
            }
        }
    }
    r
}

/// The four sign-flipped axis alignments, then the identity when either structure has repeated axes; none inverted.
pub fn principal_axes(reference: &Axes, target: &Axes) -> Vec<Start> {
    let mut starts: Vec<Start> = SIGNS
        .iter()
        .map(|signs| Start {
            rotation: axis_rotation(&reference.axes, &target.axes, signs),
            inverted: false,
            source: Source::PrincipalAxes,
        })
        .collect();
    if reference.repeated || target.repeated {
        starts.push(Start {
            rotation: IDENTITY,
            inverted: false,
            source: Source::Identity,
        });
    }
    starts
}
