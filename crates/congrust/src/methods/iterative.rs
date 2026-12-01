use nalgebra::{Matrix3, SymmetricEigen};

use crate::aligner::Aligner;
use crate::assignment::Workspace;
use crate::geometry::{centered, check_finite};
use crate::groups::Groups;
use crate::refine::iterate;
use crate::{Alignment, Error, Point, Result};

const SIGNS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
const REPEATED_EIGENVALUE_TOLERANCE: f64 = 1e-6;
const MAX_SQUARED_NORM: f64 = 1e300;

#[derive(Debug, Clone)]
pub struct IterativeAlign {
    pub groups: Groups,
    pub invert: bool,
    pub max_iter: usize,
}

impl IterativeAlign {
    pub fn new(groups: Groups) -> Self {
        IterativeAlign {
            groups,
            invert: true,
            max_iter: 50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Prepared {
    centred: Vec<Point>,
    centroid: Point,
    axes: [[f64; 3]; 3],
    repeated_axes: bool,
}

fn principal_axes(centred: &[Point]) -> ([[f64; 3]; 3], bool) {
    let mut cov = Matrix3::<f64>::zeros();
    for p in centred {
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
    (axes, repeated)
}

fn axis_rotation(
    reference: &[[f64; 3]; 3],
    target: &[[f64; 3]; 3],
    signs: &[f64; 3],
) -> [[f64; 3]; 3] {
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

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Aligner for IterativeAlign {
    type Prepared = Prepared;
    type Workspace = Workspace;

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<Prepared> {
        if structure.len() != self.groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: self.groups.n_atoms(),
                found: structure.len(),
            });
        }
        if structure.is_empty() {
            return Err(Error::Empty);
        }
        check_finite(structure)?;
        let (centred, centroid) = centered(structure);
        let squared_norm: f64 = centred.iter().flatten().map(|x| x * x).sum();
        if !squared_norm.is_finite()
            || squared_norm >= MAX_SQUARED_NORM
            || !centroid.iter().all(|x| x.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let (axes, repeated_axes) = principal_axes(&centred);
        Ok(Prepared {
            centred,
            centroid,
            axes,
            repeated_axes,
        })
    }

    fn workspace(&self) -> Workspace {
        Workspace::default()
    }

    fn align_prepared(
        &self,
        reference: &Prepared,
        target: &Prepared,
        ws: &mut Workspace,
    ) -> Alignment {
        let mut starts: Vec<[[f64; 3]; 3]> = SIGNS
            .iter()
            .map(|signs| axis_rotation(&reference.axes, &target.axes, signs))
            .collect();
        if reference.repeated_axes || target.repeated_axes {
            starts.push(IDENTITY);
        }
        let orientations: &[bool] = if self.invert {
            &[false, true]
        } else {
            &[false]
        };

        let mut best: Option<Alignment> = None;
        for &inverted in orientations {
            for &start in &starts {
                let candidate = iterate(
                    &reference.centred,
                    &target.centred,
                    &self.groups,
                    start,
                    inverted,
                    self.max_iter,
                    ws,
                );
                if best
                    .as_ref()
                    .is_none_or(|b| candidate.distance < b.distance)
                {
                    best = Some(candidate);
                }
            }
        }
        let mut best = best.expect("at least one start orientation");
        best.translation = reference.centroid;
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::centroid;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_cluster(rng: &mut ChaCha8Rng, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| {
                [
                    rng.gen_range(-3.0..3.0),
                    rng.gen_range(-2.0..2.0),
                    rng.gen_range(-1.0..1.0),
                ]
            })
            .collect()
    }

    fn random_rotation(rng: &mut ChaCha8Rng) -> [[f64; 3]; 3] {
        let q = loop {
            let q: [f64; 4] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
            let n2: f64 = q.iter().map(|x| x * x).sum();
            if n2 > 0.01 && n2 <= 1.0 {
                let n = n2.sqrt();
                break q.map(|x| x / n);
            }
        };
        let [w, x, y, z] = q;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    fn transform(points: &[Point], r: &[[f64; 3]; 3], s: f64, shift: Point) -> Vec<Point> {
        points
            .iter()
            .map(|p| {
                std::array::from_fn(|k| {
                    s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]) + shift[k]
                })
            })
            .collect()
    }

    fn two_groups(n: usize) -> Groups {
        let half = (n / 2) as u32;
        Groups::new(vec![(0..half).collect(), (half..n as u32).collect()], n).unwrap()
    }

    fn scrambled_copy(rng: &mut ChaCha8Rng, reference: &[Point], s: f64) -> (Vec<Point>, Vec<u32>) {
        let n = reference.len();
        let half = n / 2;
        let mut q: Vec<u32> = (0..half as u32).collect();
        q.shuffle(rng);
        let mut second: Vec<u32> = (half as u32..n as u32).collect();
        second.shuffle(rng);
        q.extend(second);
        let moved = transform(reference, &random_rotation(rng), s, [4.0, -2.0, 7.0]);
        let target = q.iter().map(|&i| moved[i as usize]).collect();
        (target, q)
    }

    #[test]
    fn recovers_rotated_permuted_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let reference = random_cluster(&mut rng, 30);
        let (target, q) = scrambled_copy(&mut rng, &reference, 1.0);
        let aligner = IterativeAlign::new(two_groups(30));
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(!result.inverted);
        assert_eq!(result.permutation, crate::Permutation(q).inverse());
    }

    #[test]
    fn recovers_inverted_copy_only_when_allowed() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let reference = random_cluster(&mut rng, 30);
        let (target, _) = scrambled_copy(&mut rng, &reference, -1.0);
        let mut aligner = IterativeAlign::new(two_groups(30));
        let allowed = aligner.align(&reference, &target).unwrap();
        assert!(allowed.distance < 1e-8, "{}", allowed.distance);
        assert!(allowed.inverted);
        aligner.invert = false;
        let forbidden = aligner.align(&reference, &target).unwrap();
        assert!(!forbidden.inverted);
    }

    #[test]
    fn reported_distance_matches_applied_transform() {
        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let aligner = IterativeAlign::new(two_groups(20));
        for _ in 0..50 {
            let reference = random_cluster(&mut rng, 20);
            let target = random_cluster(&mut rng, 20);
            let result = aligner.align(&reference, &target).unwrap();
            let applied = result.apply(&target);
            let direct: f64 = applied
                .iter()
                .zip(&reference)
                .flat_map(|(a, r)| (0..3).map(move |k| (a[k] - r[k]).powi(2)))
                .sum::<f64>()
                .sqrt();
            assert!(
                (direct - result.distance).abs() < 1e-9,
                "{direct} vs {}",
                result.distance
            );
        }
    }

    #[test]
    fn symmetric_structure_is_deterministic() {
        let mut rng = ChaCha8Rng::seed_from_u64(14);
        let reference: Vec<Point> = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let target = transform(&reference, &random_rotation(&mut rng), 1.0, [1.0, 2.0, 3.0]);
        let aligner = IterativeAlign::new(Groups::single(6));
        let first = aligner.align(&reference, &target).unwrap();
        assert!(first.distance < 1e-8, "{}", first.distance);
        for _ in 0..20 {
            assert_eq!(aligner.align(&reference, &target).unwrap(), first);
        }
    }

    #[test]
    fn degenerate_structures_do_not_produce_nan() {
        let single = vec![[1.0, 2.0, 3.0]];
        let line: Vec<Point> = (0..5).map(|i| [i as f64, 0.0, 0.0]).collect();
        let plane: Vec<Point> = (0..6)
            .map(|i| [(i as f64).cos(), (i as f64).sin() * 2.0, 0.0])
            .collect();
        for shape in [single, line, plane] {
            let aligner = IterativeAlign::new(Groups::single(shape.len()));
            let other = transform(
                &shape,
                &[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                1.0,
                [1.0, 0.0, 0.0],
            );
            let result = aligner.align(&shape, &other).unwrap();
            assert!(result.distance.is_finite());
            assert!(result.rotation.iter().flatten().all(|x| x.is_finite()));
            assert!(result.translation.iter().all(|x| x.is_finite()));
            let r = result.rotation;
            let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
            assert!((det - 1.0).abs() < 1e-9, "{det}");
            assert_eq!(result.translation, centroid(&shape));
        }
    }

    #[test]
    fn prepare_rejects_wrong_atom_count_and_nan() {
        let aligner = IterativeAlign::new(Groups::single(3));
        assert!(matches!(
            aligner.prepare(&[[0.0; 3]; 2]),
            Err(Error::ShapeMismatch {
                expected: 3,
                found: 2
            })
        ));
        assert!(matches!(
            aligner.prepare(&[[0.0; 3], [f64::NAN, 0.0, 0.0], [1.0; 3]]),
            Err(Error::NonFinite)
        ));
    }
}
