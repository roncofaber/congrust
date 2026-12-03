use crate::aligner::{public_aligner, GroupAligner, Labelled, Recompose};
use crate::alignment::Method;
use crate::blocks::cell::Cell;
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::blocks::groups::Groups;
use crate::blocks::refine::{best_of_starts, Start, Workspace};
use crate::blocks::starts::{principal_axes, Axes};
use crate::{Alignment, Error, Point, Result};

#[derive(Debug, Clone)]
pub(crate) struct IterativeKernel {
    pub groups: Groups,
    pub invert: bool,
    pub max_iter: usize,
}

impl IterativeKernel {
    pub fn new(groups: Groups) -> Self {
        IterativeKernel {
            groups,
            invert: false,
            max_iter: 50,
        }
    }
}

public_aligner! {
    /// Alternating assignment and Kabsch fits from the principal-axes starts.
    IterativeAlign(IterativeKernel)
}

impl IterativeAlign {
    pub fn new() -> Self {
        Self(Labelled::from_kernel(IterativeKernel::new(Groups::single(
            0,
        ))))
    }

    pub fn with_invert(self, invert: bool) -> Self {
        Self(self.0.map(|mut kernel| {
            kernel.invert = invert;
            kernel
        }))
    }

    pub fn with_max_iter(self, max_iter: usize) -> Self {
        Self(self.0.map(|mut kernel| {
            kernel.max_iter = max_iter;
            kernel
        }))
    }
}

impl Default for IterativeAlign {
    fn default() -> Self {
        Self::new()
    }
}

impl Recompose for IterativeKernel {
    fn recompose(&self, groups: Groups, _cell: Option<&Cell>) -> Result<Self> {
        Ok(IterativeKernel {
            groups,
            ..self.clone()
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct IterativePrepared {
    centred: Vec<Point>,
    centroid: Point,
    axes: Axes,
}

impl GroupAligner for IterativeKernel {
    type Prepared = IterativePrepared;
    type Workspace = Workspace;

    fn producer(&self) -> Method {
        Method::IterativeAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<IterativePrepared> {
        if self.max_iter == 0 {
            return Err(Error::InvalidParameter(
                "max_iter must be at least 1".into(),
            ));
        }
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
        check_magnitude(&centred, &centroid)?;
        let axes = Axes::new(&centred);
        Ok(IterativePrepared {
            centred,
            centroid,
            axes,
        })
    }

    fn workspace(&self) -> Workspace {
        Workspace::default()
    }

    fn align_prepared(
        &self,
        reference: &IterativePrepared,
        target: &IterativePrepared,
        ws: &mut Workspace,
    ) -> Result<Alignment> {
        let base = principal_axes(&reference.axes, &target.axes);
        let mut starts = base.clone();
        if self.invert {
            starts.extend(base.into_iter().map(|s| Start {
                inverted: true,
                ..s
            }));
        }
        let best = best_of_starts(
            &reference.centred,
            &target.centred,
            &self.groups,
            &starts,
            self.max_iter,
            ws,
        )?;
        Ok(best.finish_centred(
            &reference.centred,
            &target.centred,
            reference.centroid,
            target.centroid,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let aligner = IterativeKernel::new(two_groups(30));
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(!result.inverted);
        assert_eq!(result.permutation, crate::Permutation(q).inverse().unwrap());
    }

    #[test]
    fn recovers_inverted_copy_only_when_allowed() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let reference = random_cluster(&mut rng, 30);
        let (target, _) = scrambled_copy(&mut rng, &reference, -1.0);
        let mut aligner = IterativeKernel::new(two_groups(30));
        aligner.invert = true;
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
        let aligner = IterativeKernel::new(two_groups(20));
        for _ in 0..50 {
            let reference = random_cluster(&mut rng, 20);
            let target = random_cluster(&mut rng, 20);
            let result = aligner.align(&reference, &target).unwrap();
            let applied = result.apply(&target).unwrap();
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
        let aligner = IterativeKernel::new(Groups::single(6));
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
            let aligner = IterativeKernel::new(Groups::single(shape.len()));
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
            let moved = result.apply(&other).unwrap();
            let residual = moved
                .iter()
                .zip(&shape)
                .map(|(m, s)| (0..3).map(|k| (m[k] - s[k]).powi(2)).sum::<f64>())
                .sum::<f64>()
                .sqrt();
            assert!((residual - result.distance).abs() < 1e-9, "{residual}");
        }
    }

    #[test]
    fn prepare_rejects_wrong_atom_count_and_nan() {
        let aligner = IterativeKernel::new(Groups::single(3));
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

    #[test]
    fn max_iter_zero_is_rejected() {
        let mut aligner = IterativeKernel::new(Groups::single(3));
        aligner.max_iter = 0;
        assert!(matches!(
            aligner.prepare(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn source_reports_principal_axes() {
        let mut rng = ChaCha8Rng::seed_from_u64(15);
        let reference = random_cluster(&mut rng, 30);
        let (target, _) = scrambled_copy(&mut rng, &reference, 1.0);
        let result = IterativeKernel::new(two_groups(30))
            .align(&reference, &target)
            .unwrap();
        assert_eq!(result.source, crate::Source::PrincipalAxes);
    }
}
