use crate::aligner::Aligner;
use crate::alignment::Source;
use crate::blocks::cshda;
use crate::blocks::frames::{frame, mirrored};
use crate::blocks::geometry::{centered, check_finite, check_magnitude};
use crate::blocks::groups::Groups;
use crate::blocks::refine::{self, best_of_starts, rotate_into, Start};
use crate::blocks::rotation::{matmul, Rotation};
use crate::blocks::starts::{principal_axes, Axes};
use crate::{Alignment, Error, Point, Result};

const MIN_RADIUS: f64 = 1e-8;

/// Alignment from local atomic frames: frames built from pairs of atoms near the centroid of the reference are matched to frames of same-group atom pairs in the target, each candidate rotation is scored by the Hausdorff distance of the group-wise greedy assignment, and the best `n_frames` are refined by alternating assignment and Kabsch fits.
#[derive(Debug, Clone)]
pub struct FrameAlign {
    groups: Groups,
    labels: Vec<u32>,
    k_ref: usize,
    cutoff_factor: f64,
    n_frames: usize,
    invert: bool,
    max_iter: usize,
    strict: bool,
}

impl FrameAlign {
    pub fn new(groups: Groups) -> FrameAlign {
        let mut labels = vec![0u32; groups.n_atoms()];
        for (g, members) in groups.iter().enumerate() {
            for &i in members {
                labels[i as usize] = g as u32;
            }
        }
        FrameAlign {
            groups,
            labels,
            k_ref: 4,
            cutoff_factor: 1.2,
            n_frames: 8,
            invert: true,
            max_iter: 50,
            strict: false,
        }
    }

    /// Number of reference atoms nearest the centroid whose ordered pairs define reference frames.
    pub fn with_k_ref(mut self, k_ref: usize) -> Result<Self> {
        if k_ref < 2 {
            return Err(Error::InvalidParameter(format!(
                "k_ref must be at least 2, got {k_ref}"
            )));
        }
        self.k_ref = k_ref;
        Ok(self)
    }

    /// Target atoms farther than `cutoff_factor` times the largest reference basis radius from the centroid are not used for frames.
    pub fn with_cutoff_factor(mut self, cutoff_factor: f64) -> Result<Self> {
        if !(cutoff_factor.is_finite() && cutoff_factor >= 1.0) {
            return Err(Error::InvalidParameter(format!(
                "cutoff_factor must be finite and at least 1, got {cutoff_factor}"
            )));
        }
        self.cutoff_factor = cutoff_factor;
        Ok(self)
    }

    pub fn with_n_frames(mut self, n_frames: usize) -> Result<Self> {
        if n_frames == 0 {
            return Err(Error::InvalidParameter(
                "n_frames must be at least 1".into(),
            ));
        }
        self.n_frames = n_frames;
        Ok(self)
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        if max_iter == 0 {
            return Err(Error::InvalidParameter(
                "max_iter must be at least 1".into(),
            ));
        }
        self.max_iter = max_iter;
        Ok(self)
    }

    /// With `strict`, a pair with no frame candidates is an `Error::Degenerate` instead of principal-axes starts tagged `Source::Fallback`.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn k_ref(&self) -> usize {
        self.k_ref
    }

    pub fn cutoff_factor(&self) -> f64 {
        self.cutoff_factor
    }

    pub fn n_frames(&self) -> usize {
        self.n_frames
    }

    pub fn invert(&self) -> bool {
        self.invert
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    pub fn strict(&self) -> bool {
        self.strict
    }
}

#[derive(Debug, Clone)]
pub struct FramePrepared {
    centred: Vec<Point>,
    centroid: Point,
    axes: Axes,
    by_radius: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct FrameWorkspace {
    refine: refine::Workspace,
    cshda: cshda::Workspace,
    rotated: Vec<Point>,
    candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f64,
    start: Start,
}

fn norm(p: Point) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

fn transposed(f: &Rotation) -> Rotation {
    std::array::from_fn(|i| std::array::from_fn(|j| f[j][i]))
}

/// Maps the target frame `b` onto the reference frame `a`.
fn proper_rotation(a: &Rotation, b: &Rotation) -> Rotation {
    matmul(&transposed(a), b)
}

/// Rotation to pair with `s = -1`, so that `s * R` maps the target frame `b` onto `a` with its third axis reversed.
fn mirror_rotation(a: &Rotation, b: &Rotation) -> Rotation {
    matmul(&transposed(a), &mirrored(b)).map(|row| row.map(|x| -x))
}

impl Aligner for FrameAlign {
    type Prepared = FramePrepared;
    type Workspace = FrameWorkspace;

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn prepare(&self, structure: &[Point]) -> Result<FramePrepared> {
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
        let mut by_radius: Vec<u32> = (0..centred.len() as u32)
            .filter(|&i| norm(centred[i as usize]) > MIN_RADIUS)
            .collect();
        by_radius.sort_by(|&i, &j| {
            norm(centred[i as usize])
                .total_cmp(&norm(centred[j as usize]))
                .then(i.cmp(&j))
        });
        Ok(FramePrepared {
            centred,
            centroid,
            axes,
            by_radius,
        })
    }

    fn workspace(&self) -> FrameWorkspace {
        FrameWorkspace::default()
    }

    fn align_prepared(
        &self,
        reference: &FramePrepared,
        target: &FramePrepared,
        ws: &mut FrameWorkspace,
    ) -> Result<Alignment> {
        let n_atoms = self.groups.n_atoms();
        for prepared in [reference, target] {
            if prepared.centred.len() != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found: prepared.centred.len(),
                });
            }
        }
        let FrameWorkspace {
            refine,
            cshda: cshda_ws,
            rotated,
            candidates,
        } = ws;

        candidates.clear();
        let basis = &reference.by_radius[..reference.by_radius.len().min(self.k_ref)];
        let r_max = basis
            .iter()
            .map(|&i| norm(reference.centred[i as usize]))
            .fold(0.0, f64::max);
        let cutoff = self.cutoff_factor * r_max;
        let near: Vec<u32> = (0..n_atoms as u32)
            .filter(|&p| {
                let r = norm(target.centred[p as usize]);
                r > MIN_RADIUS && r <= cutoff
            })
            .collect();
        for &i in basis {
            for &j in basis {
                if i == j {
                    continue;
                }
                let Some(fa) = frame(reference.centred[i as usize], reference.centred[j as usize])
                else {
                    continue;
                };
                for &p in &near {
                    if self.labels[p as usize] != self.labels[i as usize] {
                        continue;
                    }
                    for &q in &near {
                        if p == q || self.labels[q as usize] != self.labels[j as usize] {
                            continue;
                        }
                        let Some(fb) =
                            frame(target.centred[p as usize], target.centred[q as usize])
                        else {
                            continue;
                        };
                        candidates.push(Candidate {
                            score: 0.0,
                            start: Start {
                                rotation: proper_rotation(&fa, &fb),
                                inverted: false,
                                source: Source::Fallback,
                            },
                        });
                        if self.invert {
                            candidates.push(Candidate {
                                score: 0.0,
                                start: Start {
                                    rotation: mirror_rotation(&fa, &fb),
                                    inverted: true,
                                    source: Source::Fallback,
                                },
                            });
                        }
                    }
                }
            }
        }

        let starts: Vec<Start> = if candidates.is_empty() {
            if self.strict {
                return Err(Error::Degenerate(
                    "no frame candidates: the reference or target has no usable atom pairs".into(),
                ));
            }
            let base = principal_axes(&reference.axes, &target.axes);
            let mut starts = base.clone();
            if self.invert {
                starts.extend(base.into_iter().map(|s| Start {
                    inverted: true,
                    ..s
                }));
            }
            for s in &mut starts {
                s.source = Source::Fallback;
            }
            starts
        } else {
            for candidate in candidates.iter_mut() {
                let s = if candidate.start.inverted { -1.0 } else { 1.0 };
                rotate_into(rotated, &candidate.start.rotation, s, &target.centred);
                candidate.score = cshda::distance(
                    &reference.centred,
                    rotated,
                    &self.groups,
                    &self.groups,
                    cshda_ws,
                )?;
            }
            let mut order: Vec<usize> = (0..candidates.len()).collect();
            order.sort_by(|&a, &b| {
                candidates[a]
                    .score
                    .total_cmp(&candidates[b].score)
                    .then(a.cmp(&b))
            });
            order
                .iter()
                .take(self.n_frames)
                .enumerate()
                .map(|(rank, &k)| Start {
                    source: Source::Frame { rank: rank as u32 },
                    ..candidates[k].start
                })
                .collect()
        };

        let mut best = best_of_starts(
            &reference.centred,
            &target.centred,
            &self.groups,
            &starts,
            self.max_iter,
            refine,
        )?;
        best.translation = reference.centroid;
        Ok(best)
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

    fn random_rotation(rng: &mut ChaCha8Rng) -> Rotation {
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

    fn transform(points: &[Point], r: &Rotation, s: f64, shift: Point) -> Vec<Point> {
        points
            .iter()
            .map(|p| {
                std::array::from_fn(|k| {
                    s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]) + shift[k]
                })
            })
            .collect()
    }

    fn groups_12_12() -> Groups {
        Groups::new(vec![(0..12).collect(), (12..24).collect()], 24).unwrap()
    }

    fn scrambled_copy(rng: &mut ChaCha8Rng, reference: &[Point], s: f64) -> Vec<Point> {
        let mut q: Vec<u32> = (0..12).collect();
        q.shuffle(rng);
        let mut second: Vec<u32> = (12..24).collect();
        second.shuffle(rng);
        q.extend(second);
        let moved = transform(reference, &random_rotation(rng), s, [4.0, -2.0, 7.0]);
        q.iter().map(|&i| moved[i as usize]).collect()
    }

    fn det(r: &Rotation) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    fn rms(a: &[Point], b: &[Point]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).powi(2)))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn recovers_rotated_permuted_inverted_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(41);
        let reference = random_cluster(&mut rng, 24);
        let aligner = FrameAlign::new(groups_12_12());

        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(!result.inverted);
        assert!(matches!(result.source, Source::Frame { .. }));
        assert!(rms(&result.apply(&target), &reference) < 1e-9);

        let mirror = scrambled_copy(&mut rng, &reference, -1.0);
        let result = aligner.align(&reference, &mirror).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(result.inverted);
        assert!(matches!(result.source, Source::Frame { .. }));
        assert!(rms(&result.apply(&mirror), &reference) < 1e-9);

        let proper_only = FrameAlign::new(groups_12_12()).with_invert(false);
        let result = proper_only.align(&reference, &mirror).unwrap();
        assert!(result.distance > 0.1, "{}", result.distance);
    }

    #[test]
    fn mirror_start_is_proper() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..20 {
            let fa = frame(
                [rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), 0.3],
                [0.2, rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)],
            )
            .unwrap();
            let fb = frame([0.7, -0.1, 0.4], [0.1, 0.9, -0.5]).unwrap();
            assert!((det(&proper_rotation(&fa, &fb)) - 1.0).abs() < 1e-12);
            assert!((det(&mirror_rotation(&fa, &fb)) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn degenerate_reference_falls_back_visibly() {
        let line: Vec<Point> = (0..4).map(|i| [i as f64, 0.0, 0.0]).collect();
        let moved = transform(
            &line,
            &[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            1.0,
            [1.0, 2.0, 3.0],
        );
        let single = vec![[1.0, 2.0, 3.0]];
        for (reference, target) in [(line.clone(), moved), (single.clone(), single)] {
            let lax = FrameAlign::new(Groups::single(reference.len()));
            let result = lax.align(&reference, &target).unwrap();
            assert_eq!(result.source, Source::Fallback);
            assert!(result.distance < 1e-9, "{}", result.distance);
            let strict = FrameAlign::new(Groups::single(reference.len())).with_strict(true);
            assert!(matches!(
                strict.align(&reference, &target),
                Err(Error::Degenerate(_))
            ));
        }
    }

    #[test]
    fn rejects_bad_settings() {
        let g = || FrameAlign::new(Groups::single(3));
        assert!(matches!(g().with_k_ref(1), Err(Error::InvalidParameter(_))));
        for factor in [0.99, f64::NAN, f64::INFINITY, -1.0] {
            assert!(matches!(
                g().with_cutoff_factor(factor),
                Err(Error::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            g().with_n_frames(0),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            g().with_max_iter(0),
            Err(Error::InvalidParameter(_))
        ));
        let ok = g()
            .with_k_ref(2)
            .unwrap()
            .with_cutoff_factor(1.0)
            .unwrap()
            .with_n_frames(1)
            .unwrap();
        assert_eq!((ok.k_ref(), ok.cutoff_factor(), ok.n_frames()), (2, 1.0, 1));
        let defaults = g();
        assert_eq!(
            (
                defaults.k_ref(),
                defaults.cutoff_factor(),
                defaults.n_frames()
            ),
            (4, 1.2, 8)
        );
        assert!(defaults.invert() && !defaults.strict() && defaults.max_iter() == 50);
    }
}
