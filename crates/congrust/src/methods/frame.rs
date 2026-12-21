use crate::aligner::{builders, public_aligner, GroupAligner, Labeled, Recompose};
use crate::alignment::{Method, Source};
use crate::blocks::cell::Cell;
use crate::blocks::cshda;
use crate::blocks::frames::{basis_len, frame, improves, mirrored};
use crate::blocks::geometry::{centered, check_finite, check_magnitude, norm, sub};
use crate::blocks::groups::Groups;
use crate::blocks::refine::{self, best_of_starts, rotate_into, Start};
use crate::blocks::rotation::{matmul, rotation_between, Rotation};
use crate::blocks::starts::{principal_axes, Axes};
use crate::{Alignment, Error, Point, Result};

pub(super) const MIN_RADIUS: f64 = 1e-8;

public_aligner! {
    /// Alignment from local atomic frames, each candidate refined by assignment and rotation fits.
    FrameAlign(FrameKernel)
}

impl FrameAlign {
    pub fn new() -> Self {
        Self(Labeled::from_kernel(FrameKernel::new(Groups::single(0))))
    }

    pub fn k_ref(&self) -> usize {
        self.0.template().k_ref()
    }

    pub fn cutoff_factor(&self) -> f64 {
        self.0.template().cutoff_factor()
    }

    pub fn n_frames(&self) -> usize {
        self.0.template().n_frames()
    }

    pub fn invert(&self) -> bool {
        self.0.template().invert()
    }

    pub fn max_iter(&self) -> usize {
        self.0.template().max_iter()
    }

    pub fn strict(&self) -> bool {
        self.0.template().strict()
    }
}

impl Default for FrameAlign {
    fn default() -> Self {
        Self::new()
    }
}

builders!(FrameAlign;
    plain { with_invert(invert: bool), with_strict(strict: bool) }
    checked { with_k_ref(k_ref: usize), with_cutoff_factor(cutoff_factor: f64), with_n_frames(n_frames: usize), with_max_iter(max_iter: usize) });

impl Recompose for FrameKernel {
    fn recompose(&self, groups: Groups, _cell: Option<&Cell>) -> Result<Self> {
        Ok(FrameKernel {
            labels: labels_of(&groups),
            groups,
            ..self.clone()
        })
    }
}

fn labels_of(groups: &Groups) -> Vec<u32> {
    let mut labels = vec![0u32; groups.n_atoms()];
    for (g, members) in groups.iter().enumerate() {
        for &i in members {
            labels[i as usize] = g as u32;
        }
    }
    labels
}

/// Alignment from local atomic frames: frames built from pairs of atoms near the centroid of the reference are matched to frames of same-group atom pairs in the target, each candidate rotation is scored by the Hausdorff distance of the group-wise greedy assignment, and the best `n_frames` are refined by alternating assignment and Kabsch fits.
#[derive(Debug, Clone)]
pub(crate) struct FrameKernel {
    groups: Groups,
    labels: Vec<u32>,
    k_ref: usize,
    cutoff_factor: f64,
    n_frames: usize,
    invert: bool,
    max_iter: usize,
    strict: bool,
}

impl FrameKernel {
    pub fn new(groups: Groups) -> FrameKernel {
        FrameKernel {
            labels: labels_of(&groups),
            groups,
            k_ref: 4,
            cutoff_factor: 1.2,
            n_frames: 8,
            invert: false,
            max_iter: 50,
            strict: false,
        }
    }

    /// Number of reference atoms nearest the centroid whose ordered pairs define reference frames; when these hold too few pairs at an angle of 30 to 150 degrees from the center, a longer basis is searched as well and its result kept only if it fits better.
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

    /// With `strict`, a pair with no frame candidates is an `Error::Degenerate` instead of principal-axes starts tagged `Source::Fallback`. A candidate found only by the extended basis counts: its refined result is returned and `strict` does not raise.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn invert(&self) -> bool {
        self.invert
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

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    pub fn strict(&self) -> bool {
        self.strict
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FramePrepared {
    centered: Vec<Point>,
    centroid: Point,
    axes: Axes,
    by_radius: Vec<u32>,
}

#[derive(Debug, Default)]
pub(crate) struct FrameWorkspace {
    refine: refine::Workspace,
    scratch: Scratch,
    near: Vec<u32>,
    taken: Vec<usize>,
    starts: Vec<Start>,
}

#[derive(Debug, Default)]
struct Scratch {
    cshda: cshda::Workspace,
    rotated: Vec<Point>,
    pairs: Vec<(f64, u32, u32)>,
    queue: Vec<(f64, u32, Rotation, bool)>,
    top: Vec<Candidate>,
    /// Test reference: score every candidate in full, in generation order.
    #[cfg(test)]
    unpruned: bool,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f64,
    generation: u32,
    start: Start,
}

/// Target atom pairs scored per ordered reference basis pair; the pairs whose distances to the centroid and to each other deviate least from the reference basis are kept.
pub(super) const MAX_PAIRS_PER_BASIS: usize = 64;
/// Relative slack on the near-atom cutoff, so that exact copies survive rounding at `cutoff_factor = 1`.
pub(super) const CUTOFF_SLACK: f64 = 1e-9;

fn transposed(f: &Rotation) -> Rotation {
    std::array::from_fn(|i| std::array::from_fn(|j| f[j][i]))
}

/// Maps the target frame `b` onto the reference frame `a`.
pub(super) fn proper_rotation(a: &Rotation, b: &Rotation) -> Rotation {
    matmul(&transposed(a), b)
}

/// Rotation to pair with `s = -1`, so that `s * R` maps the target frame `b` onto `a` with its third axis reversed.
pub(super) fn mirror_rotation(a: &Rotation, b: &Rotation) -> Rotation {
    matmul(&transposed(a), &mirrored(b)).map(|row| row.map(|x| -x))
}

/// Fills `pairs` with the target atom pairs of `near` (labels `wanted`, `near_norms[k]` the norm of `points[near[k]]`) whose two distances to the origin and mutual distance deviate least from the reference basis pair `(ri, rj, dij)`, at most `limits.max_pairs` of them; only when more candidates exist are they ranked, best first with ties by index, and otherwise they are left in generation order. Pairs with any single deviation above `limits.slack` are dropped.
#[allow(clippy::too_many_arguments)]
pub(super) fn ranked_pairs(
    pairs: &mut Vec<(f64, u32, u32)>,
    near: &[u32],
    near_norms: &[f64],
    points: &[Point],
    label_of: impl Fn(u32) -> u32,
    wanted: (u32, u32),
    (ri, rj, dij): (f64, f64, f64),
    limits: PairLimits,
) {
    pairs.clear();
    let order = |a: &(f64, u32, u32), b: &(f64, u32, u32)| {
        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
    };
    // Largest deviation that can still be among the kept pairs, lowered whenever the list is trimmed.
    let mut cutoff = f64::INFINITY;
    let mut trimmed = false;
    for (&p, &np) in near.iter().zip(near_norms) {
        if label_of(p) != wanted.0 {
            continue;
        }
        let bp = points[p as usize];
        let dp = (np - ri).abs();
        if dp > limits.slack || dp > cutoff {
            continue;
        }
        for (&q, &nq) in near.iter().zip(near_norms) {
            if p == q || label_of(q) != wanted.1 {
                continue;
            }
            let dq = (nq - rj).abs();
            if dq > limits.slack || dp + dq > cutoff {
                continue;
            }
            let dd = (norm(sub(bp, points[q as usize])) - dij).abs();
            if dd > limits.slack || dp + dq + dd > cutoff {
                continue;
            }
            pairs.push((dp + dq + dd, p, q));
            if limits.max_pairs > 0 && pairs.len() >= limits.max_pairs.saturating_mul(4) {
                let (_, last, _) = pairs.select_nth_unstable_by(limits.max_pairs - 1, order);
                cutoff = last.0;
                pairs.truncate(limits.max_pairs);
                trimmed = true;
            }
        }
    }
    if trimmed || pairs.len() > limits.max_pairs {
        if limits.max_pairs > 0 && pairs.len() > limits.max_pairs {
            pairs.select_nth_unstable_by(limits.max_pairs - 1, order);
        }
        pairs.truncate(limits.max_pairs);
        pairs.sort_unstable_by(order);
    }
}

/// How many target atom pairs are kept per reference basis pair, and the largest tolerated deviation of any one invariant.
#[derive(Debug, Clone, Copy)]
pub(super) struct PairLimits {
    pub max_pairs: usize,
    pub slack: f64,
}

impl PairLimits {
    pub(super) const UNBOUNDED: PairLimits = PairLimits {
        max_pairs: MAX_PAIRS_PER_BASIS,
        slack: f64::INFINITY,
    };
}

/// The reference seen from its central atom, as far as candidate rotations need it: positions relative to the center, label ids, the basis atoms whose ordered pairs define frames, and the axis atom when the structure is collinear with the center.
pub(super) struct RefBasis<'a> {
    pub relative: &'a [Point],
    pub ids: &'a [u32],
    pub basis: &'a [u32],
    pub axis: Option<(Point, u32)>,
}

/// Candidate rotations of one environment (target atoms relative to the center, `near` listing the usable ones) in generation order, proper before mirrored for each frame. A reference with two independent directions yields one rotation per matched pair of basis atoms and target atoms; a collinear one only has its axis, which is mapped onto the best matching target directions, the rotation about the axis being irrelevant.
#[allow(clippy::too_many_arguments)]
pub(super) fn candidate_rotations(
    reference: &RefBasis<'_>,
    invert: bool,
    limits: PairLimits,
    near: &[u32],
    relative: &[Point],
    env_ids: &[u32],
    pairs: &mut Vec<(f64, u32, u32)>,
    out: &mut Vec<(Rotation, bool)>,
) {
    out.clear();
    let orientations: &[bool] = if invert { &[false, true] } else { &[false] };
    if let Some((axis, atom)) = reference.axis {
        let wanted = reference.ids[atom as usize];
        let radius = norm(axis);
        pairs.clear();
        pairs.extend(
            near.iter()
                .filter(|&&p| env_ids[p as usize] == wanted)
                .map(|&p| ((norm(relative[p as usize]) - radius).abs(), p, 0))
                .filter(|t| t.0 <= limits.slack),
        );
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pairs.truncate(limits.max_pairs);
        for &(_, p, _) in pairs.iter() {
            let target = relative[p as usize];
            for &inverted in orientations {
                let goal = if inverted { axis.map(|x| -x) } else { axis };
                out.push((rotation_between(target, goal), inverted));
            }
        }
        return;
    }
    let near_norms: Vec<f64> = near.iter().map(|&p| norm(relative[p as usize])).collect();
    for &i in reference.basis {
        for &j in reference.basis {
            if i == j {
                continue;
            }
            let (ai, aj) = (
                reference.relative[i as usize],
                reference.relative[j as usize],
            );
            let Some(fa) = frame(ai, aj) else {
                continue;
            };
            ranked_pairs(
                pairs,
                near,
                &near_norms,
                relative,
                |p| env_ids[p as usize],
                (reference.ids[i as usize], reference.ids[j as usize]),
                (norm(ai), norm(aj), norm(sub(ai, aj))),
                limits,
            );
            for &(_, p, q) in pairs.iter() {
                let Some(fb) = frame(relative[p as usize], relative[q as usize]) else {
                    continue;
                };
                for &inverted in orientations {
                    let rotation = if inverted {
                        mirror_rotation(&fa, &fb)
                    } else {
                        proper_rotation(&fa, &fb)
                    };
                    out.push((rotation, inverted));
                }
            }
        }
    }
}

impl GroupAligner for FrameKernel {
    type Prepared = FramePrepared;
    type Workspace = FrameWorkspace;

    fn producer(&self) -> Method {
        Method::FrameAlign
    }

    fn groups(&self) -> &Groups {
        &self.groups
    }

    fn symmetric(&self) -> bool {
        false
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
        let (centered, centroid) = centered(structure);
        check_magnitude(&centered, &centroid)?;
        let axes = Axes::new(&centered);
        let mut by_radius: Vec<u32> = (0..centered.len() as u32)
            .filter(|&i| norm(centered[i as usize]) > MIN_RADIUS)
            .collect();
        by_radius.sort_by(|&i, &j| {
            norm(centered[i as usize])
                .total_cmp(&norm(centered[j as usize]))
                .then(i.cmp(&j))
        });
        Ok(FramePrepared {
            centered,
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
            if prepared.centered.len() != n_atoms {
                return Err(Error::ShapeMismatch {
                    expected: n_atoms,
                    found: prepared.centered.len(),
                });
            }
        }
        let plain = reference.by_radius.len().min(self.k_ref);
        let found = self.search(reference, target, &reference.by_radius[..plain], ws)?;
        let extended = basis_len(&reference.by_radius, &reference.centered, self.k_ref);
        let extended = if extended > plain {
            self.search(reference, target, &reference.by_radius[..extended], ws)?
        } else {
            None
        };
        let best = match (found, extended) {
            (Some(p), Some(e)) if improves(e.distance, p.distance) => e,
            (Some(p), _) => p,
            (None, Some(e)) => e,
            (None, None) => self.fallback(reference, target, ws)?,
        };
        Ok(best.finish_centered(
            &reference.centered,
            &target.centered,
            reference.centroid,
            target.centroid,
        ))
    }
}

impl FrameKernel {
    /// Refines the best `n_frames` frame candidates of the reference `basis` on the centered structures; `None` when the basis gives no candidate.
    fn search(
        &self,
        reference: &FramePrepared,
        target: &FramePrepared,
        basis: &[u32],
        ws: &mut FrameWorkspace,
    ) -> Result<Option<Alignment>> {
        let FrameWorkspace {
            refine,
            scratch,
            near,
            taken,
            starts,
        } = ws;
        scratch.top.clear();
        starts.clear();
        let r_max = basis
            .iter()
            .map(|&i| norm(reference.centered[i as usize]))
            .fold(0.0, f64::max);
        let cutoff = (self.cutoff_factor + CUTOFF_SLACK) * r_max;
        near.clear();
        near.extend((0..target.centered.len() as u32).filter(|&p| {
            let r = norm(target.centered[p as usize]);
            r > MIN_RADIUS && r <= cutoff
        }));
        self.score_candidates(reference, target, basis, near, scratch)?;

        if scratch.top.is_empty() {
            self.widen(target, basis, near, taken);
            self.score_candidates(reference, target, basis, near, scratch)?;
        }
        if scratch.top.is_empty() {
            return Ok(None);
        }
        starts.extend(scratch.top.iter().enumerate().map(|(rank, c)| Start {
            source: Source::Frame { rank: rank as u32 },
            ..c.start
        }));
        best_of_starts(
            &reference.centered,
            &target.centered,
            &self.groups,
            starts,
            self.max_iter,
            refine,
        )
        .map(Some)
    }

    /// Principal-axes starts, for a reference basis without frame candidates; an error with `strict`.
    fn fallback(
        &self,
        reference: &FramePrepared,
        target: &FramePrepared,
        ws: &mut FrameWorkspace,
    ) -> Result<Alignment> {
        if self.strict {
            return Err(Error::Degenerate(
                "no frame candidates: the reference has fewer than two atoms away from its centroid or all its frame pairs are collinear with it, or the target has no usable atom pair in the matching groups".into(),
            ));
        }
        let starts = &mut ws.starts;
        starts.clear();
        let base = principal_axes(&reference.axes, &target.axes);
        starts.extend(base.iter().copied());
        if self.invert {
            starts.extend(base.into_iter().map(|s| Start {
                inverted: true,
                ..s
            }));
        }
        for s in starts.iter_mut() {
            s.source = Source::Fallback;
        }
        best_of_starts(
            &reference.centered,
            &target.centered,
            &self.groups,
            starts,
            self.max_iter,
            &mut ws.refine,
        )
    }

    /// Replaces `near` by the `k_ref` target atoms closest to the centroid in each group of the reference basis, for references whose cutoff leaves too few atoms.
    fn widen(
        &self,
        target: &FramePrepared,
        basis: &[u32],
        near: &mut Vec<u32>,
        taken: &mut Vec<usize>,
    ) {
        taken.clear();
        taken.resize(self.groups.iter().count(), 0);
        near.clear();
        for &p in &target.by_radius {
            let g = self.labels[p as usize] as usize;
            let needed = basis.iter().any(|&i| self.labels[i as usize] as usize == g);
            if needed && taken[g] < self.k_ref {
                taken[g] += 1;
                near.push(p);
            }
        }
        near.sort_unstable();
    }

    /// Scores candidate rotations from the `near` target pairs and keeps the best `n_frames` in `scratch.top`, ordered by score and then by generation order. Candidates are scored by increasing deviation, so good ones tighten the pruning threshold early; the generation index breaks ties, so the result is that of scoring in generation order. For each ordered reference basis pair only the `MAX_PAIRS_PER_BASIS` target pairs whose two distances to the centroid and mutual distance deviate least from the reference pair are scored; a rotation that maps an exact copy onto the reference has zero deviation and always ranks first.
    fn score_candidates(
        &self,
        reference: &FramePrepared,
        target: &FramePrepared,
        basis: &[u32],
        near: &[u32],
        scratch: &mut Scratch,
    ) -> Result<()> {
        let Scratch {
            cshda: cshda_ws,
            rotated,
            pairs,
            queue,
            top,
            #[cfg(test)]
            unpruned,
        } = scratch;
        #[cfg(test)]
        let prune = !*unpruned;
        #[cfg(not(test))]
        let prune = true;
        debug_assert!(top.is_empty());
        let orientations: &[bool] = if self.invert {
            &[false, true]
        } else {
            &[false]
        };
        let near_norms: Vec<f64> = near
            .iter()
            .map(|&p| norm(target.centered[p as usize]))
            .collect();
        queue.clear();
        for &i in basis {
            for &j in basis {
                if i == j {
                    continue;
                }
                let (ai, aj) = (
                    reference.centered[i as usize],
                    reference.centered[j as usize],
                );
                let Some(fa) = frame(ai, aj) else {
                    continue;
                };
                let (ri, rj, dij) = (norm(ai), norm(aj), norm(sub(ai, aj)));
                ranked_pairs(
                    pairs,
                    near,
                    &near_norms,
                    &target.centered,
                    |p| self.labels[p as usize],
                    (self.labels[i as usize], self.labels[j as usize]),
                    (ri, rj, dij),
                    PairLimits::UNBOUNDED,
                );
                for &(deviation, p, q) in pairs.iter() {
                    let Some(fb) = frame(target.centered[p as usize], target.centered[q as usize])
                    else {
                        continue;
                    };
                    for &inverted in orientations {
                        let rotation = if inverted {
                            mirror_rotation(&fa, &fb)
                        } else {
                            proper_rotation(&fa, &fb)
                        };
                        queue.push((deviation, queue.len() as u32, rotation, inverted));
                    }
                }
            }
        }
        if prune {
            queue.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        for &(_, generation, rotation, inverted) in queue.iter() {
            let s = if inverted { -1.0 } else { 1.0 };
            rotate_into(rotated, &rotation, s, &target.centered);
            let score = if prune && top.len() >= self.n_frames {
                let Some(score) = cshda::distance_below(
                    &reference.centered,
                    rotated,
                    &self.groups,
                    &self.groups,
                    cshda_ws,
                    top[self.n_frames - 1].score.next_up(),
                )?
                else {
                    continue;
                };
                score
            } else {
                cshda::distance(
                    &reference.centered,
                    rotated,
                    &self.groups,
                    &self.groups,
                    cshda_ws,
                )?
            };
            let at = top.partition_point(|c| {
                c.score
                    .total_cmp(&score)
                    .then(c.generation.cmp(&generation))
                    .is_le()
            });
            if at < self.n_frames {
                top.insert(
                    at,
                    Candidate {
                        score,
                        generation,
                        start: Start {
                            rotation,
                            inverted,
                            source: Source::Fallback,
                        },
                    },
                );
                top.truncate(self.n_frames);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{random_cluster, random_rotation};
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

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
    fn public_aligner_reports_its_settings() {
        let aligner = FrameAlign::new()
            .with_k_ref(3)
            .unwrap()
            .with_cutoff_factor(1.5)
            .unwrap()
            .with_n_frames(6)
            .unwrap()
            .with_max_iter(9)
            .unwrap()
            .with_invert(true)
            .with_strict(true);
        assert_eq!(
            (aligner.k_ref(), aligner.cutoff_factor(), aligner.n_frames()),
            (3, 1.5, 6)
        );
        assert_eq!(
            (aligner.max_iter(), aligner.invert(), aligner.strict()),
            (9, true, true)
        );
    }

    #[test]
    fn recovers_rotated_permuted_inverted_copy() {
        let mut rng = ChaCha8Rng::seed_from_u64(41);
        let reference = random_cluster(&mut rng, 24);
        let aligner = FrameKernel::new(groups_12_12()).with_invert(true);

        let target = scrambled_copy(&mut rng, &reference, 1.0);
        let result = aligner.align(&reference, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(!result.inverted);
        assert!(matches!(result.source, Source::Frame { .. }));
        assert!(rms(&result.apply(&target).unwrap(), &reference) < 1e-9);

        let mirror = scrambled_copy(&mut rng, &reference, -1.0);
        let result = aligner.align(&reference, &mirror).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(result.inverted);
        assert!(matches!(result.source, Source::Frame { .. }));
        assert!(rms(&result.apply(&mirror).unwrap(), &reference) < 1e-9);

        let proper_only = FrameKernel::new(groups_12_12()).with_invert(false);
        let result = proper_only.align(&reference, &mirror).unwrap();
        assert!(result.distance > 0.1, "{}", result.distance);
    }

    #[test]
    fn frame_candidates_match_full_sort() {
        let mut rng = ChaCha8Rng::seed_from_u64(45);
        let aligner = FrameKernel::new(groups_12_12()).with_n_frames(3).unwrap();
        for case in 0..40 {
            let lattice = |rng: &mut ChaCha8Rng| -> Vec<Point> {
                (0..24)
                    .map(|_| std::array::from_fn(|_| rng.gen_range(-2..=2) as f64))
                    .collect()
            };
            let (a, b) = if case % 2 == 0 {
                (lattice(&mut rng), lattice(&mut rng))
            } else {
                let a = random_cluster(&mut rng, 24);
                let b = scrambled_copy(&mut rng, &a, 1.0);
                (a, b)
            };
            let reference = aligner.prepare(&a).unwrap();
            let target = aligner.prepare(&b).unwrap();
            let basis = &reference.by_radius[..reference.by_radius.len().min(aligner.k_ref)];
            let near: Vec<u32> = (0..24).collect();
            let mut pruned = Scratch::default();
            let mut full = Scratch {
                unpruned: true,
                ..Scratch::default()
            };
            aligner
                .score_candidates(&reference, &target, basis, &near, &mut pruned)
                .unwrap();
            aligner
                .score_candidates(&reference, &target, basis, &near, &mut full)
                .unwrap();
            assert_eq!(pruned.top.len(), full.top.len(), "case {case}");
            for (p, q) in pruned.top.iter().zip(&full.top) {
                assert_eq!(p.score, q.score, "case {case}");
                assert_eq!(p.start.rotation, q.start.rotation, "case {case}");
                assert_eq!(p.start.inverted, q.start.inverted, "case {case}");
            }
        }
    }

    #[test]
    fn frame_candidate_ties_keep_generation_order() {
        let groups = Groups::new(vec![(0..6).collect(), (6..12).collect()], 12).unwrap();
        let aligner = FrameKernel::new(groups)
            .with_n_frames(4)
            .unwrap()
            .with_invert(true);
        let axes = |r: [f64; 3]| -> Vec<Point> {
            (0..3)
                .flat_map(|k| {
                    [1.0, -1.0]
                        .map(|s| std::array::from_fn(|c| if c == k { s * r[k] } else { 0.0 }))
                })
                .collect()
        };
        // Signed permutation rotations are exact, and the second group, at the center of the reference and at radius 10 in the target, makes every candidate score exactly 10. The first target pairs deviate from the reference basis and later ones match it.
        let mut a = axes([1.0, 2.0, 3.0]);
        a.extend([[0.0; 3]; 6]);
        let mut b = axes([3.0, 1.0, 2.0]);
        b.extend(axes([10.0; 3]));
        let (reference, target) = (aligner.prepare(&a).unwrap(), aligner.prepare(&b).unwrap());
        let basis = &reference.by_radius[..reference.by_radius.len().min(aligner.k_ref)];
        let near: Vec<u32> = (0..12).collect();
        let mut pruned = Scratch::default();
        let mut full = Scratch {
            unpruned: true,
            ..Scratch::default()
        };
        aligner
            .score_candidates(&reference, &target, basis, &near, &mut pruned)
            .unwrap();
        aligner
            .score_candidates(&reference, &target, basis, &near, &mut full)
            .unwrap();
        let kept = |s: &Scratch| -> Vec<(f64, u32)> {
            s.top.iter().map(|c| (c.score, c.generation)).collect()
        };
        assert_eq!(kept(&full), [0, 1, 2, 3].map(|g| (10.0, g)));
        assert_eq!(kept(&pruned), kept(&full));
    }

    #[test]
    fn extended_basis_never_loses_the_plain_result() {
        let axis = [
            [0.0, 0.0, 0.4],
            [0.0, 0.0, -0.4],
            [0.0, 0.0, 0.9],
            [0.0, 0.0, -0.9],
        ];
        let v = [[2.5, 0.3, 0.1], [-0.7, 2.4, 0.5], [0.5, -0.6, 2.6]];
        let points: Vec<Point> = axis
            .into_iter()
            .chain(v)
            .chain(v.map(|p| p.map(|x| -x)))
            .collect();
        let n = points.len();
        let aligner = FrameKernel::new(Groups::new(vec![(0..n as u32).collect()], n).unwrap())
            .with_invert(true);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut ws = aligner.workspace();
        let mut improved = 0;
        for case in 0..30 {
            let noisy = |rng: &mut ChaCha8Rng| -> Vec<Point> {
                points
                    .iter()
                    .map(|p| p.map(|x| x + rng.gen_range(-0.1..0.1)))
                    .collect()
            };
            let a = noisy(&mut rng);
            let b = noisy(&mut rng);
            let mut b = transform(&b, &random_rotation(&mut rng), 1.0, [1.0, 2.0, 3.0]);
            b.shuffle(&mut rng);
            let (reference, target) = (aligner.prepare(&a).unwrap(), aligner.prepare(&b).unwrap());
            let plain = aligner
                .search(&reference, &target, &reference.by_radius[..4], &mut ws)
                .unwrap()
                .unwrap()
                .distance;
            let full = aligner
                .align_prepared(&reference, &target, &mut ws)
                .unwrap()
                .distance;
            assert!(full <= plain, "case {case}: {full} > {plain}");
            improved += usize::from(full < plain);
        }
        assert!(improved > 0);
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
            let lax = FrameKernel::new(Groups::single(reference.len()));
            let result = lax.align(&reference, &target).unwrap();
            assert_eq!(result.source, Source::Fallback);
            assert!(result.distance < 1e-9, "{}", result.distance);
            let strict = FrameKernel::new(Groups::single(reference.len())).with_strict(true);
            assert!(matches!(
                strict.align(&reference, &target),
                Err(Error::Degenerate(_))
            ));
        }
    }

    #[test]
    fn shell_structure_is_bounded_and_exact_copy_recovered() {
        let mut rng = ChaCha8Rng::seed_from_u64(43);
        let shell: Vec<Point> = (0..100)
            .map(|_| loop {
                let v: [f64; 3] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
                let n = norm(v);
                if (0.1..=1.0).contains(&n) {
                    break v.map(|x| 5.0 * x / n);
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..100).collect();
        order.shuffle(&mut rng);
        let moved = transform(&shell, &random_rotation(&mut rng), 1.0, [1.0, 2.0, 3.0]);
        let target: Vec<Point> = order.iter().map(|&i| moved[i]).collect();
        let aligner = FrameKernel::new(Groups::single(100));
        let start = std::time::Instant::now();
        let result = aligner.align(&shell, &target).unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert!(matches!(result.source, Source::Frame { .. }));
        if !cfg!(debug_assertions) {
            assert!(start.elapsed().as_secs_f64() < 2.0, "{:?}", start.elapsed());
        }
    }

    #[test]
    fn strict_does_not_reject_ordinary_clusters() {
        let mut rng = ChaCha8Rng::seed_from_u64(44);
        let strict = FrameKernel::new(groups_12_12()).with_strict(true);
        for _ in 0..60 {
            let a = random_cluster(&mut rng, 24);
            let b = random_cluster(&mut rng, 24);
            let result = strict.align(&a, &b).unwrap();
            assert!(matches!(result.source, Source::Frame { .. }));
        }
    }

    #[test]
    fn rejects_bad_settings() {
        let g = || FrameKernel::new(Groups::single(3));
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
        assert!(!defaults.invert() && !defaults.strict() && defaults.max_iter() == 50);
    }
}
