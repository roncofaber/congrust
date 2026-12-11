use std::fmt::Debug;
use std::hash::Hash;

use crate::alignment::Source;
use crate::batch::{map_structures, BatchOptions};
use crate::blocks::cell::Cell;
use crate::blocks::cshda;
use crate::blocks::environment::{extract, Environment};
use crate::blocks::frames::{basis_len, frame, improves};
use crate::blocks::geometry::{
    centered, centroid, check_finite, check_labelled, check_magnitude, norm, sub,
};
use crate::blocks::groups::Groups;
use crate::blocks::labels::paired;
use crate::blocks::refine::{rotate_into, Start};
use crate::blocks::refine_sub::{best_of_sub_starts, iterate_sub_about, SubWorkspace};
use crate::blocks::rotation::{matmul, Rotation};
use crate::blocks::starts::{principal_axes, Axes};
use crate::methods::frame::{candidate_rotations, PairLimits, RefBasis, CUTOFF_SLACK, MIN_RADIUS};
use crate::structure::{reject_weights, search_cell, search_labels};
use crate::{Error, Label, MotifMatch, Point, Result, Side, Structure};

/// Best match of a smaller structure (the motif) inside a larger one, a cluster or a periodic box. Candidate centres are target atoms with the label of the motif atom nearest its centroid (or of each motif atom given by `with_centres`); frames from pairs of atoms around that atom are matched to frames around each centre, scored by the Hausdorff distance of the label-wise greedy assignment, and the best `n_frames` are refined by rectangular assignment and Kabsch fits.
#[derive(Debug, Clone)]
pub struct MotifSearch {
    invert: bool,
    k_ref: usize,
    cutoff_factor: f64,
    n_frames: usize,
    n_per_centre: usize,
    max_iter: usize,
    strict: bool,
    centres: Option<Vec<usize>>,
}

impl Default for MotifSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl MotifSearch {
    pub fn new() -> MotifSearch {
        MotifSearch {
            invert: false,
            k_ref: 4,
            cutoff_factor: 1.5,
            n_frames: 8,
            n_per_centre: 8,
            max_iter: 50,
            strict: false,
            centres: None,
        }
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    /// Number of motif atoms nearest the central atom whose ordered pairs define motif frames; when these hold too few pairs at an angle of 30 to 150 degrees from the centre, a longer basis is searched as well and its result kept only if it fits better.
    pub fn with_k_ref(mut self, k_ref: usize) -> Result<Self> {
        if k_ref < 2 {
            return Err(Error::InvalidParameter(format!(
                "k_ref must be at least 2, got {k_ref}"
            )));
        }
        self.k_ref = k_ref;
        Ok(self)
    }

    /// Candidates are also scored in environments of `cutoff_factor` times the largest distance of a motif atom from its central atom, beside the tight pass at `min(cutoff_factor, 1.2)` times, and the wide result wins only if it fits better. `align` and `align_many` are never worse than the tight pass alone when it has a candidate; `find_all` pools both passes before its overlap filter. The wide radius is capped at half the shortest cell width, the tight one is an error beyond it.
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

    pub fn with_n_per_centre(mut self, n_per_centre: usize) -> Result<Self> {
        if n_per_centre == 0 {
            return Err(Error::InvalidParameter(
                "n_per_centre must be at least 1".into(),
            ));
        }
        self.n_per_centre = n_per_centre;
        Ok(self)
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

    /// With `strict`, a search with no frame candidates is an `Error::Degenerate` instead of principal-axes starts tagged `Source::Fallback`. A candidate found only by the wide pass or the extended basis counts: its refined result is returned and `strict` does not raise.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Motif atoms to use as central atoms in place of the one nearest the centroid. Each runs the whole search, and `align` keeps the lowest distance (ties to the earlier centre), while `find_all` pools the matches of all centres. Indices refer to the motif, the smaller structure, whichever order the structures are passed; they must be distinct and are checked against its size at search time.
    pub fn with_centres(mut self, centres: Vec<usize>) -> Result<Self> {
        if centres.is_empty() {
            return Err(Error::InvalidParameter(
                "centres must name at least one motif atom".into(),
            ));
        }
        for (k, &c) in centres.iter().enumerate() {
            if centres[..k].contains(&c) {
                return Err(Error::InvalidParameter(format!(
                    "centres lists motif atom {c} more than once"
                )));
            }
        }
        self.centres = Some(centres);
        Ok(self)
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

    pub fn n_per_centre(&self) -> usize {
        self.n_per_centre
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    pub fn strict(&self) -> bool {
        self.strict
    }

    pub fn centres(&self) -> Option<&[usize]> {
        self.centres.as_deref()
    }
}

#[derive(Debug, Default)]
pub struct MotifWorkspace {
    env: Environment,
    sub: SubWorkspace,
    cshda: cshda::Workspace,
    relative: Vec<Point>,
    moved: Vec<Point>,
    rotated: Vec<Point>,
    env_ids: Vec<u32>,
    pairs: Vec<(f64, u32, u32)>,
    near: Vec<u32>,
    rotations: Vec<(Rotation, bool)>,
    env_groups: Option<Groups>,
    cached: Option<(usize, Option<u64>)>,
    radii: Vec<f64>,
    /// Test reference: score every candidate in full.
    #[cfg(test)]
    unpruned: bool,
}

const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const UNBOUNDED_RADIUS: f64 = 1e150;
const DEFAULT_MAX_OVERLAP: f64 = 0.5;
/// A larger `cutoff_factor` adds a second scoring pass at this factor, so widening the radius cannot lose the candidates it keeps.
const TIGHT_FACTOR: f64 = 1.2;
/// Relative margin by which a match must beat another to replace it (a wide-pass match the tight-pass one, a repeated `find_all` match the kept one), so that equal fits keep the earlier result.
const REPLACE_MARGIN: f64 = 1e-9;

fn replaces(distance: f64, kept: f64) -> bool {
    distance < kept - REPLACE_MARGIN * kept.max(1.0)
}

/// Adds `f` to `found` unless it repeats (same `inverted` and `permutation`) a match in `found[..scope]`, which it then replaces when `replaces` says so.
fn add_unless_repeat(found: &mut Vec<Found>, scope: usize, f: Found) {
    match found[..scope]
        .iter()
        .position(|t| t.inverted == f.inverted && t.permutation == f.permutation)
    {
        None => found.push(f),
        Some(e) => {
            if replaces(f.distance, found[e].distance) {
                found[e] = f;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    /// Extraction radius of the scored environment; `None` for the widened one.
    radius: Option<f64>,
    wide: bool,
    score: f64,
    centre: usize,
    rotation: Rotation,
    inverted: bool,
}

struct Found {
    centre: usize,
    distance: f64,
    rotation: Rotation,
    inverted: bool,
    permutation: Vec<u32>,
    matched_centroid: Point,
    images: Option<Vec<[i32; 3]>>,
    source: Source,
}

/// The motif seen from its central atom (for frames and scoring) and from its centroid (for refinement).
struct Motif {
    relative: Vec<Point>,
    centred: Vec<Point>,
    centroid: Point,
    offset: Point,
    ids: Vec<u32>,
    /// The extended basis (`basis_len`, or `framed_len` when that is longer); its first `n_plain` atoms are the `k_ref` basis.
    basis: Vec<u32>,
    n_plain: usize,
    /// Whether the basis was grown by `framed_len`, its `k_ref` atoms holding no pair that defines a frame.
    grown: bool,
    r_max: f64,
    radii: Vec<f64>,
    axes: Axes,
    axis: Option<(Point, u32)>,
}

struct Run<'a> {
    cfg: &'a MotifSearch,
    motif: Motif,
    ref_groups: Groups,
    counts: Vec<usize>,
    central_id: u32,
    target_ids: Vec<u32>,
    n_ids: usize,
    points: &'a [Point],
    motif_points: &'a [Point],
    cell: Option<&'a Cell>,
}

fn central_atom(centred: &[Point]) -> usize {
    (0..centred.len())
        .min_by(|&i, &j| {
            norm(centred[i])
                .total_cmp(&norm(centred[j]))
                .then(i.cmp(&j))
        })
        .unwrap_or(0)
}

impl Motif {
    fn plain_basis(&self) -> &[u32] {
        &self.basis[..self.n_plain]
    }

    /// The extended basis when it is longer than the `k_ref` one.
    fn extended_basis(&self) -> Option<&[u32]> {
        (self.basis.len() > self.n_plain).then_some(&self.basis[..])
    }

    fn new(
        points: &[Point],
        k_ref: usize,
        ids: Vec<u32>,
        central: Option<usize>,
    ) -> (Motif, usize) {
        let (centred, centroid) = centered(points);
        let central = central.unwrap_or_else(|| central_atom(&centred));
        let c = points[central];
        let relative: Vec<Point> = points.iter().map(|&p| sub(p, c)).collect();
        let mut basis: Vec<u32> = (0..points.len() as u32)
            .filter(|&i| norm(relative[i as usize]) > MIN_RADIUS)
            .collect();
        basis.sort_by(|&i, &j| {
            norm(relative[i as usize])
                .total_cmp(&norm(relative[j as usize]))
                .then(i.cmp(&j))
        });
        let n_plain = basis.len().min(k_ref);
        let (conditioned, framed) = (
            basis_len(&basis, &relative, k_ref),
            framed_len(&basis, &relative),
        );
        basis.truncate(conditioned.max(framed));
        let radii: Vec<f64> = relative.iter().map(|&p| norm(p)).collect();
        let r_max = radii.iter().copied().fold(0.0, f64::max);
        let axes = Axes::new(&centred);
        let axis = (0..points.len() as u32)
            .filter(|&i| norm(relative[i as usize]) > MIN_RADIUS)
            .max_by(|&i, &j| {
                norm(relative[i as usize])
                    .total_cmp(&norm(relative[j as usize]))
                    .then(j.cmp(&i))
            })
            .filter(|&far| {
                let a = relative[far as usize];
                relative
                    .iter()
                    .all(|&v| norm(v) <= MIN_RADIUS || frame(a, v).is_none())
            })
            .map(|far| (relative[far as usize], far));
        (
            Motif {
                offset: sub(c, centroid),
                relative,
                centred,
                centroid,
                ids,
                basis,
                n_plain,
                grown: framed > conditioned,
                r_max,
                radii,
                axes,
                axis,
            },
            central,
        )
    }
}

/// The length of the shortest prefix of `order` holding a pair of atoms that defines a frame, or 0 when no prefix does.
fn framed_len(order: &[u32], relative: &[Point]) -> usize {
    (1..order.len())
        .find(|&m| {
            let v = relative[order[m] as usize];
            order[..m]
                .iter()
                .any(|&i| frame(relative[i as usize], v).is_some())
        })
        .map_or(0, |m| m + 1)
}

fn compact<T>(v: &mut Vec<T>, keep: &[bool]) {
    let mut k = 0;
    v.retain(|_| {
        k += 1;
        keep[k - 1]
    });
}

fn relative_to_centre(env: &Environment, out: &mut Vec<Point>) {
    out.clear();
    let c = env.positions[0];
    out.extend(env.positions.iter().map(|&p| sub(p, c)));
}

impl MotifSearch {
    /// Finds the smaller of the two structures inside the larger one. The smaller is the motif, always a finite set of atoms whose cell is not used, and `swapped` is set when it is `b`. The cell of the larger structure is the periodic box (that of `b` when both have the same size, and the two cells must then agree when both are present); `periodic` of the result names that side. Labels pair atoms of the two structures, and target atoms whose label is not in the motif are never matched. Weights are rejected.
    pub fn align(&self, motif: &Structure, structure: &Structure) -> Result<MotifMatch> {
        let (la, lb, cell) = self.inputs(motif, structure)?;
        self.align_labelled(
            motif.positions(),
            &la,
            structure.positions(),
            &lb,
            cell,
            &mut MotifWorkspace::default(),
        )
    }

    /// `find_all_with` for the occurrences within `max_rmsd`, with matches kept apart when they share at most half of the motif's atoms.
    pub fn find_all(
        &self,
        motif: &Structure,
        structure: &Structure,
        max_rmsd: f64,
    ) -> Result<Vec<MotifMatch>> {
        self.find_all_with(motif, structure, Some(max_rmsd), None, DEFAULT_MAX_OVERLAP)
    }

    fn check_centres(&self, motif_len: usize) -> Result<()> {
        match self.centres.iter().flatten().find(|&&c| c >= motif_len) {
            Some(c) => Err(Error::InvalidParameter(format!(
                "centres index {c} is out of range for a motif of {motif_len} atoms"
            ))),
            None => Ok(()),
        }
    }

    fn inputs<'s>(
        &self,
        a: &'s Structure,
        b: &'s Structure,
    ) -> Result<(Vec<Label>, Vec<Label>, Option<&'s Cell>)> {
        reject_weights("MotifSearch", &[a, b])?;
        let (la, lb) = search_labels(a, b)?;
        Ok((la, lb, search_cell(a, b)?))
    }

    pub(crate) fn align_labelled<L: Eq + Hash + Clone + Debug>(
        &self,
        a: &[Point],
        a_labels: &[L],
        b: &[Point],
        b_labels: &[L],
        cell: Option<&Cell>,
        ws: &mut MotifWorkspace,
    ) -> Result<MotifMatch> {
        self.with_run(a, a_labels, b, b_labels, cell, |runs, swapped| {
            let mut best: Option<(&Run, Found)> = None;
            let mut only_grown = true;
            for run in runs {
                if let Some(found) = run.best_frame_match(ws)? {
                    only_grown &= run.motif.grown;
                    if best
                        .as_ref()
                        .is_none_or(|(_, b)| found.distance < b.distance)
                    {
                        best = Some((run, found));
                    }
                }
            }
            let (run, found) = match best {
                Some(best) if only_grown && !self.strict => match best_fallback(runs, ws)? {
                    Some(fb) if replaces(fb.1.distance, best.1.distance) => fb,
                    _ => best,
                },
                Some(best) => best,
                None => no_candidates(runs, ws)?,
            };
            run.finish(found, swapped)
        })
    }

    /// Every distinct occurrence of the smaller structure in the larger one. The best `n_per_centre` frame candidates of each centre are refined, and the match `align` returns is added, so the best result is never worse than `align`'s by more than 1e-9 max(d, 1). A match with the `permutation` and `inverted` of one from an earlier stage (another centre, the tight pass, the other basis, or the added `align` match) is dropped, or replaces it when its distance is lower by more than 1e-9 max(d, 1). Results are sorted by distance, then centre index, then rank; the ranks of one centre run from 0 without gaps. A result is dropped when its matched target atoms overlap an already kept one by more than `max_overlap` times the motif size; then `max_rmsd` and `top_k` are applied. At least one of the two filters is required; a `max_rmsd` of infinity keeps every match. When no frame candidate exists, a single result tagged `Source::Fallback` is returned (subject to the filters), or `Error::Degenerate` with `strict`; when only a basis grown to the first atom that defines a frame gives candidates, the fallback match is also added unless `strict` is set.
    pub fn find_all_with(
        &self,
        motif: &Structure,
        structure: &Structure,
        max_rmsd: Option<f64>,
        top_k: Option<usize>,
        max_overlap: f64,
    ) -> Result<Vec<MotifMatch>> {
        let (la, lb, cell) = self.inputs(motif, structure)?;
        self.find_all_labelled(
            motif.positions(),
            &la,
            structure.positions(),
            &lb,
            cell,
            max_rmsd,
            top_k,
            max_overlap,
            &mut MotifWorkspace::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_all_labelled<L: Eq + Hash + Clone + Debug>(
        &self,
        a: &[Point],
        a_labels: &[L],
        b: &[Point],
        b_labels: &[L],
        cell: Option<&Cell>,
        max_rmsd: Option<f64>,
        top_k: Option<usize>,
        max_overlap: f64,
        ws: &mut MotifWorkspace,
    ) -> Result<Vec<MotifMatch>> {
        if top_k == Some(0) {
            return Err(Error::InvalidParameter("top_k must be at least 1".into()));
        }
        if max_rmsd.is_none() && top_k.is_none() {
            return Err(Error::InvalidParameter(
                "find_all needs max_rmsd or top_k".into(),
            ));
        }
        if !(0.0..=1.0).contains(&max_overlap) {
            return Err(Error::InvalidParameter(format!(
                "max_overlap must lie in [0, 1], got {max_overlap}"
            )));
        }
        if max_rmsd.is_some_and(|r| r.is_nan() || r < 0.0) {
            return Err(Error::InvalidParameter(
                "max_rmsd must be a non-negative number".into(),
            ));
        }
        self.with_run(a, a_labels, b, b_labels, cell, |runs, swapped| {
            let run = &runs[0];
            let mut found: Vec<Found> = Vec::new();
            let mut ranks = vec![0u32; run.points.len()];
            let (mut any, mut only_grown) = (false, true);
            for r in runs {
                let had = r.refine_all(&mut found, &mut ranks, ws)?;
                any |= had;
                only_grown &= !had || r.motif.grown;
            }
            for r in runs {
                if let Some(mut f) = r.best_frame_match(ws)? {
                    f.source = Source::Frame {
                        rank: ranks[f.centre],
                    };
                    ranks[f.centre] += 1;
                    let n = found.len();
                    add_unless_repeat(&mut found, n, f);
                }
            }
            if !any {
                found.push(no_candidates(runs, ws)?.1);
            } else if only_grown && !self.strict {
                if let Some((_, f)) = best_fallback(runs, ws)? {
                    let n = found.len();
                    add_unless_repeat(&mut found, n, f);
                }
            }
            found.sort_by(|x, y| {
                x.distance
                    .total_cmp(&y.distance)
                    .then(x.centre.cmp(&y.centre))
                    .then(x.rank().cmp(&y.rank()))
            });
            let n_m = run.motif.centred.len();
            let limit = max_overlap * n_m as f64;
            let mut kept: Vec<(Found, Vec<u32>)> = Vec::new();
            for f in found {
                let mut atoms = f.permutation.clone();
                atoms.sort_unstable();
                let distinct = kept
                    .iter()
                    .all(|(_, other)| sorted_overlap(&atoms, other) as f64 <= limit);
                if distinct {
                    kept.push((f, atoms));
                }
            }
            let max_distance = max_rmsd.map(|r| r * (n_m as f64).sqrt());
            let mut kept: Vec<Found> = kept
                .into_iter()
                .map(|(f, _)| f)
                .filter(|f| max_distance.is_none_or(|m| f.distance <= m))
                .collect();
            if let Some(k) = top_k {
                kept.truncate(k);
            }
            close_rank_gaps(&mut kept);
            kept.into_iter().map(|f| run.finish(f, swapped)).collect()
        })
    }

    /// Runs `align` of one motif against many structures over a thread pool. Results are in input order and independent of the thread count; a failing structure gives `Error::Structure` with its index (the lowest failing one); errors of the motif itself are returned unwrapped and first. `distances_only` is rejected: a match has no lighter form.
    pub fn align_many(
        &self,
        motif: &Structure,
        structures: &[Structure],
        opts: &BatchOptions,
    ) -> Result<Vec<MotifMatch>> {
        if opts.distances_only {
            return Err(Error::InvalidParameter(
                "MotifSearch does not support distances_only".into(),
            ));
        }
        reject_weights("MotifSearch", &[motif])?;
        check_labelled(motif.positions(), motif.len())?;
        self.check_centres(motif.len())?;
        map_structures(
            structures,
            opts.threads,
            MotifWorkspace::default,
            |ws, structure| {
                let (la, lb, cell) = self.inputs(motif, structure)?;
                self.align_labelled(motif.positions(), &la, structure.positions(), &lb, cell, ws)
            },
        )
    }

    fn with_run<L: Eq + Hash + Clone + Debug, T>(
        &self,
        a: &[Point],
        a_labels: &[L],
        b: &[Point],
        b_labels: &[L],
        cell: Option<&Cell>,
        f: impl FnOnce(&[Run<'_>], bool) -> Result<T>,
    ) -> Result<T> {
        for (points, labels) in [(a, a_labels), (b, b_labels)] {
            if points.len() != labels.len() {
                return Err(Error::ShapeMismatch {
                    expected: points.len(),
                    found: labels.len(),
                });
            }
            if points.is_empty() {
                return Err(Error::Empty);
            }
            check_finite(points)?;
        }
        let swapped = b.len() < a.len();
        let ((motif_points, motif_labels), (points, labels)) = if swapped {
            ((b, b_labels), (a, a_labels))
        } else {
            ((a, a_labels), (b, b_labels))
        };
        for p in [motif_points, points] {
            let (centred, centroid) = centered(p);
            check_magnitude(&centred, &centroid)?;
        }
        let (motif_groups, target_groups) = paired(motif_labels, labels)?;
        let mut ids = vec![0u32; motif_points.len()];
        for (g, members) in motif_groups.iter().enumerate() {
            for &i in members {
                ids[i as usize] = g as u32;
            }
        }
        let mut target_ids = vec![0u32; points.len()];
        let mut n_ids = 0;
        for (g, members) in target_groups.iter().enumerate() {
            n_ids = g + 1;
            for &j in members {
                target_ids[j as usize] = g as u32;
            }
        }
        let counts: Vec<usize> = motif_groups.iter().map(|m| m.len()).collect();
        self.check_centres(motif_points.len())?;
        let centres: Vec<Option<usize>> = match &self.centres {
            None => vec![None],
            Some(centres) => centres.iter().map(|&c| Some(c)).collect(),
        };
        let runs: Vec<Run> = centres
            .into_iter()
            .map(|centre| {
                let (motif, central) = Motif::new(motif_points, self.k_ref, ids.clone(), centre);
                Run {
                    cfg: self,
                    central_id: motif.ids[central],
                    motif,
                    ref_groups: motif_groups.clone(),
                    counts: counts.clone(),
                    target_ids: target_ids.clone(),
                    n_ids,
                    points,
                    motif_points,
                    cell,
                }
            })
            .collect();
        f(&runs, swapped)
    }
}

impl Found {
    fn rank(&self) -> u32 {
        match self.source {
            Source::Frame { rank } => rank,
            _ => 0,
        }
    }
}

/// Renumbers the frame ranks of each centre to 0, 1, 2, ... in their existing order, so that dropped candidates leave no gaps.
fn close_rank_gaps(found: &mut [Found]) {
    let mut ranks: Vec<(usize, u32)> = found
        .iter()
        .filter_map(|f| match f.source {
            Source::Frame { rank } => Some((f.centre, rank)),
            _ => None,
        })
        .collect();
    ranks.sort_unstable();
    ranks.dedup();
    for f in found {
        if let Source::Frame { rank } = &mut f.source {
            let at = ranks
                .binary_search(&(f.centre, *rank))
                .expect("ranks holds every frame rank of found");
            *rank = (at - ranks.partition_point(|&(c, _)| c < f.centre)) as u32;
        }
    }
}

fn sorted_overlap(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

impl Run<'_> {
    fn finish(&self, found: Found, swapped: bool) -> Result<MotifMatch> {
        let mut unmatched: Vec<u32> = (0..self.points.len() as u32).collect();
        let mut matched = found.permutation.clone();
        matched.sort_unstable();
        unmatched.retain(|j| matched.binary_search(j).is_err());
        let s = if found.inverted { -1.0 } else { 1.0 };
        let (r, mc) = (&found.rotation, &found.matched_centroid);
        let translation = std::array::from_fn(|k| {
            self.motif.centroid[k] - s * (r[k][0] * mc[0] + r[k][1] * mc[1] + r[k][2] * mc[2])
        });
        let mut found = MotifMatch {
            distance: found.distance,
            rmsd: found.distance / (self.motif_points.len() as f64).sqrt(),
            max_deviation: 0.0,
            rotation: found.rotation,
            inverted: found.inverted,
            translation,
            matched_centroid: found.matched_centroid,
            permutation: found.permutation,
            unmatched,
            images: found.images,
            swapped,
            periodic: self.cell.map(|_| if swapped { Side::A } else { Side::B }),
            source: found.source,
        };
        found.max_deviation = found
            .matched_positions(self.points, self.cell)?
            .iter()
            .zip(self.motif_points)
            .map(|(m, r)| norm(sub(*m, *r)))
            .fold(0.0, f64::max);
        Ok(found)
    }

    /// The better of the refined plain-basis and extended-basis matches, or `None` when neither basis gives a frame candidate.
    fn best_frame_match(&self, ws: &mut MotifWorkspace) -> Result<Option<Found>> {
        let candidates = self.candidates(self.motif.plain_basis(), false, ws)?;
        let plain = if candidates.is_empty() {
            None
        } else {
            Some(self.refine(&candidates, ws)?)
        };
        let mut extended = None;
        if let Some(basis) = self.motif.extended_basis() {
            let candidates = self.candidates(basis, false, ws)?;
            if !candidates.is_empty() {
                extended = Some(self.refine(&candidates, ws)?);
            }
        }
        Ok(match (plain, extended) {
            (Some(p), Some(e)) if improves(e.distance, p.distance) => Some(e),
            (Some(p), _) => Some(p),
            (None, e) => e,
        })
    }

    /// Adds the `find_all` matches of this run to `found`. A match that repeats one of an earlier run, a wide-pass match that repeats a tight-pass one, and an extended-basis match that repeats any is dropped, or replaces the repeated match when `replaces` says so; returns whether there was a frame candidate.
    fn refine_all(
        &self,
        found: &mut Vec<Found>,
        ranks: &mut [u32],
        ws: &mut MotifWorkspace,
    ) -> Result<bool> {
        let start = found.len();
        let candidates = self.candidates(self.motif.plain_basis(), true, ws)?;
        let mut tight_end = start;
        for c in &candidates {
            let f = self.refine_one(c, ranks[c.centre], ws)?;
            ranks[c.centre] += 1;
            let scope = if c.wide { tight_end } else { start };
            add_unless_repeat(found, scope, f);
            if !c.wide {
                tight_end = found.len();
            }
        }
        let extended = match self.motif.extended_basis() {
            Some(basis) => self.candidates(basis, true, ws)?,
            None => Vec::new(),
        };
        for c in &extended {
            let f = self.refine_one(c, ranks[c.centre], ws)?;
            ranks[c.centre] += 1;
            add_unless_repeat(found, found.len(), f);
        }
        Ok(!(candidates.is_empty() && extended.is_empty()))
    }

    fn radius(&self, factor: f64) -> f64 {
        (factor + CUTOFF_SLACK) * self.motif.r_max
    }

    /// Radius of the second, wide scoring pass, clamped to what the cell holds; `None` when there is no such pass.
    fn wide_radius(&self) -> Option<f64> {
        let cf = self.cfg.cutoff_factor;
        if cf <= TIGHT_FACTOR {
            return None;
        }
        let r = self
            .radius(cf)
            .min(self.cell.map_or(f64::INFINITY, |c| c.max_radius()));
        (r > self.radius(TIGHT_FACTOR)).then_some(r)
    }

    /// Frame candidates of the tight pass (`cutoff_factor` at most `TIGHT_FACTOR`), or of the widened environments when it has none, followed by those of the wide pass.
    fn candidates(
        &self,
        basis: &[u32],
        per_centre: bool,
        ws: &mut MotifWorkspace,
    ) -> Result<Vec<Candidate>> {
        let tight = self.radius(self.cfg.cutoff_factor.min(TIGHT_FACTOR));
        let mut out = self.collect(basis, Some(tight), per_centre, false, ws)?;
        if out.is_empty() {
            out = self.collect(basis, None, per_centre, false, ws)?;
        }
        if let Some(r) = self.wide_radius() {
            out.extend(self.collect(basis, Some(r), per_centre, true, ws)?);
        }
        Ok(out)
    }

    /// Fills `env` with the atoms within `radius` of `centre` and returns its groups (motif labels first, in motif order), or `None` when the environment lacks atoms of a motif label. Without a radius the environment is widened to the cell (or everything) and keeps only the `n_m` atoms nearest the centre for each motif label.
    fn environment(
        &self,
        centre: usize,
        radius: Option<f64>,
        env: &mut Environment,
    ) -> Result<Option<Groups>> {
        let widen = radius.is_none();
        let radius = match (radius, self.cell) {
            (Some(r), _) => r,
            (None, Some(cell)) => cell.max_radius(),
            (None, None) => UNBOUNDED_RADIUS,
        };
        extract(self.points, centre, radius, self.cell, env)?;
        if widen {
            self.keep_nearest(env);
        }
        let n_labels = self.counts.len();
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_labels];
        let mut extra = vec![u32::MAX; self.n_ids];
        for (k, &j) in env.indices.iter().enumerate() {
            let id = self.target_ids[j as usize] as usize;
            let g = if id < n_labels {
                id
            } else {
                if extra[id] == u32::MAX {
                    extra[id] = members.len() as u32;
                    members.push(Vec::new());
                }
                extra[id] as usize
            };
            members[g].push(k as u32);
        }
        if members.iter().zip(&self.counts).any(|(m, &c)| m.len() < c) {
            return Ok(None);
        }
        Ok(Some(Groups::new(members, env.len())?))
    }

    fn keep_nearest(&self, env: &mut Environment) {
        let n_m = self.motif.centred.len();
        let n_labels = self.counts.len();
        let c = env.positions[0];
        let d2 = |i: usize| {
            let d = sub(env.positions[i], c);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let mut order: Vec<usize> = (1..env.len()).collect();
        order.sort_by(|&i, &j| d2(i).total_cmp(&d2(j)).then(i.cmp(&j)));
        let mut taken = vec![0usize; n_labels];
        let mut keep = vec![false; env.len()];
        keep[0] = true;
        for i in order {
            let g = self.target_ids[env.indices[i] as usize] as usize;
            if g < n_labels && taken[g] < n_m {
                taken[g] += 1;
                keep[i] = true;
            }
        }
        compact(&mut env.indices, &keep);
        compact(&mut env.positions, &keep);
        compact(&mut env.images, &keep);
    }

    /// Frame candidates of every target atom with the central label, best `n_frames` overall ordered by score, then centre index, then generation order.
    /// With `per_centre`, each centre instead keeps its own best `n_per_centre` candidates, listed by centre.
    fn collect(
        &self,
        basis: &[u32],
        radius: Option<f64>,
        per_centre: bool,
        wide: bool,
        ws: &mut MotifWorkspace,
    ) -> Result<Vec<Candidate>> {
        let mut top: Vec<Candidate> = Vec::new();
        let mut kept: Vec<Candidate> = Vec::new();
        let cap = if per_centre {
            self.cfg.n_per_centre
        } else {
            self.cfg.n_frames
        };
        for centre in 0..self.points.len() {
            if self.target_ids[centre] != self.central_id {
                continue;
            }
            ws.cached = None;
            let Some(env_groups) = self.environment(centre, radius, &mut ws.env)? else {
                continue;
            };
            self.score_environment(
                centre,
                basis,
                (radius, wide),
                &env_groups,
                cap,
                per_centre,
                ws,
                &mut top,
            )?;
            if per_centre {
                kept.append(&mut top);
            }
        }
        Ok(if per_centre { kept } else { top })
    }

    #[allow(clippy::too_many_arguments)]
    fn score_environment(
        &self,
        centre: usize,
        basis: &[u32],
        (radius, wide): (Option<f64>, bool),
        env_groups: &Groups,
        cap: usize,
        distinct: bool,
        ws: &mut MotifWorkspace,
        top: &mut Vec<Candidate>,
    ) -> Result<()> {
        let MotifWorkspace {
            env,
            cshda: cshda_ws,
            relative,
            rotated,
            env_ids,
            pairs,
            near,
            rotations,
            radii,
            #[cfg(test)]
            unpruned,
            ..
        } = ws;
        #[cfg(test)]
        let prune = !*unpruned;
        #[cfg(not(test))]
        let prune = true;
        relative_to_centre(env, relative);
        let motif = &self.motif;
        let full = prune && top.len() >= cap;
        if full && self.radially_excluded(relative, env_groups, radii, top[cap - 1].score) {
            return Ok(());
        }
        env_ids.clear();
        env_ids.resize(env.len(), 0);
        for (g, members) in env_groups.iter().enumerate() {
            for &i in members {
                env_ids[i as usize] = g as u32;
            }
        }
        near.clear();
        near.extend((1..env.len() as u32).filter(|&p| norm(relative[p as usize]) > MIN_RADIUS));
        self.rotations(basis, near, relative, env_ids, pairs, rotations);
        let mut sets: Vec<Vec<bool>> = Vec::new();
        for &(rotation, inverted) in rotations.iter() {
            let s = if inverted { -1.0 } else { 1.0 };
            rotate_into(rotated, &rotation, s, relative);
            let score = if prune && top.len() >= cap {
                match cshda::distance_below(
                    &motif.relative,
                    rotated,
                    &self.ref_groups,
                    env_groups,
                    cshda_ws,
                    top[cap - 1].score,
                )? {
                    Some(score) => score,
                    None => continue,
                }
            } else {
                cshda::distance(
                    &motif.relative,
                    rotated,
                    &self.ref_groups,
                    env_groups,
                    cshda_ws,
                )?
            };
            let at = top.partition_point(|c| c.score.total_cmp(&score).is_le());
            if at >= cap {
                continue;
            }
            if distinct {
                let mask = cshda_ws.matched_target();
                if let Some(e) = sets.iter().position(|m| m == mask) {
                    if e < at {
                        continue;
                    }
                    top.remove(e);
                    sets.remove(e);
                }
                let at = top.partition_point(|c| c.score.total_cmp(&score).is_le());
                sets.insert(at, mask.to_vec());
                sets.truncate(cap);
            }
            let at = top.partition_point(|c| c.score.total_cmp(&score).is_le());
            top.insert(
                at,
                Candidate {
                    radius,
                    wide,
                    score,
                    centre,
                    rotation,
                    inverted,
                },
            );
            top.truncate(cap);
        }
        Ok(())
    }

    /// Rotations about the centre keep radii, so every candidate of a centre scores at least the largest, over motif atoms, gap between its radius and the nearest radius of an environment atom of its label.
    fn radially_excluded(
        &self,
        relative: &[Point],
        env_groups: &Groups,
        radii: &mut Vec<f64>,
        threshold: f64,
    ) -> bool {
        radii.clear();
        radii.extend(relative.iter().map(|&p| norm(p)));
        let limit = threshold * (1.0 + 1e-9) + 1e-12;
        for (rm, tm) in self.ref_groups.iter().zip(env_groups.iter()) {
            for &i in rm {
                let a = self.motif.radii[i as usize];
                let gap = tm
                    .iter()
                    .map(|&j| (a - radii[j as usize]).abs())
                    .fold(f64::INFINITY, f64::min);
                if gap > limit {
                    return true;
                }
            }
        }
        false
    }

    fn rotations(
        &self,
        basis: &[u32],
        near: &[u32],
        relative: &[Point],
        env_ids: &[u32],
        pairs: &mut Vec<(f64, u32, u32)>,
        out: &mut Vec<(Rotation, bool)>,
    ) {
        let motif = &self.motif;
        let reference = RefBasis {
            relative: &motif.relative,
            ids: &motif.ids,
            basis,
            axis: motif.axis,
        };
        candidate_rotations(
            &reference,
            self.cfg.invert,
            PairLimits::UNBOUNDED,
            near,
            relative,
            env_ids,
            pairs,
            out,
        );
    }

    fn has_usable_basis(&self) -> bool {
        let m = &self.motif;
        m.axis.is_some()
            || m.basis.iter().any(|&i| {
                m.basis.iter().any(|&j| {
                    i != j && frame(m.relative[i as usize], m.relative[j as usize]).is_some()
                })
            })
    }

    fn found(
        &self,
        env: &Environment,
        local: &[u32],
        distance: f64,
        rotation: Rotation,
        inverted: bool,
        source: Source,
    ) -> Found {
        let positions: Vec<Point> = local.iter().map(|&l| env.positions[l as usize]).collect();
        Found {
            centre: env.indices[0] as usize,
            distance,
            rotation,
            inverted,
            permutation: local.iter().map(|&l| env.indices[l as usize]).collect(),
            matched_centroid: centroid(&positions),
            images: self
                .cell
                .map(|_| local.iter().map(|&l| env.images[l as usize]).collect()),
            source,
        }
    }

    /// Refines each candidate against its own environment. The environment is first moved by the candidate frame rotation onto the motif, so the refinement starts from the identity and its rotation is composed back afterwards. The best wide-pass match replaces the best tight-pass one only when it is lower by more than `REPLACE_MARGIN`.
    fn refine(&self, candidates: &[Candidate], ws: &mut MotifWorkspace) -> Result<Found> {
        let (mut tight, mut wide): (Option<Found>, Option<Found>) = (None, None);
        for (rank, c) in candidates.iter().enumerate() {
            let found = self.refine_one(c, rank as u32, ws)?;
            let best = if c.wide { &mut wide } else { &mut tight };
            if best.as_ref().is_none_or(|b| found.distance < b.distance) {
                *best = Some(found);
            }
        }
        match (tight, wide) {
            (Some(t), Some(w)) if replaces(w.distance, t.distance) => Ok(w),
            (Some(t), _) => Ok(t),
            (None, w) => w.ok_or_else(|| Error::Degenerate("no candidate could be refined".into())),
        }
    }

    fn refine_one(&self, c: &Candidate, rank: u32, ws: &mut MotifWorkspace) -> Result<Found> {
        let key = (c.centre, c.radius.map(f64::to_bits));
        if ws.cached != Some(key) {
            ws.cached = None;
            ws.env_groups = self.environment(c.centre, c.radius, &mut ws.env)?;
            ws.cached = ws.env_groups.is_some().then_some(key);
        }
        let Some(env_groups) = ws.env_groups.as_ref() else {
            return Err(Error::Degenerate(
                "a scored environment lost atoms of a motif label".into(),
            ));
        };
        relative_to_centre(&ws.env, &mut ws.relative);
        let s = if c.inverted { -1.0 } else { 1.0 };
        rotate_into(&mut ws.moved, &c.rotation, s, &ws.relative);
        for p in ws.moved.iter_mut() {
            *p = [
                p[0] + self.motif.offset[0],
                p[1] + self.motif.offset[1],
                p[2] + self.motif.offset[2],
            ];
        }
        let fit = iterate_sub_about(
            &self.motif.centred,
            &ws.moved,
            &self.ref_groups,
            env_groups,
            IDENTITY,
            false,
            Some([0.0; 3]),
            self.cfg.max_iter,
            &mut ws.sub,
        )?;
        Ok(self.found(
            &ws.env,
            &fit.permutation,
            fit.distance,
            matmul(&fit.rotation, &c.rotation),
            c.inverted,
            Source::Frame { rank },
        ))
    }

    /// Principal-axes starts of the motif against the widened environment of every centre.
    fn fallback(&self, ws: &mut MotifWorkspace) -> Result<Option<Found>> {
        let mut best: Option<Found> = None;
        for centre in 0..self.points.len() {
            if self.target_ids[centre] != self.central_id {
                continue;
            }
            ws.cached = None;
            let Some(env_groups) = self.environment(centre, None, &mut ws.env)? else {
                continue;
            };
            let (env_centred, _) = centered(&ws.env.positions);
            let mut starts = principal_axes(&self.motif.axes, &Axes::new(&env_centred));
            if self.cfg.invert {
                let proper = starts.clone();
                starts.extend(proper.into_iter().map(|s| Start {
                    inverted: true,
                    ..s
                }));
            }
            let (fit, _) = best_of_sub_starts(
                &self.motif.centred,
                &ws.env.positions,
                &self.ref_groups,
                &env_groups,
                &starts,
                self.cfg.max_iter,
                &mut ws.sub,
            )?;
            if best.as_ref().is_none_or(|b| fit.distance < b.distance) {
                best = Some(self.found(
                    &ws.env,
                    &fit.permutation,
                    fit.distance,
                    fit.rotation,
                    fit.inverted,
                    Source::Fallback,
                ));
            }
        }
        Ok(best)
    }
}

/// The principal-axes fallback of the run with the lowest distance (ties to the earlier one), or the `strict` error.
fn no_candidates<'r, 'a>(
    runs: &'r [Run<'a>],
    ws: &mut MotifWorkspace,
) -> Result<(&'r Run<'a>, Found)> {
    if runs[0].cfg.strict {
        let cause = if runs.iter().any(Run::has_usable_basis) {
            "no frame candidates: no target atom with the central label has a usable atom or atom pair of the motif labels around it"
        } else {
            "no frame candidates: the motif has no atom away from its central atom"
        };
        return Err(Error::Degenerate(cause.into()));
    }
    best_fallback(runs, ws)?
        .ok_or_else(|| Error::Degenerate("no target atom can serve as a centre".into()))
}

/// The principal-axes fallback of the run with the lowest distance (ties to the earlier one), or `None` when no target atom can serve as a centre.
fn best_fallback<'r, 'a>(
    runs: &'r [Run<'a>],
    ws: &mut MotifWorkspace,
) -> Result<Option<(&'r Run<'a>, Found)>> {
    let mut best: Option<(&Run, Found)> = None;
    for run in runs {
        if let Some(found) = run.fallback(ws)? {
            if best
                .as_ref()
                .is_none_or(|(_, b)| found.distance < b.distance)
            {
                best = Some((run, found));
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::random_rotation;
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

    fn random_points(rng: &mut ChaCha8Rng, n: usize, half: f64) -> Vec<Point> {
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-half..half)))
            .collect()
    }

    fn rms(a: &[Point], b: &[Point]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).powi(2)))
            .sum::<f64>()
            .sqrt()
    }

    /// Plants `motif` (moved by a random rotation, optional inversion and shift) at shuffled positions of a target whose other atoms come from `others`; returns the target, its labels and the target index of each motif atom.
    fn plant(
        rng: &mut ChaCha8Rng,
        motif: &[Point],
        motif_labels: &[u8],
        others: Vec<(Point, u8)>,
        s: f64,
        shift: Point,
    ) -> (Vec<Point>, Vec<u8>, Vec<u32>) {
        let moved = transform(motif, &random_rotation(rng), s, shift);
        let n = motif.len() + others.len();
        let mut slots: Vec<u32> = (0..n as u32).collect();
        slots.shuffle(rng);
        let mut target = vec![[0.0; 3]; n];
        let mut labels = vec![0u8; n];
        let mut planted = Vec::new();
        for (i, p) in moved.iter().enumerate() {
            let j = slots[i] as usize;
            target[j] = *p;
            labels[j] = motif_labels[i];
            planted.push(slots[i]);
        }
        for (k, (p, l)) in others.into_iter().enumerate() {
            let j = slots[motif.len() + k] as usize;
            target[j] = p;
            labels[j] = l;
        }
        (target, labels, planted)
    }

    fn far_atoms(rng: &mut ChaCha8Rng, n: usize, centre: Point, labels: &[u8]) -> Vec<(Point, u8)> {
        let mut out = Vec::new();
        while out.len() < n {
            let p: Point = std::array::from_fn(|k| rng.gen_range(-6.0..6.0) + centre[k]);
            let d = norm(sub(p, centre));
            if d > 2.5 {
                out.push((p, labels[rng.gen_range(0..labels.len())]));
            }
        }
        out
    }

    fn two_label_motif(rng: &mut ChaCha8Rng) -> (Vec<Point>, Vec<u8>) {
        (
            random_points(rng, 8, 1.2),
            vec![b'A', b'B', b'A', b'B', b'A', b'B', b'A', b'B'],
        )
    }

    /// A dense one-label host where wide scoring gives wrong frames lower scores than the planted one.
    fn crowded_case(seed: u64) -> (Vec<Point>, Vec<u8>, Vec<Point>, Vec<u8>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let motif = random_points(&mut rng, 5, 1.0);
        let ml = vec![b'A'; 5];
        let mut others = Vec::new();
        while others.len() < 45 {
            let p: Point = std::array::from_fn(|_| rng.gen_range(-2.6..2.6));
            if norm(p) > 0.9 {
                others.push((p, b'A'));
            }
        }
        let (mut host, hl, _) = plant(&mut rng, &motif, &ml, others, 1.0, [0.0; 3]);
        host.iter_mut()
            .for_each(|p| *p = p.map(|x| x + rng.gen_range(-0.15..0.15)));
        (motif, ml, host, hl)
    }

    fn distance_at(factor: f64, case: &(Vec<Point>, Vec<u8>, Vec<Point>, Vec<u8>)) -> f64 {
        MotifSearch::new()
            .with_cutoff_factor(factor)
            .unwrap()
            .align_labelled(
                &case.0,
                &case.1,
                &case.2,
                &case.3,
                None,
                &mut MotifWorkspace::default(),
            )
            .unwrap()
            .distance
    }

    #[test]
    fn wide_pass_does_not_lose_the_tight_match() {
        for seed in [75, 1017, 2937, 2987] {
            let case = crowded_case(seed);
            let (tight, wide) = (distance_at(1.2, &case), distance_at(1.5, &case));
            assert!(wide <= tight + 1e-9, "seed {seed}: {wide} > {tight}");
        }
    }

    fn sorted_complement(n: usize, taken: &[u32]) -> Vec<u32> {
        (0..n as u32).filter(|i| !taken.contains(i)).collect()
    }

    #[test]
    fn pruned_candidates_match_unpruned() {
        let mut rng = ChaCha8Rng::seed_from_u64(604);
        let search = MotifSearch::new().with_invert(true);
        for case in 0..24 {
            let (motif, ml, host, hl) = if case % 3 == 0 {
                let lattice = |rng: &mut ChaCha8Rng, n: usize| -> Vec<Point> {
                    (0..n)
                        .map(|_| std::array::from_fn(|_| rng.gen_range(-2..=2) as f64))
                        .collect()
                };
                let labels = |n: usize| -> Vec<u8> { (0..n).map(|i| b"AAB"[i % 3]).collect() };
                (
                    lattice(&mut rng, 6),
                    labels(6),
                    lattice(&mut rng, 40),
                    labels(40),
                )
            } else {
                let (motif, ml) = two_label_motif(&mut rng);
                let others = far_atoms(&mut rng, 40, [0.0; 3], b"ABC");
                let (mut host, hl, _) = plant(&mut rng, &motif, &ml, others, 1.0, [0.0; 3]);
                if case % 3 == 2 {
                    host.iter_mut()
                        .for_each(|p| *p = p.map(|x| x + rng.gen_range(-0.1..0.1)));
                }
                (motif, ml, host, hl)
            };
            for per_centre in [false, true] {
                let collect = |unpruned: bool| {
                    let mut ws = MotifWorkspace {
                        unpruned,
                        ..MotifWorkspace::default()
                    };
                    search
                        .with_run(&motif, &ml, &host, &hl, None, |runs, _| {
                            runs[0].candidates(runs[0].motif.plain_basis(), per_centre, &mut ws)
                        })
                        .unwrap()
                };
                let (pruned, full) = (collect(false), collect(true));
                assert_eq!(pruned.len(), full.len(), "case {case}");
                for (p, q) in pruned.iter().zip(&full) {
                    assert_eq!(p.score, q.score, "case {case}");
                    assert_eq!(p.centre, q.centre, "case {case}");
                    assert_eq!(p.rotation, q.rotation, "case {case}");
                    assert_eq!(p.inverted, q.inverted, "case {case}");
                }
            }
        }
    }

    #[test]
    fn finds_planted_motif_in_cluster() {
        let mut rng = ChaCha8Rng::seed_from_u64(401);
        let search = MotifSearch::new().with_invert(true);
        for s in [1.0, -1.0] {
            let (motif, ml) = two_label_motif(&mut rng);
            let centre = [0.5, -1.0, 2.0];
            let others = far_atoms(&mut rng, 52, centre, b"ABC");
            let (target, tl, planted) = plant(&mut rng, &motif, &ml, others, s, centre);
            let result = search
                .align_labelled(
                    &motif,
                    &ml,
                    &target,
                    &tl,
                    None,
                    &mut MotifWorkspace::default(),
                )
                .unwrap();
            assert!(result.distance < 1e-8, "{}", result.distance);
            assert_eq!(result.permutation, planted);
            assert_eq!(result.unmatched, sorted_complement(60, &planted));
            assert_eq!(result.inverted, s < 0.0);
            assert!(!result.swapped && result.images.is_none());
            assert!(matches!(result.source, Source::Frame { .. }));
            let placed = result.matched_positions(&target, None).unwrap();
            assert!(rms(&placed, &motif) < 1e-8);
        }
    }

    #[test]
    fn finds_motif_with_missing_atoms_anywhere() {
        let mut rng = ChaCha8Rng::seed_from_u64(402);
        let motif = random_points(&mut rng, 4, 1.0);
        let ml = vec![b'o'; 4];
        let search = MotifSearch::new();
        for at in 0..=4 {
            let moved = transform(&motif, &random_rotation(&mut rng), 1.0, [1.0, 2.0, 3.0]);
            let mut target = moved.clone();
            let mut labels = vec![b'o'; 4];
            target.insert(at, [1.3, 2.4, 2.5]);
            labels.insert(at, b'o');
            let planted: Vec<u32> = (0..5u32).filter(|&i| i as usize != at).collect();
            let result = search
                .align_labelled(
                    &motif,
                    &ml,
                    &target,
                    &labels,
                    None,
                    &mut MotifWorkspace::default(),
                )
                .unwrap();
            assert!(result.distance < 1e-8, "at {at}: {}", result.distance);
            assert_eq!(result.permutation, planted);
            assert_eq!(result.unmatched, vec![at as u32]);
        }
    }

    fn wrap(cell: &Cell, p: Point) -> Point {
        let l = cell.lattice();
        let mut frac = [0.0; 3];
        let (a, b, c) = (l[0], l[1], l[2]);
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        let cols = [
            [
                (b[1] * c[2] - b[2] * c[1]) / det,
                (a[2] * c[1] - a[1] * c[2]) / det,
                (a[1] * b[2] - a[2] * b[1]) / det,
            ],
            [
                (b[2] * c[0] - b[0] * c[2]) / det,
                (a[0] * c[2] - a[2] * c[0]) / det,
                (a[2] * b[0] - a[0] * b[2]) / det,
            ],
            [
                (b[0] * c[1] - b[1] * c[0]) / det,
                (a[1] * c[0] - a[0] * c[1]) / det,
                (a[0] * b[1] - a[1] * b[0]) / det,
            ],
        ];
        for (k, f) in frac.iter_mut().enumerate() {
            *f = cols[0][k] * p[0] + cols[1][k] * p[1] + cols[2][k] * p[2];
            *f -= f.floor();
        }
        std::array::from_fn(|k| (0..3).map(|a| frac[a] * l[a][k]).sum())
    }

    fn periodic_case(lattice: [[f64; 3]; 3], seed: u64, s: f64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let cell = Cell::new(lattice).unwrap();
        let (motif, ml) = two_label_motif(&mut rng);
        let moved = transform(&motif, &random_rotation(&mut rng), s, [0.0; 3]);
        let mut slots: Vec<u32> = (0..40).collect();
        slots.shuffle(&mut rng);
        let mut target = vec![[0.0; 3]; 40];
        let mut tl = vec![b'C'; 40];
        for (i, p) in moved.iter().enumerate() {
            let j = slots[i] as usize;
            target[j] = wrap(&cell, *p);
            tl[j] = ml[i];
        }
        for &j in &slots[8..] {
            let q = loop {
                let p: Point = std::array::from_fn(|_| rng.gen_range(0.0..1.0));
                let l = cell.lattice();
                let q: Point = std::array::from_fn(|k| (0..3).map(|a| p[a] * l[a][k]).sum());
                if norm(cell.min_image(q).0) > 3.5 {
                    break q;
                }
            };
            target[j as usize] = q;
            tl[j as usize] = b"ABC"[rng.gen_range(0..3)];
        }
        let planted: Vec<u32> = slots[..8].to_vec();
        let result = MotifSearch::new()
            .with_invert(true)
            .align_labelled(
                &motif,
                &ml,
                &target,
                &tl,
                Some(&cell),
                &mut MotifWorkspace::default(),
            )
            .unwrap();
        assert!(result.distance < 1e-8, "{}", result.distance);
        assert_eq!(result.permutation, planted);
        assert!(result.images.as_ref().unwrap().iter().any(|i| *i != [0; 3]));
        let placed = result.matched_positions(&target, Some(&cell)).unwrap();
        assert!(rms(&placed, &motif) < 1e-8, "{}", rms(&placed, &motif));
        assert!(result.apply(&target).is_err());
        let boxed_first = MotifSearch::new()
            .with_invert(true)
            .align_labelled(
                &target,
                &tl,
                &motif,
                &ml,
                Some(&cell),
                &mut MotifWorkspace::default(),
            )
            .unwrap();
        assert!(boxed_first.swapped);
        assert!((boxed_first.distance - result.distance).abs() < 1e-8);
        assert_eq!(boxed_first.permutation, planted);
        assert_eq!(boxed_first.images, result.images);

        let search = MotifSearch::new().with_invert(true);
        let motif_s = Structure::new(&motif).with_labels(&ml).unwrap();
        let target_s = Structure::new(&target)
            .with_labels(&tl)
            .unwrap()
            .with_cell(cell.clone());
        let by_structure = search.align(&motif_s, &target_s).unwrap();
        assert_eq!(by_structure, result);
        assert_eq!(by_structure.periodic(), Some(Side::B));
        assert!(by_structure.max_deviation() < 1e-8);
        let tiny = Cell::new([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
        let motif_in_cell = motif_s.with_cell(tiny);
        assert_eq!(
            search.align(&motif_in_cell, &target_s).unwrap(),
            by_structure
        );
        let boxed_first = search.align(&target_s, &motif_in_cell).unwrap();
        assert_eq!(boxed_first.periodic(), Some(Side::A));
    }

    #[test]
    fn finds_motif_across_periodic_boundary() {
        periodic_case(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            403,
            1.0,
        );
        periodic_case(
            [[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [2.0, 1.5, 11.0]],
            404,
            1.0,
        );
        periodic_case(
            [[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [2.0, 1.5, 11.0]],
            405,
            -1.0,
        );
    }

    #[test]
    fn larger_first_sets_swapped() {
        let mut rng = ChaCha8Rng::seed_from_u64(406);
        let (motif, ml) = two_label_motif(&mut rng);
        let others = far_atoms(&mut rng, 30, [0.0; 3], b"ABC");
        let (target, tl, planted) = plant(&mut rng, &motif, &ml, others, 1.0, [0.0; 3]);
        let search = MotifSearch::new();
        let mut ws = MotifWorkspace::default();
        let straight = search
            .align_labelled(&motif, &ml, &target, &tl, None, &mut ws)
            .unwrap();
        let flipped = search
            .align_labelled(&target, &tl, &motif, &ml, None, &mut ws)
            .unwrap();
        assert!(flipped.swapped && !straight.swapped);
        assert!(flipped.distance < 1e-8);
        assert_eq!(flipped.permutation, planted);
        assert!((flipped.distance - straight.distance).abs() < 1e-8);
    }

    #[test]
    fn rejects_missing_labels_and_small_cells() {
        let mut rng = ChaCha8Rng::seed_from_u64(408);
        let (motif, ml) = two_label_motif(&mut rng);
        let big = random_points(&mut rng, 20, 3.0);
        let search = MotifSearch::new();
        let mut ws = MotifWorkspace::default();
        let only_a = vec![b'A'; 20];
        assert!(matches!(
            search.align_labelled(&motif, &ml, &big, &only_a, None, &mut ws),
            Err(Error::InvalidGroups(_))
        ));
        let mixed: Vec<u8> = (0..20)
            .map(|i| if i % 2 == 0 { b'A' } else { b'B' })
            .collect();
        let tiny = Cell::new([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]).unwrap();
        assert!(matches!(
            search.align_labelled(&motif, &ml, &big, &mixed, Some(&tiny), &mut ws),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn finds_planted_collinear_motifs_with_frame_source() {
        let diatomic = (vec![[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]], vec![b'A', b'B']);
        let triatomic = (
            vec![[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
            vec![b'B', b'A', b'C'],
        );
        let search = MotifSearch::new();
        for (motif, ml) in [diatomic, triatomic] {
            for seed in 0..50u64 {
                let mut rng = ChaCha8Rng::seed_from_u64(900 + seed);
                let centre = [0.5, -1.0, 2.0];
                let others = far_atoms(&mut rng, 40, centre, b"ABC");
                let s = if seed % 2 == 0 { 1.0 } else { -1.0 };
                let (target, tl, planted) = plant(&mut rng, &motif, &ml, others, s, centre);
                let result = search
                    .align_labelled(
                        &motif,
                        &ml,
                        &target,
                        &tl,
                        None,
                        &mut MotifWorkspace::default(),
                    )
                    .unwrap();
                assert!(result.distance < 1e-8, "seed {seed}: {}", result.distance);
                assert_eq!(result.permutation, planted, "seed {seed}");
                assert!(matches!(result.source, Source::Frame { .. }), "seed {seed}");
                let placed = result.matched_positions(&target, None).unwrap();
                assert!(rms(&placed, &motif) < 1e-8, "seed {seed}");
            }
        }
    }

    #[test]
    fn single_atom_motif_falls_back_visibly_or_strict_errors() {
        let mut rng = ChaCha8Rng::seed_from_u64(409);
        let single = vec![[0.0; 3]];
        let sl = vec![b'A'];
        let others = far_atoms(&mut rng, 10, [0.0; 3], b"A");
        let (target, tl, _) = plant(&mut rng, &single, &sl, others, 1.0, [1.0, 1.0, 1.0]);
        let lax = MotifSearch::new()
            .align_labelled(
                &single,
                &sl,
                &target,
                &tl,
                None,
                &mut MotifWorkspace::default(),
            )
            .unwrap();
        assert_eq!(lax.source, Source::Fallback);
        let strict = MotifSearch::new().with_strict(true).align_labelled(
            &single,
            &sl,
            &target,
            &tl,
            None,
            &mut MotifWorkspace::default(),
        );
        assert!(matches!(strict, Err(Error::Degenerate(_))));
    }

    #[test]
    fn refines_through_dense_one_sided_environment() {
        let search = MotifSearch::new();
        for seed in 0..30u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(500 + seed);
            let (motif, ml) = two_label_motif(&mut rng);
            let (centred, _) = centered(&motif);
            let central = central_atom(&centred);
            let r_max = motif
                .iter()
                .map(|&p| norm(sub(p, motif[central])))
                .fold(0.0, f64::max);
            let mut others: Vec<(Point, u8)> = Vec::new();
            while others.len() < 12 {
                let p: Point = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
                let q = [
                    motif[central][0] + 0.3 * r_max + p[0].abs() * 0.8 * r_max,
                    motif[central][1] + p[1] * r_max,
                    motif[central][2] + p[2] * r_max,
                ];
                let inside = norm(sub(q, motif[central])) <= 1.15 * r_max;
                let clear = motif.iter().all(|&m| norm(sub(q, m)) > 0.3);
                if inside && clear {
                    others.push((q, b"AB"[rng.gen_range(0..2)]));
                }
            }
            others.extend(far_atoms(&mut rng, 20, motif[central], b"ABC"));
            let rotation = random_rotation(&mut rng);
            let moved_motif = transform(&motif, &rotation, 1.0, [0.0; 3]);
            let moved_others: Vec<(Point, u8)> = others
                .iter()
                .map(|(p, l)| (transform(&[*p], &rotation, 1.0, [0.0; 3])[0], *l))
                .collect();
            let (target, tl, planted) =
                plant(&mut rng, &moved_motif, &ml, moved_others, 1.0, [0.0; 3]);
            let result = search
                .align_labelled(
                    &motif,
                    &ml,
                    &target,
                    &tl,
                    None,
                    &mut MotifWorkspace::default(),
                )
                .unwrap();
            assert!(result.distance < 1e-8, "seed {seed}: {}", result.distance);
            assert_eq!(result.permutation, planted, "seed {seed}");
        }
    }

    #[test]
    fn identical_occurrences_resolve_to_the_lower_centre() {
        let motif: Vec<Point> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ];
        let ml = vec![b'A'; 4];
        let mut target = motif.clone();
        target.extend(motif.iter().map(|p| [p[0] + 16.0, p[1], p[2]]));
        let tl = vec![b'A'; 8];
        let result = MotifSearch::new()
            .align_labelled(
                &motif,
                &ml,
                &target,
                &tl,
                None,
                &mut MotifWorkspace::default(),
            )
            .unwrap();
        assert_eq!(result.permutation, vec![0, 1, 2, 3]);
        assert_eq!(result.unmatched, vec![4, 5, 6, 7]);
    }

    #[test]
    fn rejects_bad_settings() {
        let g = MotifSearch::new;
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
            g().with_n_per_centre(0),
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
            .unwrap()
            .with_n_per_centre(1)
            .unwrap()
            .with_invert(false);
        assert_eq!(
            (
                ok.k_ref(),
                ok.cutoff_factor(),
                ok.n_frames(),
                ok.n_per_centre(),
                ok.invert()
            ),
            (2, 1.0, 1, 1, false)
        );
        let d = g();
        assert_eq!(
            (
                d.invert(),
                d.k_ref(),
                d.cutoff_factor(),
                d.n_frames(),
                d.n_per_centre(),
                d.max_iter(),
                d.strict()
            ),
            (false, 4, 1.5, 8, 8, 50, false)
        );
    }

    #[test]
    fn find_all_recovers_three_planted_copies() {
        let mut rng = ChaCha8Rng::seed_from_u64(601);
        let (motif, ml) = two_label_motif(&mut rng);
        let mut target = Vec::new();
        let mut tl = Vec::new();
        for shift in [[0.0; 3], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]] {
            target.extend(transform(&motif, &random_rotation(&mut rng), 1.0, shift));
            tl.extend(ml.iter().copied());
            for (p, l) in far_atoms(&mut rng, 32, shift, b"ABC") {
                target.push(p);
                tl.push(l);
            }
        }
        assert_eq!(target.len(), 120);
        let found = MotifSearch::new()
            .find_all_labelled(
                &motif,
                &ml,
                &target,
                &tl,
                None,
                Some(1e-6),
                None,
                0.5,
                &mut MotifWorkspace::default(),
            )
            .unwrap();
        let mut got: Vec<Vec<u32>> = found.iter().map(|f| f.permutation.clone()).collect();
        got.sort();
        let expected: Vec<Vec<u32>> = (0..3u32).map(|c| (c * 40..c * 40 + 8).collect()).collect();
        assert_eq!(got, expected);
        assert!(found.windows(2).all(|w| w[0].distance <= w[1].distance));
    }

    #[test]
    fn find_all_symmetric_partial_motif_shares_centre() {
        let motif: Vec<Point> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut target = vec![[0.0; 3]];
        for axis in 0..3 {
            for sign in [1.0, -1.0] {
                let mut p = [0.0; 3];
                p[axis] = sign;
                target.push(p);
            }
        }
        let (ml, tl) = (vec![b'A'; 4], vec![b'A'; 7]);
        let search = |max_overlap| {
            let found = MotifSearch::new()
                .find_all_labelled(
                    &motif,
                    &ml,
                    &target,
                    &tl,
                    None,
                    Some(1e-6),
                    None,
                    max_overlap,
                    &mut MotifWorkspace::default(),
                )
                .unwrap();
            let mut sets: Vec<Vec<u32>> = found
                .iter()
                .map(|f| {
                    let mut s = f.permutation.clone();
                    s.sort_unstable();
                    s
                })
                .collect();
            sets.sort();
            sets.dedup();
            assert_eq!(sets.len(), found.len());
            assert!(sets.iter().all(|s| s[0] == 0));
            found.len()
        };
        assert_eq!(search(0.75), 8);
        assert_eq!(search(0.5), 4);
    }

    #[test]
    fn find_all_requires_a_filter() {
        let motif: Vec<Point> = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let ml = vec![b'A'; 3];
        let target = motif.clone();
        let call = |max_rmsd, top_k, overlap| {
            MotifSearch::new().find_all_labelled(
                &motif,
                &ml,
                &target,
                &ml,
                None,
                max_rmsd,
                top_k,
                overlap,
                &mut MotifWorkspace::default(),
            )
        };
        assert!(matches!(
            call(None, None, 0.5),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            call(None, Some(1), 1.5),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            call(None, Some(0), 0.5),
            Err(Error::InvalidParameter(_))
        ));
        assert_eq!(call(None, Some(1), 0.5).unwrap().len(), 1);
        for bad in [f64::NAN, -1.0] {
            assert!(matches!(
                call(Some(bad), None, 0.5),
                Err(Error::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn align_many_is_thread_independent() {
        let mut rng = ChaCha8Rng::seed_from_u64(602);
        let (motif, ml) = two_label_motif(&mut rng);
        let cell = Cell::new([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).unwrap();
        let mut owned: Vec<(Vec<Point>, Vec<u8>)> = Vec::new();
        for (k, n_others) in [10, 40, 25, 60, 15].into_iter().enumerate() {
            let others = far_atoms(&mut rng, n_others, [0.0; 3], b"ABC");
            let (mut t, l, _) = plant(&mut rng, &motif, &ml, others, 1.0, [0.0; 3]);
            if k == 2 {
                t.iter_mut().for_each(|p| *p = wrap(&cell, *p));
            }
            owned.push((t, l));
        }
        let m = Structure::new(&motif).with_labels(&ml).unwrap();
        let structures: Vec<Structure> = owned
            .iter()
            .enumerate()
            .map(|(k, (t, l))| {
                let s = Structure::new(t).with_labels(l).unwrap();
                if k == 2 {
                    s.with_cell(cell.clone())
                } else {
                    s
                }
            })
            .collect();
        let opts = |threads| BatchOptions {
            threads,
            ..Default::default()
        };
        let search = MotifSearch::new();
        let one = search.align_many(&m, &structures, &opts(Some(1))).unwrap();
        let four = search.align_many(&m, &structures, &opts(Some(4))).unwrap();
        let default = search.align_many(&m, &structures, &opts(None)).unwrap();
        assert_eq!(one, four);
        assert_eq!(one, default);
        assert!(one[2].images.is_some() && one[0].images.is_none());
        for (r, s) in one.iter().zip(&structures) {
            assert_eq!(*r, search.align(&m, s).unwrap());
        }
        let only_a = vec![b'A'; owned[1].0.len()];
        let mut bad = structures.clone();
        bad[1] = Structure::new(&owned[1].0).with_labels(&only_a).unwrap();
        for threads in [Some(1), Some(4), None] {
            match search.align_many(&m, &bad, &opts(threads)) {
                Err(Error::Structure { index: 1, error }) => {
                    assert!(matches!(*error, Error::InvalidGroups(_)));
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let far = [[1e160, 0.0, 0.0], [0.0; 3]];
        let far = Structure::new(&far).with_labels(&ml[..2]).unwrap();
        assert_eq!(
            search.align_many(&far, &[], &opts(None)),
            Err(Error::OutOfRange)
        );
        let misplaced = MotifSearch::new().with_centres(vec![99]).unwrap();
        assert!(matches!(
            misplaced.align_many(&m, &[], &opts(None)),
            Err(Error::InvalidParameter(_))
        ));
        let distances_only = BatchOptions {
            distances_only: true,
            ..Default::default()
        };
        assert!(matches!(
            search.align_many(&m, &structures, &distances_only),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn rejects_weights_naming_the_search() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let w = [1.0; 4];
        let plain = Structure::new(&pts);
        let weighted = Structure::new(&pts).with_weights(&w).unwrap();
        let search = MotifSearch::new();
        for (a, b) in [(&weighted, &plain), (&plain, &weighted)] {
            match search.align(a, b) {
                Err(Error::InvalidParameter(msg)) => assert!(msg.contains("MotifSearch"), "{msg}"),
                other => panic!("unexpected {other:?}"),
            }
        }
        let opts = BatchOptions::default();
        assert!(matches!(
            search.align_many(&weighted, std::slice::from_ref(&plain), &opts),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            search.align_many(&plain, &[weighted], &opts),
            Err(Error::Structure { index: 0, .. })
        ));
    }

    #[test]
    fn equal_sizes_with_disagreeing_cells_raise() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let cubic = |w: f64| Cell::new([[w, 0.0, 0.0], [0.0, w, 0.0], [0.0, 0.0, w]]).unwrap();
        let a = Structure::new(&pts).with_cell(cubic(10.0));
        let b = Structure::new(&pts).with_cell(cubic(12.0));
        match MotifSearch::new().align(&a, &b) {
            Err(Error::InvalidParameter(msg)) => assert!(msg.contains("cells disagree"), "{msg}"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn equal_sizes_with_a_cell_only_on_a_raise() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let cell = Cell::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
        let a = Structure::new(&pts).with_cell(cell);
        let b = Structure::new(&pts);
        match MotifSearch::new().align(&a, &b) {
            Err(Error::InvalidParameter(msg)) => assert!(msg.contains("cell of b"), "{msg}"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn max_deviation_is_the_largest_matched_deviation() {
        let mut rng = ChaCha8Rng::seed_from_u64(603);
        let (motif, ml) = two_label_motif(&mut rng);
        let others = far_atoms(&mut rng, 30, [0.0; 3], b"ABC");
        let (mut target, tl, _) = plant(&mut rng, &motif, &ml, others, 1.0, [0.0; 3]);
        for p in &mut target {
            *p = std::array::from_fn(|k| p[k] + rng.gen_range(-0.04..0.04));
        }
        let found = MotifSearch::new()
            .align(
                &Structure::new(&motif).with_labels(&ml).unwrap(),
                &Structure::new(&target).with_labels(&tl).unwrap(),
            )
            .unwrap();
        let placed = found.matched_positions(&target, None).unwrap();
        let worst = placed
            .iter()
            .zip(&motif)
            .map(|(p, r)| norm(sub(*p, *r)))
            .fold(0.0, f64::max);
        assert!(worst > 1e-3);
        assert!((found.max_deviation() - worst).abs() < 1e-12);
        let distance = rms(&placed, &motif);
        assert!((found.distance() - distance).abs() < 1e-9);
        assert!((found.rmsd() - distance / (motif.len() as f64).sqrt()).abs() < 1e-9);
        assert!(found.max_deviation() <= found.distance());
        assert_eq!(found.periodic(), None);
    }

    #[test]
    fn bent_line_motif_among_distractors_gets_a_frame() {
        let motif: Vec<Point> = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
            [1.0, 0.0, 2.2],
            [-1.0, 0.0, -2.2],
        ];
        let r = crate::rotation::from_euler_zyz(0.4, 1.1, -0.7);
        let mut target = transform(&motif, &r, 1.0, [3.0, 1.0, -2.0]);
        target.extend([
            [4.5, 1.0, -2.0],
            [3.0, 2.6, -2.5],
            [1.8, 0.2, -1.0],
            [3.5, -0.5, -3.0],
            [2.0, 2.0, 0.0],
            [4.0, 0.0, 0.0],
        ]);
        let found = MotifSearch::new()
            .with_strict(true)
            .align(&Structure::new(&motif), &Structure::new(&target))
            .unwrap();
        assert!(matches!(found.source, Source::Frame { .. }));
        assert!(found.distance < 1e-9, "{}", found.distance);
        assert_eq!(found.permutation, (0..7).collect::<Vec<u32>>());
    }

    #[test]
    fn find_all_keeps_the_better_periodic_image_of_a_repeat() {
        let motif = [
            [2.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let target = [
            [5.2, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [6.0, 6.0, 6.0],
        ];
        let cell = Cell::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).unwrap();
        let m = Structure::new(&motif)
            .with_labels(&["A", "B", "C", "D"])
            .unwrap();
        let t = Structure::new(&target)
            .with_labels(&["A", "B", "C", "D", "X"])
            .unwrap()
            .with_cell(cell);
        let search = MotifSearch::new()
            .with_cutoff_factor(2.2)
            .unwrap()
            .with_centres(vec![0, 1])
            .unwrap();
        let best = search.align(&m, &t).unwrap();
        let all = search.find_all(&m, &t, 1.5).unwrap();
        assert_eq!(all.len(), 1);
        assert!((all[0].distance - best.distance).abs() < 1e-9 * best.distance.max(1.0));
        assert_eq!(all[0].images, best.images);
    }

    #[test]
    fn find_all_best_is_never_worse_than_align() {
        let side = 6.289659866937542;
        let target = [
            [3.77894075686393, 0.33669350066230136, 3.8145289407396157],
            [1.8804860172875304, 0.41433159915856727, 2.8134397035418375],
            [5.030119354407832, 5.4082335663918935, 4.721294423902097],
            [0.8547987802400481, 0.5960819879769822, 0.9549877288436425],
            [0.15129544025660993, 5.593369263069767, 0.7829565532924379],
            [3.5496806592607135, 4.398955575111041, 3.6981483268383775],
        ];
        let motif = [
            [
                -0.4287656237272771,
                0.04507859832753371,
                -0.36187820020856126,
            ],
            [0.6097274943333088, 1.1380105127794578, 1.4574236888002712],
            [0.4363686023149898, 1.5023534677592014, 0.12582378778613323],
        ];
        let cell = Cell::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).unwrap();
        let (m, t) = (
            Structure::new(&motif),
            Structure::new(&target).with_cell(cell),
        );
        let search = MotifSearch::new().with_cutoff_factor(1.2).unwrap();
        let best = search.align(&m, &t).unwrap();
        let all = search.find_all_with(&m, &t, None, Some(50), 1.0).unwrap();
        assert!(all[0].distance <= best.distance + 1e-9 * best.distance.max(1.0));
        assert!(all
            .iter()
            .any(|f| f.permutation == best.permutation && f.inverted == best.inverted));
    }
}
