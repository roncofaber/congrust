use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use crate::alignment::Source;
use crate::batch::{map_structures, BatchOptions};
use crate::blocks::cell::Cell;
use crate::blocks::clique::{search_cliques, Graph, Prune, SearchOutcome};
use crate::blocks::environment::{extract, Environment};
use crate::blocks::frames::{basis_len, frame, improves};
use crate::blocks::geometry::{centroid, check_labeled, norm, sub};
use crate::blocks::groups::Groups;
use crate::blocks::kabsch::fit_centered;
use crate::blocks::refine::{rotate_into, Start};
use crate::blocks::refine_common::{best_of, iterate, CommonFit, CommonWorkspace};
use crate::blocks::rotation::Rotation;
use crate::methods::frame::{candidate_rotations, PairLimits, RefBasis, MIN_RADIUS};
use crate::structure::{reject_weights, search_cell, search_labels};
use crate::{CommonMatch, Error, Label, Point, Result, Side, Structure};

const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// Each atom pair within the tolerance costs this many pair evaluations in `CommonSearch::max_work`, for the sort of the hits.
const HIT_COST: usize = 16;
const UNBOUNDED_RADIUS: f64 = 1e150;
/// Frame candidates from pairs of basis atoms are enough when one of them matches this many atoms; otherwise single-vector candidates are added.
const ENOUGH_MATCHED: usize = 3;
/// Expansions charged to the budget for every clique the exact search visits: a visit runs two refinements, each costing about as much as a few hundred branch nodes on clusters of tens of atoms.
const VISIT_COST: usize = 1000;

/// How the common part is searched.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommonMethod {
    /// Local frames around same-label center pairs, refined by truncated least squares.
    Frames,
    /// Exact search over the consistency graph.
    Exact,
}

/// Largest set of same-label atom pairs of two structures that one rigid motion (rotation, optional inversion, translation) brings within a tolerance.
///
/// The frames search is unbounded by default. With `max_work` set (see `with_max_work`) it stops collecting candidates once its work exceeds the limit, refines the best ones found so far and flags the result with `search_complete == false`; with `strict` it returns `Error::Incomplete` naming `max_work` instead. The searches from an extended basis (see `with_k_ref`) and from collinear lines count towards the limit too and stop there silently, keeping the result found without them.
///
/// The frames method tries every same-label center pair (atom i of the smaller structure, atom j of the larger one). The invariants of the `k_ref` atoms nearest i (and of a longer basis when these are nearly collinear, as in `FrameAlign`), compared within twice the tolerance, give candidate frames; each is scored by a greedy count of atoms within the tolerance on the whole structures, or on the environment of j when a cell is given. The best `n_frames` candidates are refined by `refine_common`, which returns the widest set of pairs it assigned within the tolerance, under the start or along the way. When the `k_ref` atoms of a center are collinear with it and its basis is widened past them, a separate pass maps their line onto the target; its result replaces the frames result only with more pairs, or as many at a distance lower by the margin of the extended basis. When the frames give no candidate the line result is used and `strict` does not raise; without `strict` the translation-only fallback also runs and replaces it on the same terms. The cost is about `n_a * n_b` center pairs times a few candidates, each scored in `n_a * n_b` operations, so it grows roughly as `n^4` for single-label structures and suits clusters and environments of tens of atoms: a 100-atom single-label case takes about 20 s. A tolerance that is large against a single-element structure makes every atom pair a hit and can run much longer; set `max_work` to bound the time.
#[derive(Debug, Clone)]
pub struct CommonSearch {
    tolerance: f64,
    method: CommonMethod,
    invert: bool,
    k_ref: usize,
    n_frames: usize,
    max_pairs: usize,
    min_matched: usize,
    max_iter: usize,
    max_nodes: usize,
    max_expansions: usize,
    max_work: Option<u64>,
    strict: bool,
}

fn at_least_one(value: usize, name: &str) -> Result<usize> {
    if value == 0 {
        return Err(Error::InvalidParameter(format!(
            "{name} must be at least 1"
        )));
    }
    Ok(value)
}

impl CommonSearch {
    /// `tolerance` is in the length unit of the coordinates and must be finite and positive, with a normal square.
    pub fn new(tolerance: f64) -> Result<CommonSearch> {
        if !(tolerance.is_finite() && tolerance > 0.0 && (tolerance * tolerance).is_normal()) {
            return Err(Error::InvalidParameter(
                "tolerance must be finite and positive, with a normal square".into(),
            ));
        }
        Ok(CommonSearch {
            tolerance,
            method: CommonMethod::Frames,
            invert: false,
            k_ref: 4,
            n_frames: 16,
            max_pairs: 64,
            min_matched: 3,
            max_iter: 50,
            max_nodes: 4000,
            max_expansions: 1_000_000,
            max_work: None,
            strict: false,
        })
    }

    pub fn with_method(mut self, method: CommonMethod) -> Self {
        self.method = method;
        self
    }

    pub fn with_invert(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    /// Number of atoms nearest a center whose ordered pairs define reference frames; when these hold too few pairs at an angle of 30 to 150 degrees from the center, a longer basis is searched as well and its result kept only if it fits better.
    pub fn with_k_ref(mut self, k_ref: usize) -> Result<Self> {
        if k_ref < 2 {
            return Err(Error::InvalidParameter(format!(
                "k_ref must be at least 2, got {k_ref}"
            )));
        }
        self.k_ref = k_ref;
        Ok(self)
    }

    pub fn with_n_frames(mut self, n_frames: usize) -> Result<Self> {
        self.n_frames = at_least_one(n_frames, "n_frames")?;
        Ok(self)
    }

    /// Candidate atom pairs kept per reference basis pair.
    pub fn with_max_pairs(mut self, max_pairs: usize) -> Result<Self> {
        self.max_pairs = at_least_one(max_pairs, "max_pairs")?;
        Ok(self)
    }

    /// Smallest common part worth reporting; `align` returns `None` below it.
    pub fn with_min_matched(mut self, min_matched: usize) -> Result<Self> {
        self.min_matched = at_least_one(min_matched, "min_matched")?;
        Ok(self)
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Result<Self> {
        self.max_iter = at_least_one(max_iter, "max_iter")?;
        Ok(self)
    }

    pub fn with_max_nodes(mut self, max_nodes: usize) -> Result<Self> {
        self.max_nodes = at_least_one(max_nodes, "max_nodes")?;
        Ok(self)
    }

    /// Budget of the exact search, in units of one branch node of the clique search; every clique visited, which costs two refinements, is charged 1000 units. At the default of one million that is at most about a thousand visited cliques, a few seconds on clusters of tens of atoms; the cost grows with the number of atoms. Equal sizes without a cell search both roles, each with its own budget, so the cost can double. The budget is a count, not a clock, so results are deterministic.
    pub fn with_max_expansions(mut self, max_expansions: usize) -> Result<Self> {
        self.max_expansions = at_least_one(max_expansions, "max_expansions")?;
        Ok(self)
    }

    /// With `strict`, a search with no frame candidates anywhere is an `Error::Degenerate` instead of translation-only starts tagged `Source::Fallback`, the exact method returns `Error::InvalidParameter` when `max_nodes` or `max_expansions` is reached instead of the frames result, and a frames search that exceeds `max_work` is an `Error::Incomplete`.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Limit on the work of one frames search (also the frames result used by the exact method); `None`, the default, leaves it unbounded. Work counts every candidate frame scored: the atom pairs compared (reference size times environment size) plus `HIT_COST` for each pair within the tolerance, so it grows roughly as `n^4` for single-label structures, and a tolerance far above the structure size makes every pair a hit. Roughly 1e9 units take a second or so, so set about 1e10 to bound a search to tens of seconds. Once the work exceeds the limit the search refines the best candidates found so far and the result has `search_complete == false`; with `strict` it returns `Error::Incomplete` naming `max_work`. The search from an extended basis stops silently at the limit, keeping the result found without it. Equal sizes searched twice apply the limit to each role.
    pub fn with_max_work(mut self, max_work: Option<u64>) -> Result<Self> {
        if max_work == Some(0) {
            return Err(Error::InvalidParameter(
                "max_work must be at least 1".into(),
            ));
        }
        self.max_work = max_work;
        Ok(self)
    }

    pub fn max_work(&self) -> Option<u64> {
        self.max_work
    }

    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    pub fn method(&self) -> CommonMethod {
        self.method
    }

    pub fn invert(&self) -> bool {
        self.invert
    }

    pub fn k_ref(&self) -> usize {
        self.k_ref
    }

    pub fn n_frames(&self) -> usize {
        self.n_frames
    }

    pub fn max_pairs(&self) -> usize {
        self.max_pairs
    }

    pub fn min_matched(&self) -> usize {
        self.min_matched
    }

    pub fn max_iter(&self) -> usize {
        self.max_iter
    }

    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    pub fn max_expansions(&self) -> usize {
        self.max_expansions
    }

    pub fn strict(&self) -> bool {
        self.strict
    }
}

#[derive(Debug, Default)]
pub struct CommonSearchWorkspace {
    env: Environment,
    common: CommonWorkspace,
    relative: Vec<Point>,
    rotated: Vec<Point>,
    env_ids: Vec<u32>,
    near: Vec<u32>,
    pairs: Vec<(f64, u32, u32)>,
    rotations: Vec<(Rotation, bool)>,
    more: Vec<(Rotation, bool)>,
    counting: Counting,
    work: u64,
}

#[derive(Debug, Default)]
struct Counting {
    order: Vec<(f64, u32)>,
    /// (reference, target) pairs that some rotation about the origin can bring within the tolerance.
    reachable: Vec<(u32, u32)>,
    hits: Vec<(f64, u32, u32)>,
    taken_reference: Vec<bool>,
    taken_target: Vec<bool>,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    count: usize,
    sum: f64,
    center: (u32, u32),
    rotation: Rotation,
    inverted: bool,
}

impl Candidate {
    fn beats(&self, other: &Candidate) -> bool {
        self.count > other.count || (self.count == other.count && self.sum < other.sum)
    }
}

enum Exact {
    Done {
        found: Option<Box<Found>>,
        upper_bound: usize,
        /// The most pairs any clique held before the deviation-weighted refits.
        unweighted: usize,
    },
    /// The name of the guard that stopped the search.
    Limit(&'static str),
}

struct Found {
    fit: CommonFit,
    source: Source,
    reference_atom: Point,
    env: Environment,
}

/// The reference atoms around one center: positions relative to it and the basis for frames.
struct RefCenter {
    relative: Vec<Point>,
    basis: Vec<u32>,
    axis: Option<(Point, u32)>,
    /// The farthest of the `k_ref` atoms when they are collinear with the center and the basis was widened past them: the line they form can be the common part, which the widened frames miss.
    line: Option<(Point, u32)>,
    r_nbr: f64,
    r_all: f64,
    /// The basis extended by `basis_len`, when longer than the `k_ref` one.
    extension: Option<Vec<u32>>,
}

impl RefCenter {
    fn new(points: &[Point], center: usize, k_ref: usize) -> RefCenter {
        let c = points[center];
        let relative: Vec<Point> = points.iter().map(|&p| sub(p, c)).collect();
        let mut order: Vec<u32> = (0..points.len() as u32)
            .filter(|&i| norm(relative[i as usize]) > MIN_RADIUS)
            .collect();
        order.sort_by(|&i, &j| {
            norm(relative[i as usize])
                .total_cmp(&norm(relative[j as usize]))
                .then(i.cmp(&j))
        });
        let usable = |basis: &[u32]| {
            basis.iter().any(|&i| {
                basis
                    .iter()
                    .any(|&j| i != j && frame(relative[i as usize], relative[j as usize]).is_some())
            })
        };
        let mut basis: Vec<u32> = order.iter().copied().take(k_ref).collect();
        let extended = basis_len(&order, &relative, k_ref);
        let extension = (extended > basis.len()).then(|| order[..extended].to_vec());
        let mut axis = None;
        let mut line = None;
        if !usable(&basis) {
            let widened = order.first().and_then(|&u| {
                order
                    .iter()
                    .copied()
                    .find(|&v| {
                        v != u && frame(relative[u as usize], relative[v as usize]).is_some()
                    })
                    .map(|v| vec![u, v])
            });
            match widened {
                Some(w) => {
                    line = basis.last().map(|&far| (relative[far as usize], far));
                    basis = w;
                }
                None => {
                    axis = order.last().map(|&far| (relative[far as usize], far));
                }
            }
        }
        let r_nbr = basis
            .iter()
            .map(|&i| norm(relative[i as usize]))
            .fold(0.0, f64::max);
        let r_all = relative.iter().map(|&p| norm(p)).fold(0.0, f64::max);
        RefCenter {
            relative,
            basis,
            axis,
            line,
            r_nbr,
            r_all,
            extension,
        }
    }

    /// The same center with the extended basis, if there is one.
    fn extended(self) -> Option<RefCenter> {
        let basis = self.extension?;
        let r_nbr = basis
            .iter()
            .map(|&i| norm(self.relative[i as usize]))
            .fold(0.0, f64::max);
        Some(RefCenter {
            basis,
            axis: None,
            line: None,
            r_nbr,
            extension: None,
            ..self
        })
    }
}

/// The candidates a frames pass collects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Frames from the `k_ref` basis, or the axis of a collinear structure.
    Basis,
    /// Each basis atom alone defines a rotation mapping it onto the candidate target atoms.
    OneVector,
    /// Frames from the extended basis.
    Extended,
    /// The axis of the collinear `k_ref` atoms of a center whose basis was widened past them.
    Line,
}

/// Whether `found` beats `held`: more pairs, or as many at a smaller distance.
fn more_or_closer(found: &Found, held: &Found) -> bool {
    found.fit.pairs.len() > held.fit.pairs.len()
        || (found.fit.pairs.len() == held.fit.pairs.len() && found.fit.distance < held.fit.distance)
}

/// `other` when it has more pairs than `best`, or as many at a distance lower by the margin of `improves`; otherwise `best`.
fn keep_better(best: Option<Found>, other: Option<Found>) -> Option<Found> {
    match (best, other) {
        (Some(b), Some(e))
            if e.fit.pairs.len() > b.fit.pairs.len()
                || (e.fit.pairs.len() == b.fit.pairs.len()
                    && improves(e.fit.distance, b.fit.distance)) =>
        {
            Some(e)
        }
        (None, e) => e,
        (b, _) => b,
    }
}

struct Run<'a> {
    cfg: &'a CommonSearch,
    reference: Vec<Point>,
    ref_ids: Vec<u32>,
    ref_orig: Vec<u32>,
    target: Vec<Point>,
    target_ids: Vec<u32>,
    target_orig: Vec<u32>,
    n_ids: usize,
    cell: Option<&'a Cell>,
    ref_len: usize,
    target_len: usize,
}

impl CommonSearch {
    /// Finds the largest common part of `a` and `b`, or `None` when it has fewer than `min_matched` pairs. The smaller structure serves as reference and the larger one as target; the cell of the larger structure is the periodic box (that of `b` when the sizes are equal, and the two cells must then agree when both are present), the smaller structure is always a finite set of atoms whose cell is not used, and `images` in the result belong to the periodic atoms, `periodic` naming which side that is. Without a cell, equal sizes are searched with both roles and the better result kept (more pairs, then smaller distance, then the order of the arguments). Only labels present in both structures can match. Weights are rejected. Ties are broken by candidate generation order, so results are deterministic.
    ///
    /// With the exact method, a result that does not reach `upper_bound` may come from the frames search that runs when the bound is not met: its `source` is then `Source::Frame`, `exact_completed` is true and `upper_bound` is set. The frames search also runs when no clique reached the best count without the deviation-weighted refits, so a certified result can come from it too; that run counts towards `max_work`, which can then leave `search_complete` false, or raise `Error::Incomplete` with `strict`.
    pub fn align(&self, a: &Structure, b: &Structure) -> Result<Option<CommonMatch>> {
        let (la, lb, cell) = self.inputs(a, b)?;
        self.align_labeled(
            a.positions(),
            &la,
            b.positions(),
            &lb,
            cell,
            &mut CommonSearchWorkspace::default(),
        )
    }

    fn inputs<'s>(
        &self,
        a: &'s Structure,
        b: &'s Structure,
    ) -> Result<(Vec<Label>, Vec<Label>, Option<&'s Cell>)> {
        reject_weights("CommonSearch", &[a, b])?;
        let (la, lb) = search_labels(a, b)?;
        Ok((la, lb, search_cell(a, b)?))
    }

    pub(crate) fn align_labeled<L: Eq + Hash + Clone + Debug>(
        &self,
        a: &[Point],
        a_labels: &[L],
        b: &[Point],
        b_labels: &[L],
        cell: Option<&Cell>,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<Option<CommonMatch>> {
        if self.method == CommonMethod::Exact && cell.is_some() {
            return Err(Error::InvalidParameter(
                "the exact method does not support a cell: minimum-image distances are not invariant under rigid motions".into(),
            ));
        }
        for (points, labels) in [(a, a_labels), (b, b_labels)] {
            check_labeled(points, labels.len())?;
        }
        let swapped = b.len() < a.len();
        let (first, first_complete) = self.solve(a, a_labels, b, b_labels, cell, swapped, ws)?;
        if a.len() != b.len() || cell.is_some() {
            return self.flagged(first, first_complete);
        }
        let (second, second_complete) = self.solve(a, a_labels, b, b_labels, None, true, ws)?;
        let chosen = match (first, second) {
            (Some(f), Some(s)) => {
                let slack = 1e-9 * f.distance.max(1.0);
                let second_wins = s.n_matched() > f.n_matched()
                    || (s.n_matched() == f.n_matched() && s.distance < f.distance - slack);
                let (mut kept, other) = if second_wins { (s, f) } else { (f, s) };
                kept.exact_completed |= other.exact_completed;
                kept.upper_bound = match (kept.upper_bound, other.upper_bound) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
                .map(|bound| bound.max(kept.n_matched()));
                Some(kept)
            }
            (f, s) => f.or(s),
        };
        self.flagged(chosen, first_complete && second_complete)
    }

    /// Records whether the search ran to the end; a search stopped at `max_work` that found nothing cannot be flagged, so it is an error.
    fn flagged(&self, result: Option<CommonMatch>, complete: bool) -> Result<Option<CommonMatch>> {
        match result {
            Some(mut r) => {
                r.search_complete = complete;
                Ok(Some(r))
            }
            None if !complete => Err(Error::Incomplete(format!(
                "the frames search exceeded max_work ({}) before finding a common part of at least min_matched atoms; raise max_work (None removes the limit)",
                self.max_work.unwrap_or(0)
            ))),
            None => Ok(None),
        }
    }

    /// One role assignment: the reference is `b` when `swapped`, else `a`.
    #[allow(clippy::too_many_arguments)]
    fn solve<L: Eq + Hash + Clone + Debug>(
        &self,
        a: &[Point],
        a_labels: &[L],
        b: &[Point],
        b_labels: &[L],
        cell: Option<&Cell>,
        swapped: bool,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<(Option<CommonMatch>, bool)> {
        let ((rp, rl), (tp, tl)) = if swapped {
            ((b, b_labels), (a, a_labels))
        } else {
            ((a, a_labels), (b, b_labels))
        };
        let Some(run) = Run::new(self, rp, rl, tp, tl, cell) else {
            return Ok((None, true));
        };
        let mut complete = true;
        let (found, upper_bound) = match self.method {
            CommonMethod::Frames => {
                let (found, done) = run.search(ws)?;
                complete = done;
                (found, None)
            }
            CommonMethod::Exact => match run.exact(ws)? {
                Exact::Done {
                    found,
                    upper_bound,
                    unweighted,
                } => {
                    let mut found = found.map(|f| *f);
                    let held = found.as_ref().map_or(0, |f| f.fit.pairs.len());
                    // A count no clique reached without the deviation-weighted refits can come with a higher distance than the frames search finds for it.
                    if held < upper_bound || unweighted < held {
                        let frames = match run.search(ws) {
                            Ok((frames, done)) => {
                                complete = done;
                                frames
                            }
                            Err(Error::Degenerate(_)) => None,
                            Err(e) => return Err(e),
                        };
                        if let Some(frames) = frames {
                            let better = found.as_ref().is_none_or(|held| {
                                frames.fit.pairs.len() > held.fit.pairs.len()
                                    || (frames.fit.pairs.len() == held.fit.pairs.len()
                                        && frames.fit.distance < held.fit.distance)
                            });
                            if better {
                                found = Some(frames);
                            }
                        }
                    }
                    (found, Some(upper_bound))
                }
                Exact::Limit(name) if self.strict => {
                    return Err(Error::InvalidParameter(format!(
                        "the exact search reached {name}; raise it or set strict to false for the frames result"
                    )));
                }
                Exact::Limit(_) => {
                    let (found, done) = run.search(ws)?;
                    complete = done;
                    (found, None)
                }
            },
        };
        let result = found
            .filter(|f| f.fit.pairs.len() >= self.min_matched)
            .map(|f| {
                let mut result = run.finish(f, swapped);
                result.max_deviation = result.deviation_from(a, b, cell);
                result.exact_completed = upper_bound.is_some();
                result.upper_bound = upper_bound;
                result
            });
        Ok((result, complete))
    }
}

impl CommonSearch {
    /// Runs `align` of `a` against many structures over a thread pool. Results are in input order and independent of the thread count; a failing structure gives `Error::Structure` with its index (the lowest failing one); errors of `a` itself are returned unwrapped and first. `distances_only` is rejected: a match has no lighter form.
    pub fn align_many(
        &self,
        a: &Structure,
        structures: &[Structure],
        opts: &BatchOptions,
    ) -> Result<Vec<Option<CommonMatch>>> {
        if opts.distances_only {
            return Err(Error::InvalidParameter(
                "CommonSearch does not support distances_only".into(),
            ));
        }
        reject_weights("CommonSearch", &[a])?;
        check_labeled(a.positions(), a.len())?;
        map_structures(
            structures,
            opts.threads,
            CommonSearchWorkspace::default,
            |ws, structure| {
                let (la, lb, cell) = self.inputs(a, structure)?;
                self.align_labeled(a.positions(), &la, structure.positions(), &lb, cell, ws)
            },
        )
    }
}

impl<'a> Run<'a> {
    /// `None` when the structures share no label.
    fn new<L: Eq + Hash + Clone + Debug>(
        cfg: &'a CommonSearch,
        rp: &[Point],
        rl: &[L],
        tp: &[Point],
        tl: &[L],
        cell: Option<&'a Cell>,
    ) -> Option<Run<'a>> {
        let target_labels: HashSet<&L> = tl.iter().collect();
        let mut id_of: HashMap<&L, u32> = HashMap::new();
        let (mut reference, mut ref_ids, mut ref_orig) = (Vec::new(), Vec::new(), Vec::new());
        for (i, label) in rl.iter().enumerate() {
            if !target_labels.contains(label) {
                continue;
            }
            let next = id_of.len() as u32;
            let id = *id_of.entry(label).or_insert(next);
            reference.push(rp[i]);
            ref_ids.push(id);
            ref_orig.push(i as u32);
        }
        if reference.is_empty() {
            return None;
        }
        let (mut target, mut target_ids, mut target_orig) = (Vec::new(), Vec::new(), Vec::new());
        for (j, label) in tl.iter().enumerate() {
            if let Some(&id) = id_of.get(label) {
                target.push(tp[j]);
                target_ids.push(id);
                target_orig.push(j as u32);
            }
        }
        Some(Run {
            cfg,
            reference,
            ref_ids,
            ref_orig,
            target,
            target_ids,
            target_orig,
            n_ids: id_of.len(),
            cell,
            ref_len: rp.len(),
            target_len: tp.len(),
        })
    }

    fn environment(&self, j: usize, r_all: f64, env: &mut Environment) -> Result<()> {
        let radius = match self.cell {
            Some(_) => r_all + 2.0 * self.cfg.tolerance,
            None => UNBOUNDED_RADIUS,
        };
        extract(&self.target, j, radius, self.cell, env)
    }

    fn fits(&self, r_all: f64) -> bool {
        self.cell
            .is_none_or(|cell| r_all + 2.0 * self.cfg.tolerance <= cell.max_radius())
    }

    /// Centers whose environment does not fit the cell are skipped; with a cell too small for every center, the error names the supercell the smallest one needs.
    fn check_cell(&self, ws: &mut CommonSearchWorkspace) -> Result<()> {
        if self.cell.is_none() {
            return Ok(());
        }
        let reach = |i: usize| {
            self.reference
                .iter()
                .map(|&p| norm(sub(p, self.reference[i])))
                .fold(0.0, f64::max)
        };
        let smallest = (0..self.reference.len())
            .map(reach)
            .fold(f64::INFINITY, f64::min);
        if self.fits(smallest) {
            return Ok(());
        }
        self.environment(0, smallest, &mut ws.env)
    }

    /// The best frames result, and whether the search ran to the end without exceeding `max_work`.
    fn search(&self, ws: &mut CommonSearchWorkspace) -> Result<(Option<Found>, bool)> {
        self.check_cell(ws)?;
        let mut top: Vec<Candidate> = Vec::new();
        ws.work = 0;
        let mut complete = self.collect(Pass::Basis, &mut top, ws)?;
        if complete && top.first().is_none_or(|c| c.count < ENOUGH_MATCHED) {
            complete = self.collect(Pass::OneVector, &mut top, ws)?;
        }
        let lines_tried = top.is_empty() && complete;
        if lines_tried {
            self.collect(Pass::Line, &mut top, ws)?;
        }
        let fallback = top.is_empty();
        if fallback {
            if self.cfg.strict {
                return Err(Error::Degenerate(
                    "no frame candidates: no center pair has an atom pair of consistent distances"
                        .into(),
                ));
            }
            complete = self.collect_fallback(&mut top, ws)? && complete;
        }
        let source = |rank: usize| {
            if fallback {
                Source::Fallback
            } else {
                Source::Frame { rank: rank as u32 }
            }
        };
        let mut best = self.refine_top(&top, source, ws)?;
        if lines_tried && !fallback && !self.cfg.strict {
            let mut starts: Vec<Candidate> = Vec::new();
            complete = self.collect_fallback(&mut starts, ws)? && complete;
            let other = self.refine_top(&starts, |_| Source::Fallback, ws)?;
            best = keep_better(best, other);
        }
        if complete {
            best = self.replace_if_better(best, Pass::Extended, ws)?;
            if !lines_tried {
                best = self.replace_if_better(best, Pass::Line, ws)?;
            }
        }
        Ok((best, complete))
    }

    /// The best refined candidate: most pairs, then lowest distance, the earlier one on ties.
    fn refine_top(
        &self,
        top: &[Candidate],
        source: impl Fn(usize) -> Source,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<Option<Found>> {
        let mut best: Option<Found> = None;
        for (rank, c) in top.iter().enumerate() {
            if let Some(f) = self.refine_one(c, source(rank), ws)? {
                if best.as_ref().is_none_or(|held| more_or_closer(&f, held)) {
                    best = Some(f);
                }
            }
        }
        Ok(best)
    }

    /// Replaces `best` by the best result of the candidates of `pass` (the extended bases or the lines), if it has more pairs or as many at a distance lower by more than the margin of `improves`. Its work counts towards `max_work`, which stops it without flagging the search.
    fn replace_if_better(
        &self,
        best: Option<Found>,
        pass: Pass,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<Option<Found>> {
        let mut top: Vec<Candidate> = Vec::new();
        self.collect(pass, &mut top, ws)?;
        let other = self.refine_top(&top, |rank| Source::Frame { rank: rank as u32 }, ws)?;
        Ok(keep_better(best, other))
    }

    /// Whether the work has passed `max_work`: `Ok(false)` to stop, an error with `strict`.
    fn within_limit(&self, ws: &CommonSearchWorkspace) -> Result<bool> {
        let Some(limit) = self.cfg.max_work.filter(|&limit| ws.work > limit) else {
            return Ok(true);
        };
        if self.cfg.strict {
            return Err(Error::Incomplete(format!(
                "the frames search exceeded max_work ({limit}); raise max_work (None removes the limit), or reduce tolerance, max_pairs or k_ref, or use smaller structures"
            )));
        }
        Ok(false)
    }

    /// Search over the consistency graph: nodes are same-label atom pairs, edges join pairs whose distances agree within twice the tolerance. Cliques are fitted, trimmed and polished into rigid sets; the largest clique bounds the common part from above.
    fn exact(&self, ws: &mut CommonSearchWorkspace) -> Result<Exact> {
        let mut by_id: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); self.n_ids];
        for (i, &id) in self.ref_ids.iter().enumerate() {
            by_id[id as usize].0.push(i as u32);
        }
        for (j, &id) in self.target_ids.iter().enumerate() {
            by_id[id as usize].1.push(j as u32);
        }
        let n_nodes: usize = by_id.iter().map(|(r, t)| r.len() * t.len()).sum();
        if n_nodes > self.cfg.max_nodes {
            return Ok(Exact::Limit("max_nodes"));
        }
        let mut nodes: Vec<(u32, u32)> = Vec::with_capacity(n_nodes);
        for i in 0..self.reference.len() {
            for &j in &by_id[self.ref_ids[i] as usize].1 {
                nodes.push((i as u32, j));
            }
        }
        let slack = 2.0 * self.cfg.tolerance;
        let pairwise = |points: &[Point]| -> Vec<f64> {
            let n = points.len();
            let mut d = vec![0.0; n * n];
            for p in 0..n {
                for q in p + 1..n {
                    let v = norm(sub(points[p], points[q]));
                    d[p * n + q] = v;
                    d[q * n + p] = v;
                }
            }
            d
        };
        let (d_ref, d_target) = (pairwise(&self.reference), pairwise(&self.target));
        let (n_ref, n_target) = (self.reference.len(), self.target.len());
        let mut graph = Graph::new(n_nodes);
        for (u, &(i, j)) in nodes.iter().enumerate() {
            for (v, &(i2, j2)) in nodes.iter().enumerate().skip(u + 1) {
                if i == i2 || j == j2 {
                    continue;
                }
                let a = d_ref[i as usize * n_ref + i2 as usize];
                let b = d_target[j as usize * n_target + j2 as usize];
                if (a - b).abs() <= slack {
                    graph.add_edge(u, v);
                }
            }
        }
        let (ref_members, target_members): (Vec<_>, Vec<_>) = by_id.into_iter().unzip();
        let ref_groups = Groups::new(ref_members, self.reference.len())?;
        let target_groups = Groups::new(target_members, self.target.len())?;
        let orientations: &[bool] = if self.cfg.invert {
            &[false, true]
        } else {
            &[false]
        };

        let mut best: Option<(CommonFit, u32, Point)> = None;
        let mut unweighted = 0;
        let mut visited = 0u32;
        let mut a_rel = Vec::with_capacity(self.reference.len());
        let outcome = search_cliques(
            &graph,
            self.cfg.min_matched - 1,
            self.cfg.max_expansions,
            VISIT_COST,
            |clique| {
                let a_pts: Vec<Point> = clique
                    .iter()
                    .map(|&u| self.reference[nodes[u].0 as usize])
                    .collect();
                let b_pts: Vec<Point> = clique
                    .iter()
                    .map(|&u| self.target[nodes[u].1 as usize])
                    .collect();
                let (a_centroid, b_centroid) = (centroid(&a_pts), centroid(&b_pts));
                let a_centered: Vec<Point> = a_pts.iter().map(|&p| sub(p, a_centroid)).collect();
                let b_centered: Vec<Point> = b_pts.iter().map(|&p| sub(p, b_centroid)).collect();
                a_rel.clear();
                a_rel.extend(self.reference.iter().map(|&p| sub(p, a_centroid)));
                let rank = visited;
                visited = visited.saturating_add(1);
                for &inverted in orientations {
                    let (start, _) = fit_centered(&a_centered, &b_centered, inverted);
                    let fit = iterate(
                        &a_rel,
                        &self.target,
                        &ref_groups,
                        &target_groups,
                        self.cfg.tolerance,
                        start,
                        inverted,
                        b_centroid,
                        self.cfg.max_iter,
                        false,
                        &mut ws.common,
                    )?;
                    let better = !fit.pairs.is_empty()
                        && best.as_ref().is_none_or(|(held, _, _)| {
                            fit.pairs.len() > held.pairs.len()
                                || (fit.pairs.len() == held.pairs.len()
                                    && fit.distance < held.distance)
                        });
                    unweighted = unweighted.max(fit.unweighted_len);
                    if better {
                        best = Some((fit, rank, a_centroid));
                    }
                }
                // Pruning by the counts before the weighted refits still visits cliques that tie a weighted count with a lower distance.
                Ok(Prune::AtMost(unweighted))
            },
        )?;
        let largest = match outcome {
            SearchOutcome::Complete { largest } => largest,
            SearchOutcome::Incomplete => return Ok(Exact::Limit("max_expansions")),
        };
        let matched = best.as_ref().map_or(0, |(f, _, _)| f.pairs.len());
        let found = best.map(|(fit, rank, reference_atom)| {
            Box::new(Found {
                fit,
                source: Source::Clique { rank },
                reference_atom,
                env: Environment {
                    indices: (0..self.target.len() as u32).collect(),
                    positions: self.target.clone(),
                    images: vec![[0; 3]; self.target.len()],
                },
            })
        });
        Ok(Exact::Done {
            found,
            upper_bound: largest.max(matched),
            unweighted,
        })
    }

    /// Frame candidates of every same-label center pair, merged into `top` (best `n_frames`); `Ok(false)` when stopped at `max_work`.
    fn collect(
        &self,
        pass: Pass,
        top: &mut Vec<Candidate>,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<bool> {
        let limits = PairLimits {
            max_pairs: self.cfg.max_pairs,
            slack: 2.0 * self.cfg.tolerance,
        };
        for i in 0..self.reference.len() {
            let center = RefCenter::new(&self.reference, i, self.cfg.k_ref);
            let center = match pass {
                Pass::Extended => match center.extended() {
                    Some(c) => c,
                    None => continue,
                },
                Pass::Line if center.line.is_none() => continue,
                _ => center,
            };
            if !self.fits(center.r_all) || (center.basis.is_empty() && center.axis.is_none()) {
                continue;
            }
            for j in 0..self.target.len() {
                if self.target_ids[j] != self.ref_ids[i] {
                    continue;
                }
                self.prepare_environment(j, &center, ws)?;
                let CommonSearchWorkspace {
                    relative,
                    env_ids,
                    near,
                    pairs,
                    rotations,
                    more,
                    ..
                } = ws;
                if pass == Pass::OneVector {
                    rotations.clear();
                    for &u in &center.basis {
                        let reference = RefBasis {
                            relative: &center.relative,
                            ids: &self.ref_ids,
                            basis: &[],
                            axis: Some((center.relative[u as usize], u)),
                        };
                        candidate_rotations(
                            &reference,
                            self.cfg.invert,
                            limits,
                            near,
                            relative,
                            env_ids,
                            pairs,
                            more,
                        );
                        rotations.append(more);
                    }
                } else {
                    let reference = RefBasis {
                        relative: &center.relative,
                        ids: &self.ref_ids,
                        basis: &center.basis,
                        axis: center.axis,
                    };
                    let reference = if pass == Pass::Line {
                        RefBasis {
                            basis: &[],
                            axis: center.line,
                            ..reference
                        }
                    } else {
                        reference
                    };
                    candidate_rotations(
                        &reference,
                        self.cfg.invert,
                        limits,
                        near,
                        relative,
                        env_ids,
                        pairs,
                        rotations,
                    );
                }
                let rotations = std::mem::take(&mut ws.rotations);
                for &(rotation, inverted) in &rotations {
                    self.score((i as u32, j as u32), &center, rotation, inverted, top, ws);
                    let within = if matches!(pass, Pass::Extended | Pass::Line) {
                        self.cfg.max_work.is_none_or(|limit| ws.work <= limit)
                    } else {
                        self.within_limit(ws)?
                    };
                    if !within {
                        ws.rotations = rotations;
                        return Ok(false);
                    }
                }
                ws.rotations = rotations;
            }
        }
        Ok(true)
    }

    /// Translation-only starts of every center pair, for when no frame exists anywhere; `Ok(false)` when stopped at `max_work`.
    fn collect_fallback(
        &self,
        top: &mut Vec<Candidate>,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<bool> {
        let orientations: &[bool] = if self.cfg.invert {
            &[false, true]
        } else {
            &[false]
        };
        for i in 0..self.reference.len() {
            let center = RefCenter::new(&self.reference, i, self.cfg.k_ref);
            if !self.fits(center.r_all) {
                continue;
            }
            for j in 0..self.target.len() {
                if self.target_ids[j] != self.ref_ids[i] {
                    continue;
                }
                self.prepare_environment(j, &center, ws)?;
                for &inverted in orientations {
                    self.score((i as u32, j as u32), &center, IDENTITY, inverted, top, ws);
                    if !self.within_limit(ws)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Extracts the environment of target atom `j` and fills the workspace with its relative positions, label ids and the atoms near enough to take part in a frame.
    fn prepare_environment(
        &self,
        j: usize,
        center: &RefCenter,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<()> {
        self.environment(j, center.r_all, &mut ws.env)?;
        let env = &ws.env;
        ws.relative.clear();
        let c = env.positions[0];
        ws.relative.extend(env.positions.iter().map(|&p| sub(p, c)));
        ws.env_ids.clear();
        ws.env_ids
            .extend(env.indices.iter().map(|&k| self.target_ids[k as usize]));
        ws.counting.set_reachable(
            &center.relative,
            &self.ref_ids,
            &ws.relative,
            &ws.env_ids,
            self.cfg.tolerance,
        );
        let reach = center.r_nbr + 2.0 * self.cfg.tolerance;
        ws.near.clear();
        ws.near.extend((1..env.len() as u32).filter(|&p| {
            let r = norm(ws.relative[p as usize]);
            r > MIN_RADIUS && r <= reach
        }));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score(
        &self,
        center_pair: (u32, u32),
        center: &RefCenter,
        rotation: Rotation,
        inverted: bool,
        top: &mut Vec<Candidate>,
        ws: &mut CommonSearchWorkspace,
    ) {
        let s = if inverted { -1.0 } else { 1.0 };
        rotate_into(&mut ws.rotated, &rotation, s, &ws.relative);
        let (count, sum) = count_within(
            &center.relative,
            &ws.rotated,
            self.cfg.tolerance,
            &mut ws.counting,
        );
        ws.work +=
            (center.relative.len() * ws.relative.len() + HIT_COST * ws.counting.hits.len()) as u64;
        let candidate = Candidate {
            count,
            sum,
            center: center_pair,
            rotation,
            inverted,
        };
        let at = top.partition_point(|c| !candidate.beats(c));
        if at < self.cfg.n_frames {
            top.insert(at, candidate);
            top.truncate(self.cfg.n_frames);
        }
    }

    /// Refines one candidate in the environment of its target center, keeping only the reference atoms whose label occurs there.
    fn refine_one(
        &self,
        c: &Candidate,
        source: Source,
        ws: &mut CommonSearchWorkspace,
    ) -> Result<Option<Found>> {
        let (i, j) = (c.center.0 as usize, c.center.1 as usize);
        let center = RefCenter::new(&self.reference, i, self.cfg.k_ref);
        self.environment(j, center.r_all, &mut ws.env)?;
        let env = ws.env.clone();
        let mut present = vec![false; self.n_ids];
        for &k in &env.indices {
            present[self.target_ids[k as usize] as usize] = true;
        }
        let kept: Vec<u32> = (0..self.reference.len() as u32)
            .filter(|&a| present[self.ref_ids[a as usize] as usize])
            .collect();
        let a_rel: Vec<Point> = kept.iter().map(|&a| center.relative[a as usize]).collect();
        let mut ref_members: Vec<Vec<u32>> = vec![Vec::new(); self.n_ids];
        for (r, &a) in kept.iter().enumerate() {
            ref_members[self.ref_ids[a as usize] as usize].push(r as u32);
        }
        let mut env_members: Vec<Vec<u32>> = vec![Vec::new(); self.n_ids];
        for (e, &k) in env.indices.iter().enumerate() {
            env_members[self.target_ids[k as usize] as usize].push(e as u32);
        }
        let (ref_members, env_members): (Vec<_>, Vec<_>) = ref_members
            .into_iter()
            .zip(env_members)
            .filter(|(r, _)| !r.is_empty())
            .unzip();
        let ref_groups = Groups::new(ref_members, kept.len())?;
        let env_groups = Groups::new(env_members, env.len())?;
        let start = Start {
            rotation: c.rotation,
            inverted: c.inverted,
            source,
        };
        let pivot = env.positions[0];
        let fit = best_of(
            &a_rel,
            &env.positions,
            &ref_groups,
            &env_groups,
            self.cfg.tolerance,
            &[(start, pivot)],
            self.cfg.max_iter,
            &mut ws.common,
        )?;
        Ok(fit.map(|(mut fit, source)| {
            for p in fit.pairs.iter_mut() {
                p.0 = kept[p.0 as usize];
            }
            Found {
                fit,
                source,
                reference_atom: self.reference[i],
                env,
            }
        }))
    }

    /// Converts to the original indices and, when the target is `a`, to the transform taking `b` onto `a`.
    fn finish(&self, found: Found, swapped: bool) -> CommonMatch {
        let Found {
            fit,
            source,
            reference_atom,
            env,
        } = found;
        let mut rows: Vec<(u32, u32, [i32; 3])> = fit
            .pairs
            .iter()
            .map(|&(r, e)| {
                (
                    self.ref_orig[r as usize],
                    self.target_orig[env.indices[e as usize] as usize],
                    env.images[e as usize],
                )
            })
            .collect();
        let ref_centroid = [0, 1, 2].map(|k| fit.a_centroid[k] + reference_atom[k]);
        let (rotation, translation, matched_centroid) = if swapped {
            rows.iter_mut().for_each(|row| *row = (row.1, row.0, row.2));
            let transposed = std::array::from_fn(|r| std::array::from_fn(|c| fit.rotation[c][r]));
            (transposed, fit.matched_centroid, ref_centroid)
        } else {
            (fit.rotation, ref_centroid, fit.matched_centroid)
        };
        let s = if fit.inverted { -1.0 } else { 1.0 };
        let translation: Point = std::array::from_fn(|k| {
            translation[k]
                - s * (rotation[k][0] * matched_centroid[0]
                    + rotation[k][1] * matched_centroid[1]
                    + rotation[k][2] * matched_centroid[2])
        });
        rows.sort_unstable_by_key(|row| row.0);
        let (len_a, len_b) = if swapped {
            (self.target_len, self.ref_len)
        } else {
            (self.ref_len, self.target_len)
        };
        let pairs_a: Vec<u32> = rows.iter().map(|r| r.0).collect();
        let pairs_b: Vec<u32> = rows.iter().map(|r| r.1).collect();
        CommonMatch {
            distance: fit.distance,
            max_deviation: 0.0,
            rotation,
            inverted: fit.inverted,
            translation,
            matched_centroid,
            unmatched_a: complement(&pairs_a, len_a),
            unmatched_b: complement(&pairs_b, len_b),
            pairs_a,
            pairs_b,
            images: self.cell.map(|_| rows.iter().map(|r| r.2).collect()),
            periodic: self.cell.map(|_| if swapped { Side::A } else { Side::B }),
            tolerance: self.cfg.tolerance,
            source,
            upper_bound: None,
            exact_completed: false,
            search_complete: true,
        }
    }
}

fn complement(sorted_or_not: &[u32], len: usize) -> Vec<u32> {
    let mut taken = vec![false; len];
    for &i in sorted_or_not {
        taken[i as usize] = true;
    }
    (0..len as u32).filter(|&i| !taken[i as usize]).collect()
}

impl Counting {
    /// Lists the same-id pairs whose distances from the origin differ by at most `tolerance`. By the triangle inequality no other pair can match, whatever the rotation.
    fn set_reachable(
        &mut self,
        reference: &[Point],
        ref_ids: &[u32],
        target: &[Point],
        target_ids: &[u32],
        tolerance: f64,
    ) {
        let Counting {
            order, reachable, ..
        } = self;
        order.clear();
        order.extend(target.iter().enumerate().map(|(e, t)| (norm(*t), e as u32)));
        order.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        reachable.clear();
        for (a, r) in reference.iter().enumerate() {
            let ra = norm(*r);
            let margin = tolerance * (1.0 + 1e-9) + 1e-12 * ra;
            let lo = order.partition_point(|x| x.0 < ra - margin);
            reachable.extend(
                order[lo..]
                    .iter()
                    .take_while(|x| x.0 <= ra + margin)
                    .filter(|x| ref_ids[a] == target_ids[x.1 as usize])
                    .map(|x| (a as u32, x.1)),
            );
        }
    }
}

/// Greedy one-to-one matching within `tolerance` of the pairs listed by `set_reachable` for the unrotated `target`, nearest pairs first with ties by index; returns the number of pairs and the sum of their squared distances.
fn count_within(
    reference: &[Point],
    target: &[Point],
    tolerance: f64,
    scratch: &mut Counting,
) -> (usize, f64) {
    let Counting {
        reachable,
        hits,
        taken_reference: taken_ref,
        taken_target,
        ..
    } = scratch;
    let tol2 = tolerance * tolerance;
    hits.clear();
    for &(a, e) in reachable.iter() {
        let (r, t) = (&reference[a as usize], &target[e as usize]);
        let d2: f64 = (0..3).map(|k| (r[k] - t[k]).powi(2)).sum();
        if d2 <= tol2 {
            hits.push((d2, a, e));
        }
    }
    hits.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    taken_ref.clear();
    taken_ref.resize(reference.len(), false);
    taken_target.clear();
    taken_target.resize(target.len(), false);
    let (mut count, mut sum) = (0, 0.0);
    for &(d2, a, e) in hits.iter() {
        if taken_ref[a as usize] || taken_target[e as usize] {
            continue;
        }
        taken_ref[a as usize] = true;
        taken_target[e as usize] = true;
        count += 1;
        sum += d2;
    }
    (count, sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::in_pool;
    use crate::test_util::random_rotation;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    const TOL: f64 = 0.3;

    fn move_point(p: Point, r: &Rotation, s: f64, shift: Point) -> Point {
        std::array::from_fn(|k| s * (r[k][0] * p[0] + r[k][1] * p[1] + r[k][2] * p[2]) + shift[k])
    }

    fn dist(a: Point, b: Point) -> f64 {
        norm(sub(a, b))
    }

    fn count_within_unpruned(
        reference: &[Point],
        ref_ids: &[u32],
        target: &[Point],
        target_ids: &[u32],
        tolerance: f64,
    ) -> (usize, f64) {
        let mut hits = Vec::new();
        for (a, r) in reference.iter().enumerate() {
            for (e, t) in target.iter().enumerate() {
                let d2: f64 = (0..3).map(|k| (r[k] - t[k]).powi(2)).sum();
                if ref_ids[a] == target_ids[e] && d2 <= tolerance * tolerance {
                    hits.push((d2, a, e));
                }
            }
        }
        hits.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let (mut ta, mut te) = (vec![false; reference.len()], vec![false; target.len()]);
        let (mut count, mut sum) = (0, 0.0);
        for (d2, a, e) in hits {
            if !ta[a] && !te[e] {
                ta[a] = true;
                te[e] = true;
                count += 1;
                sum += d2;
            }
        }
        (count, sum)
    }

    #[test]
    fn radius_window_matches_unpruned_count_with_ties() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut scratch = Counting::default();
        for _ in 0..200 {
            let grid = |rng: &mut ChaCha8Rng| -> Point {
                std::array::from_fn(|_| rng.gen_range(-3..=3) as f64 * 0.15)
            };
            let reference: Vec<Point> = (0..rng.gen_range(1..40)).map(|_| grid(&mut rng)).collect();
            let target: Vec<Point> = (0..rng.gen_range(1..40)).map(|_| grid(&mut rng)).collect();
            let ref_ids: Vec<u32> = reference.iter().map(|_| rng.gen_range(0..2)).collect();
            let target_ids: Vec<u32> = target.iter().map(|_| rng.gen_range(0..2)).collect();
            for tolerance in [0.0, 0.15, 0.3, 0.45] {
                scratch.set_reachable(&reference, &ref_ids, &target, &target_ids, tolerance);
                let pruned = count_within(&reference, &target, tolerance, &mut scratch);
                let plain =
                    count_within_unpruned(&reference, &ref_ids, &target, &target_ids, tolerance);
                assert_eq!((pruned.0, pruned.1.to_bits()), (plain.0, plain.1.to_bits()));
            }
        }
    }

    fn separated(
        rng: &mut ChaCha8Rng,
        n: usize,
        radius: (f64, f64),
        gap: f64,
        taken: &mut Vec<Point>,
    ) -> Vec<Point> {
        let mut out = Vec::new();
        while out.len() < n {
            let p: Point = std::array::from_fn(|_| rng.gen_range(-radius.1..radius.1));
            let r = norm(p);
            if r >= radius.0 && r <= radius.1 && taken.iter().all(|&q| dist(p, q) >= gap) {
                taken.push(p);
                out.push(p);
            }
        }
        out
    }

    struct Case {
        a: Vec<Point>,
        la: Vec<u8>,
        b: Vec<Point>,
        lb: Vec<u8>,
        expected: Vec<(u32, u32)>,
    }

    /// Ten common atoms in two labels, one displaced by 0.2 (within the tolerance) and one by 0.55 (beyond it), extras on both sides including labels the other side lacks, noise and a random rigid motion.
    fn planted(seed: u64, extras_a: usize, extras_b: usize, inverted: bool) -> Case {
        planted_beyond(seed, extras_a, extras_b, inverted, 0.55)
    }

    /// As `planted`, with the second atom displaced by `beyond`. At 0.55 a motion that keeps the other common atoms within the tolerance can reach it; at 0.9 none does in these cases, so the planted pairs are the largest common part.
    fn planted_beyond(
        seed: u64,
        extras_a: usize,
        extras_b: usize,
        inverted: bool,
        beyond: f64,
    ) -> Case {
        let s = if inverted { -1.0 } else { 1.0 };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let rotation = random_rotation(&mut rng);
        let shift: Point = std::array::from_fn(|_| rng.gen_range(-5.0..5.0));
        let mut taken = Vec::new();
        let common = separated(&mut rng, 10, (0.0, 2.2), 1.0, &mut taken);
        let xa = separated(&mut rng, extras_a, (3.2, 5.0), 1.0, &mut taken);
        let xb = separated(&mut rng, extras_b, (3.2, 5.0), 1.0, &mut taken);
        let mut a: Vec<(u8, Point, Option<usize>)> = Vec::new();
        let mut b: Vec<(u8, Point, Option<usize>)> = Vec::new();
        for (k, &p) in common.iter().enumerate() {
            a.push(((k % 2) as u8, p, Some(k)));
            let mut q = move_point(p, &rotation, s, shift);
            for c in &mut q {
                *c += rng.gen_range(-0.05..0.05);
            }
            let push = match k {
                0 => 0.2,
                1 => beyond,
                _ => 0.0,
            };
            q[0] += push;
            b.push(((k % 2) as u8, q, (k != 1).then_some(k)));
        }
        for (k, &p) in xa.iter().enumerate() {
            a.push((if k == 0 { 7 } else { (k % 2) as u8 }, p, None));
        }
        for (k, &p) in xb.iter().enumerate() {
            let q = move_point(p, &rotation, s, shift);
            b.push((if k == 0 { 9 } else { (k % 2) as u8 }, q, None));
        }
        a.shuffle(&mut rng);
        b.shuffle(&mut rng);
        let mut expected = Vec::new();
        for (i, ea) in a.iter().enumerate() {
            if let Some(k) = ea.2 {
                if let Some(j) = b.iter().position(|eb| eb.2 == Some(k)) {
                    expected.push((i as u32, j as u32));
                }
            }
        }
        Case {
            a: a.iter().map(|e| e.1).collect(),
            la: a.iter().map(|e| e.0).collect(),
            b: b.iter().map(|e| e.1).collect(),
            lb: b.iter().map(|e| e.0).collect(),
            expected,
        }
    }

    fn pairs_of(r: &CommonMatch) -> Vec<(u32, u32)> {
        r.pairs_a
            .iter()
            .copied()
            .zip(r.pairs_b.iter().copied())
            .collect()
    }

    fn search() -> CommonSearch {
        CommonSearch::new(TOL).unwrap().with_invert(true)
    }

    fn align(
        c: &CommonSearch,
        a: &[Point],
        la: &[u8],
        b: &[Point],
        lb: &[u8],
    ) -> Option<CommonMatch> {
        c.align_labeled(a, la, b, lb, None, &mut CommonSearchWorkspace::default())
            .unwrap()
    }

    #[test]
    fn finds_planted_common_part_in_clusters() {
        for seed in 0..20u64 {
            let (extras_a, extras_b) = if seed % 2 == 0 { (5, 3) } else { (3, 5) };
            let inverted = seed % 3 == 0;
            let case = planted_beyond(seed, extras_a, extras_b, inverted, 0.9);
            let r = align(&search(), &case.a, &case.la, &case.b, &case.lb)
                .unwrap_or_else(|| panic!("seed {seed}: no common part"));
            assert_eq!(pairs_of(&r), case.expected, "seed {seed}");
            assert_eq!(r.inverted, inverted, "seed {seed}");
            let moved = r.apply(&case.b).unwrap();
            let mut sum = 0.0;
            for (&i, &j) in r.pairs_a.iter().zip(&r.pairs_b) {
                let d = dist(moved[j as usize], case.a[i as usize]);
                assert!(d <= TOL, "seed {seed}: pair at {d}");
                sum += d * d;
            }
            assert!((r.distance - f64::sqrt(sum)).abs() < 1e-9, "seed {seed}");
            assert_eq!(r.unmatched_a.len(), case.a.len() - r.n_matched());
            assert_eq!(r.unmatched_b.len(), case.b.len() - r.n_matched());
            assert!(matches!(r.source, Source::Frame { .. }), "seed {seed}");
        }
    }

    #[test]
    fn coordination_change_between_frames() {
        let mut a: Vec<Point> = vec![[0.0; 3]];
        for axis in 0..3 {
            for sign in [2.0, -2.0] {
                let mut p = [0.0; 3];
                p[axis] = sign;
                a.push(p);
            }
        }
        let la: Vec<u8> = std::iter::once(0)
            .chain(std::iter::repeat_n(1, 6))
            .collect();
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let rotation = random_rotation(&mut rng);
        let kept: Vec<usize> = vec![0, 1, 2, 4, 5, 6];
        let mut b: Vec<(Point, u8, bool)> = kept
            .iter()
            .map(|&k| {
                (
                    move_point(a[k], &rotation, 1.0, [3.0, -1.0, 2.0]),
                    la[k],
                    true,
                )
            })
            .collect();
        for extra in [[2.9, 2.9, 0.0], [-2.0, -2.0, -2.5]] {
            b.push((
                move_point(extra, &rotation, 1.0, [3.0, -1.0, 2.0]),
                1,
                false,
            ));
        }
        b.shuffle(&mut rng);
        let pb: Vec<Point> = b.iter().map(|e| e.0).collect();
        let lb: Vec<u8> = b.iter().map(|e| e.1).collect();
        let shared_b: Vec<u32> = (0..b.len() as u32).filter(|&j| b[j as usize].2).collect();
        for swap in [false, true] {
            let r = if swap {
                align(&search(), &pb, &lb, &a, &la)
            } else {
                align(&search(), &a, &la, &pb, &lb)
            }
            .unwrap();
            let (matched_a, mut matched_b) = if swap {
                (r.pairs_b.clone(), r.pairs_a.clone())
            } else {
                (r.pairs_a.clone(), r.pairs_b.clone())
            };
            matched_b.sort_unstable();
            assert_eq!(r.n_matched(), 6, "swap {swap}");
            assert!(matched_a.contains(&0), "swap {swap}");
            assert_eq!(matched_b, shared_b, "swap {swap}");
        }
    }

    fn cubic(width: f64) -> Cell {
        Cell::new([[width, 0.0, 0.0], [0.0, width, 0.0], [0.0, 0.0, width]]).unwrap()
    }

    #[test]
    fn periodic_b_across_boundary() {
        let width = 14.0;
        let cell = cubic(width);
        for (seed, inverted) in [(1u64, false), (2, true), (3, false)] {
            let s = if inverted { -1.0 } else { 1.0 };
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let rotation = random_rotation(&mut rng);
            let mut taken = Vec::new();
            let common = separated(&mut rng, 8, (0.0, 2.0), 1.0, &mut taken);
            let extra_a = separated(&mut rng, 1, (3.0, 3.0001), 1.0, &mut taken)[0];
            let anchor = [13.6, 7.0, 0.4];
            let wrap = |p: Point| -> Point { std::array::from_fn(|k| p[k].rem_euclid(width)) };
            let mut b: Vec<(Point, u8)> = common
                .iter()
                .enumerate()
                .map(|(k, &p)| {
                    let mut q = move_point(p, &rotation, s, anchor);
                    for c in &mut q {
                        *c += rng.gen_range(-0.05..0.05);
                    }
                    (wrap(q), (k % 2) as u8)
                })
                .collect();
            let mut forbidden: Vec<Point> = common
                .iter()
                .chain([&extra_a])
                .map(|&p| move_point(p, &rotation, s, anchor))
                .collect();
            let far_label = 5u8;
            let mut fillers = 0;
            while fillers < 25 {
                let p: Point = std::array::from_fn(|_| rng.gen_range(0.0..width));
                let apart = forbidden
                    .iter()
                    .all(|&q| norm(cell.min_image(sub(p, wrap(q))).0) >= 1.0);
                let far = norm(cell.min_image(sub(p, wrap(anchor))).0) > 7.0;
                if !apart || (fillers == 0) != far {
                    continue;
                }
                forbidden.push(p);
                b.push((
                    p,
                    if fillers == 0 {
                        far_label
                    } else {
                        (fillers % 2) as u8
                    },
                ));
                fillers += 1;
            }
            let mut a: Vec<(Point, u8)> = common
                .iter()
                .enumerate()
                .map(|(k, &p)| (p, (k % 2) as u8))
                .collect();
            a.push((extra_a, far_label));
            let order: Vec<usize> = {
                let mut o: Vec<usize> = (0..b.len()).collect();
                o.shuffle(&mut rng);
                o
            };
            let pa: Vec<Point> = a.iter().map(|e| e.0).collect();
            let la: Vec<u8> = a.iter().map(|e| e.1).collect();
            let pb: Vec<Point> = order.iter().map(|&k| b[k].0).collect();
            let lb: Vec<u8> = order.iter().map(|&k| b[k].1).collect();
            let r = search()
                .align_labeled(
                    &pa,
                    &la,
                    &pb,
                    &lb,
                    Some(&cell),
                    &mut CommonSearchWorkspace::default(),
                )
                .unwrap()
                .unwrap_or_else(|| panic!("seed {seed}: no common part"));
            assert_eq!(r.n_matched(), 8, "seed {seed}");
            assert_eq!(r.pairs_a, (0..8).collect::<Vec<u32>>(), "seed {seed}");
            for (k, &j) in r.pairs_b.iter().enumerate() {
                let expected_slot = order.iter().position(|&o| o == k).unwrap();
                assert_eq!(j as usize, expected_slot, "seed {seed}");
            }
            let images = r.images.as_ref().unwrap();
            assert!(images.iter().any(|i| *i != [0; 3]), "seed {seed}");
            let lattice = cell.lattice();
            for (k, (&i, &j)) in r.pairs_a.iter().zip(&r.pairs_b).enumerate() {
                let unwrapped: Point = std::array::from_fn(|c| {
                    pb[j as usize][c]
                        + (0..3)
                            .map(|m| images[k][m] as f64 * lattice[m][c])
                            .sum::<f64>()
                });
                let d = unwrapped;
                let moved: Point = std::array::from_fn(|c| {
                    let sgn = if r.inverted { -1.0 } else { 1.0 };
                    sgn * (0..3).map(|m| r.rotation[c][m] * d[m]).sum::<f64>() + r.translation[c]
                });
                assert!(dist(moved, pa[i as usize]) <= TOL, "seed {seed}");
            }
        }
    }

    #[test]
    fn returns_none_below_min_matched() {
        let case = planted(3, 4, 4, false);
        let base = search().with_min_matched(10).unwrap();
        assert_eq!(
            align(&base, &case.a, &case.la, &case.b, &case.lb)
                .unwrap()
                .n_matched(),
            10
        );
        let tight = search().with_min_matched(11).unwrap();
        assert!(align(&tight, &case.a, &case.la, &case.b, &case.lb).is_none());

        let a = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [8.0, 3.0, 1.0]];
        let b = [
            [5.0, 5.0, 5.0],
            [5.0, 5.0, 6.5],
            [-4.0, 2.0, 9.0],
            [0.0, 9.0, 0.0],
        ];
        let (la, lb) = ([0u8, 0, 0], [0u8, 0, 0, 1]);
        assert!(align(&search(), &a, &la, &b, &lb).is_none());
        let two = align(&search().with_min_matched(2).unwrap(), &a, &la, &b, &lb).unwrap();
        assert_eq!(pairs_of(&two), vec![(0, 0), (1, 1)]);
        assert!(two.rmsd() < 1e-9);

        let one = [[1.0, 2.0, 3.0]];
        let single = search().with_min_matched(1).unwrap();
        let r = align(&single, &one, &[0u8], &[[4.0, 4.0, 4.0]], &[0u8]).unwrap();
        assert_eq!((r.n_matched(), r.source), (1, Source::Fallback));
        let err = single
            .clone()
            .with_strict(true)
            .align_labeled(
                &one,
                &[0u8],
                &[[4.0, 4.0, 4.0]],
                &[0u8],
                None,
                &mut CommonSearchWorkspace::default(),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Degenerate(_)));
        assert!(align(&single, &one, &[0u8], &[[4.0, 4.0, 4.0]], &[1u8]).is_none());
    }

    #[test]
    fn invariant_to_argument_order() {
        for seed in 0..6u64 {
            let case = planted(100 + seed, 4, 2, seed % 2 == 0);
            let ab = align(&search(), &case.a, &case.la, &case.b, &case.lb).unwrap();
            let ba = align(&search(), &case.b, &case.lb, &case.a, &case.la).unwrap();
            assert_eq!(ab.n_matched(), ba.n_matched(), "seed {seed}");
            assert_eq!(ab.distance, ba.distance, "seed {seed}");
            let mut flipped: Vec<(u32, u32)> =
                pairs_of(&ba).into_iter().map(|(x, y)| (y, x)).collect();
            flipped.sort_unstable();
            assert_eq!(pairs_of(&ab), flipped, "seed {seed}");
            let moved = ba.apply(&case.a).unwrap();
            for (&i, &j) in ba.pairs_a.iter().zip(&ba.pairs_b) {
                assert!(
                    dist(moved[j as usize], case.b[i as usize]) <= TOL,
                    "seed {seed}"
                );
            }
        }
    }

    /// A planted cluster (label 0) spread over `radius` and a periodic structure of `width` holding the rotated copy across a boundary plus fillers of an unrelated label.
    fn periodic_pair(seed: u64, n: usize, radius: f64, width: f64) -> (Vec<Point>, Vec<Point>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let rotation = random_rotation(&mut rng);
        let mut taken = Vec::new();
        let small = separated(&mut rng, n, (0.0, radius), 1.0, &mut taken);
        let anchor = [width - 0.4, width / 2.0, 0.3];
        let wrap = |p: Point| -> Point { std::array::from_fn(|k| p[k].rem_euclid(width)) };
        let mut big: Vec<Point> = small
            .iter()
            .map(|&p| {
                let mut q = move_point(p, &rotation, 1.0, anchor);
                for c in &mut q {
                    *c += rng.gen_range(-0.05..0.05);
                }
                wrap(q)
            })
            .collect();
        let cell = cubic(width);
        while big.len() < n + 20 {
            let p: Point = std::array::from_fn(|_| rng.gen_range(0.0..width));
            if big
                .iter()
                .all(|&q| norm(cell.min_image(sub(p, q)).0) >= 1.5)
            {
                big.push(p);
            }
        }
        (small, big)
    }

    fn big_labels(n_small: usize, n_big: usize) -> Vec<u8> {
        (0..n_big)
            .map(|k| if k < n_small { 0 } else { 7 })
            .collect()
    }

    fn unwrap_side(
        points: &[Point],
        pairs: &[u32],
        images: &[[i32; 3]],
        cell: &Cell,
    ) -> Vec<Point> {
        let lattice = cell.lattice();
        pairs
            .iter()
            .zip(images)
            .map(|(&p, image)| {
                std::array::from_fn(|c| {
                    points[p as usize][c]
                        + (0..3).map(|m| image[m] as f64 * lattice[m][c]).sum::<f64>()
                })
            })
            .collect()
    }

    #[test]
    fn periodic_side_is_named_and_the_reconstruction_holds_for_both() {
        let width = 14.0;
        let cell = cubic(width);
        let (small, big) = periodic_pair(7, 8, 2.0, width);
        let (ls, lb) = (vec![0u8; small.len()], big_labels(small.len(), big.len()));
        for big_first in [false, true] {
            let r = if big_first {
                search().align_labeled(
                    &big,
                    &lb,
                    &small,
                    &ls,
                    Some(&cell),
                    &mut CommonSearchWorkspace::default(),
                )
            } else {
                search().align_labeled(
                    &small,
                    &ls,
                    &big,
                    &lb,
                    Some(&cell),
                    &mut CommonSearchWorkspace::default(),
                )
            }
            .unwrap()
            .unwrap();
            assert_eq!(r.n_matched(), 8, "big_first {big_first}");
            let expected = if big_first { Side::A } else { Side::B };
            assert_eq!(r.periodic, Some(expected));
            let images = r.images.as_ref().unwrap();
            assert!(images.iter().any(|i| *i != [0; 3]));
            let (a_pts, b_pts) = if big_first {
                (&big, &small)
            } else {
                (&small, &big)
            };
            let a_u = if big_first {
                unwrap_side(a_pts, &r.pairs_a, images, &cell)
            } else {
                r.pairs_a.iter().map(|&i| a_pts[i as usize]).collect()
            };
            let b_u = if big_first {
                r.pairs_b.iter().map(|&j| b_pts[j as usize]).collect()
            } else {
                unwrap_side(b_pts, &r.pairs_b, images, &cell)
            };
            let s = if r.inverted { -1.0 } else { 1.0 };
            let mut worst = 0.0f64;
            for (k, (pa, pb)) in a_u.iter().zip(&b_u).enumerate() {
                let d = *pb;
                let moved: Point = std::array::from_fn(|c| {
                    s * (0..3).map(|m| r.rotation[c][m] * d[m]).sum::<f64>() + r.translation[c]
                });
                assert!(
                    dist(moved, *pa) <= TOL + 1e-8,
                    "big_first {big_first} pair {k}"
                );
                worst = worst.max(dist(moved, *pa));
            }
            assert!(
                (r.max_deviation() - worst).abs() < 1e-9,
                "big_first {big_first}: {} vs {worst}",
                r.max_deviation()
            );
            if big_first {
                let moved = r.apply(&small).unwrap();
                for (k, (&i, &j)) in r.pairs_a.iter().zip(&r.pairs_b).enumerate() {
                    let _ = i;
                    assert!(dist(moved[j as usize], a_u[k]) <= TOL + 1e-8);
                }
            } else {
                assert!(matches!(r.apply(&big), Err(Error::InvalidParameter(_))));
            }
        }
    }

    #[test]
    fn centers_that_overflow_the_cell_are_skipped() {
        let width = 12.0;
        let cell = cubic(width);
        let (small, big) = periodic_pair(3, 11, 3.5, width);
        let reach: Vec<f64> = small
            .iter()
            .map(|&p| small.iter().map(|&q| dist(p, q)).fold(0.0, f64::max))
            .collect();
        let limit = cell.max_radius() - 2.0 * TOL;
        assert!(reach.iter().any(|&r| r > limit) && reach.iter().any(|&r| r <= limit));
        let (ls, lb) = (vec![0u8; small.len()], big_labels(small.len(), big.len()));
        let r = search()
            .align_labeled(
                &small,
                &ls,
                &big,
                &lb,
                Some(&cell),
                &mut CommonSearchWorkspace::default(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(r.n_matched(), 11);

        let tiny = cubic(6.0);
        let err = search()
            .align_labeled(
                &small,
                &ls,
                &big,
                &lb,
                Some(&tiny),
                &mut CommonSearchWorkspace::default(),
            )
            .unwrap_err();
        match err {
            Error::InvalidParameter(msg) => assert!(msg.contains("repeat the cell"), "{msg}"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn equal_sizes_are_searched_with_both_roles() {
        for seed in 0..400u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let a: Vec<Point> = (0..9)
                .map(|_| std::array::from_fn(|_| rng.gen_range(-3.0..3.0)))
                .collect();
            let labels: Vec<u8> = (0..9).map(|k| (k % 3 == 1) as u8).collect();
            let rotation = random_rotation(&mut rng);
            let mut b: Vec<Point> = a
                .iter()
                .map(|&p| move_point(p, &rotation, 1.0, [0.0; 3]))
                .collect();
            for (k, p) in b.iter_mut().enumerate() {
                let spread = if k < 3 { 2.0 } else { 0.15 };
                for c in p.iter_mut() {
                    *c += rng.gen_range(-spread..spread);
                }
            }
            let ab = align(&search(), &a, &labels, &b, &labels);
            let ba = align(&search(), &b, &labels, &a, &labels);
            let n = |r: &Option<CommonMatch>| r.as_ref().map_or(0, |r| r.n_matched());
            assert_eq!(n(&ab), n(&ba), "seed {seed}");
            if let (Some(x), Some(y)) = (&ab, &ba) {
                assert!((x.distance - y.distance).abs() < 1e-6, "seed {seed}");
            }
        }
    }

    #[test]
    fn frames_rarely_trail_the_exact_search_on_noisy_environments() {
        let mut base: Vec<Point> = vec![[0.0; 3]];
        for axis in 0..3 {
            for sign in [2.5, -2.5] {
                let mut p = [0.0; 3];
                p[axis] = sign;
                base.push(p);
            }
        }
        base.extend([
            [2.0, 2.0, 1.5],
            [-2.0, 2.0, -1.5],
            [2.0, -2.0, -1.5],
            [-2.0, -2.0, 1.5],
            [3.4, 0.5, 0.3],
            [-0.4, 3.3, -0.8],
            [0.2, -0.7, 3.5],
        ]);
        let labels: Vec<u8> = (0..base.len())
            .map(|k| (k > 0) as u8 + (k > 6) as u8)
            .collect();
        let keep: Vec<usize> = (0..base.len()).filter(|k| ![6, 12].contains(k)).collect();
        let tol = 0.5;
        let frames = CommonSearch::new(tol).unwrap();
        let exact = frames.clone().with_method(CommonMethod::Exact);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let noisy = |p: Point, rng: &mut ChaCha8Rng| -> Point {
            std::array::from_fn(|k| p[k] + rng.gen_range(-0.3..0.3))
        };
        let mut trailing = 0;
        for _ in 0..60 {
            let a: Vec<Point> = base.iter().map(|&p| noisy(p, &mut rng)).collect();
            let mut b: Vec<Point> = keep.iter().map(|&k| noisy(base[k], &mut rng)).collect();
            let mut lb: Vec<u8> = keep.iter().map(|&k| labels[k]).collect();
            b.push([1.8, 1.8, -1.8]);
            lb.push(1);
            let rotation = random_rotation(&mut rng);
            let b: Vec<Point> = b
                .iter()
                .map(|&p| move_point(p, &rotation, 1.0, [0.0; 3]))
                .collect();
            let n = |c: &CommonSearch| align(c, &a, &labels, &b, &lb).map_or(0, |r| r.n_matched());
            if n(&frames) < n(&exact) {
                trailing += 1;
            }
        }
        assert!(trailing <= 15, "{trailing} of 60");
    }

    #[test]
    fn exact_visits_are_charged_to_the_budget() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut lattice: Vec<Point> = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    lattice.push([i as f64 * 2.5, j as f64 * 2.5, k as f64 * 2.5]);
                }
            }
        }
        let center = [5.0, 5.0, 5.0];
        lattice.sort_by(|p, q| dist(*p, center).total_cmp(&dist(*q, center)));
        lattice.truncate(60);
        let mut jitter =
            |p: &Point| -> Point { std::array::from_fn(|k| p[k] + rng.gen_range(-0.1..0.1)) };
        let a: Vec<Point> = lattice.iter().map(&mut jitter).collect();
        let b: Vec<Point> = lattice[3..].iter().map(&mut jitter).collect();
        let (la, lb) = (vec![0u8; a.len()], vec![0u8; b.len()]);
        let capped = CommonSearch::new(1.0)
            .unwrap()
            .with_method(CommonMethod::Exact)
            .with_max_expansions(5_000)
            .unwrap()
            .with_strict(true);
        let started = std::time::Instant::now();
        let err = capped
            .align_labeled(
                &a,
                &la,
                &b,
                &lb,
                None,
                &mut CommonSearchWorkspace::default(),
            )
            .unwrap_err();
        match err {
            Error::InvalidParameter(msg) => assert!(msg.contains("max_expansions"), "{msg}"),
            other => panic!("unexpected {other:?}"),
        }
        assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
    }

    #[test]
    fn deterministic_across_threads() {
        let case = planted(11, 3, 3, true);
        let run = |threads| {
            in_pool(Some(threads), || {
                search().align_labeled(
                    &case.a,
                    &case.la,
                    &case.b,
                    &case.lb,
                    None,
                    &mut CommonSearchWorkspace::default(),
                )
            })
            .unwrap()
        };
        let one = run(1);
        assert!(one.as_ref().unwrap().is_some());
        assert_eq!(one, run(4));
        assert_eq!(one, run(1));
    }

    #[test]
    fn align_many_is_thread_independent_and_reports_the_lowest_error() {
        let base = planted(31, 2, 2, false);
        let others: Vec<Case> = (0..4).map(|k| planted(40 + k, 2, 3, k % 2 == 0)).collect();
        let disjoint = vec![99u8; base.b.len()];
        fn labeled<'a>(p: &'a [Point], l: &[u8]) -> Structure<'a> {
            Structure::new(p).with_labels(l).unwrap()
        }
        let a = labeled(&base.a, &base.la);
        let mut structures: Vec<Structure> = others.iter().map(|c| labeled(&c.b, &c.lb)).collect();
        structures.insert(1, labeled(&base.b, &base.lb));
        structures.push(labeled(&base.b, &disjoint));
        let opts = |threads| BatchOptions {
            threads,
            ..Default::default()
        };
        let c = search();
        let one = c.align_many(&a, &structures, &opts(Some(1))).unwrap();
        let four = c.align_many(&a, &structures, &opts(Some(4))).unwrap();
        let default = c.align_many(&a, &structures, &opts(None)).unwrap();
        assert_eq!(one, four);
        assert_eq!(one, default);
        assert_eq!(one.len(), structures.len());
        assert!(one.last().unwrap().is_none());
        for (r, s) in one.iter().zip(&structures) {
            assert_eq!(*r, c.align(&a, s).unwrap());
        }
        let mut bad = structures.clone();
        bad[2] = Structure::new(&[]).with_labels::<u8>(&[]).unwrap();
        let w = vec![1.0; base.b.len()];
        bad[4] = Structure::new(&base.b).with_weights(&w).unwrap();
        for threads in [Some(1), Some(4), None] {
            match c.align_many(&a, &bad, &opts(threads)) {
                Err(Error::Structure { index: 2, error }) => {
                    assert_eq!(*error, Error::Empty);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let far = [[1e160, 0.0, 0.0], [0.0; 3]];
        let far = labeled(&far, &base.la[..2]);
        assert_eq!(c.align_many(&far, &[], &opts(None)), Err(Error::OutOfRange));
    }

    #[test]
    fn rejects_weights_naming_the_search() {
        let case = planted(5, 2, 2, false);
        let w = vec![1.0; case.a.len()];
        let weighted = Structure::new(&case.a).with_weights(&w).unwrap();
        let plain = Structure::new(&case.b);
        for (x, y) in [(&weighted, &plain), (&plain, &weighted)] {
            match search().align(x, y) {
                Err(Error::InvalidParameter(msg)) => {
                    assert!(msg.contains("CommonSearch"), "{msg}")
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn exact_raises_only_with_a_periodic_larger_structure() {
        let case = planted(6, 3, 1, false);
        let cell = cubic(30.0);
        let a = || Structure::new(&case.a).with_labels(&case.la).unwrap();
        let b = || Structure::new(&case.b).with_labels(&case.lb).unwrap();
        assert!(case.a.len() > case.b.len());
        assert!(matches!(
            exact().align(&a().with_cell(cell.clone()), &b()),
            Err(Error::InvalidParameter(_))
        ));
        assert!(exact().align(&a(), &b().with_cell(cell.clone())).is_ok());
        let equal = planted(4, 2, 2, false);
        assert_eq!(equal.a.len(), equal.b.len());
        let eb = Structure::new(&equal.b).with_labels(&equal.lb).unwrap();
        let ea = Structure::new(&equal.a).with_labels(&equal.la).unwrap();
        assert!(matches!(
            exact().align(&ea, &eb.with_cell(cell)),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn reports_the_largest_matched_deviation() {
        let case = planted(7, 2, 2, true);
        let a = Structure::new(&case.a).with_labels(&case.la).unwrap();
        let b = Structure::new(&case.b).with_labels(&case.lb).unwrap();
        let found = search().align(&a, &b).unwrap().unwrap();
        let moved = found.apply(&case.b).unwrap();
        let worst = found
            .pairs_a
            .iter()
            .zip(&found.pairs_b)
            .map(|(&i, &j)| dist(case.a[i as usize], moved[j as usize]))
            .fold(0.0, f64::max);
        assert!((found.max_deviation() - worst).abs() < 1e-12);
        assert!(found.max_deviation() <= found.distance());
    }

    fn exact() -> CommonSearch {
        search().with_method(CommonMethod::Exact)
    }

    /// Ten rigid common atoms (noise 0.05) and extras that are not distance-consistent with them.
    fn rigid(seed: u64, inverted: bool) -> Case {
        let s = if inverted { -1.0 } else { 1.0 };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let rotation = random_rotation(&mut rng);
        let shift: Point = std::array::from_fn(|_| rng.gen_range(-5.0..5.0));
        let mut taken = Vec::new();
        let common = separated(&mut rng, 10, (0.0, 2.2), 1.0, &mut taken);
        let xa = separated(&mut rng, 4, (3.2, 5.0), 1.0, &mut taken);
        let xb = separated(&mut rng, 3, (3.2, 5.0), 1.0, &mut taken);
        let mut a: Vec<(u8, Point, Option<usize>)> = Vec::new();
        let mut b: Vec<(u8, Point, Option<usize>)> = Vec::new();
        for (k, &p) in common.iter().enumerate() {
            a.push(((k % 2) as u8, p, Some(k)));
            let mut q = move_point(p, &rotation, s, shift);
            for c in &mut q {
                *c += rng.gen_range(-0.05..0.05);
            }
            b.push(((k % 2) as u8, q, Some(k)));
        }
        for (k, &p) in xa.iter().enumerate() {
            a.push(((k % 2) as u8, p, None));
        }
        for (k, &p) in xb.iter().enumerate() {
            b.push(((k % 2) as u8, move_point(p, &rotation, s, shift), None));
        }
        a.shuffle(&mut rng);
        b.shuffle(&mut rng);
        let mut expected = Vec::new();
        for (i, ea) in a.iter().enumerate() {
            if let Some(k) = ea.2 {
                let j = b.iter().position(|eb| eb.2 == Some(k)).unwrap();
                expected.push((i as u32, j as u32));
            }
        }
        Case {
            a: a.iter().map(|e| e.1).collect(),
            la: a.iter().map(|e| e.0).collect(),
            b: b.iter().map(|e| e.1).collect(),
            lb: b.iter().map(|e| e.0).collect(),
            expected,
        }
    }

    #[test]
    fn exact_certifies_planted_common_part() {
        for seed in 0..20u64 {
            let case = rigid(seed, seed % 3 == 0);
            let r = align(&exact(), &case.a, &case.la, &case.b, &case.lb)
                .unwrap_or_else(|| panic!("seed {seed}: no common part"));
            assert_eq!(pairs_of(&r), case.expected, "seed {seed}");
            assert!(r.certified(), "seed {seed}: {:?}", r.upper_bound);
            assert!(r.exact_completed, "seed {seed}");
            assert!(matches!(r.source, Source::Clique { .. }), "seed {seed}");
            let moved = r.apply(&case.b).unwrap();
            for (&i, &j) in r.pairs_a.iter().zip(&r.pairs_b) {
                assert!(
                    dist(moved[j as usize], case.a[i as usize]) <= TOL,
                    "seed {seed}"
                );
            }
            let swapped = align(&exact(), &case.b, &case.lb, &case.a, &case.la).unwrap();
            assert_eq!(swapped.n_matched(), r.n_matched(), "seed {seed}");
            assert!(swapped.certified(), "seed {seed}");
        }
    }

    #[test]
    fn exact_at_least_frames() {
        let min2 = |c: CommonSearch| c.with_min_matched(2).unwrap();
        for seed in 0..50u64 {
            let (a, la, b, lb) = if seed % 5 == 4 {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut cloud = |n: usize| -> (Vec<Point>, Vec<u8>) {
                    let mut taken = Vec::new();
                    let p = separated(&mut rng, n, (0.0, 3.0), 0.8, &mut taken);
                    (p, (0..n).map(|k| (k % 2) as u8).collect())
                };
                let (a, la) = cloud(7);
                let (b, lb) = cloud(8);
                (a, la, b, lb)
            } else {
                let case = planted(
                    seed,
                    (seed % 3) as usize,
                    (seed % 4) as usize,
                    seed % 2 == 0,
                );
                (case.a, case.la, case.b, case.lb)
            };
            let frames = align(&min2(search()), &a, &la, &b, &lb).map_or(0, |r| r.n_matched());
            let exact = align(&min2(exact()), &a, &la, &b, &lb);
            let found = exact.as_ref().map_or(0, |r| r.n_matched());
            assert!(
                found >= frames,
                "seed {seed}: exact {found} < frames {frames}"
            );
            if let Some(r) = exact {
                assert!(r.upper_bound.unwrap() >= r.n_matched(), "seed {seed}");
            }
        }
    }

    #[test]
    fn guards_are_visible() {
        let case = planted(3, 4, 4, false);
        let frames = align(&search(), &case.a, &case.la, &case.b, &case.lb).unwrap();
        for limited in [
            exact().with_max_expansions(1).unwrap(),
            exact().with_max_nodes(5).unwrap(),
        ] {
            let r = align(&limited, &case.a, &case.la, &case.b, &case.lb).unwrap();
            assert!(!r.exact_completed);
            assert_eq!(r.upper_bound, None);
            assert!(!r.certified());
            assert_eq!(pairs_of(&r), pairs_of(&frames));
            assert!(matches!(r.source, Source::Frame { .. }));
        }
        for (limited, name) in [
            (exact().with_max_expansions(1).unwrap(), "max_expansions"),
            (exact().with_max_nodes(5).unwrap(), "max_nodes"),
        ] {
            let err = limited
                .with_strict(true)
                .align_labeled(
                    &case.a,
                    &case.la,
                    &case.b,
                    &case.lb,
                    None,
                    &mut CommonSearchWorkspace::default(),
                )
                .unwrap_err();
            match err {
                Error::InvalidParameter(msg) => assert!(msg.contains(name), "{msg}"),
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    /// The four atoms nearest each line atom are collinear, so the frames come from a basis widened to the far triangle, which matches only itself; the line is found from its own axis.
    #[test]
    fn frames_find_a_line_beside_a_matching_triangle() {
        let a = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 100.0],
            [1.0, 0.0, 100.0],
            [0.0, 1.0, 100.0],
        ];
        let b = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 25.0, 0.0],
            [0.0, 0.0, 200.0],
            [1.0, 0.0, 200.0],
            [0.0, 1.0, 200.0],
        ];
        let labels = [0u8, 1, 1, 1, 1, 1, 2, 3, 3];
        let r = align(&CommonSearch::new(0.3).unwrap(), &a, &labels, &b, &labels).unwrap();
        assert_eq!(r.pairs_a, vec![0, 1, 2, 3, 4]);
    }

    /// Every center's nearest atoms are decoys placed elsewhere in `b`, so only the line from atom 0 to atom 2 gives a frame candidate; the translation-only fallback keeps the shifted cluster of atoms 0, 4, 5 and 6, which the line start misses.
    #[test]
    fn frames_keep_the_fallback_when_it_beats_the_only_line() {
        let a = [
            [0.0, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, 2.5, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 3.0, 0.0],
            [10.0, 0.0, 3.0],
            [10.4, 0.3, 0.2],
            [9.7, 0.2, -0.4],
            [10.3, 3.4, 0.1],
            [9.6, 2.8, 0.4],
            [10.4, 0.1, 3.3],
            [9.7, -0.3, 2.7],
        ];
        let b = [
            [50.0, 0.0, 0.0],
            [0.0, 0.0, 120.0],
            [50.0, 2.0, 0.0],
            [0.0, 0.0, 160.0],
            [60.0, 0.0, 0.0],
            [60.0, 3.0, 0.0],
            [60.0, 0.0, 3.0],
            [0.0, 0.0, 240.0],
            [0.0, 0.0, 260.0],
            [0.0, 0.0, 280.0],
            [0.0, 0.0, 300.0],
            [0.0, 0.0, 320.0],
            [0.0, 0.0, 340.0],
            [0.0, 0.0, -300.0],
        ];
        let la: Vec<u8> = (0..13).collect();
        let lb: Vec<u8> = (0..14).collect();
        let lax = CommonSearch::new(0.1).unwrap().with_k_ref(2).unwrap();
        let r = align(&lax, &a, &la, &b, &lb).unwrap();
        assert_eq!(
            (r.pairs_a.clone(), r.source),
            (vec![0, 4, 5, 6], Source::Fallback)
        );
        let strict = lax.with_strict(true);
        let line = align(&strict, &a, &la, &b, &lb);
        assert!(line.is_none_or(|m| matches!(m.source, Source::Frame { .. })));
    }

    #[test]
    fn exact_falls_back_to_frames_when_uncertified() {
        let mut uncertified = 0;
        let mut from_frames = 0;
        for seed in 0..10u64 {
            let case = planted_beyond(seed, 2, 2, seed % 2 == 0, 0.6);
            let frames = align(&search(), &case.a, &case.la, &case.b, &case.lb).unwrap();
            let r = align(&exact(), &case.a, &case.la, &case.b, &case.lb).unwrap();
            assert!(r.exact_completed, "seed {seed}");
            assert!(r.n_matched() >= frames.n_matched(), "seed {seed}");
            if !r.certified() {
                uncertified += 1;
                assert!(r.upper_bound.unwrap() > r.n_matched(), "seed {seed}");
                from_frames += matches!(r.source, Source::Frame { .. }) as usize;
            }
        }
        assert!(uncertified > 0);
        assert!(from_frames > 0);
    }

    #[test]
    fn work_limit_flags_or_names_max_work() {
        let named = |r: Result<Option<CommonMatch>>| match r.unwrap_err() {
            Error::Incomplete(msg) => assert!(msg.contains("max_work"), "{msg}"),
            other => panic!("unexpected {other:?}"),
        };
        let run = |m: &CommonSearch, case: &Case| {
            m.align_labeled(
                &case.a,
                &case.la,
                &case.b,
                &case.lb,
                None,
                &mut CommonSearchWorkspace::default(),
            )
        };
        let case = planted(3, 4, 4, false);
        assert!(
            align(&search(), &case.a, &case.la, &case.b, &case.lb)
                .unwrap()
                .search_complete
        );
        let limited = search().with_max_work(Some(1)).unwrap();
        let r = run(&limited, &case).unwrap().unwrap();
        assert!(!r.search_complete);
        let moved = r.apply(&case.b).unwrap();
        for (&i, &j) in r.pairs_a.iter().zip(&r.pairs_b) {
            assert!(dist(moved[j as usize], case.a[i as usize]) <= TOL);
        }
        named(run(&limited.clone().with_strict(true), &case));

        let uncertified = (0..10u64)
            .map(|seed| planted_beyond(seed, 2, 2, seed % 2 == 0, 0.6))
            .find(|case| !run(&exact(), case).unwrap().unwrap().certified())
            .expect("a case the exact search cannot certify");
        let limited = exact().with_max_work(Some(1)).unwrap();
        let r = run(&limited, &uncertified).unwrap().unwrap();
        assert!(r.exact_completed && !r.search_complete);
        named(run(&limited.with_strict(true), &uncertified));
    }

    #[test]
    fn exact_rejects_cell() {
        let case = planted(4, 2, 2, false);
        let cell = cubic(30.0);
        let err = exact()
            .align_labeled(
                &case.a,
                &case.la,
                &case.b,
                &case.lb,
                Some(&cell),
                &mut CommonSearchWorkspace::default(),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidParameter(_)));
    }

    /// Seven pairs deviate by 0.29 at the identity and three decoys by 0.55; the least-squares fit of the seven leaves the worst at 0.35, beyond the tolerance.
    #[test]
    fn keeps_pairs_a_least_squares_refit_pushes_beyond_tolerance() {
        let b: Vec<Point> = vec![
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 2.0, 0.0],
            [-1.0, -2.0, 0.0],
            [-1.0, 0.0, 2.0],
            [-10.0, 1.0, 0.0],
            [-10.0, -1.0, 0.0],
            [-10.0, 0.0, 1.0],
        ];
        let mut a = b.clone();
        for p in &mut a[..7] {
            p[0] *= 1.29;
        }
        for p in &mut a[7..] {
            p[0] -= 0.55;
        }
        let labels = [0u8; 10];
        let c = CommonSearch::new(TOL)
            .unwrap()
            .with_method(CommonMethod::Exact);
        let r = align(&c, &a, &labels, &b, &labels).unwrap();
        assert_eq!(r.pairs_a, (0..7).collect::<Vec<u32>>());
        let moved = r.apply(&b).unwrap();
        for (&i, &j) in r.pairs_a.iter().zip(&r.pairs_b) {
            assert!(dist(moved[j as usize], a[i as usize]) <= TOL);
        }
    }

    #[test]
    fn rejects_bad_settings() {
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-200] {
            assert!(
                matches!(
                    CommonSearch::new(tolerance),
                    Err(Error::InvalidParameter(_))
                ),
                "{tolerance}"
            );
        }
        let c = search();
        assert!(c.clone().with_k_ref(1).is_err());
        assert!(c.clone().with_n_frames(0).is_err());
        assert!(c.clone().with_max_pairs(0).is_err());
        assert!(c.clone().with_min_matched(0).is_err());
        assert!(c.clone().with_max_iter(0).is_err());
        assert!(c.clone().with_max_nodes(0).is_err());
        assert!(c.clone().with_max_expansions(0).is_err());
        assert!(c.clone().with_max_work(Some(0)).is_err());
        assert_eq!(c.max_work(), None);
        assert_eq!(
            c.clone().with_max_work(Some(5)).unwrap().max_work(),
            Some(5)
        );
        let p = [[0.0; 3], [1.0, 0.0, 0.0]];
        let mut ws = CommonSearchWorkspace::default();
        assert!(matches!(
            c.align_labeled(&p, &[0u8], &p, &[0u8, 0], None, &mut ws),
            Err(Error::ShapeMismatch { .. })
        ));
        assert!(matches!(
            c.align_labeled(&p, &[0u8, 0], &[], &[], None, &mut ws),
            Err(Error::Empty)
        ));
        assert!(matches!(
            c.align_labeled(&p, &[0u8, 0], &[[f64::NAN; 3]], &[0u8], None, &mut ws),
            Err(Error::NonFinite)
        ));
    }
}
