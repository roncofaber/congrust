use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::blocks::cell::Cell;
use crate::{Alignment, Error, Point, Result};

const CELL_RTOL: f64 = 1e-5;
const CELL_ATOL: f64 = 1e-8;
const WEIGHT_RTOL: f64 = 1e-9;

/// An atom label: an integer or a string. Labels compare exactly; an integer never equals a string.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Label {
    Int(i64),
    Str(Arc<str>),
}

impl std::fmt::Debug for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Label::Int(i) => write!(f, "{i}"),
            Label::Str(s) => write!(f, "{s:?}"),
        }
    }
}

impl From<&str> for Label {
    fn from(s: &str) -> Self {
        Label::Str(s.into())
    }
}

impl From<String> for Label {
    fn from(s: String) -> Self {
        Label::Str(s.into())
    }
}

impl From<&String> for Label {
    fn from(s: &String) -> Self {
        Label::Str(s.as_str().into())
    }
}

macro_rules! label_from_int {
    ($($t:ty),*) => {$(
        impl From<$t> for Label {
            fn from(i: $t) -> Self {
                Label::Int(i64::from(i))
            }
        }
    )*};
}
label_from_int!(i8, i16, i32, i64, u8, u16, u32);

macro_rules! label_try_from_int {
    ($($t:ty),*) => {$(
        impl TryFrom<$t> for Label {
            type Error = Error;
            fn try_from(i: $t) -> Result<Self> {
                i64::try_from(i).map(Label::Int).map_err(|_| {
                    Error::InvalidParameter(format!("integer label {i} does not fit in i64"))
                })
            }
        }
    )*};
}
label_try_from_int!(u64, usize, i128, u128);

#[derive(Debug, Clone)]
struct Labels {
    /// Per atom, the index of its label in order of first appearance.
    ids: Vec<u32>,
    distinct: Vec<Label>,
}

fn check_label_kinds(distinct: &[Label]) -> Result<()> {
    let ints = distinct
        .iter()
        .filter(|l| matches!(l, Label::Int(_)))
        .count();
    if ints != 0 && ints != distinct.len() {
        return Err(Error::InvalidGroups(
            "labels mix integers and strings".into(),
        ));
    }
    Ok(())
}

/// Atom positions with optional labels, weights and a periodic cell.
///
/// Atoms pair only within equal labels, and the atom order may differ between two structures. Labels are encoded as integer codes when they are set and compared exactly.
#[derive(Debug, Clone)]
pub struct Structure<'a> {
    positions: &'a [Point],
    labels: Option<Labels>,
    weights: Option<&'a [f64]>,
    cell: Option<Box<Cell>>,
}

impl<'a> Structure<'a> {
    pub fn new(positions: &'a [Point]) -> Structure<'a> {
        Structure {
            positions,
            labels: None,
            weights: None,
            cell: None,
        }
    }

    /// One label per atom; atoms pair only within equal labels. Integer labels of any width are accepted and an integer that does not fit in `i64` is an error.
    pub fn with_labels<L: Clone + TryInto<Label>>(mut self, labels: &[L]) -> Result<Self>
    where
        Error: From<L::Error>,
    {
        if labels.len() != self.positions.len() {
            return Err(Error::ShapeMismatch {
                expected: self.positions.len(),
                found: labels.len(),
            });
        }
        let mut slot: HashMap<Label, u32> = HashMap::new();
        let mut distinct: Vec<Label> = Vec::new();
        let mut ids = Vec::with_capacity(labels.len());
        for label in labels {
            let label: Label = label.clone().try_into()?;
            let id = match slot.get(&label) {
                Some(&id) => id,
                None => {
                    let id = distinct.len() as u32;
                    slot.insert(label.clone(), id);
                    distinct.push(label);
                    id
                }
            };
            ids.push(id);
        }
        check_label_kinds(&distinct)?;
        self.labels = Some(Labels { ids, distinct });
        Ok(self)
    }

    /// Sets the labels from a table of distinct `labels` and one index (`codes`) per atom, like the codes and categories of `numpy.unique(..., return_inverse=True)` or a pandas `Categorical`. It spares a caller that already holds the encoding, such as one encoding a large batch once, the hashing of `with_labels`, and gives the same result as `with_labels` of the expanded labels. It returns an error if `codes` does not have one entry per atom, a code is not below `labels.len()`, the labels the atoms use repeat or mix str and int.
    pub fn with_label_codes(mut self, codes: &[u32], labels: Vec<Label>) -> Result<Self> {
        if codes.len() != self.positions.len() {
            return Err(Error::ShapeMismatch {
                expected: self.positions.len(),
                found: codes.len(),
            });
        }
        let mut remap = vec![u32::MAX; labels.len()];
        let mut used: Vec<Label> = Vec::new();
        let mut out = Vec::with_capacity(codes.len());
        for &code in codes {
            let Some(slot) = remap.get_mut(code as usize) else {
                return Err(Error::InvalidParameter(format!(
                    "label index {code} is out of range for {} distinct labels",
                    labels.len()
                )));
            };
            if *slot == u32::MAX {
                *slot = used.len() as u32;
                used.push(labels[code as usize].clone());
            }
            out.push(*slot);
        }
        let repeats = if used.len() <= 16 {
            (1..used.len()).any(|i| used[..i].contains(&used[i]))
        } else {
            used.iter().collect::<std::collections::HashSet<_>>().len() != used.len()
        };
        if repeats {
            return Err(Error::InvalidGroups("distinct labels repeat".into()));
        }
        check_label_kinds(&used)?;
        self.labels = Some(Labels {
            ids: out,
            distinct: used,
        });
        Ok(self)
    }

    /// One positive, finite weight per atom, constant within each label. The aligners minimise the weighted sum of squared deviations and centre on the weighted centroid. Weights on one structure of a pair are used for both; weights on both must agree per label. Candidate stages stay unweighted, the final fit and the reported distance, rmsd and translation are weighted, and `max_deviation` is not. Branch and bound methods reject weights. The final weighted fit alternates assignment and rotation for at most 100 iterations and then keeps the last rotation, so on a pathological input it can stop before the permutation settles.
    pub fn with_weights(mut self, weights: &'a [f64]) -> Result<Self> {
        if weights.len() != self.positions.len() {
            return Err(Error::ShapeMismatch {
                expected: self.positions.len(),
                found: weights.len(),
            });
        }
        if let Some(i) = weights.iter().position(|w| !(w.is_finite() && *w > 0.0)) {
            return Err(Error::InvalidParameter(format!(
                "weight {i} is {}; weights must be positive and finite",
                weights[i]
            )));
        }
        self.weights = Some(weights);
        Ok(self)
    }

    pub fn with_cell(mut self, cell: Cell) -> Self {
        self.cell = Some(Box::new(cell));
        self
    }

    pub fn positions(&self) -> &'a [Point] {
        self.positions
    }

    pub fn weights(&self) -> Option<&'a [f64]> {
        self.weights
    }

    pub fn cell(&self) -> Option<&Cell> {
        self.cell.as_deref()
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

impl Structure<'_> {
    /// The label of every atom in order, or `None` for an unlabelled structure.
    pub fn labels(&self) -> Option<impl ExactSizeIterator<Item = &Label> + '_> {
        self.labels
            .as_ref()
            .map(|l| l.ids.iter().map(|&id| &l.distinct[id as usize]))
    }

    /// The label of every atom, or one shared label for an unlabelled structure.
    pub(crate) fn label_vec(&self) -> Vec<Label> {
        match &self.labels {
            Some(l) => l
                .ids
                .iter()
                .map(|&id| l.distinct[id as usize].clone())
                .collect(),
            None => vec![Label::Int(0); self.positions.len()],
        }
    }

    pub(crate) fn is_labelled(&self) -> bool {
        self.labels.is_some()
    }
}

/// The labels of the two structures of a search, which are both given or both absent.
pub(crate) fn search_labels(a: &Structure, b: &Structure) -> Result<(Vec<Label>, Vec<Label>)> {
    if a.is_labelled() != b.is_labelled() {
        return Err(Error::InvalidGroups(
            "one structure has labels and the other has none".into(),
        ));
    }
    Ok((a.label_vec(), b.label_vec()))
}

/// Rejects weights on either structure, naming the search that does not take them.
pub(crate) fn reject_weights(search: &str, structures: &[&Structure]) -> Result<()> {
    if structures.iter().any(|s| s.weights.is_some()) {
        return Err(Error::InvalidParameter(format!(
            "{search} does not support weights; remove them from the structures"
        )));
    }
    Ok(())
}

/// The cell a search uses. The smaller structure is a finite set of atoms whose cell is not used; the larger one supplies the cell. With equal sizes the cell of `b` is used and the two cells, when both are present, must agree.
pub(crate) fn search_cell<'s>(a: &'s Structure, b: &'s Structure) -> Result<Option<&'s Cell>> {
    use std::cmp::Ordering;
    Ok(match a.len().cmp(&b.len()) {
        Ordering::Greater => a.cell.as_deref(),
        Ordering::Less => b.cell.as_deref(),
        Ordering::Equal => {
            if let (Some(ca), Some(cb)) = (&a.cell, &b.cell) {
                if !cells_agree(ca, cb) {
                    return Err(Error::InvalidParameter(
                        "the structures have the same size and their cells disagree".into(),
                    ));
                }
            }
            if a.cell.is_some() && b.cell.is_none() {
                return Err(Error::InvalidParameter(
                    "the structures have the same size, so the cell of b is used and a has the only cell; put the cell on b (or on both, agreeing)".into(),
                ));
            }
            b.cell.as_deref()
        }
    })
}

fn cells_agree(a: &Cell, b: &Cell) -> bool {
    a.lattice()
        .iter()
        .flatten()
        .zip(b.lattice().iter().flatten())
        .all(|(x, y)| (x - y).abs() <= CELL_ATOL + CELL_RTOL * x.abs().max(y.abs()))
}

/// The part of a [`Canonical`] a batch keeps per target, so that the reference's ids and cell are not repeated for every target.
pub(crate) struct Laid<'a> {
    pub target: Cow<'a, [Point]>,
    pub target_order: Option<Vec<u32>>,
    pub label_weights: Option<Vec<f64>>,
}

/// The target laid out in the reference's atom order, with the reference's label ids and the cell they share.
pub(crate) struct Canonical<'a> {
    pub reference: &'a [Point],
    pub target: Cow<'a, [Point]>,
    /// The reference's label id per atom, in order of first appearance; the group layout.
    pub ids: Vec<u32>,
    pub cell: Option<Cell>,
    pub(crate) target_order: Option<Vec<u32>>,
    /// The weight of each label, from whichever structure carries weights; `None` when neither does.
    pub label_weights: Option<Vec<f64>>,
}

fn agree(a: f64, b: f64) -> bool {
    (a - b).abs() <= WEIGHT_RTOL * a.abs().max(b.abs())
}

/// The weight of each label of one structure, which must be constant within a label.
fn weights_by_label(
    who: &str,
    ids: &[u32],
    weights: &[f64],
    n_labels: usize,
    name: &dyn Fn(usize) -> String,
) -> Result<Vec<f64>> {
    let mut found: Vec<Option<f64>> = vec![None; n_labels];
    for (&id, &w) in ids.iter().zip(weights) {
        match &mut found[id as usize] {
            slot @ None => *slot = Some(w),
            Some(first) if agree(*first, w) => {}
            Some(first) => {
                return Err(Error::InvalidParameter(format!(
                    "the weights of the {who} differ within {}: {first} and {w}; weights must be equal within a label, and an unlabelled structure is one label (give labels to weigh atoms differently)",
                    name(id as usize)
                )))
            }
        }
    }
    Ok(found.into_iter().map(|w| w.unwrap_or(1.0)).collect())
}

impl<'a> Canonical<'a> {
    pub fn new(reference: &Structure<'a>, target: &Structure<'a>) -> Result<Self> {
        let cell = match (&reference.cell, &target.cell) {
            (None, None) => None,
            (Some(a), Some(b)) if cells_agree(a, b) => Some(Cell::clone(a)),
            (Some(_), Some(_)) => {
                return Err(Error::InvalidParameter(
                    "the cells of the two structures disagree".into(),
                ))
            }
            _ => {
                return Err(Error::InvalidParameter(
                    "only one of the two structures has a cell".into(),
                ))
            }
        };
        if reference.len() != target.len() {
            return Err(Error::ShapeMismatch {
                expected: reference.len(),
                found: target.len(),
            });
        }
        let (ids, target_ids, target_order, distinct) = match (&reference.labels, &target.labels) {
            (None, None) => (
                vec![0u32; reference.len()],
                vec![0u32; reference.len()],
                None,
                None,
            ),
            (Some(r), Some(t)) => {
                if let (Some(a), Some(b)) = (r.distinct.first(), t.distinct.first()) {
                    if matches!(a, Label::Int(_)) != matches!(b, Label::Int(_)) {
                        let kind = |l: &Label| {
                            if matches!(l, Label::Int(_)) {
                                "integer"
                            } else {
                                "string"
                            }
                        };
                        return Err(Error::InvalidGroups(format!(
                            "the label types differ: the reference has {} labels and the target has {} labels",
                            kind(a),
                            kind(b)
                        )));
                    }
                }
                let known: HashMap<&Label, u32> = r
                    .distinct
                    .iter()
                    .enumerate()
                    .map(|(id, l)| (l, id as u32))
                    .collect();
                let mut extra = 0u32;
                let mapped: Vec<u32> = t
                    .distinct
                    .iter()
                    .map(|l| {
                        known.get(l).copied().unwrap_or_else(|| {
                            extra += 1;
                            r.distinct.len() as u32 + extra - 1
                        })
                    })
                    .collect();
                let target_ids: Vec<u32> = t.ids.iter().map(|&id| mapped[id as usize]).collect();
                let n_ids = r.distinct.len() + extra as usize;
                let count = |ids: &[u32]| {
                    let mut counts = vec![0u32; n_ids];
                    for &id in ids {
                        counts[id as usize] += 1;
                    }
                    counts
                };
                let (reference_counts, target_counts) = (count(&r.ids), count(&target_ids));
                if reference_counts != target_counts {
                    return Err(Error::InvalidGroups(format!(
                        "the structures have different label counts: reference {:?}, target {:?} (labels in order of first appearance in the reference, then labels only in the target)",
                        &reference_counts[..r.distinct.len()],
                        target_counts
                    )));
                }
                let order: Option<Vec<u32>> = if target_ids == r.ids {
                    None
                } else {
                    let mut queues: Vec<std::collections::VecDeque<u32>> =
                        vec![Default::default(); n_ids];
                    for (j, &id) in target_ids.iter().enumerate() {
                        queues[id as usize].push_back(j as u32);
                    }
                    Some(
                        r.ids
                            .iter()
                            .map(|&id| {
                                queues[id as usize].pop_front().ok_or_else(|| {
                                    Error::InvalidGroups("label counts are inconsistent".into())
                                })
                            })
                            .collect::<Result<Vec<u32>>>()?,
                    )
                };
                (r.ids.clone(), target_ids, order, Some(&r.distinct))
            }
            _ => {
                return Err(Error::InvalidGroups(
                    "one structure has labels and the other has none".into(),
                ))
            }
        };
        let n_labels = distinct.map_or(1, |d| d.len());
        let name = |id: usize| match distinct {
            Some(d) => format!("label {:?}", d[id]),
            None => "the structure".to_string(),
        };
        let reference_weights = reference
            .weights
            .map(|w| weights_by_label("reference", &ids, w, n_labels, &name))
            .transpose()?;
        let target_weights = target
            .weights
            .map(|w| weights_by_label("target", &target_ids, w, n_labels, &name))
            .transpose()?;
        let label_weights = match (reference_weights, target_weights) {
            (Some(r), Some(t)) => {
                if let Some(id) = (0..n_labels).find(|&id| !agree(r[id], t[id])) {
                    return Err(Error::InvalidParameter(format!(
                        "the structures weigh {} differently: {} and {}",
                        name(id),
                        r[id],
                        t[id]
                    )));
                }
                Some(r)
            }
            (Some(w), None) | (None, Some(w)) => Some(w),
            (None, None) => None,
        };
        let target_points = match &target_order {
            None => Cow::Borrowed(target.positions),
            Some(order) => Cow::Owned(
                order
                    .iter()
                    .map(|&j| target.positions[j as usize])
                    .collect(),
            ),
        };
        Ok(Canonical {
            reference: reference.positions,
            target: target_points,
            ids,
            cell,
            target_order,
            label_weights,
        })
    }

    /// What a batch keeps of each target once it is validated and laid out.
    pub(crate) fn into_laid(self) -> Laid<'a> {
        Laid {
            target: self.target,
            target_order: self.target_order,
            label_weights: self.label_weights,
        }
    }

    /// The weight of each atom in the reference's order.
    pub fn atom_weights(&self) -> Option<Vec<f64>> {
        self.label_weights
            .as_ref()
            .map(|w| self.ids.iter().map(|&id| w[id as usize]).collect())
    }

    /// Rewrites the permutation of a result found on the reordered target so that it indexes the caller's target.
    pub fn restore(&self, mut alignment: Alignment) -> Alignment {
        if let Some(order) = &self.target_order {
            for p in &mut alignment.permutation.0 {
                *p = order[*p as usize];
            }
        }
        alignment
    }
}

/// Merges the label weights of the structures of one batch call, which must agree wherever more than one carries weights.
pub(crate) fn merge_label_weights<'w>(
    layout: Option<&[f64]>,
    others: impl Iterator<Item = (usize, Option<&'w [f64]>)>,
    wrap: impl Fn(usize, Error) -> Error,
) -> Result<Option<Vec<f64>>> {
    let mut merged: Option<Vec<f64>> = layout.map(<[f64]>::to_vec);
    for (i, weights) in others {
        match (&merged, weights) {
            (_, None) => {}
            (None, Some(w)) => merged = Some(w.to_vec()),
            (Some(m), Some(w)) => {
                if let Some(id) = m.iter().zip(w).position(|(&a, &b)| !agree(a, b)) {
                    return Err(wrap(
                        i,
                        Error::InvalidParameter(format!(
                            "its weights disagree with the other structures of the call for the label at position {id} in order of first appearance in the reference: {} and {}",
                            w[id], m[id]
                        )),
                    ));
                }
            }
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagonal(x: f64) -> Cell {
        Cell::new([[x, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap()
    }

    #[test]
    fn labels_lists_each_atom_in_order_or_none() {
        let points = [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(Structure::new(&points).labels().is_none());
        let labelled = Structure::new(&points)
            .with_labels(&["b", "a", "b"])
            .unwrap();
        let labels: Vec<&Label> = labelled.labels().unwrap().collect();
        assert_eq!(
            labels,
            [&Label::from("b"), &Label::from("a"), &Label::from("b")]
        );
    }

    #[test]
    fn structures_stay_small_for_large_batches() {
        assert!(std::mem::size_of::<Structure>() <= 128);
        assert!(std::mem::size_of::<Laid>() <= 96);
    }

    #[test]
    fn cells_agree_is_symmetric() {
        let x = 10.0;
        let y = x + CELL_ATOL + CELL_RTOL * x * 1.0000005;
        assert_eq!(
            cells_agree(&diagonal(x), &diagonal(y)),
            cells_agree(&diagonal(y), &diagonal(x))
        );
    }
}
