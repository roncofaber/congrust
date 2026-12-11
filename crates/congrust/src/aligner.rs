use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use crate::alignment::Method;
use crate::batch::{self, Alignments, BatchOptions};
use crate::blocks::cell::Cell;
use crate::blocks::groups::Groups;
use crate::structure::{merge_label_weights, Canonical, Laid};
use crate::{Alignment, Error, Point, Result, Structure};

/// Aligns one structure onto another; atoms pair only within equal labels.
pub trait Aligner: Sync {
    fn align(&self, reference: &Structure, target: &Structure) -> Result<Alignment>;

    /// Aligns every target onto `reference`, giving a result of shape (1, targets.len()). Each target is laid out in the reference's label order separately and its permutations index the caller's arrays. An error names the index of the failing target.
    fn align_many(
        &self,
        reference: &Structure,
        targets: &[Structure],
        opts: &BatchOptions,
    ) -> Result<Alignments>;

    /// Aligns structures against each other. Without `others` the result is (n, n) with an exact zero diagonal, the cell at (i, j) aligning structure j onto structure i. With `others` it is (structures.len(), others.len()) and the cell at (i, j) aligns `others[j]` onto `structures[i]`. The first structure of `structures` sets the label layout of the whole call, and each permutation indexes the caller's atoms of its target structure. Errors name the failing index, in `others` for those structures.
    fn pairwise(
        &self,
        structures: &[Structure],
        others: Option<&[Structure]>,
        opts: &BatchOptions,
    ) -> Result<Alignments>;
}

/// The group-parameterised kernels that the batch functions drive; the public aligners wrap them.
pub(crate) trait GroupAligner: Sync {
    type Prepared: Send + Sync;
    type Workspace: Send;

    fn groups(&self) -> &Groups;

    /// The public method this kernel implements.
    fn producer(&self) -> Method;

    /// Records the producing method on a result; a combinator that chooses among members records the winner itself and keeps its results as they are.
    fn named(&self, alignment: Alignment) -> Alignment {
        alignment.named(self.producer())
    }

    /// Whether aligning `B` onto `A` gives the transpose of aligning `A` onto `B`; batch `pairwise` aligns each pair once only for symmetric methods and takes the better direction otherwise.
    fn symmetric(&self) -> bool {
        true
    }

    /// The certificate tolerance `abs_tol + rel_tol * distance` of a kernel that proves lower bounds, `None` for one that does not.
    fn certificate_tolerance(&self, _distance: f64) -> Option<f64> {
        None
    }

    /// Whether the alignments follow the periodic convention, whose results store their cell.
    fn periodic(&self) -> bool {
        self.periodic_cell().is_some()
    }

    /// The cell of a periodic method.
    fn periodic_cell(&self) -> Option<&Cell> {
        None
    }
    fn prepare(&self, structure: &[Point]) -> Result<Self::Prepared>;

    /// Records whether a prepared structure carries weights of its own; a pair is aligned under the weights of the call only when one of its structures does.
    fn set_weighted(&self, _prepared: &mut Self::Prepared, _weighted: bool) {}

    fn workspace(&self) -> Self::Workspace;
    fn align_prepared(
        &self,
        reference: &Self::Prepared,
        target: &Self::Prepared,
        ws: &mut Self::Workspace,
    ) -> Result<Alignment>;

    fn align(&self, reference: &[Point], target: &[Point]) -> Result<Alignment> {
        let reference = self.prepare(reference)?;
        let target = self.prepare(target)?;
        let mut ws = self.workspace();
        Ok(self.named(self.align_prepared(&reference, &target, &mut ws)?))
    }

    /// The name of the method when its search or certificate is only valid for the unweighted objective, so that weighted structures are rejected.
    fn weights_unsupported(&self) -> Option<&'static str> {
        None
    }

    /// Refits a result found by the unweighted search under per-atom `weights` in the reference's order, giving absolute transforms and weighted metrics.
    fn refit_weighted(
        &self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
        found: Alignment,
    ) -> Result<Alignment> {
        crate::blocks::refine::refit_weighted(reference, target, weights, self.groups(), found)
    }

    /// Aligns and refits under `weights`; a combinator that chooses among several searches refits each before comparing.
    #[allow(clippy::too_many_arguments)]
    fn align_prepared_weighted(
        &self,
        reference: &Self::Prepared,
        target: &Self::Prepared,
        reference_points: &[Point],
        target_points: &[Point],
        weights: &[f64],
        ws: &mut Self::Workspace,
    ) -> Result<Alignment> {
        let found = self.align_prepared(reference, target, ws)?;
        self.refit_weighted(reference_points, target_points, weights, found)
    }

    fn align_weighted(
        &self,
        reference: &[Point],
        target: &[Point],
        weights: &[f64],
    ) -> Result<Alignment> {
        let prepared_reference = self.prepare(reference)?;
        let prepared_target = self.prepare(target)?;
        let mut ws = self.workspace();
        Ok(self.named(self.align_prepared_weighted(
            &prepared_reference,
            &prepared_target,
            reference,
            target,
            weights,
            &mut ws,
        )?))
    }

    /// Turns the result of aligning `B` onto `A` into the result of aligning `A` onto `B`.
    fn transposed(&self, forward: &Alignment) -> Result<Alignment> {
        forward.inverse()
    }
}

/// A kernel that can be rebuilt for another composition of the atoms.
pub(crate) trait Recompose: Clone + Send + Sync {
    /// The same settings over `groups`, and over `cell` for periodic kernels.
    fn recompose(&self, groups: Groups, cell: Option<&Cell>) -> Result<Self>;
}

/// Builder methods of a public aligner that rebuild the kernel template; `plain` ones cannot fail, `checked` ones return the kernel's validation error.
macro_rules! builders {
    ($aligner:ident; plain { $($plain:ident($pa:ident: $pt:ty)),* $(,)? } checked { $($checked:ident($ca:ident: $ct:ty)),* $(,)? }) => {
        impl $aligner {
            $(pub fn $plain(self, $pa: $pt) -> Self {
                Self(self.0.map(|kernel| kernel.$plain($pa)))
            })*
            $(pub fn $checked(self, $ca: $ct) -> Result<Self> {
                Ok(Self(self.0.try_map(|kernel| kernel.$checked($ca))?))
            })*
        }
    };
}
pub(crate) use builders;

/// Declares a public aligner as a wrapper around the cached labelled form of its kernel.
macro_rules! public_aligner {
    ($(#[$meta:meta])* $name:ident($kernel:ty)) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(pub(crate) $crate::aligner::Labelled<$kernel>);

        impl $crate::aligner::Aligner for $name {
            fn align(
                &self,
                reference: &$crate::Structure,
                target: &$crate::Structure,
            ) -> $crate::Result<$crate::Alignment> {
                self.0.align(reference, target)
            }

            fn align_many(
                &self,
                reference: &$crate::Structure,
                targets: &[$crate::Structure],
                opts: &$crate::BatchOptions,
            ) -> $crate::Result<$crate::Alignments> {
                self.0.align_many(reference, targets, opts)
            }

            fn pairwise(
                &self,
                structures: &[$crate::Structure],
                others: Option<&[$crate::Structure]>,
                opts: &$crate::BatchOptions,
            ) -> $crate::Result<$crate::Alignments> {
                self.0.pairwise(structures, others, opts)
            }
        }
    };
}
pub(crate) use public_aligner;

type Key = (Vec<u32>, Option<[u64; 9]>);

const CACHE_LIMIT: usize = 256;

/// An aligner over labelled structures: a kernel template whose group-parameterised copies are cached per composition, so repeated calls with the same label counts do not rebuild tables.
pub(crate) struct Labelled<K: Recompose + GroupAligner> {
    template: K,
    cache: Mutex<HashMap<Key, Arc<K>>>,
}

impl<K: Recompose + GroupAligner> Clone for Labelled<K> {
    fn clone(&self) -> Self {
        Labelled::from_kernel(self.template.clone())
    }
}

impl<K: Recompose + GroupAligner + std::fmt::Debug> std::fmt::Debug for Labelled<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Labelled")
            .field("template", &self.template)
            .finish_non_exhaustive()
    }
}

impl<K: Recompose + GroupAligner> Labelled<K> {
    /// Wraps `template`, whose own groups are ignored.
    pub(crate) fn from_kernel(template: K) -> Self {
        Labelled {
            template,
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn template(&self) -> &K {
        &self.template
    }

    pub(crate) fn map(self, f: impl FnOnce(K) -> K) -> Self {
        Labelled::from_kernel(f(self.template))
    }

    pub(crate) fn try_map(self, f: impl FnOnce(K) -> Result<K>) -> Result<Self> {
        Ok(Labelled::from_kernel(f(self.template)?))
    }

    fn check_cell(&self, has_cell: bool) -> Result<()> {
        match (GroupAligner::periodic(&self.template), has_cell) {
            (true, false) => Err(Error::InvalidParameter(
                "a periodic method needs a cell on both structures".into(),
            )),
            (false, true) => Err(Error::InvalidParameter(
                "this method does not use a cell; use a periodic method for structures with one"
                    .into(),
            )),
            _ => Ok(()),
        }
    }

    fn kernel(&self, ids: &[u32], cell: Option<&Cell>) -> Result<Arc<K>> {
        let cell_bits = cell.map(|cell| {
            let mut bits = [0u64; 9];
            for (slot, x) in bits.iter_mut().zip(cell.lattice().iter().flatten()) {
                *slot = x.to_bits();
            }
            bits
        });
        let key = (ids.to_vec(), cell_bits);
        if let Some(found) = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(self.template.recompose(Groups::from_labels(ids), cell)?);
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&built));
        Ok(built)
    }
}

/// Lays every structure out in the order of `layout`, in parallel, naming the lowest failing index.
fn lay_out<'a>(
    layout: &Structure<'a>,
    structures: &[Structure<'a>],
    wrap: impl Fn(usize, Error) -> Error + Sync,
) -> Result<Vec<Laid<'a>>> {
    let laid: Vec<Result<Laid<'a>>> = structures
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            Canonical::new(layout, s)
                .map(Canonical::into_laid)
                .map_err(|e| wrap(i, e))
        })
        .collect();
    laid.into_iter().collect()
}

fn in_structure(index: usize, error: Error) -> Error {
    Error::Structure {
        index,
        error: Box::new(error),
    }
}

fn in_others(index: usize, error: Error) -> Error {
    Error::Other {
        index,
        error: Box::new(error),
    }
}

fn prepare_error((index, error): (usize, Error)) -> Error {
    in_structure(index, error)
}

/// Rewrites each cell's permutation, which indexes the laid-out target of its column against the laid-out reference of its row, to index the caller's target in the order of the caller's reference.
fn restore_permutations(
    result: &mut Alignments,
    row_orders: &[Option<&[u32]>],
    column_orders: &[Option<&[u32]>],
) {
    let n = result.n_atoms;
    let cols = result.shape.1;
    let identity = |orders: &[Option<&[u32]>]| orders.iter().all(Option::is_none);
    if result.permutation.is_empty() || n == 0 || (identity(row_orders) && identity(column_orders))
    {
        return;
    }
    result
        .permutation
        .par_chunks_mut(n)
        .enumerate()
        .for_each_init(
            || vec![0u32; n],
            |scratch, (k, chunk)| {
                let (row, column) = (row_orders[k / cols], column_orders[k % cols]);
                for (slot, &p) in chunk.iter().enumerate() {
                    let at = row.map_or(slot, |o| o[slot] as usize);
                    scratch[at] = column.map_or(p, |o| o[p as usize]);
                }
                chunk.copy_from_slice(scratch);
            },
        );
}

fn orders_of<'a>(laid: &'a [Laid]) -> Vec<Option<&'a [u32]>> {
    laid.iter().map(|c| c.target_order.as_deref()).collect()
}

/// A kernel whose results are refit under per-atom weights in the reference's order.
struct Weighted<'k, K: GroupAligner> {
    inner: &'k K,
    weights: Vec<f64>,
}

struct WeightedPrepared<P> {
    inner: P,
    points: Vec<Point>,
    weighted: bool,
}

impl<K: GroupAligner> GroupAligner for Weighted<'_, K> {
    type Prepared = WeightedPrepared<K::Prepared>;
    type Workspace = K::Workspace;

    fn groups(&self) -> &Groups {
        self.inner.groups()
    }

    fn producer(&self) -> Method {
        self.inner.producer()
    }

    fn named(&self, alignment: Alignment) -> Alignment {
        self.inner.named(alignment)
    }

    fn symmetric(&self) -> bool {
        self.inner.symmetric()
    }

    fn certificate_tolerance(&self, distance: f64) -> Option<f64> {
        self.inner.certificate_tolerance(distance)
    }

    fn periodic_cell(&self) -> Option<&Cell> {
        self.inner.periodic_cell()
    }

    fn prepare(&self, structure: &[Point]) -> Result<Self::Prepared> {
        Ok(WeightedPrepared {
            inner: self.inner.prepare(structure)?,
            points: structure.to_vec(),
            weighted: true,
        })
    }

    fn set_weighted(&self, prepared: &mut Self::Prepared, weighted: bool) {
        prepared.weighted = weighted;
    }

    fn workspace(&self) -> K::Workspace {
        self.inner.workspace()
    }

    fn align_prepared(
        &self,
        reference: &Self::Prepared,
        target: &Self::Prepared,
        ws: &mut K::Workspace,
    ) -> Result<Alignment> {
        if !reference.weighted && !target.weighted {
            return self
                .inner
                .align_prepared(&reference.inner, &target.inner, ws);
        }
        Ok(self.inner.named(self.inner.align_prepared_weighted(
            &reference.inner,
            &target.inner,
            &reference.points,
            &target.points,
            &self.weights,
            ws,
        )?))
    }

    fn transposed(&self, forward: &Alignment) -> Result<Alignment> {
        self.inner.transposed(forward)
    }
}

fn with_others<'a>(
    columns: &'a Option<Vec<Laid<'a>>>,
    others: Option<&'a [Structure<'a>]>,
) -> Option<(&'a [Laid<'a>], &'a [Structure<'a>])> {
    columns.as_deref().zip(others)
}

fn mark_weighted<A: GroupAligner>(kernel: &A, prepared: &mut [A::Prepared], from: &[Structure]) {
    for (p, s) in prepared.iter_mut().zip(from) {
        kernel.set_weighted(p, s.weights().is_some());
    }
}

fn many_with<A: GroupAligner>(
    kernel: &A,
    reference: &Structure,
    laid: &[Laid],
    targets: &[Structure],
    out: batch::Output,
) -> Result<Alignments> {
    let mut prepared_reference = kernel.prepare(reference.positions())?;
    kernel.set_weighted(&mut prepared_reference, reference.weights().is_some());
    let mut prepared =
        batch::prepare_with(kernel, laid.len(), |i| &laid[i].target).map_err(prepare_error)?;
    mark_weighted(kernel, &mut prepared, targets);
    let mut result = batch::run_grid(
        kernel,
        std::slice::from_ref(&prepared_reference),
        &prepared,
        out,
    )?;
    restore_permutations(&mut result, &[None], &orders_of(laid));
    Ok(result)
}

fn pairs_with<A: GroupAligner>(
    kernel: &A,
    rows: &[Laid],
    row_structures: &[Structure],
    columns: Option<(&[Laid], &[Structure])>,
    out: batch::Output,
) -> Result<Alignments> {
    let mut prepared_rows =
        batch::prepare_with(kernel, rows.len(), |i| &rows[i].target).map_err(prepare_error)?;
    mark_weighted(kernel, &mut prepared_rows, row_structures);
    let row_orders = orders_of(rows);
    let (mut result, orders) = match columns {
        None => (
            batch::run_pairs(kernel, &prepared_rows, out)?,
            row_orders.clone(),
        ),
        Some((columns, column_structures)) => {
            let mut prepared = batch::prepare_with(kernel, columns.len(), |i| &columns[i].target)
                .map_err(|(index, error)| in_others(index, error))?;
            mark_weighted(kernel, &mut prepared, column_structures);
            (
                batch::run_grid(kernel, &prepared_rows, &prepared, out)?,
                orders_of(columns),
            )
        }
    };
    restore_permutations(&mut result, &row_orders, &orders);
    Ok(result)
}

fn per_atom(ids: &[u32], label_weights: &[f64]) -> Vec<f64> {
    ids.iter().map(|&id| label_weights[id as usize]).collect()
}

impl<K: Recompose + GroupAligner> Labelled<K> {
    fn check_weights(&self) -> Result<()> {
        match self.template.weights_unsupported() {
            Some(name) => Err(Error::InvalidParameter(format!(
                "{name} does not support weights: its search and lower bound are for the unweighted objective"
            ))),
            None => Ok(()),
        }
    }
}

impl<K: Recompose + GroupAligner> Aligner for Labelled<K> {
    fn align(&self, reference: &Structure, target: &Structure) -> Result<Alignment> {
        let canonical = Canonical::new(reference, target)?;
        self.check_cell(canonical.cell.is_some())?;
        let weights = canonical.atom_weights();
        if weights.is_some() {
            self.check_weights()?;
        }
        let kernel = self.kernel(&canonical.ids, canonical.cell.as_ref())?;
        let found = match weights {
            None => kernel.align(canonical.reference, &canonical.target)?,
            Some(weights) => {
                kernel.align_weighted(canonical.reference, &canonical.target, &weights)?
            }
        };
        Ok(canonical.restore(found))
    }

    fn align_many(
        &self,
        reference: &Structure,
        targets: &[Structure],
        opts: &BatchOptions,
    ) -> Result<Alignments> {
        let own = Canonical::new(reference, reference)?;
        self.check_cell(own.cell.is_some())?;
        if reference.is_empty() {
            return Err(Error::Empty);
        }
        let out = opts.output();
        batch::in_pool(opts.threads, || {
            let laid = lay_out(reference, targets, in_structure)?;
            let weights = merge_label_weights(
                own.label_weights.as_deref(),
                laid.iter()
                    .enumerate()
                    .map(|(i, c)| (i, c.label_weights.as_deref())),
                in_structure,
            )?;
            let kernel = self.kernel(&own.ids, own.cell.as_ref())?;
            match weights {
                None => many_with(&*kernel, reference, &laid, targets, out),
                Some(w) => {
                    self.check_weights()?;
                    let weighted = Weighted {
                        inner: &*kernel,
                        weights: per_atom(&own.ids, &w),
                    };
                    many_with(&weighted, reference, &laid, targets, out)
                }
            }
        })?
    }

    fn pairwise(
        &self,
        structures: &[Structure],
        others: Option<&[Structure]>,
        opts: &BatchOptions,
    ) -> Result<Alignments> {
        let out = opts.output();
        let Some(layout) = structures.first().or_else(|| others?.first()) else {
            return Alignments::new((0, 0), 0, out, None);
        };
        let from_others = structures.is_empty();
        let on_layout = |error| {
            if from_others {
                in_others(0, error)
            } else {
                error
            }
        };
        let own = Canonical::new(layout, layout).map_err(on_layout)?;
        self.check_cell(own.cell.is_some()).map_err(on_layout)?;
        if layout.is_empty() {
            return Err(on_layout(Error::Empty));
        }
        batch::in_pool(opts.threads, || {
            let rows = lay_out(layout, structures, in_structure)?;
            let columns = match others {
                Some(others) => Some(lay_out(layout, others, in_others)?),
                None => None,
            };
            let weights = merge_label_weights(
                own.label_weights.as_deref(),
                rows.iter()
                    .enumerate()
                    .map(|(i, c)| (i, c.label_weights.as_deref())),
                in_structure,
            )?;
            let weights = match &columns {
                None => weights,
                Some(columns) => merge_label_weights(
                    weights.as_deref(),
                    columns
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (i, c.label_weights.as_deref())),
                    in_others,
                )?,
            };
            let kernel = self.kernel(&own.ids, own.cell.as_ref())?;
            match weights {
                None => pairs_with(
                    &*kernel,
                    &rows,
                    structures,
                    with_others(&columns, others),
                    out,
                ),
                Some(w) => {
                    self.check_weights()?;
                    let weighted = Weighted {
                        inner: &*kernel,
                        weights: per_atom(&own.ids, &w),
                    };
                    pairs_with(
                        &weighted,
                        &rows,
                        structures,
                        with_others(&columns, others),
                        out,
                    )
                }
            }
        })?
    }
}
