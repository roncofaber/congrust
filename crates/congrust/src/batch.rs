use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::aligner::GroupAligner;
use crate::alignment::Method;
use crate::blocks::cell::Cell;
use crate::{Alignment, Error, Permutation, Point, Result, Source, Structure};

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StructureSet<'a> {
    pub coords: &'a [Point],
    pub n_atoms: usize,
}

#[cfg(test)]
impl<'a> StructureSet<'a> {
    pub fn new(coords: &'a [Point], n_atoms: usize) -> Result<Self> {
        if n_atoms == 0 {
            return Err(Error::Empty);
        }
        if !coords.len().is_multiple_of(n_atoms) {
            return Err(Error::InvalidParameter(format!(
                "{} coordinates are not a whole number of structures of {n_atoms} atoms",
                coords.len()
            )));
        }
        Ok(StructureSet { coords, n_atoms })
    }

    pub fn len(&self) -> usize {
        self.coords.len() / self.n_atoms
    }

    pub fn get(&self, i: usize) -> &'a [Point] {
        &self.coords[i * self.n_atoms..(i + 1) * self.n_atoms]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Output {
    Full,
    DistancesOnly,
}

/// Settings shared by the batch calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BatchOptions {
    /// Worker threads; `None` uses the global pool.
    pub threads: Option<usize>,
    /// Keep only distances, metrics and certificates, and not the transforms or permutations.
    pub distances_only: bool,
}

impl BatchOptions {
    /// Worker threads; `None` uses the global pool.
    pub fn with_threads(mut self, threads: Option<usize>) -> Self {
        self.threads = threads;
        self
    }

    /// Keep only distances, metrics and certificates.
    pub fn with_distances_only(mut self, distances_only: bool) -> Self {
        self.distances_only = distances_only;
        self
    }

    pub(crate) fn output(&self) -> Output {
        if self.distances_only {
            Output::DistancesOnly
        } else {
            Output::Full
        }
    }
}

/// The alignments of a batch call in row-major order: one row for `align_many`, one row per structure for `pairwise`.
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "raw::AlignmentsData"))]
pub struct Alignments {
    pub(crate) shape: (usize, usize),
    pub(crate) n_atoms: usize,
    pub(crate) distance: Vec<f64>,
    /// `sqrt(sum w d^2 / sum w)` per cell (`distance / sqrt(n_atoms)` without weights), filled in every output mode.
    pub(crate) rmsd: Vec<f64>,
    /// The largest single-atom deviation per cell, filled in every output mode.
    #[cfg_attr(feature = "serde", serde(with = "crate::alignment::nan_as_none"))]
    pub(crate) max_deviation: Vec<f64>,
    pub(crate) rotation: Vec<[[f64; 3]; 3]>,
    pub(crate) translation: Vec<Point>,
    pub(crate) inverted: Vec<bool>,
    pub(crate) permutation: Vec<u32>,
    /// The `Source` of each cell, filled in every output mode.
    pub(crate) sources: Vec<Source>,
    /// The proven lower bound on each cell's distance; NaN where the method computes none (the diagonal of `pairwise` is an exact 0). Filled in every output mode.
    #[cfg_attr(feature = "serde", serde(with = "crate::alignment::nan_as_none"))]
    pub(crate) lower_bound: Vec<f64>,
    /// Whether each cell's distance is certified against its lower bound; the diagonal of `pairwise` is always certified.
    pub(crate) certified: Vec<bool>,
    /// The cell of periodic results.
    pub(crate) cell: Option<Cell>,
    /// The class name of the method behind each cell, the winning member for a `BestOf`; filled in every output mode.
    pub(crate) methods: Vec<Method>,
}

/// The buffers of an [`Alignments`], moved out by [`Alignments::into_parts`]; every vector is row-major over the cells, empty where only distances were kept.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AlignmentsParts {
    /// The `(rows, columns)` shape of the batch.
    pub shape: (usize, usize),
    /// The atom count of every structure.
    pub n_atoms: usize,
    /// The distance of each cell.
    pub distance: Vec<f64>,
    /// The RMSD of each cell.
    pub rmsd: Vec<f64>,
    /// The largest single-atom deviation of each cell.
    pub max_deviation: Vec<f64>,
    /// The rotation of each cell; empty for distances only.
    pub rotation: Vec<[[f64; 3]; 3]>,
    /// The translation of each cell; empty for distances only.
    pub translation: Vec<Point>,
    /// Whether each cell's alignment is inverted; empty for distances only.
    pub inverted: Vec<bool>,
    /// The permutation of each cell, `n_atoms` entries per cell; empty for distances only.
    pub permutation: Vec<u32>,
    /// The `Source` of each cell.
    pub sources: Vec<Source>,
    /// The proven lower bound of each cell; NaN where none is computed.
    pub lower_bound: Vec<f64>,
    /// Whether each cell's distance is certified against its lower bound.
    pub certified: Vec<bool>,
    /// The cell of periodic results.
    pub cell: Option<Cell>,
    /// The class name of the method behind each cell.
    pub methods: Vec<&'static str>,
}

#[cfg(feature = "serde")]
mod raw {
    use super::{Alignments, Method};
    use crate::blocks::cell::Cell;
    use crate::{Point, Source};

    /// The serialized form of [`Alignments`]; deserializing checks every length against `shape` and `n_atoms` so that no accessor can index out of range.
    #[derive(serde::Deserialize)]
    pub(super) struct AlignmentsData {
        shape: (usize, usize),
        n_atoms: usize,
        distance: Vec<f64>,
        rmsd: Vec<f64>,
        #[serde(with = "crate::alignment::nan_as_none")]
        max_deviation: Vec<f64>,
        rotation: Vec<[[f64; 3]; 3]>,
        translation: Vec<Point>,
        inverted: Vec<bool>,
        permutation: Vec<u32>,
        sources: Vec<Source>,
        #[serde(with = "crate::alignment::nan_as_none")]
        lower_bound: Vec<f64>,
        certified: Vec<bool>,
        cell: Option<Cell>,
        methods: Vec<Method>,
    }

    impl TryFrom<AlignmentsData> for Alignments {
        type Error = String;

        fn try_from(d: AlignmentsData) -> Result<Self, String> {
            let cells = d.shape.0.checked_mul(d.shape.1).ok_or("shape overflows")?;
            for (name, len) in [
                ("distance", d.distance.len()),
                ("rmsd", d.rmsd.len()),
                ("max_deviation", d.max_deviation.len()),
                ("sources", d.sources.len()),
                ("lower_bound", d.lower_bound.len()),
                ("certified", d.certified.len()),
                ("methods", d.methods.len()),
            ] {
                if len != cells {
                    return Err(format!(
                        "{name} has {len} entries for shape {:?} ({cells} cells)",
                        d.shape
                    ));
                }
            }
            let atoms = cells.checked_mul(d.n_atoms).ok_or("n_atoms overflows")?;
            let full = [
                d.rotation.len() == cells,
                d.translation.len() == cells,
                d.inverted.len() == cells,
                d.permutation.len() == atoms,
            ];
            let distances_only = d.rotation.is_empty()
                && d.translation.is_empty()
                && d.inverted.is_empty()
                && d.permutation.is_empty();
            if !(full.iter().all(|&ok| ok) || distances_only) {
                return Err(format!(
                    "rotation, translation, inverted and permutation must all be empty or have {cells} cells of {} atoms",
                    d.n_atoms
                ));
            }
            for r in &d.rotation {
                crate::blocks::geometry::check_proper_rotation(r).map_err(|e| e.to_string())?;
            }
            if let Some(&p) = d.permutation.iter().find(|&&p| p as usize >= d.n_atoms) {
                return Err(format!(
                    "permutation index {p} is out of range for {} atoms",
                    d.n_atoms
                ));
            }
            Ok(Alignments {
                shape: d.shape,
                n_atoms: d.n_atoms,
                distance: d.distance,
                rmsd: d.rmsd,
                max_deviation: d.max_deviation,
                rotation: d.rotation,
                translation: d.translation,
                inverted: d.inverted,
                permutation: d.permutation,
                sources: d.sources,
                lower_bound: d.lower_bound,
                certified: d.certified,
                cell: d.cell,
                methods: d.methods,
            })
        }
    }
}

pub(crate) fn zeroed<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let bytes = len.saturating_mul(std::mem::size_of::<T>());
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::OutOfMemory { bytes })?;
    v.resize(len, value);
    Ok(v)
}

impl Alignments {
    pub(crate) fn new(
        shape: (usize, usize),
        n_atoms: usize,
        out: Output,
        cell: Option<Cell>,
    ) -> Result<Self> {
        let too_large = Error::OutOfMemory { bytes: usize::MAX };
        let cells = shape.0.checked_mul(shape.1).ok_or(too_large.clone())?;
        let distance = zeroed(cells, 0.0)?;
        let rmsd = zeroed(cells, 0.0)?;
        let max_deviation = zeroed(cells, 0.0)?;
        let sources = zeroed(cells, Source::Identity)?;
        let lower_bound = zeroed(cells, f64::NAN)?;
        let certified = zeroed(cells, false)?;
        let methods = zeroed(cells, Method::Unknown)?;
        if out == Output::DistancesOnly {
            return Ok(Alignments {
                shape,
                n_atoms,
                distance,
                rmsd,
                max_deviation,
                rotation: Vec::new(),
                translation: Vec::new(),
                inverted: Vec::new(),
                permutation: Vec::new(),
                sources,
                lower_bound,
                certified,
                cell,
                methods,
            });
        }
        let permutation_len = cells.checked_mul(n_atoms).ok_or(too_large)?;
        Ok(Alignments {
            shape,
            n_atoms,
            distance,
            rmsd,
            max_deviation,
            rotation: zeroed(cells, [[0.0; 3]; 3])?,
            translation: zeroed(cells, [0.0; 3])?,
            inverted: zeroed(cells, false)?,
            permutation: zeroed(permutation_len, 0)?,
            sources,
            lower_bound,
            certified,
            cell,
            methods,
        })
    }

    pub fn periodic(&self) -> bool {
        self.cell.is_some()
    }

    /// The number of rows and columns.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The number of cells.
    pub fn len(&self) -> usize {
        self.distance.len()
    }

    pub fn is_empty(&self) -> bool {
        self.distance.is_empty()
    }

    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    pub fn distance(&self) -> &[f64] {
        &self.distance
    }

    pub fn rmsd(&self) -> &[f64] {
        &self.rmsd
    }

    pub fn max_deviation(&self) -> &[f64] {
        &self.max_deviation
    }

    /// Empty when only distances were kept.
    pub fn rotation(&self) -> &[[[f64; 3]; 3]] {
        &self.rotation
    }

    /// Empty when only distances were kept.
    pub fn translation(&self) -> &[Point] {
        &self.translation
    }

    /// Empty when only distances were kept.
    pub fn inverted(&self) -> &[bool] {
        &self.inverted
    }

    /// `n_atoms` indices per cell, empty when only distances were kept.
    pub fn permutation(&self) -> &[u32] {
        &self.permutation
    }

    pub fn sources(&self) -> &[Source] {
        &self.sources
    }

    /// NaN where the method computes no bound.
    pub fn lower_bound(&self) -> &[f64] {
        &self.lower_bound
    }

    pub fn certified(&self) -> &[bool] {
        &self.certified
    }

    pub fn cell(&self) -> Option<&Cell> {
        self.cell.as_ref()
    }

    /// The class name of the method behind each cell; for a `BestOf` the member that won it.
    pub fn methods(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.methods.iter().map(|m| m.name())
    }

    /// Moves the buffers out, so a caller that owns the result takes them without copying.
    pub fn into_parts(self) -> AlignmentsParts {
        AlignmentsParts {
            shape: self.shape,
            n_atoms: self.n_atoms,
            distance: self.distance,
            rmsd: self.rmsd,
            max_deviation: self.max_deviation,
            rotation: self.rotation,
            translation: self.translation,
            inverted: self.inverted,
            permutation: self.permutation,
            sources: self.sources,
            lower_bound: self.lower_bound,
            certified: self.certified,
            cell: self.cell,
            methods: self.methods.iter().map(|m| m.name()).collect(),
        }
    }

    /// The alignment at row-major cell `i`; `None` past the end or when only distances were kept.
    pub fn get(&self, i: usize) -> Option<Alignment> {
        (i < self.len() && !self.rotation.is_empty()).then(|| self.alignment(i))
    }

    /// The alignment at cell (`i`, `j`) of the row-major grid of [`shape`](Self::shape); `None` outside the grid or when only distances were kept.
    pub fn get_2d(&self, i: usize, j: usize) -> Option<Alignment> {
        let (rows, cols) = self.shape;
        (i < rows && j < cols)
            .then(|| self.get(i * cols + j))
            .flatten()
    }

    /// Whether rotations, translations and permutations were kept, as opposed to distances only.
    pub fn has_transforms(&self) -> bool {
        !self.rotation.is_empty()
    }

    fn alignment(&self, k: usize) -> Alignment {
        let n = self.n_atoms;
        let mut a = Alignment::new(
            self.distance[k],
            self.rotation[k],
            self.translation[k],
            self.inverted[k],
            Permutation(self.permutation[k * n..(k + 1) * n].to_vec()),
        );
        a.rmsd = self.rmsd[k];
        a.max_deviation = self.max_deviation[k];
        a.certified = self.certified[k];
        a.source = self.sources[k];
        a.method = self.methods[k];
        a.cell.clone_from(&self.cell);
        if !self.lower_bound[k].is_nan() {
            a.lower_bound = Some(self.lower_bound[k]);
        }
        a
    }
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl PartialEq for Alignments {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self.n_atoms == other.n_atoms
            && self.distance == other.distance
            && self.rmsd == other.rmsd
            && same_bits(&self.max_deviation, &other.max_deviation)
            && self.rotation == other.rotation
            && self.translation == other.translation
            && self.inverted == other.inverted
            && self.permutation == other.permutation
            && self.cell == other.cell
            && self.sources == other.sources
            && self.methods == other.methods
            && self.certified == other.certified
            && same_bits(&self.lower_bound, &other.lower_bound)
    }
}

type FullSlot<'a> = (
    &'a mut [[f64; 3]; 3],
    &'a mut Point,
    &'a mut bool,
    &'a mut [u32],
);

struct Slot<'a> {
    distance: &'a mut f64,
    rmsd: &'a mut f64,
    max_deviation: &'a mut f64,
    source: &'a mut Source,
    lower_bound: &'a mut f64,
    certified: &'a mut bool,
    method: &'a mut Method,
    full: Option<FullSlot<'a>>,
}

impl Slot<'_> {
    fn is_full(&self) -> bool {
        self.full.is_some()
    }

    fn write(self, a: &Alignment) {
        self.write_with_source(a, a.source);
    }

    fn write_with_source(self, a: &Alignment, source: Source) {
        *self.distance = a.distance;
        *self.rmsd = a.rmsd;
        *self.max_deviation = a.max_deviation;
        *self.source = source;
        *self.method = a.method;
        *self.lower_bound = a.lower_bound.unwrap_or(f64::NAN);
        *self.certified = a.certified;
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = a.rotation;
            *translation = a.translation;
            *inverted = a.inverted;
            permutation.copy_from_slice(&a.permutation.0);
        }
    }

    fn write_summary(self, a: &Alignment) {
        *self.distance = a.distance;
        *self.rmsd = a.rmsd;
        *self.max_deviation = a.max_deviation;
        *self.source = a.source;
        *self.method = a.method;
        *self.lower_bound = a.lower_bound.unwrap_or(f64::NAN);
        *self.certified = a.certified;
    }

    fn write_identity(self, method: Method) {
        *self.method = method;
        *self.distance = 0.0;
        *self.rmsd = 0.0;
        *self.max_deviation = 0.0;
        *self.source = Source::Identity;
        *self.lower_bound = 0.0;
        *self.certified = true;
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            *translation = [0.0; 3];
            *inverted = false;
            for (k, p) in permutation.iter_mut().enumerate() {
                *p = k as u32;
            }
        }
    }

    fn write_copy(self, source: &Alignments, k: usize) {
        *self.distance = source.distance[k];
        *self.rmsd = source.rmsd[k];
        *self.max_deviation = source.max_deviation[k];
        *self.source = source.sources[k];
        *self.method = source.methods[k];
        *self.lower_bound = source.lower_bound[k];
        *self.certified = source.certified[k];
        if let Some((rotation, translation, inverted, permutation)) = self.full {
            *rotation = source.rotation[k];
            *translation = source.translation[k];
            *inverted = source.inverted[k];
            let n = source.n_atoms;
            permutation.copy_from_slice(&source.permutation[k * n..(k + 1) * n]);
        }
    }
}

fn fill<W: Send>(
    result: &mut Alignments,
    init: impl Fn() -> W + Sync + Send,
    f: impl Fn(usize, &mut W, Slot) -> Result<()> + Sync + Send,
) -> Result<()> {
    let n = result.n_atoms;
    let Alignments {
        distance,
        rmsd,
        max_deviation,
        rotation,
        translation,
        inverted,
        permutation,
        sources,
        lower_bound,
        certified,
        methods,
        ..
    } = result;
    let lowest = AtomicUsize::new(usize::MAX);
    let first_error: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    let run = |cell: usize, w: &mut W, slot: Slot| {
        if cell > lowest.load(Ordering::Relaxed) {
            return;
        }
        if let Err(e) = f(cell, w, slot) {
            let mut guard = first_error.lock().unwrap_or_else(|p| p.into_inner());
            if guard.as_ref().is_none_or(|(c, _)| cell < *c) {
                *guard = Some((cell, e));
            }
            lowest.fetch_min(cell, Ordering::Relaxed);
        }
    };
    if rotation.is_empty() {
        distance
            .par_iter_mut()
            .zip(rmsd.par_iter_mut())
            .zip(max_deviation.par_iter_mut())
            .zip(sources.par_iter_mut())
            .zip(lower_bound.par_iter_mut())
            .zip(certified.par_iter_mut())
            .zip(methods.par_iter_mut())
            .enumerate()
            .for_each_init(
                init,
                |w, (cell, ((((((d, rm), md), src), lb), cert), method))| {
                    run(
                        cell,
                        w,
                        Slot {
                            distance: d,
                            rmsd: rm,
                            max_deviation: md,
                            source: src,
                            lower_bound: lb,
                            certified: cert,
                            method,
                            full: None,
                        },
                    )
                },
            );
    } else {
        distance
            .par_iter_mut()
            .zip(rmsd.par_iter_mut())
            .zip(max_deviation.par_iter_mut())
            .zip(rotation.par_iter_mut())
            .zip(translation.par_iter_mut())
            .zip(inverted.par_iter_mut())
            .zip(permutation.par_chunks_mut(n))
            .zip(sources.par_iter_mut())
            .zip(lower_bound.par_iter_mut())
            .zip(certified.par_iter_mut())
            .zip(methods.par_iter_mut())
            .enumerate()
            .for_each_init(
                init,
                |w, (cell, ((((((((((d, rm), md), r), t), i), p), src), lb), cert), method))| {
                    run(
                        cell,
                        w,
                        Slot {
                            distance: d,
                            rmsd: rm,
                            max_deviation: md,
                            source: src,
                            lower_bound: lb,
                            certified: cert,
                            method,
                            full: Some((r, t, i, p)),
                        },
                    )
                },
            );
    }
    match first_error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

pub(crate) fn in_pool<T: Send>(threads: Option<usize>, f: impl FnOnce() -> T + Send) -> Result<T> {
    match threads {
        None => Ok(f()),
        Some(0) => Err(Error::InvalidParameter("threads must be at least 1".into())),
        Some(n) => {
            let held = PooledThreads::checkout(n)?;
            Ok(held
                .pool
                .as_ref()
                .expect("pool is held until drop")
                .install(f))
        }
    }
}

/// Runs `work` on every structure over the thread pool, each worker with a workspace of its own, and returns the results in input order. Once a structure fails, later ones are skipped and the failure of the lowest index is returned as `Error::Structure`.
pub(crate) fn map_structures<T: Send, W>(
    structures: &[Structure],
    threads: Option<usize>,
    new_workspace: impl Fn() -> W + Sync + Send,
    work: impl Fn(&mut W, &Structure) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    let mut slots: Vec<Option<Result<T>>> = (0..structures.len()).map(|_| None).collect();
    let lowest = AtomicUsize::new(usize::MAX);
    in_pool(threads, || {
        slots
            .par_iter_mut()
            .zip(structures.par_iter())
            .enumerate()
            .for_each_init(&new_workspace, |ws, (k, (slot, structure))| {
                if k > lowest.load(Ordering::Relaxed) {
                    return;
                }
                let result = work(ws, structure);
                if result.is_err() {
                    lowest.fetch_min(k, Ordering::Relaxed);
                }
                *slot = Some(result);
            });
    })?;
    slots
        .into_iter()
        .enumerate()
        .map(|(index, slot)| {
            let result = slot.expect("slots up to the first failure are filled");
            result.map_err(|error| Error::Structure {
                index,
                error: Box::new(error),
            })
        })
        .collect()
}

const MAX_IDLE_POOLS: usize = 2;

type Pools = Mutex<HashMap<usize, Vec<(u32, Arc<rayon::ThreadPool>)>>>;

fn pools() -> &'static Pools {
    static POOLS: OnceLock<Pools> = OnceLock::new();
    POOLS.get_or_init(Default::default)
}

/// A pool checked out for one batch call and returned on drop, so concurrent callers never share (and serialize on) one pool while sequential calls reuse it. Pools remember the process that built them: a forked child inherits the cache but not the worker threads.
struct PooledThreads {
    n: usize,
    pid: u32,
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl PooledThreads {
    fn checkout(n: usize) -> Result<Self> {
        Self::checkout_as(n, std::process::id())
    }

    fn checkout_as(n: usize, pid: u32) -> Result<Self> {
        let idle = {
            let mut cache = pools().lock().unwrap_or_else(|p| p.into_inner());
            let idle = cache.entry(n).or_default();
            let mut found = None;
            while let Some((owner, pool)) = idle.pop() {
                if owner == pid {
                    found = Some(pool);
                    break;
                }
                // Its workers do not exist in this process; dropping would signal them.
                std::mem::forget(pool);
            }
            found
        };
        let pool = match idle {
            Some(pool) => pool,
            None => Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .map_err(|e| Error::ThreadPool(e.to_string()))?,
            ),
        };
        Ok(Self {
            n,
            pid,
            pool: Some(pool),
        })
    }
}

impl Drop for PooledThreads {
    fn drop(&mut self) {
        let Some(pool) = self.pool.take() else { return };
        if self.pid != std::process::id() {
            std::mem::forget(pool);
            return;
        }
        let mut cache = pools().lock().unwrap_or_else(|p| p.into_inner());
        let idle = cache.entry(self.n).or_default();
        if idle.len() < MAX_IDLE_POOLS {
            idle.push((self.pid, pool));
        }
    }
}

#[cfg(test)]
fn check_set<A: GroupAligner>(m: &A, set: &StructureSet) -> Result<()> {
    let expected = m.groups().n_atoms();
    if set.n_atoms != expected {
        return Err(Error::ShapeMismatch {
            expected,
            found: set.n_atoms,
        });
    }
    Ok(())
}

#[cfg(test)]
fn prepare_all<A: GroupAligner>(m: &A, set: &StructureSet) -> Result<Vec<A::Prepared>> {
    prepare_with(m, set.len(), |i| set.get(i)).map_err(|(_, e)| e)
}

/// Prepares `count` structures in parallel; on failure returns the lowest failing index with its error.
pub(crate) fn prepare_with<'s, A: GroupAligner>(
    m: &A,
    count: usize,
    get: impl Fn(usize) -> &'s [Point] + Sync,
) -> std::result::Result<Vec<A::Prepared>, (usize, Error)> {
    let prepared: Vec<Result<A::Prepared>> = (0..count)
        .into_par_iter()
        .map(|i| m.prepare(get(i)))
        .collect();
    prepared
        .into_iter()
        .enumerate()
        .map(|(i, p)| p.map_err(|e| (i, e)))
        .collect()
}

pub(crate) fn run_grid<A: GroupAligner>(
    m: &A,
    references: &[A::Prepared],
    targets: &[A::Prepared],
    out: Output,
) -> Result<Alignments> {
    let n_cols = targets.len();
    let mut result = Alignments::new(
        (references.len(), n_cols),
        m.groups().n_atoms(),
        out,
        m.periodic_cell().cloned(),
    )?;
    fill(
        &mut result,
        || m.workspace(),
        |cell, ws, slot| {
            let (i, j) = (cell / n_cols, cell % n_cols);
            slot.write(&m.named(m.align_prepared(&references[i], &targets[j], ws)?));
            Ok(())
        },
    )?;
    Ok(result)
}

#[cfg(test)]
pub(crate) fn one_to_many<A: GroupAligner>(
    m: &A,
    reference: &[Point],
    targets: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<Alignments> {
    check_set(m, targets)?;
    let reference = m.prepare(reference)?;
    in_pool(threads, || {
        let targets = prepare_all(m, targets)?;
        run_grid(m, std::slice::from_ref(&reference), &targets, out)
    })?
}

#[cfg(test)]
pub(crate) fn many_to_many<A: GroupAligner>(
    m: &A,
    references: &StructureSet,
    targets: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<Alignments> {
    check_set(m, references)?;
    check_set(m, targets)?;
    in_pool(threads, || {
        let references = prepare_all(m, references)?;
        let targets = prepare_all(m, targets)?;
        run_grid(m, &references, &targets, out)
    })?
}

#[cfg(test)]
pub(crate) fn all_pairs<A: GroupAligner>(
    m: &A,
    set: &StructureSet,
    out: Output,
    threads: Option<usize>,
) -> Result<Alignments> {
    check_set(m, set)?;
    in_pool(threads, || {
        let prepared = prepare_all(m, set)?;
        run_pairs(m, &prepared, out)
    })?
}

/// The square matrix of every structure against every other, each pair aligned once for symmetric methods and in both directions otherwise; the diagonal is an exact zero.
pub(crate) fn run_pairs<A: GroupAligner>(
    m: &A,
    prepared: &[A::Prepared],
    out: Output,
) -> Result<Alignments> {
    let n = prepared.len();
    let n_atoms = m.groups().n_atoms();
    let symmetric = m.symmetric();
    let starts: Vec<usize> = (0..=n).map(|i| i * n - i * (i + 1) / 2).collect();
    let tri_index = |i: usize, j: usize| starts[i] + (j - i - 1);
    let mut triangle = Alignments::new((1, starts[n]), n_atoms, out, m.periodic_cell().cloned())?;
    fill(
        &mut triangle,
        || m.workspace(),
        |k, ws, slot| {
            let i = starts.partition_point(|&s| s <= k) - 1;
            let j = i + 1 + (k - starts[i]);
            let forward = m.named(m.align_prepared(&prepared[i], &prepared[j], ws)?);
            if !symmetric {
                let reverse = m.named(m.align_prepared(&prepared[j], &prepared[i], ws)?);
                let use_reverse = reverse.distance < forward.distance;
                let (mut kept, other) = if use_reverse {
                    (reverse, forward)
                } else {
                    (forward, reverse)
                };
                if let (Some(a), Some(b)) = (kept.lower_bound, other.lower_bound) {
                    let lower = a.max(b).min(kept.distance);
                    kept.lower_bound = Some(lower);
                    kept.certified = match m.certificate_tolerance(kept.distance) {
                        Some(tol) => kept.distance - lower <= tol,
                        None => kept.certified | other.certified,
                    };
                }
                if use_reverse && slot.is_full() {
                    slot.write(&m.transposed(&kept)?);
                } else if use_reverse {
                    slot.write_summary(&kept);
                } else {
                    slot.write(&kept);
                }
                return Ok(());
            }
            slot.write(&forward);
            Ok(())
        },
    )?;
    let mut result = Alignments::new((n, n), n_atoms, out, m.periodic_cell().cloned())?;
    fill(
        &mut result,
        || (),
        |cell, _, slot| {
            let (i, j) = (cell / n, cell % n);
            match i.cmp(&j) {
                std::cmp::Ordering::Equal => slot.write_identity(m.producer()),
                std::cmp::Ordering::Less => slot.write_copy(&triangle, tri_index(i, j)),
                std::cmp::Ordering::Greater => {
                    let k = tri_index(j, i);
                    if slot.is_full() {
                        let transposed = m.transposed(&triangle.alignment(k))?;
                        slot.write_with_source(&transposed, triangle.sources[k]);
                    } else {
                        slot.write_copy(&triangle, k);
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::groups::Groups;
    use crate::methods::IterativeKernel;
    use rand::{Rng, SeedableRng};

    #[test]
    fn sources_are_filled_in_every_output_mode() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(31);
        let coords: Vec<Point> = (0..5 * 8)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-2.0..2.0)))
            .collect();
        let set = StructureSet::new(&coords, 8).unwrap();
        let m = IterativeKernel::new(Groups::single(8));
        let full = all_pairs(&m, &set, Output::Full, Some(1)).unwrap();
        let only = all_pairs(&m, &set, Output::DistancesOnly, Some(1)).unwrap();
        assert_eq!(full.sources.len(), 25);
        assert_eq!(full.sources, only.sources);
        let principal = [Source::PrincipalAxes, Source::Identity];
        for i in 0..5 {
            assert_eq!(full.sources[i * 5 + i], Source::Identity);
            for j in 0..5 {
                assert!(principal.contains(&full.sources[i * 5 + j]));
                assert_eq!(full.sources[i * 5 + j], full.sources[j * 5 + i]);
            }
        }
    }

    #[test]
    fn pools_are_reused_per_thread_count_and_results_do_not_depend_on_them() {
        let first = {
            let held = PooledThreads::checkout(7).unwrap();
            Arc::clone(held.pool.as_ref().unwrap())
        };
        let again = PooledThreads::checkout(7).unwrap();
        assert!(Arc::ptr_eq(&first, again.pool.as_ref().unwrap()));
        let concurrent = PooledThreads::checkout(7).unwrap();
        assert!(!Arc::ptr_eq(&first, concurrent.pool.as_ref().unwrap()));
        drop((again, concurrent));
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let coords: Vec<Point> = (0..6 * 8)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-2.0..2.0)))
            .collect();
        let set = StructureSet::new(&coords, 8).unwrap();
        let m = IterativeKernel::new(Groups::single(8));
        let one = all_pairs(&m, &set, Output::Full, Some(1)).unwrap();
        for threads in [Some(7), Some(2), Some(7), None] {
            let r = all_pairs(&m, &set, Output::Full, threads).unwrap();
            assert_eq!(r.distance, one.distance);
            assert_eq!(r.sources, one.sources);
        }
    }

    #[test]
    fn idle_pools_are_capped_per_thread_count() {
        let n = 13;
        let held: Vec<_> = (0..5)
            .map(|_| PooledThreads::checkout(n).unwrap())
            .collect();
        drop(held);
        let cache = pools().lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(cache.get(&n).unwrap().len(), MAX_IDLE_POOLS);
    }

    #[test]
    fn pools_built_by_another_process_are_not_reused() {
        let n = 11;
        let ours = std::process::id();
        // Checkout forgets a foreign pool for good, so keep the stand-in to one worker.
        let foreign = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        pools()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(n)
            .or_default()
            .push((ours.wrapping_add(1), Arc::clone(&foreign)));
        let held = PooledThreads::checkout_as(n, ours).unwrap();
        assert_eq!(held.pid, ours);
        assert!(!Arc::ptr_eq(&foreign, held.pool.as_ref().unwrap()));
        let cache = pools().lock().unwrap_or_else(|p| p.into_inner());
        assert!(cache
            .get(&n)
            .unwrap()
            .iter()
            .all(|(o, p)| *o == ours && !Arc::ptr_eq(p, &foreign)));
    }

    #[test]
    fn oversized_results_report_out_of_memory() {
        assert!(matches!(
            Alignments::new((usize::MAX, 2), 1, Output::Full, None),
            Err(Error::OutOfMemory { .. })
        ));
        assert!(matches!(
            Alignments::new((1 << 60, 1), 1, Output::DistancesOnly, None),
            Err(Error::OutOfMemory { .. })
        ));
        assert!(matches!(
            Alignments::new((1 << 40, 1 << 20), 28, Output::Full, None),
            Err(Error::OutOfMemory { .. })
        ));
    }
}
