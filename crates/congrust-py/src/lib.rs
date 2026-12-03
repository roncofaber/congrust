use congrust::batch::{self, BatchResult, Output, StructureSet};
use congrust::blocks::cell::Cell;
use congrust::blocks::groups::Groups;
use congrust::blocks::real_wigner::{check_degrees, real_d_ordered, rotate_l_rows, RealOrder};
use congrust::blocks::rotation::{
    from_euler_zyz as euler_to_matrix, to_euler_zyz as matrix_to_euler,
};
use congrust::blocks::wigner::big_d;
use congrust::blocks::{assignment, kabsch};
use congrust::methods::{AnyAligner, Seed};
use congrust::methods::{CommonMethod, CommonSearch, CommonSearchWorkspace};
use congrust::{
    Aligner, Alignment, BestOf, BranchBoundAlign, CommonAlignment, Error, FrameAlign,
    HarmonicAlign, IterativeAlign, MotifSearch, MotifWorkspace, PeriodicAlign, PeriodicMethod,
    Permutation, Point, Side, SphericalAlign, SubAlignment,
};
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type Arrays<'py> = (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    Bound<'py, PyArray1<u32>>,
    u8,
    i64,
    Option<f64>,
    bool,
);

type BatchArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<bool>>>,
    Option<Bound<'py, PyArray1<u32>>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
);

fn value_error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn core_error(e: Error) -> PyErr {
    let inner = match &e {
        Error::Structure { error, .. } => error.as_ref(),
        other => other,
    };
    match inner {
        Error::OutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn points<'a>(array: &'a PyReadonlyArray2<'_, f64>) -> PyResult<&'a [Point]> {
    let flat = array.as_slice().map_err(value_error)?;
    let (chunks, rest) = flat.as_chunks::<3>();
    if !rest.is_empty() || array.shape()[1] != 3 {
        return Err(value_error("expected an array of shape (n, 3)"));
    }
    Ok(chunks)
}

fn aligner(
    groups: Option<Vec<Vec<u32>>>,
    n_atoms: usize,
    invert: bool,
    max_iter: usize,
) -> PyResult<IterativeAlign> {
    let groups = match groups {
        None => Groups::single(n_atoms),
        Some(members) => Groups::new(members, n_atoms).map_err(core_error)?,
    };
    let mut aligner = IterativeAlign::new(groups);
    aligner.invert = invert;
    aligner.max_iter = max_iter;
    Ok(aligner)
}

fn alignment_arrays<'py>(py: Python<'py>, a: Alignment) -> PyResult<Arrays<'py>> {
    let rotation: Vec<Vec<f64>> = a.rotation.iter().map(|row| row.to_vec()).collect();
    Ok((
        a.distance,
        PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
        PyArray1::from_slice(py, &a.translation),
        a.inverted,
        PyArray1::from_vec(py, a.permutation.0),
        a.source.code(),
        a.source.rank().map_or(-1, i64::from),
        a.lower_bound,
        a.certified,
    ))
}

fn batch_arrays<'py>(py: Python<'py>, r: BatchResult, out: Output) -> BatchArrays<'py> {
    let distance = PyArray1::from_vec(py, r.distance);
    let source = PyArray1::from_vec(py, r.sources);
    let lower_bound = PyArray1::from_vec(py, r.lower_bound);
    let certified = PyArray1::from_vec(py, r.certified);
    if out == Output::DistancesOnly {
        return (
            distance,
            None,
            None,
            None,
            None,
            source,
            lower_bound,
            certified,
        );
    }
    let rotation = r.rotation.into_flattened().into_flattened();
    let translation = r.translation.into_flattened();
    (
        distance,
        Some(PyArray1::from_vec(py, rotation)),
        Some(PyArray1::from_vec(py, translation)),
        Some(PyArray1::from_vec(py, r.inverted)),
        Some(PyArray1::from_vec(py, r.permutation)),
        source,
        lower_bound,
        certified,
    )
}

fn output(distances_only: bool) -> Output {
    if distances_only {
        Output::DistancesOnly
    } else {
        Output::Full
    }
}

fn run_align<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    reference: &PyReadonlyArray2<'py, f64>,
    target: &PyReadonlyArray2<'py, f64>,
) -> PyResult<Arrays<'py>> {
    let (reference, target) = (points(reference)?, points(target)?);
    let result = py
        .detach(|| method.align(reference, target))
        .map_err(core_error)?;
    alignment_arrays(py, result)
}

fn run_one_to_many<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    reference: &PyReadonlyArray2<'py, f64>,
    targets: &PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let (reference, targets) = (points(reference)?, points(targets)?);
    let targets = StructureSet::new(targets, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::one_to_many(method, reference, &targets, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
}

fn run_many_to_many<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    references: &PyReadonlyArray2<'py, f64>,
    targets: &PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let (references, targets) = (points(references)?, points(targets)?);
    let references = StructureSet::new(references, n_atoms).map_err(core_error)?;
    let targets = StructureSet::new(targets, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::many_to_many(method, &references, &targets, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
}

fn run_all_pairs<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    structures: &PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let set = StructureSet::new(points(structures)?, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::all_pairs(method, &set, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
}

#[pyfunction]
fn align<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    target: PyReadonlyArray2<'py, f64>,
    groups: Option<Vec<Vec<u32>>>,
    invert: bool,
    max_iter: usize,
) -> PyResult<Arrays<'py>> {
    let n_atoms = reference.shape()[0];
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    run_align(py, &method, &reference, &target)
}

#[pyfunction]
fn kabsch_fit<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    target: PyReadonlyArray2<'py, f64>,
    inverted: bool,
) -> PyResult<Arrays<'py>> {
    let (reference, target) = (points(&reference)?, points(&target)?);
    let result = py
        .detach(|| kabsch::fit(reference, target, inverted))
        .map_err(core_error)?;
    alignment_arrays(py, result)
}

#[pyfunction]
fn assign<'py>(
    py: Python<'py>,
    cost: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let shape = cost.shape();
    let (n_rows, n_cols) = (shape[0], shape[1]);
    let flat = cost.as_slice().map_err(value_error)?;
    let (cols, _) = py
        .detach(|| assignment::solve(flat, n_rows, n_cols))
        .map_err(core_error)?;
    Ok(PyArray1::from_iter(py, cols.iter().map(|&c| i64::from(c))))
}

#[pyfunction]
#[pyo3(signature = (reference, targets, n_atoms, groups, invert, max_iter, threads, distances_only))]
#[allow(clippy::too_many_arguments)]
fn one_to_many<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    targets: PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    groups: Option<Vec<Vec<u32>>>,
    invert: bool,
    max_iter: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    run_one_to_many(
        py,
        &method,
        &reference,
        &targets,
        n_atoms,
        threads,
        distances_only,
    )
}

#[pyfunction]
#[pyo3(signature = (references, targets, n_atoms, groups, invert, max_iter, threads, distances_only))]
#[allow(clippy::too_many_arguments)]
fn many_to_many<'py>(
    py: Python<'py>,
    references: PyReadonlyArray2<'py, f64>,
    targets: PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    groups: Option<Vec<Vec<u32>>>,
    invert: bool,
    max_iter: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    run_many_to_many(
        py,
        &method,
        &references,
        &targets,
        n_atoms,
        threads,
        distances_only,
    )
}

#[pyfunction]
#[pyo3(signature = (structures, n_atoms, groups, invert, max_iter, threads, distances_only))]
#[allow(clippy::too_many_arguments)]
fn all_pairs<'py>(
    py: Python<'py>,
    structures: PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
    groups: Option<Vec<Vec<u32>>>,
    invert: bool,
    max_iter: usize,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    run_all_pairs(py, &method, &structures, n_atoms, threads, distances_only)
}

macro_rules! method_api {
    ($ty:ident, { $($extra:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($extra)*

            fn align<'py>(
                &self,
                py: Python<'py>,
                reference: PyReadonlyArray2<'py, f64>,
                target: PyReadonlyArray2<'py, f64>,
            ) -> PyResult<Arrays<'py>> {
                let method = self.method(reference.shape()[0])?;
                run_align(py, &*method, &reference, &target)
            }

            #[pyo3(signature = (reference, targets, n_atoms, threads, distances_only))]
            fn one_to_many<'py>(
                &self,
                py: Python<'py>,
                reference: PyReadonlyArray2<'py, f64>,
                targets: PyReadonlyArray2<'py, f64>,
                n_atoms: usize,
                threads: Option<usize>,
                distances_only: bool,
            ) -> PyResult<BatchArrays<'py>> {
                let method = self.method(n_atoms)?;
                run_one_to_many(
                    py,
                    &*method,
                    &reference,
                    &targets,
                    n_atoms,
                    threads,
                    distances_only,
                )
            }

            #[pyo3(signature = (references, targets, n_atoms, threads, distances_only))]
            fn many_to_many<'py>(
                &self,
                py: Python<'py>,
                references: PyReadonlyArray2<'py, f64>,
                targets: PyReadonlyArray2<'py, f64>,
                n_atoms: usize,
                threads: Option<usize>,
                distances_only: bool,
            ) -> PyResult<BatchArrays<'py>> {
                let method = self.method(n_atoms)?;
                run_many_to_many(
                    py,
                    &*method,
                    &references,
                    &targets,
                    n_atoms,
                    threads,
                    distances_only,
                )
            }

            #[pyo3(signature = (structures, n_atoms, threads, distances_only))]
            fn all_pairs<'py>(
                &self,
                py: Python<'py>,
                structures: PyReadonlyArray2<'py, f64>,
                n_atoms: usize,
                threads: Option<usize>,
                distances_only: bool,
            ) -> PyResult<BatchArrays<'py>> {
                let method = self.method(n_atoms)?;
                run_all_pairs(py, &*method, &structures, n_atoms, threads, distances_only)
            }
        }
    };
}

/// The method for `n_atoms` atoms: `base` itself when it has explicit groups, otherwise a copy over one group, cached per atom count.
fn cached_with_groups<T>(
    explicit: bool,
    base: &Arc<T>,
    cache: &Mutex<HashMap<usize, Arc<T>>>,
    n_atoms: usize,
    with_groups: fn(&T, Groups) -> T,
) -> PyResult<Arc<T>> {
    if explicit {
        return Ok(Arc::clone(base));
    }
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    let found = cache
        .entry(n_atoms)
        .or_insert_with(|| Arc::new(with_groups(base, Groups::single(n_atoms))));
    Ok(Arc::clone(found))
}

fn adopt_groups(partition: Option<&[Vec<u32>]>, n_atoms: usize) -> PyResult<Groups> {
    match partition {
        Some(p) => Groups::new(p.to_vec(), n_atoms).map_err(core_error),
        None => Ok(Groups::single(n_atoms)),
    }
}

fn explicit_partition(groups: &Groups) -> Vec<Vec<u32>> {
    groups.iter().map(<[u32]>::to_vec).collect()
}

#[pyclass(frozen, module = "congrust._core")]
struct Spherical {
    #[pyo3(get)]
    scale: f64,
    #[pyo3(get)]
    lmax: usize,
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    n_peaks: usize,
    #[pyo3(get)]
    n_refine_peaks: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    #[pyo3(get)]
    groups: Option<Vec<Vec<u32>>>,
    base: Arc<SphericalAlign>,
    cache: Mutex<HashMap<usize, Arc<SphericalAlign>>>,
}

type SphericalSettings = (
    f64,
    usize,
    Option<Vec<Vec<u32>>>,
    bool,
    usize,
    usize,
    usize,
    bool,
);

fn build_spherical(settings: SphericalSettings) -> Result<SphericalAlign, Error> {
    let (scale, lmax, groups, invert, n_peaks, n_refine_peaks, max_iter, strict) = settings;
    let groups = match groups {
        None => Groups::single(1),
        Some(members) => {
            let n_atoms = members.iter().map(Vec::len).sum();
            Groups::new(members, n_atoms)?
        }
    };
    let method = SphericalAlign::new(groups, scale, lmax)?
        .with_n_peaks(n_peaks)?
        .with_n_refine_peaks(n_refine_peaks)
        .with_max_iter(max_iter)?
        .with_invert(invert)
        .with_strict(strict);
    method.validate()?;
    Ok(method)
}

impl Spherical {
    fn method(&self, n_atoms: usize) -> PyResult<Arc<SphericalAlign>> {
        cached_with_groups(
            self.groups.is_some(),
            &self.base,
            &self.cache,
            n_atoms,
            SphericalAlign::with_groups,
        )
    }
}

method_api!(Spherical, {
    #[new]
    #[pyo3(signature = (scale, lmax, groups, invert, n_peaks, n_refine_peaks, max_iter, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        scale: f64,
        lmax: usize,
        groups: Option<Vec<Vec<u32>>>,
        invert: bool,
        n_peaks: usize,
        n_refine_peaks: usize,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let settings = (
            scale,
            lmax,
            groups.clone(),
            invert,
            n_peaks,
            n_refine_peaks,
            max_iter,
            strict,
        );
        let base = py
            .detach(|| build_spherical(settings))
            .map_err(core_error)?;
        Ok(Spherical {
            scale,
            lmax,
            invert,
            n_peaks,
            n_refine_peaks,
            max_iter,
            strict,
            groups,
            base: Arc::new(base),
            cache: Mutex::new(HashMap::new()),
        })
    }
});

#[pyclass(frozen, module = "congrust._core")]
struct Harmonic {
    #[pyo3(get)]
    scale: f64,
    #[pyo3(get)]
    lmax: usize,
    #[pyo3(get)]
    points_per_sigma: usize,
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    n_peaks: usize,
    #[pyo3(get)]
    n_refine_peaks: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    #[pyo3(get)]
    groups: Option<Vec<Vec<u32>>>,
    base: Arc<HarmonicAlign>,
    cache: Mutex<HashMap<usize, Arc<HarmonicAlign>>>,
}

type HarmonicSettings = (
    f64,
    usize,
    Option<Vec<Vec<u32>>>,
    bool,
    usize,
    usize,
    usize,
    bool,
    Option<usize>,
);

fn build_harmonic(settings: HarmonicSettings) -> Result<HarmonicAlign, Error> {
    let (scale, lmax, groups, invert, n_peaks, n_refine_peaks, max_iter, strict, points) = settings;
    let groups = match groups {
        None => Groups::single(1),
        Some(members) => {
            let n_atoms = members.iter().map(Vec::len).sum();
            Groups::new(members, n_atoms)?
        }
    };
    let mut method = HarmonicAlign::new(groups, scale, lmax)?
        .with_n_peaks(n_peaks)?
        .with_n_refine_peaks(n_refine_peaks)
        .with_max_iter(max_iter)?
        .with_invert(invert)
        .with_strict(strict);
    if let Some(points) = points {
        method = method.with_points_per_sigma(points)?;
    }
    method.validate()?;
    Ok(method)
}

impl Harmonic {
    fn method(&self, n_atoms: usize) -> PyResult<Arc<HarmonicAlign>> {
        cached_with_groups(
            self.groups.is_some(),
            &self.base,
            &self.cache,
            n_atoms,
            HarmonicAlign::with_groups,
        )
    }
}

method_api!(Harmonic, {
    #[new]
    #[pyo3(signature = (scale, lmax, groups, invert, n_peaks, n_refine_peaks, max_iter, strict, points_per_sigma))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        scale: f64,
        lmax: usize,
        groups: Option<Vec<Vec<u32>>>,
        invert: bool,
        n_peaks: usize,
        n_refine_peaks: usize,
        max_iter: usize,
        strict: bool,
        points_per_sigma: Option<usize>,
    ) -> PyResult<Self> {
        let settings = (
            scale,
            lmax,
            groups.clone(),
            invert,
            n_peaks,
            n_refine_peaks,
            max_iter,
            strict,
            points_per_sigma,
        );
        let base = py.detach(|| build_harmonic(settings)).map_err(core_error)?;
        Ok(Harmonic {
            scale,
            lmax,
            points_per_sigma: base.points_per_sigma(),
            invert,
            n_peaks,
            n_refine_peaks,
            max_iter,
            strict,
            groups,
            base: Arc::new(base),
            cache: Mutex::new(HashMap::new()),
        })
    }
});

#[derive(Clone)]
struct FrameSettings {
    groups: Option<Vec<Vec<u32>>>,
    k_ref: usize,
    cutoff_factor: f64,
    n_frames: usize,
    invert: bool,
    max_iter: usize,
    strict: bool,
}

fn build_frame(s: &FrameSettings, n_atoms: usize) -> Result<FrameAlign, Error> {
    let groups = match &s.groups {
        None => Groups::single(n_atoms),
        Some(members) => Groups::new(members.clone(), members.iter().map(Vec::len).sum())?,
    };
    Ok(FrameAlign::new(groups)
        .with_k_ref(s.k_ref)?
        .with_cutoff_factor(s.cutoff_factor)?
        .with_n_frames(s.n_frames)?
        .with_invert(s.invert)
        .with_max_iter(s.max_iter)?
        .with_strict(s.strict))
}

#[pyclass(frozen, module = "congrust._core")]
struct Frame {
    #[pyo3(get)]
    k_ref: usize,
    #[pyo3(get)]
    cutoff_factor: f64,
    #[pyo3(get)]
    n_frames: usize,
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    #[pyo3(get)]
    groups: Option<Vec<Vec<u32>>>,
    settings: FrameSettings,
    cache: Mutex<HashMap<usize, Arc<FrameAlign>>>,
}

impl Frame {
    fn method(&self, n_atoms: usize) -> PyResult<Arc<FrameAlign>> {
        if self.groups.is_some() {
            return Ok(Arc::clone(&self.cache_entry(0)?));
        }
        self.cache_entry(n_atoms)
    }

    fn cache_entry(&self, n_atoms: usize) -> PyResult<Arc<FrameAlign>> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cache.get(&n_atoms) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(build_frame(&self.settings, n_atoms).map_err(core_error)?);
        cache.insert(n_atoms, Arc::clone(&built));
        Ok(built)
    }
}

method_api!(Frame, {
    #[new]
    #[pyo3(signature = (groups, k_ref, cutoff_factor, n_frames, invert, max_iter, strict))]
    fn new(
        groups: Option<Vec<Vec<u32>>>,
        k_ref: usize,
        cutoff_factor: f64,
        n_frames: usize,
        invert: bool,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let settings = FrameSettings {
            groups: groups.clone(),
            k_ref,
            cutoff_factor,
            n_frames,
            invert,
            max_iter,
            strict,
        };
        build_frame(&settings, 1).map_err(core_error)?;
        Ok(Frame {
            k_ref,
            cutoff_factor,
            n_frames,
            invert,
            max_iter,
            strict,
            groups,
            settings,
            cache: Mutex::new(HashMap::new()),
        })
    }
});

#[derive(Clone)]
struct BranchBoundSettings {
    groups: Option<Vec<Vec<u32>>>,
    invert: bool,
    abs_tol: f64,
    rel_tol: f64,
    max_cubes: usize,
    seed: Seed,
    max_iter: usize,
    strict: bool,
}

fn parse_seed(seed: &str) -> PyResult<Seed> {
    match seed {
        "spherical" => Ok(Seed::Spherical),
        "iterative" => Ok(Seed::Iterative),
        "none" => Ok(Seed::None),
        other => Err(value_error(format!(
            "seed must be 'spherical', 'iterative' or 'none', got {other:?}"
        ))),
    }
}

fn seed_name(seed: Seed) -> &'static str {
    match seed {
        Seed::Spherical => "spherical",
        Seed::Iterative => "iterative",
        Seed::None => "none",
    }
}

fn build_branch_bound(s: &BranchBoundSettings, n_atoms: usize) -> Result<BranchBoundAlign, Error> {
    let groups = match &s.groups {
        None => Groups::single(n_atoms),
        Some(members) => Groups::new(members.clone(), members.iter().map(Vec::len).sum())?,
    };
    Ok(BranchBoundAlign::new(groups)
        .with_invert(s.invert)
        .with_abs_tol(s.abs_tol)?
        .with_rel_tol(s.rel_tol)?
        .with_max_cubes(s.max_cubes)?
        .with_seed(s.seed)
        .with_max_iter(s.max_iter)?
        .with_strict(s.strict))
}

#[pyclass(frozen, module = "congrust._core")]
struct BranchBound {
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    abs_tol: f64,
    #[pyo3(get)]
    rel_tol: f64,
    #[pyo3(get)]
    max_cubes: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    #[pyo3(get)]
    groups: Option<Vec<Vec<u32>>>,
    settings: BranchBoundSettings,
    cache: Mutex<HashMap<usize, Arc<BranchBoundAlign>>>,
}

impl BranchBound {
    fn method(&self, n_atoms: usize) -> PyResult<Arc<BranchBoundAlign>> {
        let n_atoms = if self.groups.is_some() { 0 } else { n_atoms };
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cache.get(&n_atoms) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(build_branch_bound(&self.settings, n_atoms).map_err(core_error)?);
        cache.insert(n_atoms, Arc::clone(&built));
        Ok(built)
    }
}

method_api!(BranchBound, {
    #[getter]
    fn seed(&self) -> &'static str {
        seed_name(self.settings.seed)
    }

    #[new]
    #[pyo3(signature = (groups, invert, abs_tol, rel_tol, max_cubes, seed, max_iter, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        groups: Option<Vec<Vec<u32>>>,
        invert: bool,
        abs_tol: f64,
        rel_tol: f64,
        max_cubes: usize,
        seed: &str,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let settings = BranchBoundSettings {
            groups: groups.clone(),
            invert,
            abs_tol,
            rel_tol,
            max_cubes,
            seed: parse_seed(seed)?,
            max_iter,
            strict,
        };
        py.detach(|| build_branch_bound(&settings, 1))
            .map_err(core_error)?;
        Ok(BranchBound {
            invert,
            abs_tol,
            rel_tol,
            max_cubes,
            max_iter,
            strict,
            groups,
            settings,
            cache: Mutex::new(HashMap::new()),
        })
    }
});

#[derive(Clone)]
struct PeriodicSettings {
    lattice: Lattice,
    groups: Option<Vec<Vec<u32>>>,
    method: PeriodicMethod,
    scale: Option<f64>,
    symmetries: bool,
    invert: bool,
    n_peaks: usize,
    max_iter: usize,
    abs_tol: f64,
    rel_tol: f64,
    max_cubes: usize,
    strict: bool,
}

fn parse_periodic_method(method: &str) -> PyResult<PeriodicMethod> {
    match method {
        "fourier" => Ok(PeriodicMethod::Fourier),
        "branch_bound" => Ok(PeriodicMethod::BranchBound),
        other => Err(value_error(format!(
            "method must be 'fourier' or 'branch_bound', got {other:?}"
        ))),
    }
}

fn build_periodic(s: &PeriodicSettings, n_atoms: usize) -> Result<PeriodicAlign, Error> {
    let groups = match &s.groups {
        None => Groups::single(n_atoms),
        Some(members) => Groups::new(members.clone(), members.iter().map(Vec::len).sum())?,
    };
    Ok(PeriodicAlign::new(Cell::new(s.lattice)?, groups)?
        .with_method(s.method)
        .with_scale(s.scale)?
        .with_symmetries(s.symmetries)
        .with_invert(s.invert)
        .with_n_peaks(s.n_peaks)?
        .with_max_iter(s.max_iter)?
        .with_abs_tol(s.abs_tol)?
        .with_rel_tol(s.rel_tol)?
        .with_max_cubes(s.max_cubes)?
        .with_strict(s.strict))
}

#[pyclass(frozen, module = "congrust._core")]
struct Periodic {
    #[pyo3(get)]
    lattice: Lattice,
    #[pyo3(get)]
    groups: Option<Vec<Vec<u32>>>,
    #[pyo3(get)]
    scale: Option<f64>,
    #[pyo3(get)]
    symmetries: bool,
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    n_peaks: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    abs_tol: f64,
    #[pyo3(get)]
    rel_tol: f64,
    #[pyo3(get)]
    max_cubes: usize,
    #[pyo3(get)]
    strict: bool,
    settings: PeriodicSettings,
    cache: Mutex<HashMap<usize, Arc<PeriodicAlign>>>,
}

impl Periodic {
    fn method(&self, n_atoms: usize) -> PyResult<Arc<PeriodicAlign>> {
        let n_atoms = if self.groups.is_some() { 0 } else { n_atoms };
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cache.get(&n_atoms) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(build_periodic(&self.settings, n_atoms).map_err(core_error)?);
        cache.insert(n_atoms, Arc::clone(&built));
        Ok(built)
    }
}

method_api!(Periodic, {
    #[getter]
    fn method_name(&self) -> &'static str {
        match self.settings.method {
            PeriodicMethod::Fourier => "fourier",
            PeriodicMethod::BranchBound => "branch_bound",
        }
    }

    #[new]
    #[pyo3(signature = (lattice, groups, method, scale, symmetries, invert, n_peaks, max_iter, abs_tol, rel_tol, max_cubes, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lattice: Lattice,
        groups: Option<Vec<Vec<u32>>>,
        method: &str,
        scale: Option<f64>,
        symmetries: bool,
        invert: bool,
        n_peaks: usize,
        max_iter: usize,
        abs_tol: f64,
        rel_tol: f64,
        max_cubes: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let settings = PeriodicSettings {
            lattice,
            groups: groups.clone(),
            method: parse_periodic_method(method)?,
            scale,
            symmetries,
            invert,
            n_peaks,
            max_iter,
            abs_tol,
            rel_tol,
            max_cubes,
            strict,
        };
        py.detach(|| build_periodic(&settings, 1))
            .map_err(core_error)?;
        Ok(Periodic {
            lattice,
            groups,
            scale,
            symmetries,
            invert,
            n_peaks,
            max_iter,
            abs_tol,
            rel_tol,
            max_cubes,
            strict,
            settings,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// The target moved by a periodic alignment, wrapped into the cell.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        rotation: PyReadonlyArray2<'py, f64>,
        translation: [f64; 3],
        inverted: bool,
        permutation: Vec<u32>,
        target: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rotation = rotation_matrix(&rotation)?;
        let target = points(&target)?;
        let method = self.method(permutation.len())?;
        let alignment = Alignment::new(
            0.0,
            rotation,
            translation,
            inverted,
            Permutation(permutation),
        )
        .with_periodic(true);
        let moved = py
            .detach(|| method.apply(&alignment, target))
            .map_err(core_error)?;
        let rows: Vec<Vec<f64>> = moved.iter().map(|p| p.to_vec()).collect();
        PyArray2::from_vec2(py, &rows).map_err(value_error)
    }
});

fn rotation_matrix(array: &PyReadonlyArray2<'_, f64>) -> PyResult<[[f64; 3]; 3]> {
    let flat = array.as_slice().map_err(value_error)?;
    if array.shape() != [3, 3] {
        return Err(value_error("rotation must have shape (3, 3)"));
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| flat[3 * i + j])
    }))
}

enum Member {
    Iterative {
        groups: Option<Vec<Vec<u32>>>,
        invert: bool,
        max_iter: usize,
    },
    Spherical(Arc<SphericalAlign>, bool),
    Harmonic(Arc<HarmonicAlign>, bool),
    Frame(FrameSettings),
    BranchBound(BranchBoundSettings),
    Periodic(PeriodicSettings),
}

impl Member {
    fn explicit_groups(&self) -> Option<Vec<Vec<u32>>> {
        match self {
            Member::Iterative { groups, .. } => groups.clone(),
            Member::Spherical(base, true) => Some(explicit_partition(base.groups())),
            Member::Harmonic(base, true) => Some(explicit_partition(base.groups())),
            Member::Spherical(..) | Member::Harmonic(..) => None,
            Member::Frame(s) => s.groups.clone(),
            Member::BranchBound(s) => s.groups.clone(),
            Member::Periodic(s) => s.groups.clone(),
        }
    }

    /// Members without groups of their own adopt `partition`, the explicit groups of another member.
    fn build(&self, n_atoms: usize, partition: Option<&[Vec<u32>]>) -> PyResult<AnyAligner> {
        let adopted = || partition.map(<[Vec<u32>]>::to_vec);
        Ok(match self {
            Member::Iterative {
                groups,
                invert,
                max_iter,
            } => AnyAligner::Iterative(aligner(
                groups.clone().or_else(adopted),
                n_atoms,
                *invert,
                *max_iter,
            )?),
            Member::Spherical(base, true) => AnyAligner::Spherical((**base).clone()),
            Member::Spherical(base, false) => {
                AnyAligner::Spherical(base.with_groups(adopt_groups(partition, n_atoms)?))
            }
            Member::Harmonic(base, true) => AnyAligner::Harmonic((**base).clone()),
            Member::Harmonic(base, false) => {
                AnyAligner::Harmonic(base.with_groups(adopt_groups(partition, n_atoms)?))
            }
            Member::Frame(s) => {
                let mut s = s.clone();
                s.groups = s.groups.or_else(adopted);
                AnyAligner::Frame(build_frame(&s, n_atoms).map_err(core_error)?)
            }
            Member::BranchBound(s) => {
                let mut s = s.clone();
                s.groups = s.groups.or_else(adopted);
                AnyAligner::BranchBound(build_branch_bound(&s, n_atoms).map_err(core_error)?)
            }
            Member::Periodic(s) => {
                let mut s = s.clone();
                s.groups = s.groups.or_else(adopted);
                AnyAligner::Periodic(build_periodic(&s, n_atoms).map_err(core_error)?)
            }
        })
    }
}

fn member(obj: &Bound<'_, PyAny>) -> PyResult<Member> {
    if let Ok(s) = obj.cast::<Spherical>() {
        let s = s.get();
        return Ok(Member::Spherical(Arc::clone(&s.base), s.groups.is_some()));
    }
    if let Ok(h) = obj.cast::<Harmonic>() {
        let h = h.get();
        return Ok(Member::Harmonic(Arc::clone(&h.base), h.groups.is_some()));
    }
    if let Ok(f) = obj.cast::<Frame>() {
        return Ok(Member::Frame(f.get().settings.clone()));
    }
    if let Ok(b) = obj.cast::<BranchBound>() {
        return Ok(Member::BranchBound(b.get().settings.clone()));
    }
    if let Ok(p) = obj.cast::<Periodic>() {
        return Ok(Member::Periodic(p.get().settings.clone()));
    }
    let (groups, invert, max_iter) = obj
        .extract::<(Option<Vec<Vec<u32>>>, bool, usize)>()
        .map_err(|_| value_error("unsupported best-of member"))?;
    Ok(Member::Iterative {
        groups,
        invert,
        max_iter,
    })
}

#[pyclass(frozen, module = "congrust._core")]
struct Best {
    members: Vec<Member>,
    partition: Option<Vec<Vec<u32>>>,
    fixed: Option<usize>,
    cache: Mutex<HashMap<usize, Arc<BestOf>>>,
}

impl Best {
    fn build(
        members: &[Member],
        n_atoms: usize,
        partition: Option<&[Vec<u32>]>,
    ) -> PyResult<BestOf> {
        let built = members
            .iter()
            .map(|m| m.build(n_atoms, partition))
            .collect::<PyResult<Vec<_>>>()?;
        BestOf::new(built).map_err(core_error)
    }

    fn method(&self, n_atoms: usize) -> PyResult<Arc<BestOf>> {
        let n_atoms = self.fixed.unwrap_or(n_atoms);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cache.get(&n_atoms) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(Self::build(
            &self.members,
            n_atoms,
            self.partition.as_deref(),
        )?);
        cache.insert(n_atoms, Arc::clone(&built));
        Ok(built)
    }
}

method_api!(Best, {
    #[new]
    fn new(members: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let members = members
            .iter()
            .map(member)
            .collect::<PyResult<Vec<Member>>>()?;
        let partition = members.iter().find_map(Member::explicit_groups);
        let fixed = partition.as_ref().map(|p| p.iter().map(Vec::len).sum());
        Self::build(&members, fixed.unwrap_or(1), partition.as_deref())?;
        Ok(Best {
            members,
            partition,
            fixed,
            cache: Mutex::new(HashMap::new()),
        })
    }
});

type Lattice = [[f64; 3]; 3];

type SubArrays<'py> = (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Option<Bound<'py, PyArray2<i32>>>,
    bool,
    u8,
    i64,
);

fn sub_arrays<'py>(py: Python<'py>, a: SubAlignment) -> PyResult<SubArrays<'py>> {
    let rotation: Vec<Vec<f64>> = a.rotation.iter().map(|row| row.to_vec()).collect();
    let images = match &a.images {
        None => None,
        Some(images) => {
            let rows: Vec<Vec<i32>> = images.iter().map(|i| i.to_vec()).collect();
            Some(PyArray2::from_vec2(py, &rows).map_err(value_error)?)
        }
    };
    Ok((
        a.distance,
        PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
        PyArray1::from_slice(py, &a.translation),
        PyArray1::from_slice(py, &a.matched_centroid),
        a.inverted,
        PyArray1::from_vec(py, a.permutation),
        PyArray1::from_vec(py, a.unmatched),
        images,
        a.swapped,
        a.source.code(),
        a.source.rank().map_or(-1, i64::from),
    ))
}

fn cell(lattice: Option<Lattice>) -> PyResult<Option<Cell>> {
    lattice.map(Cell::new).transpose().map_err(core_error)
}

#[pyfunction]
fn check_cell(lattice: Lattice) -> PyResult<()> {
    Cell::new(lattice).map(|_| ()).map_err(core_error)
}

#[pyclass(frozen, module = "congrust._core")]
struct Motif {
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    k_ref: usize,
    #[pyo3(get)]
    cutoff_factor: f64,
    #[pyo3(get)]
    n_frames: usize,
    #[pyo3(get)]
    n_per_centre: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    method: MotifSearch,
}

#[pymethods]
impl Motif {
    #[new]
    #[pyo3(signature = (invert, k_ref, cutoff_factor, n_frames, n_per_centre, max_iter, strict))]
    fn new(
        invert: bool,
        k_ref: usize,
        cutoff_factor: f64,
        n_frames: usize,
        n_per_centre: usize,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let method = MotifSearch::new()
            .with_invert(invert)
            .with_k_ref(k_ref)
            .and_then(|m| m.with_cutoff_factor(cutoff_factor))
            .and_then(|m| m.with_n_frames(n_frames))
            .and_then(|m| m.with_n_per_centre(n_per_centre))
            .and_then(|m| m.with_max_iter(max_iter))
            .map_err(core_error)?
            .with_strict(strict);
        Ok(Motif {
            invert,
            k_ref,
            cutoff_factor,
            n_frames,
            n_per_centre,
            max_iter,
            strict,
            method,
        })
    }

    #[pyo3(signature = (motif, motif_labels, structure, structure_labels, cell))]
    fn align<'py>(
        &self,
        py: Python<'py>,
        motif: PyReadonlyArray2<'py, f64>,
        motif_labels: Vec<String>,
        structure: PyReadonlyArray2<'py, f64>,
        structure_labels: Vec<String>,
        cell: Option<Lattice>,
    ) -> PyResult<SubArrays<'py>> {
        let (motif, structure) = (points(&motif)?, points(&structure)?);
        let cell = self::cell(cell)?;
        let result = py
            .detach(|| {
                self.method.align(
                    motif,
                    &motif_labels,
                    structure,
                    &structure_labels,
                    cell.as_ref(),
                    &mut MotifWorkspace::default(),
                )
            })
            .map_err(core_error)?;
        sub_arrays(py, result)
    }

    #[pyo3(signature = (motif, motif_labels, structure, structure_labels, cell, max_rmsd, top_k, max_overlap))]
    #[allow(clippy::too_many_arguments)]
    fn find_all<'py>(
        &self,
        py: Python<'py>,
        motif: PyReadonlyArray2<'py, f64>,
        motif_labels: Vec<String>,
        structure: PyReadonlyArray2<'py, f64>,
        structure_labels: Vec<String>,
        cell: Option<Lattice>,
        max_rmsd: Option<f64>,
        top_k: Option<usize>,
        max_overlap: f64,
    ) -> PyResult<Vec<SubArrays<'py>>> {
        let (motif, structure) = (points(&motif)?, points(&structure)?);
        let cell = self::cell(cell)?;
        let results = py
            .detach(|| {
                self.method.find_all(
                    motif,
                    &motif_labels,
                    structure,
                    &structure_labels,
                    cell.as_ref(),
                    max_rmsd,
                    top_k,
                    max_overlap,
                    &mut MotifWorkspace::default(),
                )
            })
            .map_err(core_error)?;
        results.into_iter().map(|r| sub_arrays(py, r)).collect()
    }

    #[pyo3(signature = (motif, motif_labels, structures, structures_labels, cells, threads))]
    #[allow(clippy::too_many_arguments)]
    fn one_to_many<'py>(
        &self,
        py: Python<'py>,
        motif: PyReadonlyArray2<'py, f64>,
        motif_labels: Vec<String>,
        structures: Vec<PyReadonlyArray2<'py, f64>>,
        structures_labels: Vec<Vec<String>>,
        cells: Vec<Option<Lattice>>,
        threads: Option<usize>,
    ) -> PyResult<Vec<SubArrays<'py>>> {
        if structures_labels.len() != structures.len() || cells.len() != structures.len() {
            return Err(value_error(
                "structures, labels and cells must have the same length",
            ));
        }
        let motif = points(&motif)?;
        let cells = cells
            .into_iter()
            .map(cell)
            .collect::<PyResult<Vec<Option<Cell>>>>()?;
        let slices = structures
            .iter()
            .map(points)
            .collect::<PyResult<Vec<&[Point]>>>()?;
        let set: Vec<(&[Point], &[String], Option<&Cell>)> = slices
            .iter()
            .zip(&structures_labels)
            .zip(&cells)
            .map(|((&p, l), c)| (p, l.as_slice(), c.as_ref()))
            .collect();
        let results = py
            .detach(|| self.method.one_to_many(motif, &motif_labels, &set, threads))
            .map_err(core_error)?;
        results.into_iter().map(|r| sub_arrays(py, r)).collect()
    }
}

type CommonMotion<'py> = (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    f64,
);

type CommonPairs<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Option<Bound<'py, PyArray2<i32>>>,
    Option<&'static str>,
);

type CommonArrays<'py> = (
    CommonMotion<'py>,
    CommonPairs<'py>,
    (u8, i64, Option<usize>, bool, bool),
);

fn common_arrays<'py>(
    py: Python<'py>,
    a: Option<CommonAlignment>,
) -> PyResult<Option<CommonArrays<'py>>> {
    let Some(a) = a else {
        return Ok(None);
    };
    let rotation: Vec<Vec<f64>> = a.rotation.iter().map(|row| row.to_vec()).collect();
    let images = match &a.images {
        None => None,
        Some(images) => {
            let rows: Vec<Vec<i32>> = images.iter().map(|i| i.to_vec()).collect();
            Some(PyArray2::from_vec2(py, &rows).map_err(value_error)?)
        }
    };
    Ok(Some((
        (
            a.distance,
            PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
            PyArray1::from_slice(py, &a.translation),
            PyArray1::from_slice(py, &a.matched_centroid),
            a.inverted,
            a.tolerance,
        ),
        (
            PyArray1::from_vec(py, a.pairs_a),
            PyArray1::from_vec(py, a.pairs_b),
            PyArray1::from_vec(py, a.unmatched_a),
            PyArray1::from_vec(py, a.unmatched_b),
            images,
            a.periodic.map(|side| match side {
                Side::A => "a",
                Side::B => "b",
            }),
        ),
        (
            a.source.code(),
            a.source.rank().map_or(-1, i64::from),
            a.upper_bound,
            a.exact_completed,
            a.search_complete,
        ),
    )))
}

#[pyclass(frozen, module = "congrust._core")]
struct Common {
    #[pyo3(get)]
    tolerance: f64,
    #[pyo3(get)]
    method_name: String,
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    k_ref: usize,
    #[pyo3(get)]
    n_frames: usize,
    #[pyo3(get)]
    max_pairs: usize,
    #[pyo3(get)]
    min_matched: usize,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    max_nodes: usize,
    #[pyo3(get)]
    max_expansions: usize,
    #[pyo3(get)]
    strict: bool,
    #[pyo3(get)]
    max_work: Option<u64>,
    method: CommonSearch,
}

#[pymethods]
impl Common {
    #[new]
    #[pyo3(signature = (tolerance, method, invert, k_ref, n_frames, max_pairs, min_matched, max_iter, max_nodes, max_expansions, strict, max_work))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tolerance: f64,
        method: &str,
        invert: bool,
        k_ref: usize,
        n_frames: usize,
        max_pairs: usize,
        min_matched: usize,
        max_iter: usize,
        max_nodes: usize,
        max_expansions: usize,
        strict: bool,
        max_work: Option<u64>,
    ) -> PyResult<Self> {
        let kind = match method {
            "frames" => CommonMethod::Frames,
            "exact" => CommonMethod::Exact,
            other => {
                return Err(value_error(format!(
                    "method must be 'frames' or 'exact', got {other:?}"
                )))
            }
        };
        let built = CommonSearch::new(tolerance)
            .map(|m| m.with_method(kind).with_invert(invert).with_strict(strict))
            .and_then(|m| m.with_k_ref(k_ref))
            .and_then(|m| m.with_n_frames(n_frames))
            .and_then(|m| m.with_max_pairs(max_pairs))
            .and_then(|m| m.with_min_matched(min_matched))
            .and_then(|m| m.with_max_iter(max_iter))
            .and_then(|m| m.with_max_nodes(max_nodes))
            .and_then(|m| m.with_max_expansions(max_expansions))
            .and_then(|m| m.with_max_work(max_work))
            .map_err(core_error)?;
        Ok(Common {
            tolerance,
            method_name: method.to_owned(),
            invert,
            k_ref,
            n_frames,
            max_pairs,
            min_matched,
            max_iter,
            max_nodes,
            max_expansions,
            strict,
            max_work,
            method: built,
        })
    }

    #[pyo3(signature = (a, a_labels, b, b_labels, cell))]
    fn align<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArray2<'py, f64>,
        a_labels: Vec<String>,
        b: PyReadonlyArray2<'py, f64>,
        b_labels: Vec<String>,
        cell: Option<Lattice>,
    ) -> PyResult<Option<CommonArrays<'py>>> {
        let (a, b) = (points(&a)?, points(&b)?);
        let cell = self::cell(cell)?;
        let result = py
            .detach(|| {
                self.method.align(
                    a,
                    &a_labels,
                    b,
                    &b_labels,
                    cell.as_ref(),
                    &mut CommonSearchWorkspace::default(),
                )
            })
            .map_err(core_error)?;
        common_arrays(py, result)
    }

    #[pyo3(signature = (a, a_labels, structures, structures_labels, cells, threads))]
    #[allow(clippy::too_many_arguments)]
    fn one_to_many<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArray2<'py, f64>,
        a_labels: Vec<String>,
        structures: Vec<PyReadonlyArray2<'py, f64>>,
        structures_labels: Vec<Vec<String>>,
        cells: Vec<Option<Lattice>>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Option<CommonArrays<'py>>>> {
        if structures_labels.len() != structures.len() || cells.len() != structures.len() {
            return Err(value_error(
                "structures, labels and cells must have the same length",
            ));
        }
        let a = points(&a)?;
        let cells = cells
            .into_iter()
            .map(cell)
            .collect::<PyResult<Vec<Option<Cell>>>>()?;
        let slices = structures
            .iter()
            .map(points)
            .collect::<PyResult<Vec<&[Point]>>>()?;
        let set: Vec<(&[Point], &[String], Option<&Cell>)> = slices
            .iter()
            .zip(&structures_labels)
            .zip(&cells)
            .map(|((&p, l), c)| (p, l.as_slice(), c.as_ref()))
            .collect();
        let results = py
            .detach(|| self.method.one_to_many(a, &a_labels, &set, threads))
            .map_err(core_error)?;
        results.into_iter().map(|r| common_arrays(py, r)).collect()
    }
}

type ComplexParts<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn parse_order(order: &str) -> PyResult<RealOrder> {
    match order {
        "standard" => Ok(RealOrder::Standard),
        "pyscf" => Ok(RealOrder::Pyscf),
        "qe" => Ok(RealOrder::Qe),
        other => Err(value_error(format!(
            "order must be one of 'standard', 'pyscf' or 'qe', got {other:?}"
        ))),
    }
}

fn rotation_stack(array: &PyReadonlyArray3<'_, f64>) -> PyResult<Vec<[[f64; 3]; 3]>> {
    let flat = array.as_slice().map_err(value_error)?;
    if array.shape()[1..] != [3, 3] {
        return Err(value_error("rotations must have shape (n, 3, 3)"));
    }
    Ok(flat
        .as_chunks::<9>()
        .0
        .iter()
        .map(|c| std::array::from_fn(|i| std::array::from_fn(|j| c[3 * i + j])))
        .collect())
}

#[pyfunction]
fn real_wigner_d<'py>(
    py: Python<'py>,
    l: usize,
    rotations: PyReadonlyArray3<'py, f64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    check_degrees(&[l]).map_err(core_error)?;
    let order = parse_order(order)?;
    let rotations = rotation_stack(&rotations)?;
    let blocks = py
        .detach(|| {
            rotations
                .iter()
                .map(|r| real_d_ordered(l, r, order).map(|mut d| d.swap_remove(l)))
                .collect::<Result<Vec<_>, Error>>()
        })
        .map_err(core_error)?;
    Ok(PyArray1::from_vec(py, blocks.concat()))
}

#[pyfunction]
fn complex_wigner_d<'py>(
    py: Python<'py>,
    l: usize,
    rotations: PyReadonlyArray3<'py, f64>,
) -> PyResult<ComplexParts<'py>> {
    check_degrees(&[l]).map_err(core_error)?;
    let rotations = rotation_stack(&rotations)?;
    let blocks = py.detach(|| {
        rotations
            .iter()
            .map(|r| big_d(l, r).swap_remove(l))
            .collect::<Vec<_>>()
    });
    let flat: Vec<_> = blocks.concat();
    Ok((
        PyArray1::from_iter(py, flat.iter().map(|z| z.re)),
        PyArray1::from_iter(py, flat.iter().map(|z| z.im)),
    ))
}

#[pyfunction]
fn rotate_l<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    ls: Vec<usize>,
    rotation: PyReadonlyArray2<'py, f64>,
    inverted: bool,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let order = parse_order(order)?;
    let r = rotation_matrix(&rotation)?;
    let mut flat = data.as_slice().map_err(value_error)?.to_vec();
    py.detach(|| rotate_l_rows(&mut flat, &ls, &r, inverted, order))
        .map_err(core_error)?;
    Ok(PyArray1::from_vec(py, flat))
}

#[pyfunction]
fn euler_to_rotations<'py>(
    py: Python<'py>,
    angles: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if angles.shape()[1] != 3 {
        return Err(value_error("angles must have shape (n, 3)"));
    }
    let flat = angles.as_slice().map_err(value_error)?;
    let out: Vec<f64> = flat
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|a| euler_to_matrix(a[0], a[1], a[2]).into_iter().flatten())
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn rotations_to_euler<'py>(
    py: Python<'py>,
    rotations: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out: Vec<f64> = rotation_stack(&rotations)?
        .iter()
        .flat_map(|r| {
            let (a, b, g) = matrix_to_euler(r);
            [a, b, g]
        })
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(kabsch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(assign, m)?)?;
    m.add_function(wrap_pyfunction!(check_cell, m)?)?;
    m.add_function(wrap_pyfunction!(one_to_many, m)?)?;
    m.add_function(wrap_pyfunction!(many_to_many, m)?)?;
    m.add_function(wrap_pyfunction!(all_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(real_wigner_d, m)?)?;
    m.add_function(wrap_pyfunction!(complex_wigner_d, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_l, m)?)?;
    m.add_function(wrap_pyfunction!(euler_to_rotations, m)?)?;
    m.add_function(wrap_pyfunction!(rotations_to_euler, m)?)?;
    m.add_class::<Spherical>()?;
    m.add_class::<Harmonic>()?;
    m.add_class::<Frame>()?;
    m.add_class::<BranchBound>()?;
    m.add_class::<Periodic>()?;
    m.add_class::<Best>()?;
    m.add_class::<Motif>()?;
    m.add_class::<Common>()?;
    Ok(())
}
