use congrust::batch::{self, BatchResult, Output, StructureSet};
use congrust::groups::Groups;
use congrust::{assignment, kabsch, Aligner, Alignment, Error, IterativeAlign, Point};
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

type Arrays<'py> = (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    Bound<'py, PyArray1<u32>>,
);

type BatchArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<bool>>>,
    Option<Bound<'py, PyArray1<u32>>>,
);

fn value_error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn core_error(e: Error) -> PyErr {
    match e {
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
    ))
}

fn batch_arrays<'py>(py: Python<'py>, r: BatchResult, out: Output) -> BatchArrays<'py> {
    let distance = PyArray1::from_vec(py, r.distance);
    if out == Output::DistancesOnly {
        return (distance, None, None, None, None);
    }
    let rotation: Vec<f64> = r.rotation.iter().flatten().flatten().copied().collect();
    let translation: Vec<f64> = r.translation.iter().flatten().copied().collect();
    (
        distance,
        Some(PyArray1::from_vec(py, rotation)),
        Some(PyArray1::from_vec(py, translation)),
        Some(PyArray1::from_vec(py, r.inverted)),
        Some(PyArray1::from_vec(py, r.permutation)),
    )
}

fn output(distances_only: bool) -> Output {
    if distances_only {
        Output::DistancesOnly
    } else {
        Output::Full
    }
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
    let (reference, target) = (points(&reference)?, points(&target)?);
    let method = aligner(groups, reference.len(), invert, max_iter)?;
    let result = py
        .detach(|| method.align(reference, target))
        .map_err(core_error)?;
    alignment_arrays(py, result)
}

#[pyfunction]
fn kabsch_fit<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    target: PyReadonlyArray2<'py, f64>,
    inverted: bool,
) -> PyResult<Arrays<'py>> {
    let (reference, target) = (points(&reference)?, points(&target)?);
    let result = kabsch::fit(reference, target, inverted).map_err(core_error)?;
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
    let (cols, _) = assignment::solve(flat, n_rows, n_cols).map_err(core_error)?;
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
    let (reference, targets) = (points(&reference)?, points(&targets)?);
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    let targets = StructureSet::new(targets, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::one_to_many(&method, reference, &targets, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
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
    let (references, targets) = (points(&references)?, points(&targets)?);
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    let references = StructureSet::new(references, n_atoms).map_err(core_error)?;
    let targets = StructureSet::new(targets, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::many_to_many(&method, &references, &targets, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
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
    let structures = points(&structures)?;
    let method = aligner(groups, n_atoms, invert, max_iter)?;
    let set = StructureSet::new(structures, n_atoms).map_err(core_error)?;
    let out = output(distances_only);
    let result = py
        .detach(|| batch::all_pairs(&method, &set, out, threads))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result, out))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(kabsch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(assign, m)?)?;
    m.add_function(wrap_pyfunction!(one_to_many, m)?)?;
    m.add_function(wrap_pyfunction!(many_to_many, m)?)?;
    m.add_function(wrap_pyfunction!(all_pairs, m)?)?;
    Ok(())
}
