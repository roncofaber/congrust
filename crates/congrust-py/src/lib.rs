use congrust::blocks::cell::Cell;
use congrust::blocks::real_wigner::{check_degrees, real_d_ordered, rotate_l_rows, RealOrder};
use congrust::blocks::rotation::{
    from_euler_zyz as euler_to_matrix, to_euler_zyz as matrix_to_euler,
};
use congrust::blocks::wigner::big_d;
use congrust::blocks::{assignment, kabsch};
use congrust::methods::Seed;
use congrust::{
    Aligner, Alignment, Alignments, AnyAligner, BatchOptions, BestOf, BranchBoundAlign,
    CommonMatch, CommonMethod, CommonSearch, Error, FrameAlign, IterativeAlign, Label, MotifMatch,
    MotifSearch, PeriodicAlign, PeriodicMethod, Permutation, Point, Side, SphericalAlign,
    Structure,
};
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyType};

type Lattice = [[f64; 3]; 3];

type Scalars = (f64, f64, f64, bool, u8, i64, Option<f64>, bool);

type Arrays<'py> = (
    Scalars,
    (
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u32>>,
    ),
    &'static str,
    Option<Lattice>,
);

type BatchMain<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u8>>,
);

type BatchFull<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i32>>,
);

type BatchArrays<'py> = (
    BatchMain<'py>,
    Option<BatchFull<'py>>,
    Vec<&'static str>,
    Option<Lattice>,
);

/// The labels of a structure as the Python layer sends them: per-atom label codes in order of first appearance and the distinct labels.
type LabelCodes<'py> = (PyReadonlyArray1<'py, u32>, Bound<'py, PyList>);

/// A structure as the Python layer sends it: positions, labels, weights and the cell rows.
type In<'py> = (
    PyReadonlyArray2<'py, f64>,
    Option<LabelCodes<'py>>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<Lattice>,
);

/// Structures as the Python layer sends them: a list of inputs, or one stacked (m, n, 3) array that is borrowed once.
#[derive(FromPyObject)]
enum Many<'py> {
    Stack(PyReadonlyArray3<'py, f64>),
    List(Vec<In<'py>>),
}

fn value_error(e: impl ToString) -> PyErr {
    let message = e.to_string();
    Python::attach(|py| {
        py.import("congrust._errors")
            .and_then(|module| module.getattr("Error"))
            .and_then(|class| class.cast_into::<PyType>().map_err(PyErr::from))
            .map_or_else(
                |_| PyValueError::new_err(message.clone()),
                |class| PyErr::from_type(class, message.clone()),
            )
    })
}

fn core_error(e: Error) -> PyErr {
    let inner = match &e {
        Error::Structure { error, .. } | Error::Other { error, .. } => error.as_ref(),
        other => other,
    };
    match inner {
        Error::OutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        _ => value_error(e),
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

fn structure<'a>(input: &'a In<'_>) -> Result<Structure<'a>, Error> {
    let (positions, labels, weights, lattice) = input;
    let flat = positions
        .as_slice()
        .map_err(|e| Error::InvalidParameter(e.to_string()))?;
    let (chunks, rest) = flat.as_chunks::<3>();
    if !rest.is_empty() || positions.shape()[1] != 3 {
        return Err(Error::InvalidParameter(
            "expected an array of shape (n, 3)".into(),
        ));
    }
    let mut s = Structure::new(chunks);
    if let Some((codes, labels)) = labels {
        let codes = codes
            .as_slice()
            .map_err(|e| Error::InvalidParameter(e.to_string()))?;
        let labels = labels
            .iter()
            .map(|item| {
                if item.is_instance_of::<PyString>() {
                    item.extract::<String>().map(Label::from)
                } else {
                    item.extract::<i64>().map(Label::Int)
                }
                .map_err(|e| Error::InvalidParameter(e.to_string()))
            })
            .collect::<Result<Vec<Label>, Error>>()?;
        s = s.with_label_codes(codes, labels)?;
    }
    if let Some(w) = weights {
        s = s.with_weights(
            w.as_slice()
                .map_err(|e| Error::InvalidParameter(e.to_string()))?,
        )?;
    }
    if let Some(l) = lattice {
        s = s.with_cell(Cell::new(*l)?);
    }
    Ok(s)
}

fn structures<'a>(
    inputs: &'a Many<'_>,
    wrap: fn(usize, Error) -> Error,
) -> Result<Vec<Structure<'a>>, Error> {
    match inputs {
        Many::List(list) => list
            .iter()
            .enumerate()
            .map(|(i, input)| structure(input).map_err(|e| wrap(i, e)))
            .collect(),
        Many::Stack(array) => {
            let shape = array.shape();
            let (m, n) = (shape[0], shape[1]);
            if shape[2] != 3 {
                return Err(Error::InvalidParameter(
                    "expected an array of shape (m, n, 3)".into(),
                ));
            }
            let flat = array
                .as_slice()
                .map_err(|e| Error::InvalidParameter(e.to_string()))?;
            let (points, _) = flat.as_chunks::<3>();
            Ok((0..m)
                .map(|i| Structure::new(&points[i * n..(i + 1) * n]))
                .collect())
        }
    }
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

fn lattice_of(cell: Option<&Cell>) -> Option<Lattice> {
    cell.map(|c| *c.lattice())
}

fn alignment_arrays<'py>(py: Python<'py>, a: &Alignment) -> PyResult<Arrays<'py>> {
    let rotation: Vec<Vec<f64>> = a.rotation().iter().map(|row| row.to_vec()).collect();
    Ok((
        (
            a.distance(),
            a.rmsd(),
            a.max_deviation(),
            a.inverted(),
            a.source().code(),
            a.source().rank().map_or(-1, i64::from),
            a.lower_bound(),
            a.certified(),
        ),
        (
            PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
            PyArray1::from_slice(py, &a.translation()),
            PyArray1::from_slice(py, &a.permutation().0),
        ),
        a.method(),
        lattice_of(a.cell()),
    ))
}

fn batch_arrays<'py>(py: Python<'py>, r: Alignments) -> BatchArrays<'py> {
    let parts = r.into_parts();
    let mut table: Vec<&'static str> = Vec::new();
    let codes: Vec<u8> = parts
        .methods
        .iter()
        .map(|&name| {
            let at = table
                .iter()
                .position(|&known| known == name)
                .unwrap_or_else(|| {
                    table.push(name);
                    table.len() - 1
                });
            u8::try_from(at).unwrap_or(u8::MAX)
        })
        .collect();
    let full = (!parts.rotation.is_empty()).then(|| {
        let ranks = parts.sources.iter().map(|s| {
            s.rank()
                .map_or(-1, |rank| i32::try_from(rank).unwrap_or(i32::MAX))
        });
        (
            PyArray1::from_vec(py, parts.rotation.into_flattened().into_flattened()),
            PyArray1::from_vec(py, parts.translation.into_flattened()),
            PyArray1::from_vec(py, parts.inverted),
            PyArray1::from_vec(py, parts.permutation),
            PyArray1::from_iter(py, ranks),
        )
    });
    let main = (
        PyArray1::from_vec(py, parts.distance),
        PyArray1::from_vec(py, parts.rmsd),
        PyArray1::from_vec(py, parts.max_deviation),
        PyArray1::from_iter(py, parts.sources.iter().map(|s| s.code())),
        PyArray1::from_vec(py, parts.lower_bound),
        PyArray1::from_vec(py, parts.certified),
        PyArray1::from_vec(py, codes),
    );
    (main, full, table, lattice_of(parts.cell.as_ref()))
}

fn run_align<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    reference: &In<'py>,
    target: &In<'py>,
) -> PyResult<Arrays<'py>> {
    let (reference, target) = (
        structure(reference).map_err(core_error)?,
        structure(target).map_err(core_error)?,
    );
    let result = py
        .detach(|| method.align(&reference, &target))
        .map_err(core_error)?;
    alignment_arrays(py, &result)
}

fn run_align_many<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    reference: &In<'py>,
    targets: &Many<'py>,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let reference = structure(reference).map_err(core_error)?;
    let targets = structures(targets, in_structure).map_err(core_error)?;
    let opts = BatchOptions {
        threads,
        distances_only,
    };
    let result = py
        .detach(|| method.align_many(&reference, &targets, &opts))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result))
}

fn run_pairwise<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    inputs: &Many<'py>,
    others: Option<&Many<'py>>,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let rows = structures(inputs, in_structure).map_err(core_error)?;
    let columns = others
        .map(|o| structures(o, in_others))
        .transpose()
        .map_err(core_error)?;
    let opts = BatchOptions {
        threads,
        distances_only,
    };
    let result = py
        .detach(|| method.pairwise(&rows, columns.as_deref(), &opts))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result))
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
    alignment_arrays(py, &result)
}

#[pyfunction]
fn inverse<'py>(
    py: Python<'py>,
    rotation: PyReadonlyArray2<'py, f64>,
    translation: [f64; 3],
    inverted: bool,
    permutation: Vec<u32>,
    cell: Option<Lattice>,
) -> PyResult<Arrays<'py>> {
    let mut alignment = Alignment::new(
        0.0,
        rotation_matrix(&rotation)?,
        translation,
        inverted,
        Permutation(permutation),
    );
    if let Some(lattice) = cell {
        alignment = alignment.with_cell(Cell::new(lattice).map_err(core_error)?);
    }
    let inverse = alignment.inverse().map_err(core_error)?;
    alignment_arrays(py, &inverse)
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

macro_rules! aligner_api {
    ($ty:ident, { $($extra:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($extra)*

            fn align<'py>(
                &self,
                py: Python<'py>,
                reference: In<'py>,
                target: In<'py>,
            ) -> PyResult<Arrays<'py>> {
                run_align(py, &self.aligner, &reference, &target)
            }

            #[pyo3(signature = (reference, targets, threads, distances_only))]
            fn align_many<'py>(
                &self,
                py: Python<'py>,
                reference: In<'py>,
                targets: Many<'py>,
                threads: Option<usize>,
                distances_only: bool,
            ) -> PyResult<BatchArrays<'py>> {
                run_align_many(py, &self.aligner, &reference, &targets, threads, distances_only)
            }

            #[pyo3(signature = (structures, others, threads, distances_only))]
            fn pairwise<'py>(
                &self,
                py: Python<'py>,
                structures: Many<'py>,
                others: Option<Many<'py>>,
                threads: Option<usize>,
                distances_only: bool,
            ) -> PyResult<BatchArrays<'py>> {
                run_pairwise(
                    py,
                    &self.aligner,
                    &structures,
                    others.as_ref(),
                    threads,
                    distances_only,
                )
            }
        }
    };
}

#[pyclass(frozen, module = "congrust._core")]
struct Iterative {
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    max_iter: usize,
    aligner: IterativeAlign,
}

aligner_api!(Iterative, {
    #[new]
    #[pyo3(signature = (invert, max_iter))]
    fn new(invert: bool, max_iter: usize) -> Self {
        Iterative {
            invert,
            max_iter,
            aligner: IterativeAlign::new()
                .with_invert(invert)
                .with_max_iter(max_iter),
        }
    }
});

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
    aligner: SphericalAlign,
}

aligner_api!(Spherical, {
    #[new]
    #[pyo3(signature = (scale, lmax, invert, n_peaks, n_refine_peaks, max_iter, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        scale: f64,
        lmax: usize,
        invert: bool,
        n_peaks: usize,
        n_refine_peaks: usize,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let aligner = py
            .detach(|| {
                let aligner = SphericalAlign::new(scale, lmax)?
                    .with_n_peaks(n_peaks)?
                    .with_n_refine_peaks(n_refine_peaks)
                    .with_max_iter(max_iter)?
                    .with_invert(invert)
                    .with_strict(strict);
                aligner.validate()?;
                Ok(aligner)
            })
            .map_err(core_error)?;
        Ok(Spherical {
            scale,
            lmax,
            invert,
            n_peaks,
            n_refine_peaks,
            max_iter,
            strict,
            aligner,
        })
    }
});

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
    aligner: FrameAlign,
}

aligner_api!(Frame, {
    #[new]
    #[pyo3(signature = (k_ref, cutoff_factor, n_frames, invert, max_iter, strict))]
    fn new(
        k_ref: usize,
        cutoff_factor: f64,
        n_frames: usize,
        invert: bool,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let aligner = FrameAlign::new()
            .with_k_ref(k_ref)
            .and_then(|a| a.with_cutoff_factor(cutoff_factor))
            .and_then(|a| a.with_n_frames(n_frames))
            .and_then(|a| a.with_max_iter(max_iter))
            .map_err(core_error)?
            .with_invert(invert)
            .with_strict(strict);
        Ok(Frame {
            k_ref,
            cutoff_factor,
            n_frames,
            invert,
            max_iter,
            strict,
            aligner,
        })
    }
});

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
    seed: String,
    #[pyo3(get)]
    max_iter: usize,
    #[pyo3(get)]
    strict: bool,
    aligner: BranchBoundAlign,
}

aligner_api!(BranchBound, {
    #[new]
    #[pyo3(signature = (invert, abs_tol, rel_tol, max_cubes, seed, max_iter, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        invert: bool,
        abs_tol: f64,
        rel_tol: f64,
        max_cubes: usize,
        seed: &str,
        max_iter: usize,
        strict: bool,
    ) -> PyResult<Self> {
        let parsed = parse_seed(seed)?;
        let aligner = BranchBoundAlign::new()
            .with_abs_tol(abs_tol)
            .and_then(|a| a.with_rel_tol(rel_tol))
            .and_then(|a| a.with_max_cubes(max_cubes))
            .and_then(|a| a.with_max_iter(max_iter))
            .map_err(core_error)?
            .with_invert(invert)
            .with_seed(parsed)
            .with_strict(strict);
        Ok(BranchBound {
            invert,
            abs_tol,
            rel_tol,
            max_cubes,
            seed: seed.to_owned(),
            max_iter,
            strict,
            aligner,
        })
    }
});

fn parse_periodic_method(method: &str) -> PyResult<PeriodicMethod> {
    match method {
        "fourier" => Ok(PeriodicMethod::Fourier),
        "branch_bound" => Ok(PeriodicMethod::BranchBound),
        other => Err(value_error(format!(
            "method must be 'fourier' or 'branch_bound', got {other:?}"
        ))),
    }
}

#[pyclass(frozen, module = "congrust._core")]
struct Periodic {
    #[pyo3(get)]
    method_name: String,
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
    aligner: PeriodicAlign,
}

aligner_api!(Periodic, {
    #[new]
    #[pyo3(signature = (method, scale, symmetries, invert, n_peaks, max_iter, abs_tol, rel_tol, max_cubes, strict))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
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
        let parsed = parse_periodic_method(method)?;
        let aligner = py
            .detach(|| {
                PeriodicAlign::new()?
                    .with_scale(scale)?
                    .with_n_peaks(n_peaks)?
                    .with_max_iter(max_iter)?
                    .with_abs_tol(abs_tol)?
                    .with_rel_tol(rel_tol)?
                    .with_max_cubes(max_cubes)
            })
            .map_err(core_error)?
            .with_method(parsed)
            .with_symmetries(symmetries)
            .with_invert(invert)
            .with_strict(strict);
        Ok(Periodic {
            method_name: method.to_owned(),
            scale,
            symmetries,
            invert,
            n_peaks,
            max_iter,
            abs_tol,
            rel_tol,
            max_cubes,
            strict,
            aligner,
        })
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

fn member(obj: &Bound<'_, PyAny>) -> PyResult<AnyAligner> {
    if let Ok(m) = obj.cast::<Iterative>() {
        return Ok(m.get().aligner.clone().into());
    }
    if let Ok(m) = obj.cast::<Spherical>() {
        return Ok(m.get().aligner.clone().into());
    }
    if let Ok(m) = obj.cast::<Frame>() {
        return Ok(m.get().aligner.clone().into());
    }
    if let Ok(m) = obj.cast::<BranchBound>() {
        return Ok(m.get().aligner.clone().into());
    }
    if let Ok(m) = obj.cast::<Periodic>() {
        return Ok(m.get().aligner.clone().into());
    }
    Err(value_error("unsupported best-of member"))
}

#[pyclass(frozen, module = "congrust._core")]
struct Best {
    aligner: BestOf,
}

aligner_api!(Best, {
    #[new]
    fn new(members: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let members = members
            .iter()
            .map(member)
            .collect::<PyResult<Vec<AnyAligner>>>()?;
        Ok(Best {
            aligner: BestOf::new(members).map_err(core_error)?,
        })
    }
});

type MatchScalars = (f64, f64, f64, bool, bool, u8, i64);

type SubArrays<'py> = (
    MatchScalars,
    (
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ),
    (
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<u32>>,
        Option<Bound<'py, PyArray2<i32>>>,
    ),
    Option<&'static str>,
);

fn side_name(side: Side) -> &'static str {
    match side {
        Side::A => "a",
        Side::B => "b",
    }
}

fn images_array<'py>(
    py: Python<'py>,
    images: Option<&[[i32; 3]]>,
) -> PyResult<Option<Bound<'py, PyArray2<i32>>>> {
    match images {
        None => Ok(None),
        Some(images) => {
            let rows: Vec<Vec<i32>> = images.iter().map(|i| i.to_vec()).collect();
            Ok(Some(PyArray2::from_vec2(py, &rows).map_err(value_error)?))
        }
    }
}

fn sub_arrays<'py>(py: Python<'py>, a: MotifMatch) -> PyResult<SubArrays<'py>> {
    let rotation: Vec<Vec<f64>> = a.rotation().iter().map(|row| row.to_vec()).collect();
    Ok((
        (
            a.distance(),
            a.rmsd(),
            a.max_deviation(),
            a.inverted(),
            a.swapped(),
            a.source().code(),
            a.source().rank().map_or(-1, i64::from),
        ),
        (
            PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
            PyArray1::from_slice(py, &a.translation()),
            PyArray1::from_slice(py, &a.matched_centroid()),
        ),
        (
            PyArray1::from_slice(py, a.permutation()),
            PyArray1::from_slice(py, a.unmatched()),
            images_array(py, a.images())?,
        ),
        a.periodic().map(side_name),
    ))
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

    fn align<'py>(
        &self,
        py: Python<'py>,
        motif: In<'py>,
        target: In<'py>,
    ) -> PyResult<SubArrays<'py>> {
        let (motif, target) = (
            structure(&motif).map_err(core_error)?,
            structure(&target).map_err(core_error)?,
        );
        let result = py
            .detach(|| self.method.align(&motif, &target))
            .map_err(core_error)?;
        sub_arrays(py, result)
    }

    #[pyo3(signature = (motif, target, max_rmsd, top_k, max_overlap))]
    fn find_all<'py>(
        &self,
        py: Python<'py>,
        motif: In<'py>,
        target: In<'py>,
        max_rmsd: Option<f64>,
        top_k: Option<usize>,
        max_overlap: f64,
    ) -> PyResult<Vec<SubArrays<'py>>> {
        let (motif, target) = (
            structure(&motif).map_err(core_error)?,
            structure(&target).map_err(core_error)?,
        );
        let results = py
            .detach(|| {
                self.method
                    .find_all_with(&motif, &target, max_rmsd, top_k, max_overlap)
            })
            .map_err(core_error)?;
        results.into_iter().map(|r| sub_arrays(py, r)).collect()
    }

    fn align_many<'py>(
        &self,
        py: Python<'py>,
        motif: In<'py>,
        targets: Many<'py>,
        threads: Option<usize>,
    ) -> PyResult<Vec<SubArrays<'py>>> {
        let motif = structure(&motif).map_err(core_error)?;
        let targets = structures(&targets, in_structure).map_err(core_error)?;
        let opts = BatchOptions {
            threads,
            ..BatchOptions::default()
        };
        let results = py
            .detach(|| self.method.align_many(&motif, &targets, &opts))
            .map_err(core_error)?;
        results.into_iter().map(|r| sub_arrays(py, r)).collect()
    }
}

type CommonMotion<'py> = (
    (f64, f64, f64, bool, f64),
    (
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ),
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
    a: Option<CommonMatch>,
) -> PyResult<Option<CommonArrays<'py>>> {
    let Some(a) = a else {
        return Ok(None);
    };
    let rotation: Vec<Vec<f64>> = a.rotation().iter().map(|row| row.to_vec()).collect();
    Ok(Some((
        (
            (
                a.distance(),
                a.rmsd(),
                a.max_deviation(),
                a.inverted(),
                a.tolerance(),
            ),
            (
                PyArray2::from_vec2(py, &rotation).map_err(value_error)?,
                PyArray1::from_slice(py, &a.translation()),
                PyArray1::from_slice(py, &a.matched_centroid()),
            ),
        ),
        (
            PyArray1::from_slice(py, a.pairs_a()),
            PyArray1::from_slice(py, a.pairs_b()),
            PyArray1::from_slice(py, a.unmatched_a()),
            PyArray1::from_slice(py, a.unmatched_b()),
            images_array(py, a.images())?,
            a.periodic().map(side_name),
        ),
        (
            a.source().code(),
            a.source().rank().map_or(-1, i64::from),
            a.upper_bound(),
            a.exact_completed(),
            a.search_complete(),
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

    fn align<'py>(
        &self,
        py: Python<'py>,
        a: In<'py>,
        b: In<'py>,
    ) -> PyResult<Option<CommonArrays<'py>>> {
        let (a, b) = (
            structure(&a).map_err(core_error)?,
            structure(&b).map_err(core_error)?,
        );
        let result = py
            .detach(|| self.method.align(&a, &b))
            .map_err(core_error)?;
        common_arrays(py, result)
    }

    fn align_many<'py>(
        &self,
        py: Python<'py>,
        a: In<'py>,
        targets: Many<'py>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Option<CommonArrays<'py>>>> {
        let a = structure(&a).map_err(core_error)?;
        let targets = structures(&targets, in_structure).map_err(core_error)?;
        let opts = BatchOptions {
            threads,
            ..BatchOptions::default()
        };
        let results = py
            .detach(|| self.method.align_many(&a, &targets, &opts))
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
    m.add_function(wrap_pyfunction!(kabsch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(assign, m)?)?;
    m.add_function(wrap_pyfunction!(inverse, m)?)?;
    m.add_function(wrap_pyfunction!(real_wigner_d, m)?)?;
    m.add_function(wrap_pyfunction!(complex_wigner_d, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_l, m)?)?;
    m.add_function(wrap_pyfunction!(euler_to_rotations, m)?)?;
    m.add_function(wrap_pyfunction!(rotations_to_euler, m)?)?;
    m.add_class::<Iterative>()?;
    m.add_class::<Spherical>()?;
    m.add_class::<Frame>()?;
    m.add_class::<BranchBound>()?;
    m.add_class::<Periodic>()?;
    m.add_class::<Best>()?;
    m.add_class::<Motif>()?;
    m.add_class::<Common>()?;
    Ok(())
}
