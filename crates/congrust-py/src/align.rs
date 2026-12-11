use crate::convert::*;
use crate::errors::*;
use congrust::{
    Aligner, AnyAligner, BatchOptions, BestOf, BranchBoundAlign, FrameAlign, IterativeAlign,
    PeriodicAlign, PeriodicMethod, Seed, SphericalAlign,
};
use pyo3::prelude::*;

pub(crate) fn run_align<'py, A: Aligner>(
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

pub(crate) fn run_align_many<'py, A: Aligner>(
    py: Python<'py>,
    method: &A,
    reference: &In<'py>,
    targets: &Many<'py>,
    threads: Option<usize>,
    distances_only: bool,
) -> PyResult<BatchArrays<'py>> {
    let reference = structure(reference).map_err(core_error)?;
    let targets = structures(targets, in_structure).map_err(core_error)?;
    let opts = BatchOptions::default()
        .with_threads(threads)
        .with_distances_only(distances_only);
    let result = py
        .detach(|| method.align_many(&reference, &targets, &opts))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result))
}

pub(crate) fn run_pairwise<'py, A: Aligner>(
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
    let opts = BatchOptions::default()
        .with_threads(threads)
        .with_distances_only(distances_only);
    let result = py
        .detach(|| method.pairwise(&rows, columns.as_deref(), &opts))
        .map_err(core_error)?;
    Ok(batch_arrays(py, result))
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
pub(crate) struct Iterative {
    #[pyo3(get)]
    invert: bool,
    #[pyo3(get)]
    max_iter: usize,
    aligner: IterativeAlign,
}

aligner_api!(Iterative, {
    #[new]
    #[pyo3(signature = (invert, max_iter))]
    fn new(invert: bool, max_iter: usize) -> PyResult<Self> {
        let aligner = IterativeAlign::new()
            .with_invert(invert)
            .with_max_iter(max_iter)
            .map_err(core_error)?;
        Ok(Iterative {
            invert,
            max_iter,
            aligner,
        })
    }
});

#[pyclass(frozen, module = "congrust._core")]
pub(crate) struct Spherical {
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
pub(crate) struct Frame {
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

pub(crate) fn parse_seed(seed: &str) -> PyResult<Seed> {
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
pub(crate) struct BranchBound {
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

pub(crate) fn parse_periodic_method(method: &str) -> PyResult<PeriodicMethod> {
    match method {
        "fourier" => Ok(PeriodicMethod::Fourier),
        "branch_bound" => Ok(PeriodicMethod::BranchBound),
        other => Err(value_error(format!(
            "method must be 'fourier' or 'branch_bound', got {other:?}"
        ))),
    }
}

#[pyclass(frozen, module = "congrust._core")]
pub(crate) struct Periodic {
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
                PeriodicAlign::new()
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

pub(crate) fn member(obj: &Bound<'_, PyAny>) -> PyResult<AnyAligner> {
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
pub(crate) struct Best {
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
