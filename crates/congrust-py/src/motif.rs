use crate::convert::*;
use crate::errors::*;
use congrust::{BatchOptions, MotifMatch, MotifSearch, Side};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

pub(crate) type MatchScalars = (f64, f64, f64, bool, bool, u8, i64);

pub(crate) type SubArrays<'py> = (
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

pub(crate) fn side_name(side: Side) -> &'static str {
    match side {
        Side::A => "a",
        Side::B => "b",
    }
}

pub(crate) fn images_array<'py>(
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

pub(crate) fn sub_arrays<'py>(py: Python<'py>, a: MotifMatch) -> PyResult<SubArrays<'py>> {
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
pub(crate) struct Motif {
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
    #[pyo3(get)]
    centres: Option<Vec<usize>>,
    method: MotifSearch,
}

#[pymethods]
impl Motif {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (invert, k_ref, cutoff_factor, n_frames, n_per_centre, max_iter, strict, centres))]
    fn new(
        invert: bool,
        k_ref: usize,
        cutoff_factor: f64,
        n_frames: usize,
        n_per_centre: usize,
        max_iter: usize,
        strict: bool,
        centres: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let mut method = MotifSearch::new()
            .with_invert(invert)
            .with_k_ref(k_ref)
            .and_then(|m| m.with_cutoff_factor(cutoff_factor))
            .and_then(|m| m.with_n_frames(n_frames))
            .and_then(|m| m.with_n_per_centre(n_per_centre))
            .and_then(|m| m.with_max_iter(max_iter))
            .map_err(core_error)?
            .with_strict(strict);
        if let Some(centres) = &centres {
            method = method.with_centres(centres.clone()).map_err(core_error)?;
        }
        Ok(Motif {
            invert,
            k_ref,
            cutoff_factor,
            n_frames,
            n_per_centre,
            max_iter,
            strict,
            centres,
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
