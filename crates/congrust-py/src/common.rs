use crate::convert::*;
use crate::errors::*;
use crate::motif::{images_array, side_name};
use congrust::{BatchOptions, CommonMatch, CommonMethod, CommonSearch};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

pub(crate) type CommonMotion<'py> = (
    (f64, f64, f64, bool, f64),
    (
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ),
);

pub(crate) type CommonPairs<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Option<Bound<'py, PyArray2<i32>>>,
    Option<&'static str>,
);

pub(crate) type CommonArrays<'py> = (
    CommonMotion<'py>,
    CommonPairs<'py>,
    (u8, i64, Option<usize>, bool, bool),
);

pub(crate) fn common_arrays<'py>(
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
pub(crate) struct Common {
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
