mod align;
mod common;
mod convert;
mod errors;
mod motif;
mod rotation;

use align::{Best, BranchBound, Frame, Iterative, Periodic, Spherical};
use common::Common;
use motif::Motif;
use rotation::{complex_wigner_d, euler_to_rotations, real_wigner_d, rotate_l, rotations_to_euler};

use crate::convert::*;
use crate::errors::*;
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

#[pyfunction]
fn kabsch_fit<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    target: PyReadonlyArray2<'py, f64>,
    inverted: bool,
) -> PyResult<Arrays<'py>> {
    let (reference, target) = (points(&reference)?, points(&target)?);
    let result = py
        .detach(|| congrust::kabsch(reference, target, inverted))
        .map_err(core_error)?;
    alignment_arrays(py, &result)
}

#[pyfunction]
fn assign<'py>(
    py: Python<'py>,
    cost: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let shape = cost.shape();
    let (n_rows, n_cols) = (shape[0], shape[1]);
    require_c_order(&cost).map_err(|_| value_error("cost must be C-contiguous"))?;
    let flat = cost.as_slice().map_err(value_error)?;
    let (cols, _) = py
        .detach(|| congrust::linear_assignment(flat, n_rows, n_cols))
        .map_err(core_error)?;
    Ok(PyArray1::from_iter(py, cols.iter().map(|&c| i64::from(c))))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(kabsch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(assign, m)?)?;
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
