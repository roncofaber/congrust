use crate::convert::require_c_order;
use crate::errors::*;
use congrust::rotation::{
    check_degrees, from_euler_zyz as euler_to_matrix, rotate_l_resolved as rotate_l_rows,
    to_euler_zyz as matrix_to_euler, wigner_d_complex_block, wigner_d_real_block, RealOrder,
};
use congrust::Error;
use numpy::{PyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;

fn c_order<D: numpy::ndarray::Dimension>(
    array: &numpy::PyReadonlyArray<'_, f64, D>,
    name: &str,
) -> PyResult<()> {
    require_c_order(array).map_err(|_| value_error(format!("{name} must be C-contiguous")))
}

pub(crate) fn rotation_matrix(array: &PyReadonlyArray2<'_, f64>) -> PyResult<[[f64; 3]; 3]> {
    c_order(array, "rotation")?;
    let flat = array.as_slice().map_err(value_error)?;
    if array.shape() != [3, 3] {
        return Err(value_error("rotation must have shape (3, 3)"));
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| flat[3 * i + j])
    }))
}

pub(crate) type ComplexParts<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

pub(crate) fn parse_order(order: &str) -> PyResult<RealOrder> {
    match order {
        "standard" => Ok(RealOrder::Standard),
        "pyscf" => Ok(RealOrder::Pyscf),
        "qe" => Ok(RealOrder::Qe),
        other => Err(value_error(format!(
            "order must be one of 'standard', 'pyscf' or 'qe', got {other:?}"
        ))),
    }
}

pub(crate) fn rotation_stack(array: &PyReadonlyArray3<'_, f64>) -> PyResult<Vec<[[f64; 3]; 3]>> {
    c_order(array, "rotations")?;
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
pub(crate) fn real_wigner_d<'py>(
    py: Python<'py>,
    l: usize,
    rotations: PyReadonlyArray3<'py, f64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    check_degrees(&[l]).map_err(core_error)?;
    let order = parse_order(order)?;
    let rotations = rotation_stack(&rotations)?;
    if rotations.is_empty() {
        wigner_d_real_block(
            l,
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            order,
        )
        .map_err(core_error)?;
    }
    let blocks = py
        .detach(|| {
            rotations
                .iter()
                .map(|r| wigner_d_real_block(l, r, order))
                .collect::<Result<Vec<_>, Error>>()
        })
        .map_err(core_error)?;
    Ok(PyArray1::from_vec(py, blocks.concat()))
}

#[pyfunction]
pub(crate) fn complex_wigner_d<'py>(
    py: Python<'py>,
    l: usize,
    rotations: PyReadonlyArray3<'py, f64>,
) -> PyResult<ComplexParts<'py>> {
    check_degrees(&[l]).map_err(core_error)?;
    let rotations = rotation_stack(&rotations)?;
    let blocks = py
        .detach(|| {
            rotations
                .iter()
                .map(|r| wigner_d_complex_block(l, r))
                .collect::<Result<Vec<_>, Error>>()
        })
        .map_err(core_error)?;
    let flat: Vec<_> = blocks.concat();
    Ok((
        PyArray1::from_iter(py, flat.iter().map(|z| z.re)),
        PyArray1::from_iter(py, flat.iter().map(|z| z.im)),
    ))
}

#[pyfunction]
pub(crate) fn rotate_l<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    ls: Vec<usize>,
    rotation: PyReadonlyArray2<'py, f64>,
    inverted: bool,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let order = parse_order(order)?;
    let r = rotation_matrix(&rotation)?;
    c_order(&data, "data")?;
    let mut flat = data.as_slice().map_err(value_error)?.to_vec();
    py.detach(|| rotate_l_rows(&mut flat, &ls, &r, inverted, order))
        .map_err(core_error)?;
    Ok(PyArray1::from_vec(py, flat))
}

#[pyfunction]
pub(crate) fn euler_to_rotations<'py>(
    py: Python<'py>,
    angles: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if angles.shape()[1] != 3 {
        return Err(value_error("angles must have shape (n, 3)"));
    }
    c_order(&angles, "angles")?;
    let flat = angles.as_slice().map_err(value_error)?;
    let out: Vec<f64> = py.detach(|| {
        flat.as_chunks::<3>()
            .0
            .iter()
            .flat_map(|a| euler_to_matrix(a[0], a[1], a[2]).into_iter().flatten())
            .collect()
    });
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
pub(crate) fn rotations_to_euler<'py>(
    py: Python<'py>,
    rotations: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let stack = rotation_stack(&rotations)?;
    let out: Vec<f64> = py.detach(|| {
        stack
            .iter()
            .flat_map(|r| {
                let (a, b, g) = matrix_to_euler(r);
                [a, b, g]
            })
            .collect()
    });
    Ok(PyArray1::from_vec(py, out))
}
