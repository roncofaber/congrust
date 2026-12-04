//! Positional tuples exchanged with the Python layer; each layout has exactly one consumer in `python/congrust/__init__.py`, which unpacks it by position.
//!
//! - `In` (Python to Rust): `(positions (n, 3), Option<(label codes, distinct labels)>, Option<weights>, Option<lattice rows>)`; `Many` is a list of these or one stacked (m, n, 3) array.
//! - `Arrays` (one alignment, unpacked by `_alignment`): `((distance, rmsd, max_deviation, inverted, source, rank, lower_bound, certified), (rotation, translation, permutation), method, lattice)`.
//! - `BatchArrays` (many alignments, unpacked by `_alignments`): `((distance, rmsd, max_deviation, source, lower_bound, certified, method codes), Option<(rotation, translation, inverted, permutation, rank)>, method table, lattice)`; the second element is `None` when only distances were requested.
//! - `SubArrays` (motif match, in `motif.rs`, unpacked by `_motif_match`): `((distance, rmsd, max_deviation, inverted, swapped, source, rank), (rotation, translation, centroid), (permutation, unmatched, images), periodic side)`.
//! - `CommonArrays` (common match, in `common.rs`, unpacked by `_common_match`): `(((distance, rmsd, max_deviation, inverted, tolerance), (rotation, translation, centroid)), (pairs_a, pairs_b, unmatched_a, unmatched_b, images, periodic side), (source, rank, upper_bound, completed, search_complete))`.
//!
//! Changing a layout means changing the matching Python helper in the same commit.

use crate::errors::*;
use congrust::{Alignment, Alignments, Cell, Error, Label, Point, Structure};
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};

pub(crate) type Lattice = [[f64; 3]; 3];

pub(crate) type Scalars = (f64, f64, f64, bool, u8, i64, Option<f64>, bool);

pub(crate) type Arrays<'py> = (
    Scalars,
    (
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u32>>,
    ),
    &'static str,
    Option<Lattice>,
);

pub(crate) type BatchMain<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u8>>,
);

pub(crate) type BatchFull<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i32>>,
);

pub(crate) type BatchArrays<'py> = (
    BatchMain<'py>,
    Option<BatchFull<'py>>,
    Vec<&'static str>,
    Option<Lattice>,
);

/// The labels of a structure as the Python layer sends them: per-atom label codes in order of first appearance and the distinct labels.
pub(crate) type LabelCodes<'py> = (PyReadonlyArray1<'py, u32>, Bound<'py, PyList>);

/// A structure as the Python layer sends it: positions, labels, weights and the cell rows.
pub(crate) type In<'py> = (
    PyReadonlyArray2<'py, f64>,
    Option<LabelCodes<'py>>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<Lattice>,
);

/// Structures as the Python layer sends them: a list of inputs, or one stacked (m, n, 3) array that is borrowed once.
#[derive(FromPyObject)]
pub(crate) enum Many<'py> {
    Stack(PyReadonlyArray3<'py, f64>),
    List(Vec<In<'py>>),
}

pub(crate) fn require_c_order<D: numpy::ndarray::Dimension>(
    array: &numpy::PyReadonlyArray<'_, f64, D>,
) -> Result<(), String> {
    if array.is_c_contiguous() {
        Ok(())
    } else {
        Err("array must be C-contiguous".into())
    }
}

pub(crate) fn points<'a>(array: &'a PyReadonlyArray2<'_, f64>) -> PyResult<&'a [Point]> {
    require_c_order(array).map_err(value_error)?;
    let flat = array.as_slice().map_err(value_error)?;
    let (chunks, rest) = flat.as_chunks::<3>();
    if !rest.is_empty() || array.shape()[1] != 3 {
        return Err(value_error("expected an array of shape (n, 3)"));
    }
    Ok(chunks)
}

pub(crate) fn structure<'a>(input: &'a In<'_>) -> Result<Structure<'a>, Error> {
    let (positions, labels, weights, lattice) = input;
    require_c_order(positions).map_err(Error::InvalidParameter)?;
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

pub(crate) fn structures<'a>(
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
            require_c_order(array).map_err(Error::InvalidParameter)?;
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

pub(crate) fn lattice_of(cell: Option<&Cell>) -> Option<Lattice> {
    cell.map(|c| *c.lattice())
}

pub(crate) fn alignment_arrays<'py>(py: Python<'py>, a: &Alignment) -> PyResult<Arrays<'py>> {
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

pub(crate) fn batch_arrays<'py>(py: Python<'py>, r: Alignments) -> BatchArrays<'py> {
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
