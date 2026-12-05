use congrust::Error;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

static ERROR_CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();

pub(crate) fn value_error(e: impl ToString) -> PyErr {
    let message = e.to_string();
    Python::attach(|py| {
        let class = ERROR_CLASS.get_or_try_init(py, || -> PyResult<Py<PyType>> {
            let class = py.import("congrust._errors")?.getattr("Error")?;
            Ok(class.cast_into::<PyType>().map_err(PyErr::from)?.unbind())
        });
        match class {
            Ok(class) => PyErr::from_type(class.bind(py).clone(), message),
            Err(_) => PyValueError::new_err(message),
        }
    })
}

pub(crate) fn core_error(e: Error) -> PyErr {
    let inner = match &e {
        Error::Structure { error, .. } | Error::Other { error, .. } => error.as_ref(),
        other => other,
    };
    match inner {
        Error::OutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        _ => value_error(e),
    }
}

pub(crate) fn in_structure(index: usize, error: Error) -> Error {
    Error::Structure {
        index,
        error: Box::new(error),
    }
}

pub(crate) fn in_others(index: usize, error: Error) -> Error {
    Error::Other {
        index,
        error: Box::new(error),
    }
}
