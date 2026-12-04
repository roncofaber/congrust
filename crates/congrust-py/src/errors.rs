use congrust::Error;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyType;

pub(crate) fn value_error(e: impl ToString) -> PyErr {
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
