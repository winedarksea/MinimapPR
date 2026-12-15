//! Phase 4.1 spike: in-process Python access to `minimappr-core`.
//!
//! Two functions only: `speed_of_sound_mps` (packaging proof, same signature
//! as `minimappr/core/sound_speed.py`) and `solve_cartesian_tdoa`, which takes
//! the sidecar oracle's cartesian case dict and returns the oracle's result
//! dict. A solver error returns `{"error": ...}` exactly like the oracle, so
//! callers and the scorecard treat both transports the same way.
//!
//! `solve_cartesian_tdoa_json` takes the case as a JSON string and parses it
//! with serde_json exactly as the oracle does. It exists for the bit-for-bit
//! check: serde_json without `float_roundtrip` rounds ~5 % of shortest-repr
//! floats 1 ULP off, so the oracle never sees quite the dict's numbers, while
//! the dict path (pythonize) receives Python's f64 bits unchanged.

mod cartesian_case;

use cartesian_case::CartesianCaseInput;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::json;

/// Speed of sound (m/s) at `temperature_c` (°C) and `humidity_fraction` (0..1, clamped).
#[pyfunction]
fn speed_of_sound_mps(temperature_c: f64, humidity_fraction: f64) -> f64 {
    minimappr_core::sound_speed::speed_of_sound_mps(temperature_c, humidity_fraction)
}

/// Solve one oracle-shaped cartesian case dict. Malformed input raises
/// `ValueError`; a solver refusal returns `{"error": str}` (oracle contract).
/// The GIL is released for the solve itself.
#[pyfunction]
fn solve_cartesian_tdoa<'py>(
    python: Python<'py>,
    case: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let input: CartesianCaseInput = pythonize::depythonize(case)
        .map_err(|error| PyValueError::new_err(format!("invalid cartesian case: {error}")))?;
    solve_case_to_python(python, input)
}

/// Same as `solve_cartesian_tdoa`, but the case arrives as JSON text parsed by
/// serde_json, reproducing the oracle's input rounding exactly.
#[pyfunction]
fn solve_cartesian_tdoa_json<'py>(
    python: Python<'py>,
    case_json: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let input: CartesianCaseInput = serde_json::from_str(case_json)
        .map_err(|error| PyValueError::new_err(format!("invalid cartesian case: {error}")))?;
    solve_case_to_python(python, input)
}

fn solve_case_to_python(
    python: Python<'_>,
    input: CartesianCaseInput,
) -> PyResult<Bound<'_, PyAny>> {
    let request = input.into_request();
    let result = python.detach(|| {
        match minimappr_core::tdoa_solver::cartesian_tdoa_solve::solve_cartesian_tdoa(&request) {
            Ok(solve) => cartesian_case::solve_to_value(&solve),
            Err(error) => json!({ "error": error.to_string() }),
        }
    });
    pythonize::pythonize(python, &result)
        .map_err(|error| PyValueError::new_err(format!("result conversion failed: {error}")))
}

#[pymodule]
fn minimappr_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(speed_of_sound_mps, module)?)?;
    module.add_function(wrap_pyfunction!(solve_cartesian_tdoa, module)?)?;
    module.add_function(wrap_pyfunction!(solve_cartesian_tdoa_json, module)?)?;
    Ok(())
}
