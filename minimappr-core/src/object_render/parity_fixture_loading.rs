//! Loading and comparison helpers for the Python-generated parity goldens in
//! `tests/fixtures/object_render_parity/` (written by
//! `tests/object_render_rust_parity_fixtures.py`).

use std::path::PathBuf;

use num_complex::Complex64;
use serde_json::Value;

pub fn fixture_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/object_render_parity")
}

pub fn load_json(file_name: &str) -> Value {
    let path = fixture_directory().join(file_name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("valid fixture JSON")
}

pub fn load_float32_rows(file_name: &str, rows: usize) -> Vec<Vec<f32>> {
    let path = fixture_directory().join(file_name);
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let values: Vec<f32> = bytes.chunks_exact(4).map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap())).collect();
    assert_eq!(values.len() % rows, 0, "{file_name} does not split into {rows} rows");
    values.chunks_exact(values.len() / rows).map(<[f32]>::to_vec).collect()
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(|number| number.as_f64().expect("number")).collect()
}

pub fn shape(value: &Value) -> Vec<usize> {
    value["shape"].as_array().expect("shape").iter().map(|dimension| dimension.as_u64().unwrap() as usize).collect()
}

pub fn real_array(value: &Value) -> Vec<f64> {
    numbers(&value["values"])
}

pub fn complex_array(value: &Value) -> Vec<Complex64> {
    numbers(&value["re"]).into_iter().zip(numbers(&value["im"])).map(|(re, im)| Complex64::new(re, im)).collect()
}

pub fn bools(value: &Value) -> Vec<bool> {
    value.as_array().expect("array").iter().map(|flag| flag.as_bool().expect("bool")).collect()
}

pub fn points3(values: &[f64]) -> Vec<[f64; 3]> {
    values.chunks_exact(3).map(|xyz| [xyz[0], xyz[1], xyz[2]]).collect()
}

/// Largest `|actual - expected|` relative to the largest `|expected|` (so a
/// near-zero element is judged against the array's scale, not its own).
pub fn max_relative_error_complex(actual: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    let scale = expected.iter().map(|value| value.norm()).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    actual.iter().zip(expected).map(|(first, second)| (first - second).norm()).fold(0.0, f64::max) / scale
}

pub fn max_relative_error_real(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    let scale = expected.iter().map(|value| value.abs()).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    actual.iter().zip(expected).map(|(first, second)| (first - second).abs()).fold(0.0, f64::max) / scale
}

/// Error energy relative to reference energy, in dB (-inf when identical).
pub fn error_to_signal_db(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    let error: f64 = actual.iter().zip(expected).map(|(first, second)| (*first as f64 - *second as f64).powi(2)).sum();
    let signal: f64 = expected.iter().map(|value| (*value as f64).powi(2)).sum();
    10.0 * (error / signal.max(f64::MIN_POSITIVE)).log10()
}
