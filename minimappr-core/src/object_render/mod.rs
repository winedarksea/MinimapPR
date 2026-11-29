//! Offline multi-source LCMV object extractor: Rust port of the Python
//! reference in `minimappr/object_render/` (recording-objects plan, R16).
//!
//! Selected with `object_render_backend = rust_sidecar`; the sidecar serves
//! it at `/api/v1/capture/render/object-extraction`. Parity with the Python
//! reference is pinned by goldens in `tests/fixtures/object_render_parity/`
//! (generated from Python, checked by `parity_tests` here and by
//! `tests/test_object_render_rust_parity.py`).

pub mod activity_frames;
pub mod complex_linear_algebra;
pub mod extraction_types;
pub mod lcmv_weights;
pub mod mic_domain_residual;
pub mod multi_source_extractor;
pub mod noise_covariance;
pub mod postfilter;
pub mod steering_vectors;
pub mod stft_wola;

#[cfg(test)]
mod parity_fixture_loading;
#[cfg(test)]
mod parity_tests;

pub use extraction_types::{
    ExtractionSource, ObjectExtractionOutput, ObjectExtractionParameters, ObjectExtractionReport,
    ObjectExtractionRequest, StemExtractionReport,
};
pub use multi_source_extractor::extract_objects;

/// Every failure is explicit: the caller (sidecar endpoint) reports it and
/// the Python backend never falls back to its own extractor silently.
#[derive(Debug, Clone, PartialEq)]
pub enum ObjectRenderError {
    InvalidInput(String),
    Numerical(String),
}

impl std::fmt::Display for ObjectRenderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid object extraction input: {message}"),
            Self::Numerical(message) => write!(formatter, "object extraction numerical failure: {message}"),
        }
    }
}

impl std::error::Error for ObjectRenderError {}
