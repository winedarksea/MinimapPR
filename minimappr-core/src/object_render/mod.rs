//! Offline multi-source object extractor: separates the audio of several
//! localized sources from a multichannel recording with LCMV beamforming, for
//! export as spatial audio objects.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Inputs are one array's microphone signals, the microphone positions
//! (metres, node-local) and, per source, its activity spans and its position
//! at every STFT frame centre. The extractor works in the STFT domain
//! ([`stft_wola`]): it builds steering vectors per source, estimates the
//! noise covariance from source-inactive frames, solves LCMV weights that pass
//! each source and null the others, applies a post-filter, and resynthesises
//! by weighted overlap-add. [`extract_objects`] is the entry point; each stem reports which noise
//! covariance tier it used instead of choosing one silently.
//!
//! Matches the reference Python implementation in the MinimapPR repository
//! within the tolerances of goldens generated from it.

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
