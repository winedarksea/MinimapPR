//! Stage-1 activity trigger: a cheap, always-on detector that fires when sound
//! rises above the running noise floor.
//!
//! Feed it mono `f32` blocks at your capture rate. It keeps a 32 to 48 band,
//! 20 ms-hop spectrogram history, decides per block whether there is activity
//! worth a more expensive classifier or localization solve, marks note onsets
//! (positive spectral-flux peaks) that can travel with a clip, and provides
//! noise-fill blanking at the running floor. Thresholds are relative to the
//! noise floor, not absolute levels, so faint long-range sounds are not gated
//! out by a fixed RMS cut. Start from [`detector`] or [`detector_bank`].

pub mod band_analyzer;
pub mod band_history;
pub mod configuration;
// Use-case plan 2B (pre-declared by 0A): Stage 1 configuration at any sample rate.
pub mod configuration_at_sample_rate;
// Whether a node's microphones hear the same sound (trigger noise rejection).
pub mod cross_channel_similarity;
pub mod detector;
// Review round package 12: Birds and low-band detectors side by side.
pub mod detector_bank;
pub mod noise_fill;
pub mod noise_floor;
// W4-port-server-track (S5): per-node noise-floor-relative trigger.
pub mod noise_floor_relative_trigger;
// Use-case plan 2A (pre-declared by 0A): impulse short-block sub-decision.
pub mod short_block_excess_decision;

pub use configuration::{Stage1Configuration, Stage1DetectionMode};
pub use detector::{
    NoteOnset, Stage1Counters, Stage1Detector, Stage1Event, Stage1FrameDiagnostics,
};
pub use detector_bank::{Stage1DetectorBank, Stage1DetectorBankConfiguration};
pub use noise_fill::{
    blank_span_with_noise_fill, DeterministicNoiseSource, NoiseFillConfiguration,
    DEFAULT_NOISE_FILL_CONFIGURATION,
};
