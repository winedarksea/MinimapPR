//! Sustained narrowband detector (plan package 2B): long-integration
//! detection of a faint narrowband call (coyote howl, 3-6 dB over the floor)
//! that no frame-level RMS gate opens on.
//!
//! Intended contract (pre-declared by 0A; 2B implements):
//! - Reuses the Stage 1 band analyzer and gated noise floor
//!   (`crate::stage1`), configured at any sample rate through
//!   `crate::stage1::configuration_at_sample_rate`.
//! - Per node, sans-IO: feed frames, get `open` / `close` decisions with the
//!   band and the open-to-close span so the sidecar
//!   (`dsp_sustained_narrowband_family.rs`) can solve across the whole call.
//! - Mirrored by `minimappr/core/sustained_narrowband_detector.py`, parity via
//!   the sidecar `detector-family-oracle` subcommand.

#[cfg(test)]
#[path = "sustained_narrowband_detector_tests.rs"]
mod sustained_narrowband_detector_tests;
