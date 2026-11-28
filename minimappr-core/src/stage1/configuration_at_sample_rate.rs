//! Stage 1 configuration at an arbitrary sample rate (plan package 2B): the
//! band analyzer and gated floor are tuned for one rate today; the sustained
//! narrowband detector runs on whatever rate a node streams.
//!
//! Intended contract (pre-declared by 0A; 2B implements): derive a
//! `Stage1Configuration` (FFT size, hop, band edges) for `sample_rate_hz`
//! that keeps the same band edges in Hz and the same frame duration.

#[cfg(test)]
#[path = "configuration_at_sample_rate_tests.rs"]
mod configuration_at_sample_rate_tests;
