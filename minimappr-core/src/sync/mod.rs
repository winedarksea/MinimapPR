//! Acoustic self-survey and clock sync for a group of phones: each phone plays
//! a short chirp, every phone records all of them, and the arrival times give
//! both the pairwise distances and the clock offsets. Part of Field Mode,
//! MinimapPR's ad-hoc phone microphone network.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Pipeline per round: play [`chirp_waveform`] / [`chirp_codes`] buffers in
//! round-robin slots → [`first_arrival`] picks each arrival on every phone's
//! own sample clock → [`chirp_round`] turns the arrival matrix into two-way
//! (BeepBeep-style) pairs ([`two_way_ranging`]) → distances feed
//! [`crate::layout`], offsets feed [`clock_graph`] and then each phone's
//! [`clock_filter`]. [`acoustic_islands`] decides which phones can hear each
//! other well enough to share a clock domain at all.
//!
//! Ranging, clock and island code consume arrival *times* (sample indices),
//! never waveforms, so they work unchanged with claps or other audible
//! arrivals.

pub mod acoustic_islands;
pub mod chirp_codes;
pub mod chirp_round;
pub mod chirp_waveform;
pub mod clock_filter;
pub mod clock_graph;
pub mod first_arrival;
pub mod matched_filter;
pub mod split_part_detector;
pub mod two_way_ranging;
