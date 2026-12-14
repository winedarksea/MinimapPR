//! Tracking of mostly stationary wildlife (perched, calling birds) and of
//! moving sources from a stream of position fixes.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Pieces: a perched random-walk filter, a relocation gate (a fix far from the
//! track moves it only once confirmed, and reverts if the move was a ghost)
//! with a guard against two concurrent calls being read as a jump, capped
//! per-species log-odds, and a species association gate. [`perched_tracker`]
//! composes them into the `stationary_hold` dynamics of the per-category
//! [`tracking_mode`] setting (the default for wildlife); a constant-velocity
//! filter covers moving sources.
//!
//! Sans-IO and allocation-light: time is the caller's nanoseconds, positions
//! are metres in a local east/north/up frame, and there are no clocks, threads
//! or randomness. Mirrors the reference Python implementation in the MinimapPR
//! repository; a cross-language parity test pins the two.

pub mod constant_velocity_filter;
pub mod covariance_math;
pub mod fix_pair_gate;
pub mod nearest_neighbor_association;
pub mod perched_concurrency;
pub mod perched_filter;
pub mod perched_relocation;
pub mod perched_tracker;
pub mod species_association_gate;
pub mod species_log_odds;
pub mod tracker_config;
pub mod tracking_mode;
pub mod wildlife_track;

pub type TrackId = u64;
pub type Position3 = [f64; 3];
pub type Covariance3 = [[f64; 3]; 3];

pub const NANOSECONDS_PER_SECOND: i64 = 1_000_000_000;

/// `int(seconds * 1e9)` as the reference computes window lengths (truncation).
pub fn seconds_to_nanoseconds(seconds: f64) -> i64 {
    (seconds * NANOSECONDS_PER_SECOND as f64) as i64
}
