//! Horizontal localization from three single-microphone ("point") nodes.
//!
//! Three nodes give only two independent TDOAs, which cannot fix a 3D point.
//! This module therefore takes an explicit source height band (metres, an
//! operator assumption such as "songbirds 0 to 15 m") and reports the strongest
//! claim the data still bounds: a horizontal position, a bearing, or merely
//! "heard". The height is always an assumption carried in the result, never a
//! measurement. Use it when a site has exactly three omnidirectional nodes; with
//! four or more, use [`crate::tdoa_solver`]. Mirrors the reference Python
//! implementation in the MinimapPR repository.

pub mod geometry;
pub mod localization;
pub mod solve;

#[cfg(test)]
mod parity_tests;
