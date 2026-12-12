//! Three single-microphone ("point") nodes: a horizontal outcome on an
//! explicit, published source height band. Three nodes give two TDOAs, so the
//! height is an operator assumption, never a measurement; the outcome is the
//! strongest claim the data still bounds (horizontal position, bearing, or
//! heard). Port of `minimappr/core/height_constrained_horizontal_*.py`.

pub mod geometry;
pub mod localization;
pub mod solve;

#[cfg(test)]
mod parity_tests;
