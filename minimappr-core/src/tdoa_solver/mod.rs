//! Cartesian TDOA and joint TDOA+DOA position solvers.
//!
//! - [`cartesian_tdoa_solve`]: multi-start nonlinear least squares over pair
//!   TDOAs, with radial range refinement, SVD-based covariance, a
//!   `range_projection_mode` tag saying how the range axis was resolved
//!   (see [`crate::range_projection`]) and a `[0, 1]` confidence. It mirrors
//!   the MinimapPR server's Python solver and adds an optional canopy-height
//!   prior.
//! - [`joint_objective`]: a mixed-node solver over
//!   [`node_descriptor::NodeDescriptor`]s (microphone arrays, mono and stereo
//!   phones) that fuses whitened TDOA, DOA and stereo-cone residuals, and
//!   refuses to invert an unobservable geometry.
//!
//! Supporting pieces: [`loop_consistency`] (argmax-TDOA reflection filter) and
//! [`bearing_fusion`] (multi-node bearing fusion). Nonlinear refinement runs
//! through the `levenberg-marquardt` crate via [`levenberg_marquardt_driver`].
//!
//! Frame and units: positions are metres in a local right-handed ENU frame
//! (x east, y north, z up). The frame must be ENU with z up: the canopy-height
//! prior and the SRP `HalfSpace` constraint read z as up. Times are seconds; sound speed is m/s.
//!
//! Sign convention: `tdoa_seconds = (|x - a| - |x - b|) / c`, i.e. arrival time
//! at `sensor_a` minus arrival time at `sensor_b`. The request's
//! `reference_tdoa_s[s]` is `arrival(s) - arrival(reference_sensor)`.
//!
//! # Example
//!
//! Four non-coplanar sensors and a source at a known position; exact pair
//! TDOAs recover it.
//!
//! ```
//! use std::collections::BTreeMap;
//! use minimappr_core::sound_speed::speed_of_sound_mps;
//! use minimappr_core::tdoa_solver::cartesian_tdoa_solve::{
//!     solve_cartesian_tdoa, CartesianTdoaSolveRequest,
//! };
//! use minimappr_core::tdoa_solver::measurement_types::{PairTdoaMeasurement, SensorPositions};
//! use minimappr_core::tdoa_solver::nalgebra::Vector3;
//!
//! let sensor_positions: SensorPositions = [
//!     ("A", Vector3::new(0.0, 0.0, 0.0)),
//!     ("B", Vector3::new(200.0, 0.0, 0.0)),
//!     ("C", Vector3::new(0.0, 200.0, 0.0)),
//!     ("D", Vector3::new(0.0, 0.0, 50.0)),
//! ]
//! .into_iter()
//! .map(|(sensor_id, position)| (sensor_id.to_string(), position))
//! .collect();
//! let source_m = Vector3::new(120.0, 90.0, 10.0);
//! let sound_speed_mps = speed_of_sound_mps(20.0, 0.5);
//! let arrival_s = |sensor_id: &str| {
//!     (source_m - sensor_positions[sensor_id]).norm() / sound_speed_mps
//! };
//!
//! // One measurement per pair; tdoa = arrival(sensor_a) - arrival(sensor_b).
//! let sensor_ids: Vec<&String> = sensor_positions.keys().collect();
//! let mut measurements = Vec::new();
//! for (index, sensor_a) in sensor_ids.iter().enumerate() {
//!     for sensor_b in &sensor_ids[index + 1..] {
//!         measurements.push(PairTdoaMeasurement {
//!             sensor_a: sensor_a.to_string(),
//!             sensor_b: sensor_b.to_string(),
//!             tdoa_seconds: arrival_s(sensor_a) - arrival_s(sensor_b),
//!             correlation_peak: 0.9,
//!             weight: 1.0,
//!         });
//!     }
//! }
//!
//! // Arrival of each other sensor relative to the reference sensor "A".
//! let reference_tdoa_s: BTreeMap<String, f64> = ["B", "C", "D"]
//!     .into_iter()
//!     .map(|sensor_id| (sensor_id.to_string(), arrival_s(sensor_id) - arrival_s("A")))
//!     .collect();
//!
//! let request = CartesianTdoaSolveRequest::with_defaults(
//!     sensor_positions,
//!     measurements,
//!     sound_speed_mps,
//!     48_000, // sample_rate_hz
//!     4,      // interpolation_factor
//!     "A".to_string(),
//!     reference_tdoa_s,
//! );
//! let solve = solve_cartesian_tdoa(&request).unwrap();
//! assert!((solve.position_m - source_m).norm() < 0.01);
//! ```

pub mod bearing_fusion;
pub(crate) mod bounded_scalar_minimizer;
pub mod canopy_height_prior;
pub(crate) mod cartesian_initial_positions;
pub mod cartesian_solve_quality;
pub mod cartesian_supplementary_covariance;
pub mod cartesian_tdoa_solve;
pub mod far_field_model_selection;
pub mod joint_objective;
pub mod joint_residual_terms;
pub mod levenberg_marquardt_driver;
pub mod loop_consistency;
pub mod measurement_types;
pub mod network_curvature_guard;
pub mod node_descriptor;
pub mod outlier_pair_refit;
pub(crate) mod radial_range_refinement;
pub mod reference_tdoas;
pub(crate) mod robust_linear_algebra;
pub mod scipy_trf_compatible;
pub(crate) mod spatial_constraint_terms;

#[cfg(test)]
mod cartesian_solver_tests;
#[cfg(test)]
mod degenerate_input_tests;
#[cfg(test)]
mod far_field_model_selection_tests;
#[cfg(test)]
mod radial_range_ceiling_tests;
#[cfg(test)]
mod joint_objective_tests;
#[cfg(test)]
mod loop_consistency_tests;
#[cfg(test)]
mod network_curvature_guard_tests;
#[cfg(test)]
mod test_support;

use std::fmt;

/// Re-exported so callers use the exact nalgebra version in this API.
pub use nalgebra;

/// Every recoverable failure in the solver stack. Solvers return these instead
/// of panicking so a degenerate geometry is a reported outcome.
/// `#[non_exhaustive]`: match it with a wildcard arm outside this crate.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TdoaSolverError {
    /// An input (named) contained NaN or infinity.
    NonFiniteInput(&'static str),
    /// An input collection (named) was empty.
    EmptySystem(&'static str),
    /// A matrix decomposition (named) failed to converge.
    DecompositionDidNotConverge(&'static str),
    /// The information matrix is singular or not positive definite (smallest
    /// eigenvalue <= 0): the geometry does not constrain the position.
    Singular {
        smallest_eigenvalue: f64,
    },
    /// The geometry constrains the position too weakly for a trustworthy solve.
    IllConditioned {
        condition_number: f64,
    },
    /// Fewer measurements than the method needs (e.g. bearing solve < 3 pairs).
    InsufficientMeasurements {
        needed: usize,
        available: usize,
    },
    /// A direction solve collapsed to a zero vector.
    DegenerateDirection,
    /// A measurement refers to a sensor id absent from the sensor positions.
    UnknownSensor(String),
    /// A measurement refers to a node id absent from the node descriptors.
    UnknownNode(String),
    /// A measurement refers to a microphone index the node does not have.
    MicIndexOutOfRange {
        node_id: String,
        mic_index: usize,
    },
    /// Two nodes in one TDOA residual do not share a clock domain.
    ClockDomainMismatch {
        node_a: String,
        node_b: String,
    },
    /// A node descriptor is internally inconsistent (reason attached).
    InvalidNodeDescriptor(String),
    /// No start point converged.
    RefinementDidNotConverge,
    /// Radial range refinement produced no finite candidate.
    RadialRefinementNoFiniteCandidate,
}

impl fmt::Display for TdoaSolverError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput(name) => write!(formatter, "non-finite value in input `{name}`"),
            Self::EmptySystem(name) => write!(formatter, "input `{name}` is empty"),
            Self::DecompositionDidNotConverge(name) => {
                write!(formatter, "{name} decomposition did not converge")
            }
            Self::Singular { smallest_eigenvalue } => write!(
                formatter,
                "information matrix is singular or not positive definite \
                 (smallest eigenvalue {smallest_eigenvalue:e}): the geometry \
                 does not constrain the position"
            ),
            Self::IllConditioned { condition_number } => write!(
                formatter,
                "geometry is ill-conditioned (condition number {condition_number:e})"
            ),
            Self::InsufficientMeasurements { needed, available } => write!(
                formatter,
                "insufficient measurements: need {needed}, have {available}"
            ),
            Self::DegenerateDirection => {
                write!(formatter, "direction solve collapsed to a zero vector")
            }
            Self::UnknownSensor(sensor_id) => write!(formatter, "unknown sensor id `{sensor_id}`"),
            Self::UnknownNode(node_id) => write!(formatter, "unknown node id `{node_id}`"),
            Self::MicIndexOutOfRange { node_id, mic_index } => write!(
                formatter,
                "microphone index {mic_index} is out of range for node `{node_id}`"
            ),
            Self::ClockDomainMismatch { node_a, node_b } => write!(
                formatter,
                "nodes `{node_a}` and `{node_b}` do not share a clock domain"
            ),
            Self::InvalidNodeDescriptor(reason) => {
                write!(formatter, "invalid node descriptor: {reason}")
            }
            Self::RefinementDidNotConverge => {
                write!(formatter, "no refinement start point converged")
            }
            Self::RadialRefinementNoFiniteCandidate => {
                write!(formatter, "radial range refinement found no finite candidate")
            }
        }
    }
}

impl std::error::Error for TdoaSolverError {}
