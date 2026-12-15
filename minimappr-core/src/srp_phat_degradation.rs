//! Why an SRP-PHAT solve produced no position.
//!
//! `SrpPhatLocalization::resolved_algorithm` stays a `String` on the wire
//! (JSON, the Python twin and status counters read these exact names); this
//! enum is the typed view of it. Deliberately not `#[non_exhaustive]`: a new
//! reason is a breaking change, so every exhaustive `match` downstream (e.g. a
//! per-reason drop counter) fails to compile until it handles the new case.

use std::fmt;
use std::str::FromStr;

/// `resolved_algorithm` of a successful SRP-PHAT solve (and the
/// `attempted_algorithm` of every SRP-PHAT solve).
pub const SRP_PHAT_ALGORITHM: &str = "srp_phat";

/// A degraded SRP-PHAT outcome; [`as_str`](Self::as_str) is the wire string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SrpPhatDegradation {
    /// An active channel has no window or mic position (caller bug).
    InvalidChannelLayout,
    /// Fewer active channels than [`super::minimum_solving_channels`] (four,
    /// or three for a planar array with a half-space); the admitted pair
    /// TDOAs are still returned.
    PartialArray,
    /// The reference channel sits under the configured level floor.
    LowEnergy,
    /// Fewer reference-channel TDOAs than the minimum solving channels less
    /// one survived pair admission.
    NoReferencePairs,
    /// No candidate grid point (near- or far-field) was produced.
    EmptyGrid,
    /// The grid has no SRP peak or contrast above zero.
    NoSrpPeak,
}

impl SrpPhatDegradation {
    /// Every reason, in declaration order.
    pub const ALL: [Self; 6] = [
        Self::InvalidChannelLayout,
        Self::PartialArray,
        Self::LowEnergy,
        Self::NoReferencePairs,
        Self::EmptyGrid,
        Self::NoSrpPeak,
    ];

    /// The `resolved_algorithm` wire string (`srp_phat_degraded_*`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidChannelLayout => "srp_phat_degraded_invalid_channel_layout",
            Self::PartialArray => "srp_phat_degraded_partial_array",
            Self::LowEnergy => "srp_phat_degraded_low_energy",
            Self::NoReferencePairs => "srp_phat_degraded_no_reference_pairs",
            Self::EmptyGrid => "srp_phat_degraded_empty_grid",
            Self::NoSrpPeak => "srp_phat_degraded_no_srp_peak",
        }
    }
}

impl fmt::Display for SrpPhatDegradation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The string is not one of the [`SrpPhatDegradation`] wire names (a
/// success, another solver's outcome or an unknown reason).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownSrpPhatDegradation(pub String);

impl fmt::Display for UnknownSrpPhatDegradation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "not an SRP-PHAT degradation reason: {:?}", self.0)
    }
}

impl std::error::Error for UnknownSrpPhatDegradation {}

impl FromStr for SrpPhatDegradation {
    type Err = UnknownSrpPhatDegradation;

    fn from_str(wire: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|reason| reason.as_str() == wire)
            .ok_or_else(|| UnknownSrpPhatDegradation(wire.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The literals the solver emitted before the enum existed; the wire,
    /// Python and the funnel counters depend on them byte for byte.
    const PREVIOUS_WIRE_STRINGS: [&str; 6] = [
        "srp_phat_degraded_invalid_channel_layout",
        "srp_phat_degraded_partial_array",
        "srp_phat_degraded_low_energy",
        "srp_phat_degraded_no_reference_pairs",
        "srp_phat_degraded_empty_grid",
        "srp_phat_degraded_no_srp_peak",
    ];

    #[test]
    fn every_reason_round_trips_through_from_str() {
        for reason in SrpPhatDegradation::ALL {
            assert_eq!(reason.as_str().parse::<SrpPhatDegradation>(), Ok(reason));
            assert_eq!(reason.to_string(), reason.as_str());
        }
    }

    #[test]
    fn wire_strings_equal_the_previous_literal_set() {
        let mut current: Vec<&str> = SrpPhatDegradation::ALL.map(SrpPhatDegradation::as_str).to_vec();
        let mut previous = PREVIOUS_WIRE_STRINGS.to_vec();
        current.sort_unstable();
        previous.sort_unstable();
        assert_eq!(current, previous);
    }

    #[test]
    fn success_and_foreign_outcomes_do_not_parse() {
        for wire in [SRP_PHAT_ALGORITHM, "height_constrained_tdoa_heard", "srp_phat_degraded_new_reason", ""] {
            assert!(wire.parse::<SrpPhatDegradation>().is_err(), "{wire}");
        }
    }
}
