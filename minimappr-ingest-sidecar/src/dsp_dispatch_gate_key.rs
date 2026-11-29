//! Which dispatch-gate state (trigger cooldown, localization cadence,
//! heartbeat, classifier-render schedule, the remembered event solve) a frame
//! uses.
//!
//! Why not the buffer key: every node of a cluster shares one buffer. Keyed
//! by it, whichever node posted first in a slot consumed the cluster's slots,
//! and since sensors at another sample rate are excluded from a solve (no
//! resampling), a node at a different rate never got a solve, render or
//! classification of its own. A solve's usable sensors are set by its solve
//! rate (the reporter's), so gates are kept per buffer and solve rate: a
//! same-rate cluster still solves each event once, and each rate group of a
//! mixed-rate cluster gets its own.
//!
//! Detector families (use-case plan 0A) keep their own trigger cooldown and
//! cadence under a family suffix, so an impulse volley or a drone's cadence
//! never consumes (or waits out) the broadband gate. `broadband` adds no
//! suffix: today's keys are unchanged.

use minimappr_core::detector_families::DetectorFamily;

/// Appended to the buffer key; a key without it is a plain buffer key.
const SOLVE_SAMPLE_RATE_SEPARATOR: &str = "@solve_sample_rate_hz=";
/// Appended after the rate for every family but `broadband`.
const DETECTOR_FAMILY_SEPARATOR: &str = "@detector_family=";

pub(crate) fn dispatch_gate_key(buffer_key: &str, solve_sample_rate_hz: u32) -> String {
    format!("{buffer_key}{SOLVE_SAMPLE_RATE_SEPARATOR}{solve_sample_rate_hz}")
}

/// The family's gate key under a rate gate key (`broadband`: unchanged).
pub(crate) fn detector_family_gate_key(gate_key: &str, family: DetectorFamily) -> String {
    match family {
        DetectorFamily::Broadband => gate_key.to_string(),
        other => format!("{gate_key}{DETECTOR_FAMILY_SEPARATOR}{}", other.as_str()),
    }
}

/// The family a gate key belongs to; a key without a family suffix is `broadband`.
#[allow(dead_code)]
pub(crate) fn detector_family_of_gate_key(gate_key: &str) -> DetectorFamily {
    gate_key
        .split_once(DETECTOR_FAMILY_SEPARATOR)
        .and_then(|(_, family)| DetectorFamily::from_wire_name(family))
        .unwrap_or(DetectorFamily::Broadband)
}

pub(crate) fn buffer_key_of_dispatch_gate_key(gate_key: &str) -> &str {
    gate_key
        .split_once(SOLVE_SAMPLE_RATE_SEPARATOR)
        .map_or(gate_key, |(buffer_key, _)| buffer_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_keys_split_by_rate_and_map_back_to_their_buffer() {
        let buffer_key = "cluster::auto-gps::audio_main";
        let at_48k = dispatch_gate_key(buffer_key, 48_000);
        assert_ne!(at_48k, dispatch_gate_key(buffer_key, 44_100));
        assert_eq!(at_48k, dispatch_gate_key(buffer_key, 48_000));
        assert_eq!(buffer_key_of_dispatch_gate_key(&at_48k), buffer_key);
        assert_eq!(buffer_key_of_dispatch_gate_key(buffer_key), buffer_key);
    }

    #[test]
    fn family_gate_keys_leave_broadband_unchanged_and_map_back() {
        let buffer_key = "cluster::auto-gps::audio_main";
        let rate_key = dispatch_gate_key(buffer_key, 48_000);
        assert_eq!(detector_family_gate_key(&rate_key, DetectorFamily::Broadband), rate_key);
        let impulse_key = detector_family_gate_key(&rate_key, DetectorFamily::Impulse);
        assert_ne!(impulse_key, rate_key);
        assert_eq!(buffer_key_of_dispatch_gate_key(&impulse_key), buffer_key);
        assert_eq!(detector_family_of_gate_key(&impulse_key), DetectorFamily::Impulse);
        assert_eq!(detector_family_of_gate_key(&rate_key), DetectorFamily::Broadband);
    }
}
