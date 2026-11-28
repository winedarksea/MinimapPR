//! The SRP solver's reference-channel floor for one solve: the absolute
//! dead-channel level, lowered to `localization_solver_floor_relative_db`
//! over the solving nodes' tracked noise floor (see `SolverReferenceChannelFloor`).
//!
//! The floor only answers "is there any energy to localize"; the trigger
//! decides whether there is an event. So it is measured against the quietest
//! active node: if the loudest channel is not even `relative_db` over that
//! floor, no member holds a usable signal. A noisy member cannot raise the
//! bar for a quiet member that heard a faint far call.
//!
//! An impulse solve (plan 2A) judges the reference channel's loudest short
//! block (the trigger's block length), not the whole-window RMS: a 30 ms shot
//! in a seconds-long cross-node span is otherwise diluted below the floor it
//! clears by far (`srp_phat_energy_floor_dilution_tests`). Only impulse solves
//! do: the loudest 5 ms block of a long noise-only window clears a 3 dB bar,
//! so applied to every family it would disable the floor for all of them.
//!
//! A sustained-narrowband solve only has to stand above the quietest node's
//! floor (0 dB, not `relative_db`): its in-band detector already established
//! the call over the gated in-band floor, and a 3 dB in-band howl barely moves
//! the broadband RMS this floor reads (ladder: every 3 dB howl lost as
//! `srp_phat_degraded_low_energy` at -81 dBFS, under both the 3 dB relative bar
//! and the 1e-4 absolute one). Python direct ingest has no solver floor.

use std::collections::BTreeMap;

use super::dsp_localization_trigger::window_rms;
use super::*;
use crate::srp_phat::{NoiseFloorRelativeReference, SolverReferenceChannelFloor};
use minimappr_core::detector_families::DetectorFamily;
use minimappr_core::stage1::noise_floor_relative_trigger::RelativeTriggerConfig;

/// Block length the solver floor judges for a solve of `family` (`Some` for
/// an impulse solve while the impulse family is enabled), else `None`: the
/// whole-window RMS, as before.
pub(crate) fn solver_reference_level_short_block_seconds(
    config: &DspWorkerConfig,
    family: DetectorFamily,
) -> Option<f64> {
    (family == DetectorFamily::Impulse && config.detector_families.policies.is_enabled(DetectorFamily::Impulse))
        .then_some(config.localization_solve.localization_trigger_short_block_seconds)
}

/// A sustained solve's bar over the quietest node floor: above the floor at all.
pub(crate) const SUSTAINED_NARROWBAND_SOLVER_FLOOR_RELATIVE_DB: f32 = 0.0;

/// The noise-floor-relative bar (dB) a solve of `family` is held to: the
/// configured one, or `SUSTAINED_NARROWBAND_SOLVER_FLOOR_RELATIVE_DB` for a
/// sustained call (its detector judged the call in band).
pub(crate) fn solver_floor_relative_db(family: DetectorFamily, configured_relative_db: f32) -> f32 {
    if family == DetectorFamily::SustainedNarrowband {
        SUSTAINED_NARROWBAND_SOLVER_FLOOR_RELATIVE_DB
    } else {
        configured_relative_db
    }
}

/// No floor estimate yet: the node gets the trigger's own bootstrap, which
/// seeds a floor from the first level it hears (clamped at the digital-silence
/// minimum). The reporting node's frame is always observed before its solve
/// is built, so this only covers a member whose frames never reached the
/// trigger (stale-skipped, or LRU-evicted). Seeded from this window, such a
/// node can never lower the bar below its own current level, exactly as the
/// trigger never fires on a node's first frame.
pub(crate) fn solver_reference_channel_floor(
    layout: &SolveSensorLayout,
    active_channels: &[usize],
    channel_states: &[LocalizationChannelState],
    tracked_floor_rms_by_node: &BTreeMap<String, f32>,
    relative_db: f32,
) -> SolverReferenceChannelFloor {
    let silence_clamp_rms = RelativeTriggerConfig::default().minimum_rms as f32;
    let mut bootstrap_level_by_node: BTreeMap<&str, f32> = BTreeMap::new();
    for &channel in active_channels {
        let (Some(sensor), Some(state)) =
            (layout.sensors.get(channel), channel_states.get(channel))
        else {
            continue;
        };
        let level = bootstrap_level_by_node
            .entry(sensor.node_id.as_str())
            .or_insert(silence_clamp_rms);
        *level = level.max(window_rms(&state.window));
    }
    let quietest_node_floor_rms = bootstrap_level_by_node
        .into_iter()
        .map(|(node_id, bootstrap_level)| {
            tracked_floor_rms_by_node
                .get(node_id)
                .copied()
                .unwrap_or(bootstrap_level)
        })
        .reduce(f32::min);
    SolverReferenceChannelFloor {
        // No active channel leaves no floor to be relative to; SRP reports
        // the partial array before it reaches this check anyway.
        noise_floor_relative: quietest_node_floor_rms.map(|noise_floor_rms| {
            NoiseFloorRelativeReference {
                noise_floor_rms,
                relative_db,
            }
        }),
        ..SolverReferenceChannelFloor::default()
    }
}

#[cfg(test)]
#[path = "dsp_solver_reference_floor_tests.rs"]
mod dsp_solver_reference_floor_tests;
