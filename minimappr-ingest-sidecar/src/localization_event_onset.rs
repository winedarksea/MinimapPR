//! Where an event-triggered solve (either gate) reads its window.
//!
//! The relative trigger judges the reporter's newest frame, so it fires on the
//! frame in which an event begins. The node-local window ends at that frame,
//! so an event beginning late in it left the window mostly pre-onset noise:
//! a 100 m burst put 8 ms of signal in the 80 ms window, and the noise lags
//! became the event's TDOAs (E5 range matrix, `100m-single_tetra-*`). The 5 s
//! cooldown then blocked the frame that held the event. The absolute gate
//! fails the same way on a cross-node cluster: it judges only the reporter's
//! window, which can hold the nearest node's onset in its last few
//! milliseconds while the farther nodes' arrivals fall after it (E5
//! `100m-four_node_spread-gps_locked-hand_measured` with tetra-d reporting:
//! tetra-d's onset 56 ms into the 80 ms window, tetra-a's 86 ms, so the solve
//! returned a 9.8 ms residual and an upward bearing while tetra-b's
//! onset-centred solve was right).
//!
//! A triggered window (either gate) therefore starts at the onset whenever the
//! frame located one: the first short block of the frame that reaches the
//! level the frame had to clear over its noise floor.
//! The coverage wait holds the solve until the audio after the onset has
//! arrived (the event span grows around this centre for cross-node layouts).
//! With the wait off nothing later can be read, so the window stays on the
//! newest audio.
//!
//! On a wide array the onset is the earliest moment the first microphone can
//! have heard the event: the arrival at the microphone that makes the median
//! loud, less the crossing time. The window then grows by the crossing time,
//! so it holds the event on every microphone. Taking the first loud channel
//! instead would follow a raindrop on one microphone, and would miss a first
//! arrival that fell in the previous frame.

use super::*;
use minimappr_core::stage1::cross_channel_similarity::channel_is_live;
use minimappr_core::stage1::noise_floor_relative_trigger::median_channel_level;

/// Onset resolution: short enough to place a call's attack within a few
/// milliseconds of an 80 ms window, long enough (80 samples at 16 kHz) for a
/// block RMS that noise alone rarely lifts to the trigger level.
pub(super) const ONSET_SCAN_BLOCK_SECONDS: f64 = 0.005;
const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

/// How a node's channels combine into the one level its trigger follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeLevelChannel {
    Strongest,
    /// Lower middle channel: a raindrop on one microphone cannot lift it.
    Median,
}

impl NodeLevelChannel {
    /// The channels of a frame the level is taken over: all, or the live ones
    /// if the median channel itself is dead (one of two, two of four), where
    /// the level would stay at 0 and no call could rise above it. A dead
    /// channel that is not the median stays in, as the weakest: leaving it out
    /// moves the median up one microphone and loses faint calls in rain.
    pub(crate) fn followed_channels(self, channels: &[Vec<f32>]) -> Vec<&[f32]> {
        let mut by_level: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        if self == Self::Strongest || by_level.is_empty() {
            return by_level;
        }
        by_level.sort_by(|first, second| window_rms(first).total_cmp(&window_rms(second)));
        let median_is_live = channel_is_live(by_level[(by_level.len() - 1) / 2]);
        if !median_is_live && by_level.iter().any(|channel| channel_is_live(channel)) {
            by_level.retain(|channel| channel_is_live(channel));
        }
        by_level
    }

    pub(crate) fn level(self, channel_levels: impl Iterator<Item = f64>) -> f64 {
        match self {
            Self::Strongest => channel_levels.fold(0.0, f64::max),
            Self::Median => median_channel_level(channel_levels.collect()),
        }
    }
}

/// Seconds from the frame's first sample to the first block whose
/// `level_channel` level reaches `level_rms`; `None` for an empty frame.
///
/// `array_crossing_seconds` (0 for a small array): the median microphone is
/// loud only once the sound has reached most of the others, so each channel
/// counts at its loudest within the crossing time ahead (one block more, as an
/// arrival inside a block may first show in the next). That is no later than
/// the first arrival and may lie before the frame (negative).
///
/// A frame that cleared `level_rms` as a whole has at least one block at or
/// above it (its mean square is the blocks' length-weighted mean), so the
/// loudest block answers only when float rounding (or, for the median, a
/// different middle channel per block) hides that block.
pub(crate) fn event_onset_offset_seconds(
    channels: &[Vec<f32>],
    sample_rate_hz: u32,
    level_rms: f64,
    level_channel: NodeLevelChannel,
    array_crossing_seconds: f64,
) -> Option<f64> {
    let frame_samples = channels.iter().map(Vec::len).max().unwrap_or(0);
    if frame_samples == 0 || sample_rate_hz == 0 {
        return None;
    }
    let block_samples =
        ((ONSET_SCAN_BLOCK_SECONDS * f64::from(sample_rate_hz)).round() as usize).max(1);
    let block_rms_by_channel: Vec<Vec<f64>> = level_channel
        .followed_channels(channels)
        .into_iter()
        .map(|channel| channel.chunks(block_samples).map(|block| f64::from(window_rms(block))).collect())
        .collect();
    let blocks_ahead = if level_channel == NodeLevelChannel::Median && array_crossing_seconds > 0.0 {
        (array_crossing_seconds * f64::from(sample_rate_hz) / block_samples as f64).ceil() as usize + 1
    } else {
        0
    };
    let mut loudest_block: Option<(usize, f64)> = None;
    // `last_block` counts from the frame's first block; the onset lies `blocks_ahead` before it.
    let onset_block = (0..frame_samples.div_ceil(block_samples) + blocks_ahead).find(|&last_block| {
        let level = level_channel.level(block_rms_by_channel.iter().filter_map(|blocks| {
            blocks
                .get(last_block.saturating_sub(blocks_ahead)..blocks.len().min(last_block + 1))
                .and_then(|ahead| ahead.iter().copied().reduce(f64::max))
        }));
        if loudest_block.map_or(true, |(_, loudest)| level > loudest) {
            loudest_block = Some((last_block, level));
        }
        level >= level_rms
    });
    onset_block.or(loudest_block.map(|(last_block, _)| last_block)).map(|last_block| {
        (last_block as f64 - blocks_ahead as f64) * block_samples as f64 / f64::from(sample_rate_hz)
    })
}

/// Centre of the event solve's node-local window: `onset .. onset + window`
/// for a trigger (absolute or relative) whose frame located an onset while
/// the coverage wait can collect the audio after it; otherwise the buffered
/// placement (window ending at the trigger frame). The onset exists only when
/// the frame stood above its node's noise floor (relative trigger enabled).
/// Dispatch uses `family_event_solve_window_placement`; tests pin that its
/// broadband case reproduces this placement.
#[cfg(test)]
pub(crate) fn event_window_center_time_ns(
    trigger: Option<LocalizationTriggerSource>,
    node_frame: NodeFrameTrigger,
    frame_end_time_ns: i128,
    buffered_center_time_ns: i128,
    node_local_window_seconds: f64,
    coverage_wait_enabled: bool,
) -> i128 {
    let (Some(_), Some(onset_offset_seconds), true) = (
        trigger,
        node_frame.onset_offset_seconds,
        coverage_wait_enabled,
    ) else {
        return buffered_center_time_ns;
    };
    let seconds_from_frame_end_to_center =
        node_frame.frame_seconds - onset_offset_seconds - 0.5 * node_local_window_seconds;
    frame_end_time_ns
        - (seconds_from_frame_end_to_center * NANOSECONDS_PER_SECOND_F64).round() as i128
}

/// Where an event solve's node-local window lies and how long it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EventSolveWindowPlacement {
    pub(crate) center_time_ns: i128,
    pub(crate) window_seconds: f64,
}

/// The node-local solve window of an event triggered by `trigger`, from its
/// detector family's policy (plan 2A): `solve_window_seconds` (`null` = the
/// global window) placed by `solve_span_policy` relative to the onset the
/// trigger frame located (`onset_centred`: centred on it; `fixed_window`: from
/// it, today's placement). Broadband therefore reproduces
/// `event_window_center_time_ns` exactly. With no onset, no trigger, or the
/// coverage wait off, the window keeps the buffered placement at the family's
/// length (the newest audio is all that can be read). A tight window keeps a
/// short transient from being diluted by noise in the solve.
///
/// A broadband event on a wide array gets the crossing time on top: after the
/// onset, which is the earliest first arrival, or with no onset after the
/// frame the first microphone was loud in.
pub(crate) fn family_event_solve_window_placement(
    trigger: Option<LocalizationTriggerSource>,
    node_frame: NodeFrameTrigger,
    frame_end_time_ns: i128,
    buffered_center_time_ns: i128,
    config: &DspWorkerConfig,
    coverage_wait_enabled: bool,
) -> EventSolveWindowPlacement {
    let family = trigger.map_or(DetectorFamily::Broadband, LocalizationTriggerSource::detector_family);
    let policy = config.detector_families.policies.policy(family);
    let window_seconds = policy.effective_solve_window_seconds(config.window_seconds);
    let buffered = EventSolveWindowPlacement {
        center_time_ns: buffered_center_time_ns,
        window_seconds,
    };
    if family == DetectorFamily::ContinuousSource && trigger.is_some() {
        // A cadence solve reads the policy window ending at its frame (no onset).
        return EventSolveWindowPlacement {
            center_time_ns: continuous_source_cadence_solve_center_time_ns(
                frame_end_time_ns,
                window_seconds,
            ),
            window_seconds,
        };
    }
    let crossing_seconds = if family == DetectorFamily::Broadband && trigger.is_some() && coverage_wait_enabled {
        node_frame.array_crossing_seconds
    } else {
        0.0
    };
    let with_crossing_time = |placement: EventSolveWindowPlacement| EventSolveWindowPlacement {
        center_time_ns: placement.center_time_ns
            + (0.5 * crossing_seconds * NANOSECONDS_PER_SECOND_F64).round() as i128,
        window_seconds: placement.window_seconds + crossing_seconds,
    };
    let family_onset_offset_seconds = if family == DetectorFamily::Impulse {
        node_frame.impulse_onset_offset_seconds
    } else {
        node_frame.onset_offset_seconds
    };
    let (Some(_), Some(onset_offset_seconds), true) = (
        trigger,
        family_onset_offset_seconds,
        coverage_wait_enabled,
    ) else {
        return with_crossing_time(buffered);
    };
    let Some(onset_to_center_seconds) =
        onset_to_solve_center_seconds(policy.solve_span_policy, window_seconds)
    else {
        return with_crossing_time(buffered);
    };
    let seconds_from_frame_end_to_center =
        node_frame.frame_seconds - onset_offset_seconds - onset_to_center_seconds;
    with_crossing_time(EventSolveWindowPlacement {
        center_time_ns: frame_end_time_ns
            - (seconds_from_frame_end_to_center * NANOSECONDS_PER_SECOND_F64).round() as i128,
        window_seconds,
    })
}

impl DspWorker {
    /// Moves the buffered localization window onto `placement` (a detector
    /// family's window, `family_event_solve_window_placement`) and returns the
    /// channels it now covers; `None` when the buffer has gone.
    pub(super) fn place_localization_window(
        &self,
        owned: &OwnedManifestAudio,
        buffered: &mut BufferedManifestAudio,
        placement: EventSolveWindowPlacement,
    ) -> Option<Vec<usize>> {
        let center_time_ns = placement.center_time_ns;
        let buffers = self.buffers.get(&owned.buffer_key)?;
        let mut channel_states = localization_channel_states_centered(
            buffers,
            center_time_ns,
            placement.window_seconds,
        );
        owned
            .sensor_layout
            .clear_solve_excluded_channels(&mut channel_states);
        let active_channels =
            eligible_localization_channels(&channel_states, self.config.min_coverage_ratio);
        buffered.localization_center_time_ns = center_time_ns;
        buffered.channel_states = channel_states;
        Some(active_channels)
    }
}

#[cfg(test)]
#[path = "localization_event_onset_tests.rs"]
mod localization_event_onset_tests;
