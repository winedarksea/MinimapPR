//! The live localization event trigger: today's absolute RMS gate OR the
//! node's noise-floor-relative trigger (`NoiseFloorRelativeTrigger`, the
//! Python ingest trigger's port), then the per-buffer cooldown.
//!
//! Why relative: a faint far call 10 dB over a quiet site's floor sits far
//! below any fixed gate that also keeps a noisy site calm, so long-range
//! events never opened a solve. The node floors are tracked even when the
//! relative trigger is off, because the solver's reference floor is stated
//! relative to them (`dsp_solver_reference_floor.rs`).
//!
//! Deciding and committing are separate: the cooldown starts only when a
//! solve is actually dispatched, so a trigger a later gate suppresses does
//! not silence the next 0.8 s of audio.
//!
//! The cooldown is geometry-aware (`localization_event_span.rs`): a trigger on
//! another node is the same event while it falls within the cooldown plus the
//! sound's travel time between the two nodes, either order. So a far node's
//! onset of a km-spread event never supersedes the parked solve that is
//! waiting for its audio, while a second event on the same node still only
//! waits out the plain cooldown.

use std::collections::{BTreeMap, HashMap};

use super::*;
use super::dsp_same_sound_gate::SameSoundGate;
use crate::dsp_detection_funnel_counters::TriggerRejectionReason;
use minimappr_core::stage1::noise_floor_relative_trigger::{
    peak_short_block_rms, short_block_samples, NoiseFloorRelativeTrigger, RelativeTriggerConfig,
};
use minimappr_core::stage1::short_block_excess_decision::{
    short_block_onset_offset_seconds, ShortBlockExcessDecision,
};

const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalizationTriggerSource {
    AbsoluteRms,
    NoiseFloorRelative,
    /// Impulse family (`dsp_impulse_detector_family.rs`, plan 2A).
    Impulse,
    /// Sustained narrowband family (`dsp_sustained_narrowband_family.rs`, plan 2C).
    #[allow(dead_code)]
    SustainedNarrowband,
    /// Continuous-source cadence solve (`dsp_continuous_source_cadence.rs`, plan 2D).
    #[allow(dead_code)]
    ContinuousSourceCadence,
    /// An onset-cluster analysis window (`dsp_onset_cluster_window.rs`, plan 1A).
    #[allow(dead_code)]
    OnsetCluster,
}

impl LocalizationTriggerSource {
    pub(crate) fn attempt_kind(self) -> SolveAttemptKind {
        match self {
            Self::AbsoluteRms => SolveAttemptKind::EventTriggerAbsoluteRms,
            Self::NoiseFloorRelative => SolveAttemptKind::EventTriggerNoiseFloorRelative,
            Self::Impulse => SolveAttemptKind::EventTriggerImpulse,
            Self::SustainedNarrowband => SolveAttemptKind::EventTriggerSustainedNarrowband,
            Self::ContinuousSourceCadence => SolveAttemptKind::ContinuousSourceCadence,
            Self::OnsetCluster => SolveAttemptKind::OnsetCluster,
        }
    }

    /// Selects the family's dispatch-gate state (`detector_family_gate_key`)
    /// and its policy; `broadband` for the original gates.
    pub(crate) fn detector_family(self) -> DetectorFamily {
        self.attempt_kind().detector_family()
    }
}

pub(crate) struct LocalizationEventTrigger {
    /// `<= 0` disables the energy check, so every frame passes the absolute gate.
    absolute_rms_gate: f32,
    noise_floor_relative_enabled: bool,
    /// The channel the floors and the relative frame decision follow.
    level_channel: NodeLevelChannel,
    /// `None`: a loud frame triggers whether or not its microphones agree.
    pub(super) same_sound_gate: Option<SameSoundGate>,
    /// `Some(block seconds)` when the short-block excess candidate is on
    /// (only consulted with the relative trigger on).
    short_block_seconds: Option<f64>,
    /// `Some(block seconds)` while the impulse family is enabled: blocks are
    /// measured for its sub-decision whatever the relative trigger does.
    impulse_short_block_seconds: Option<f64>,
    /// Per node: the newest frame's impulse sub-decision, taken once by
    /// `impulse_family_trigger_opening` for that same frame.
    impulse_frame_by_node: HashMap<String, ImpulseFrameEvidence>,
    node_noise_floors: NoiseFloorRelativeTrigger,
    last_dispatched_trigger_by_stream: HashMap<String, DispatchedTrigger>,
    /// Per node: the firmware boot session and receipt time of its last frame,
    /// so a reboot or a long silence resets the floor instead of leaving one
    /// learnt under another gain state.
    node_floor_sessions: HashMap<String, NodeFloorSession>,
}

/// The last trigger that dispatched (or parked) a solve on a buffer.
#[derive(Clone, Debug, PartialEq)]
struct DispatchedTrigger {
    audio_ns: u128,
    node_id: String,
}

impl DispatchedTrigger {
    fn is_same_event(&self, audio_ns: u128, same_event_window_seconds: impl Fn(&str) -> f64) -> bool {
        let window_ns = (same_event_window_seconds(&self.node_id) * NANOSECONDS_PER_SECOND_F64).round() as u128;
        audio_ns.abs_diff(self.audio_ns) < window_ns
    }
}

#[derive(Clone, Copy)]
struct NodeFloorSession {
    boot_session: Option<u32>,
    last_heard_ns: u128,
}

/// The short-block sub-decision of a node's newest frame (impulse family).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ImpulseFrameEvidence {
    /// The whole-frame decision fired (the broadband trigger's frame).
    pub(crate) frame_triggered: bool,
    pub(crate) short_block: ShortBlockExcessDecision,
    /// Seconds from the frame's first sample to the first block at the block bar.
    pub(crate) onset_offset_seconds: Option<f64>,
    pub(crate) frame_seconds: f64,
}

/// What the reporter's newest frame says about an event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct NodeFrameTrigger {
    /// The frame stood above the node's floor and the relative trigger is on.
    pub(crate) relatively_loud: bool,
    /// Seconds from the frame's first sample to the event onset (the first
    /// short block that reaches the trigger level); set when `relatively_loud`.
    pub(crate) onset_offset_seconds: Option<f64>,
    /// The impulse family's block onset, set only when its short-block
    /// sub-decision fired on a frame the frame bar missed. Kept apart so it
    /// places impulse windows only: an absolute-RMS or cadence trigger on the
    /// same frame keeps its own placement (Python parity).
    pub(crate) impulse_onset_offset_seconds: Option<f64>,
    pub(crate) frame_seconds: f64,
    /// `array_crossing_seconds` of the node: 0 unless its array is wide.
    pub(crate) array_crossing_seconds: f64,
    /// The relative trigger is on and the node's floor was still warming up
    /// for this frame (it could not fire); funnel reason only.
    pub(crate) relative_trigger_warming_up: bool,
}

/// One buffered frame as a trigger sees it: what its event solve is placed on
/// and committed under.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TriggerFrame {
    /// The clock the cooldown and the localization cadence run on.
    pub(crate) audio_end_ns: u128,
    pub(crate) end_time_ns: i128,
    /// Centre of the localization window ending at this frame (no onset known).
    pub(crate) buffered_center_time_ns: i128,
    pub(crate) node_frame: NodeFrameTrigger,
}

/// A trigger that opens now. On a wide array `frame` may be an earlier one
/// than the newest: the frame its sound began in (`dsp_same_sound_gate.rs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OpenedLocalizationTrigger {
    pub(crate) source: LocalizationTriggerSource,
    pub(crate) frame: TriggerFrame,
}

impl LocalizationEventTrigger {
    pub(crate) fn new(config: &DspWorkerConfig) -> Self {
        let relative_trigger_config = RelativeTriggerConfig {
            snr_db: f64::from(
                config
                    .localization_solve
                    .localization_trigger_noise_floor_relative_db,
            ),
            ..RelativeTriggerConfig::default()
        };
        Self {
            absolute_rms_gate: config.localization_rms_gate,
            noise_floor_relative_enabled: config
                .localization_solve
                .localization_trigger_noise_floor_relative_enabled,
            level_channel: if config
                .localization_solve
                .localization_trigger_median_channel_level_enabled
            {
                NodeLevelChannel::Median
            } else {
                NodeLevelChannel::Strongest
            },
            same_sound_gate: config
                .localization_solve
                .localization_trigger_cross_channel_similarity_enabled
                .then(SameSoundGate::default),
            short_block_seconds: config
                .localization_solve
                .localization_trigger_short_block_excess_enabled
                .then_some(config.localization_solve.localization_trigger_short_block_seconds),
            impulse_short_block_seconds: config
                .detector_families
                .policies
                .is_enabled(DetectorFamily::Impulse)
                .then_some(config.localization_solve.localization_trigger_short_block_seconds),
            impulse_frame_by_node: HashMap::new(),
            node_noise_floors: NoiseFloorRelativeTrigger::new(relative_trigger_config),
            last_dispatched_trigger_by_stream: HashMap::new(),
            node_floor_sessions: HashMap::new(),
        }
    }

    /// Resets the node's floor when its firmware rebooted (new boot session)
    /// or it was silent past `stale_after_ns`: the old floor describes another
    /// gain state, and a stale floor would mute or flood the relative trigger
    /// until it re-converged. Call before `observe_node_frame`.
    pub(crate) fn observe_node_session(
        &mut self,
        node_id: &str,
        boot_session: Option<u32>,
        now_ns: u128,
        stale_after_ns: u128,
    ) {
        let session = NodeFloorSession {
            boot_session,
            last_heard_ns: now_ns,
        };
        if let Some(previous) = self
            .node_floor_sessions
            .insert(node_id.to_string(), session)
        {
            let rebooted = previous.boot_session.is_some()
                && boot_session.is_some()
                && previous.boot_session != boot_session;
            let stale = now_ns.saturating_sub(previous.last_heard_ns) >= stale_after_ns;
            if rebooted || stale {
                self.node_noise_floors.forget_node(node_id);
                self.impulse_frame_by_node.remove(node_id);
                if let Some(gate) = self.same_sound_gate.as_mut() {
                    gate.forget_node(node_id);
                }
            }
        }
    }

    /// Forgets the floors (and sessions) of nodes silent past `stale_after_ns`,
    /// alongside the stream purge, so a node that left takes no floor with it
    /// when it returns.
    pub(crate) fn evict_stale_node_floors(&mut self, now_ns: u128, stale_after_ns: u128) {
        let node_floors = &mut self.node_noise_floors;
        let impulse_frames = &mut self.impulse_frame_by_node;
        let same_sound_gate = &mut self.same_sound_gate;
        self.node_floor_sessions.retain(|node_id, session| {
            let keep = now_ns.saturating_sub(session.last_heard_ns) < stale_after_ns;
            if !keep {
                node_floors.forget_node(node_id);
                impulse_frames.remove(node_id);
                if let Some(gate) = same_sound_gate.as_mut() {
                    gate.forget_node(node_id);
                }
            }
            keep
        });
    }

    /// Feeds the node's newly decoded (preprocessed) audio to its floor, once
    /// per frame. The level is the strongest channel's RMS, as in Python's
    /// `trigger_rms` (averaging channels can cancel narrowband birdsong), or
    /// the median channel's (`localization_trigger_median_channel_level_enabled`).
    /// A frame that stands above the node's floor (relative trigger enabled)
    /// also reports where in it the event began.
    pub(crate) fn observe_node_frame(
        &mut self,
        node_id: &str,
        channels: &[Vec<f32>],
        sample_rate_hz: u32,
        array_crossing_seconds: f64,
    ) -> NodeFrameTrigger {
        let frame_samples = channels.iter().map(Vec::len).max().unwrap_or(0);
        if frame_samples == 0 || sample_rate_hz == 0 {
            return NodeFrameTrigger::default();
        }
        let frame_seconds = frame_samples as f64 / f64::from(sample_rate_hz);
        let frame_rms = self
            .level_channel
            .level(
                self.level_channel
                    .followed_channels(channels)
                    .into_iter()
                    .map(|channel| f64::from(window_rms(channel))),
            );
        // The bar this frame is judged against, before the frame moves the floor.
        let trigger_level_rms = self.node_noise_floors.trigger_level_rms(node_id);
        let relative_trigger_warming_up =
            self.noise_floor_relative_enabled && self.node_noise_floors.is_warming_up(node_id);
        // Blocks are measured for the broadband short-block OR (relative on)
        // and for the impulse family; neither: `None`, so the floors evolve
        // exactly as before.
        let broadband_short_block_seconds = self
            .short_block_seconds
            .filter(|_| self.noise_floor_relative_enabled);
        let block_seconds = broadband_short_block_seconds.or(self.impulse_short_block_seconds);
        let frame_peak_short_block_rms = block_seconds.map(|block_seconds| {
            peak_short_block_rms(channels, f64::from(sample_rate_hz), block_seconds)
        });
        let observation = self.node_noise_floors.observe_with_decision(
            node_id,
            frame_rms,
            frame_seconds,
            frame_peak_short_block_rms,
        );
        let frame_triggered = observation.is_some_and(|observed| observed.frame_triggered);
        let short_block_fired = observation.is_some_and(|observed| observed.short_block_fired());
        let relatively_loud = self.noise_floor_relative_enabled
            && (frame_triggered
                || (broadband_short_block_seconds.is_some() && short_block_fired));
        let onset_offset_seconds = trigger_level_rms
            .filter(|_| relatively_loud)
            .and_then(|level_rms| {
                event_onset_offset_seconds(
                    channels,
                    sample_rate_hz,
                    level_rms,
                    self.level_channel,
                    array_crossing_seconds,
                )
            });
        self.impulse_frame_by_node.remove(node_id);
        let mut impulse_onset_for_placement = None;
        if let (Some(block_seconds), Some(short_block)) = (
            self.impulse_short_block_seconds,
            observation.and_then(|observed| observed.short_block),
        ) {
            let impulse_onset_offset_seconds = short_block
                .fired
                .then(|| {
                    short_block_onset_offset_seconds(
                        channels,
                        f64::from(sample_rate_hz),
                        short_block_samples(f64::from(sample_rate_hz), block_seconds),
                        short_block.trigger_level_rms(),
                    )
                })
                .flatten();
            // An impulse-only frame places impulse windows at the block onset.
            if !frame_triggered {
                impulse_onset_for_placement = impulse_onset_offset_seconds;
            }
            self.impulse_frame_by_node.insert(
                node_id.to_string(),
                ImpulseFrameEvidence {
                    frame_triggered,
                    short_block,
                    onset_offset_seconds: impulse_onset_offset_seconds,
                    frame_seconds,
                },
            );
        }
        NodeFrameTrigger {
            relatively_loud,
            onset_offset_seconds,
            impulse_onset_offset_seconds: impulse_onset_for_placement,
            frame_seconds,
            array_crossing_seconds,
            relative_trigger_warming_up,
        }
    }

    /// Feeds the same audio to the same-sound check (positions from the layout).
    /// `frame_end_time_ns`: on the buffer's timeline, which shows a packet gap.
    pub(crate) fn observe_node_audio(
        &mut self,
        channels: &[Vec<f32>],
        sample_rate_hz: u32,
        layout: &SolveSensorLayout,
        frame_end_time_ns: i128,
    ) {
        if let Some(gate) = self.same_sound_gate.as_mut() {
            gate.observe_node_audio(channels, sample_rate_hz, layout, frame_end_time_ns);
        }
    }

    /// The impulse sub-decision of `node_id`'s newest frame, once.
    pub(crate) fn take_impulse_frame_evidence(&mut self, node_id: &str) -> Option<ImpulseFrameEvidence> {
        self.impulse_frame_by_node.remove(node_id)
    }

    /// The last dispatched trigger under `gate_key` (a family gate key for a
    /// non-broadband family): its audio time and trigger node.
    pub(crate) fn last_dispatched_trigger(&self, gate_key: &str) -> Option<(u128, &str)> {
        self.last_dispatched_trigger_by_stream
            .get(gate_key)
            .map(|last| (last.audio_ns, last.node_id.as_str()))
    }

    /// The broadband trigger that opens a solve on this buffer now, else why not
    /// (detection funnel); starts no cooldown. Order: level gate, same event,
    /// cadence, then the same-sound check, which is the only costly one.
    /// `same_event_window_seconds(last_node)` is how far from the last trigger
    /// (either order) a trigger on `trigger_node_id` is still that event.
    pub(crate) fn opening(
        &mut self,
        stream_key: &str,
        trigger_node_id: &str,
        windows: &[Vec<f32>],
        frame: TriggerFrame,
        same_event_window_seconds: impl Fn(&str) -> f64,
        cadence_closed: impl Fn(u128) -> bool,
    ) -> Result<OpenedLocalizationTrigger, TriggerRejectionReason> {
        let level = self.level_gate(windows, frame.node_frame);
        let last_trigger = self.last_dispatched_trigger_by_stream.get(stream_key);
        let closed_reason = |audio_ns: u128| {
            if last_trigger.is_some_and(|last| last.is_same_event(audio_ns, &same_event_window_seconds)) {
                Some(TriggerRejectionReason::SameEvent)
            } else {
                cadence_closed(audio_ns).then_some(TriggerRejectionReason::CadenceClosed)
            }
        };
        let newest = level.map(|source| OpenedLocalizationTrigger { source, frame });
        let Some(gate) = self.same_sound_gate.as_mut().filter(|gate| gate.checks_node(trigger_node_id)) else {
            return match closed_reason(frame.audio_end_ns) {
                Some(reason) if newest.is_ok() => Err(reason),
                _ => newest,
            };
        };
        if let Ok(opened) = newest {
            gate.add_candidate(trigger_node_id, opened);
        }
        let one_to_judge =
            gate.keep_candidates(trigger_node_id, |candidate| closed_reason(candidate.frame.audio_end_ns).is_none());
        let mut rejection = TriggerRejectionReason::DifferentSounds;
        if one_to_judge {
            match gate.open_oldest_candidate(trigger_node_id) {
                Ok(opened) => return Ok(opened),
                Err(reason) => rejection = reason,
            }
        }
        // A quiet frame keeps its own reason, whatever an earlier loud one's fate.
        newest?;
        Err(closed_reason(frame.audio_end_ns).unwrap_or(rejection))
    }

    /// The level gate this frame clears, cooldown ignored.
    fn level_gate(
        &self,
        windows: &[Vec<f32>],
        node_frame: NodeFrameTrigger,
    ) -> Result<LocalizationTriggerSource, TriggerRejectionReason> {
        if self.absolute_gate_passes(windows) {
            Ok(LocalizationTriggerSource::AbsoluteRms)
        } else if node_frame.relatively_loud {
            Ok(LocalizationTriggerSource::NoiseFloorRelative)
        } else if node_frame.relative_trigger_warming_up {
            Err(TriggerRejectionReason::RelativeTriggerWarmUp)
        } else {
            Err(TriggerRejectionReason::BelowGate)
        }
    }

    /// Starts the cooldown; call only once the triggered solve is dispatched
    /// (or parked for the coverage wait, which dispatches it on release).
    pub(crate) fn commit_dispatched_trigger(
        &mut self,
        stream_key: &str,
        audio_ns: u128,
        trigger_node_id: &str,
    ) {
        self.last_dispatched_trigger_by_stream.insert(
            stream_key.to_string(),
            DispatchedTrigger {
                audio_ns,
                node_id: trigger_node_id.to_string(),
            },
        );
    }

    /// Tracked floors of the layout's nodes, snapshotted at trigger so a
    /// parked solve is judged against the floor it triggered over.
    pub(crate) fn node_noise_floor_snapshot(
        &self,
        layout: &SolveSensorLayout,
    ) -> Arc<BTreeMap<String, f32>> {
        let floors = layout
            .sensors
            .iter()
            .filter_map(|sensor| {
                let floor_rms = self.node_noise_floors.floor_rms(&sensor.node_id)?;
                Some((sensor.node_id.clone(), floor_rms as f32))
            })
            .collect();
        Arc::new(floors)
    }

    /// Forgets the gate's trigger state and every detector family's under it.
    pub(crate) fn forget_stream(&mut self, stream_key: &str) {
        for family in DetectorFamily::ALL {
            self.last_dispatched_trigger_by_stream
                .remove(&detector_family_gate_key(stream_key, family));
        }
    }

    /// Stands in for `observe_node_frame` when a test supplies the sub-decision.
    #[cfg(test)]
    pub(crate) fn set_impulse_frame_evidence(&mut self, node_id: &str, evidence: ImpulseFrameEvidence) {
        self.impulse_frame_by_node.insert(node_id.to_string(), evidence);
    }

    #[cfg(test)]
    pub(crate) fn node_floor_rms(&self, node_id: &str) -> Option<f64> {
        self.node_noise_floors.floor_rms(node_id)
    }

    #[cfg(test)]
    pub(crate) fn last_dispatched_trigger_ns(&self, stream_key: &str) -> Option<u128> {
        self.last_dispatched_trigger_by_stream
            .get(stream_key)
            .map(|last| last.audio_ns)
    }

    /// Today's gate: the strongest channel of the node-local localization windows.
    fn absolute_gate_passes(&self, windows: &[Vec<f32>]) -> bool {
        if self.absolute_rms_gate <= 0.0 {
            return true;
        }
        windows
            .iter()
            .map(|window| window_rms(window))
            .fold(0.0_f32, f32::max)
            >= self.absolute_rms_gate
    }
}

/// What the trigger decides on for one buffered frame.
#[derive(Clone, Copy)]
pub(crate) struct LocalizationTriggerEvidence<'frame> {
    pub(crate) windows: &'frame [Vec<f32>],
    pub(crate) frame: TriggerFrame,
    /// The buffer's layout (its reporting node is the trigger node) and the
    /// sound speed, for the geometry-aware same-event window.
    pub(crate) layout: &'frame SolveSensorLayout,
    pub(crate) sound_speed_mps: f32,
}

impl DspWorker {
    /// The broadband trigger that opens a solve now, if the localization
    /// cadence is also open; else why not (detection funnel). Commits nothing:
    /// see `commit_localization_trigger`.
    pub(crate) fn localization_trigger_opening(
        &mut self,
        stream_key: &str,
        evidence: LocalizationTriggerEvidence<'_>,
    ) -> Result<OpenedLocalizationTrigger, TriggerRejectionReason> {
        let trigger_node_id = &evidence.layout.reporting_node_id;
        let cadence_ns = (self.config.localization_cadence_ms as u128) * 1_000_000;
        let last_localization_ns = self.last_localization_ns_by_stream.get(stream_key).copied();
        self.localization_trigger.opening(
            stream_key,
            trigger_node_id,
            evidence.windows,
            evidence.frame,
            |last_trigger_node_id| {
                same_event_window_seconds(
                    evidence.layout,
                    &self.config,
                    evidence.sound_speed_mps,
                    last_trigger_node_id,
                    trigger_node_id,
                    |node_id| {
                        self.node_clock_quality
                            .assessment(node_id)
                            .timing_uncertainty_seconds
                    },
                )
            },
            |audio_ns| {
                cadence_ns > 0 && last_localization_ns.is_some_and(|last_ns| audio_ns.saturating_sub(last_ns) < cadence_ns)
            },
        )
    }

    /// Starts the trigger cooldown and the localization cadence once the
    /// triggered solve is dispatched (or parked, which dispatches on release).
    pub(crate) fn commit_localization_trigger(
        &mut self,
        stream_key: &str,
        audio_ns: u128,
        trigger_node_id: &str,
    ) {
        self.localization_trigger
            .commit_dispatched_trigger(stream_key, audio_ns, trigger_node_id);
        self.last_localization_ns_by_stream
            .insert(stream_key.to_string(), audio_ns);
    }
}

/// RMS of one window; 0 for an empty one.
pub(crate) fn window_rms(window: &[f32]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    (window.iter().map(|sample| sample * sample).sum::<f32>() / window.len() as f32).sqrt()
}

#[cfg(test)]
#[path = "dsp_localization_trigger_tests.rs"]
mod dsp_localization_trigger_tests;
