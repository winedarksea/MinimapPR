//! Sustained narrowband family on the live sidecar path (plan package 2C).
//!
//! `sustained_narrowband_family_trigger_opening` is called for every buffered
//! frame of a solve-eligible buffer while the family is enabled, after the
//! broadband and impulse checks (earlier sources win a tie). It feeds the
//! reporting node's newly buffered audio to that node's core detector
//! (`minimappr_core::detector_families::sustained_narrowband_detector`) and,
//! when a call closes (or reaches the policy's `max_solve_span_seconds`),
//! opens `LocalizationTriggerSource::SustainedNarrowband`.
//!
//! Why the span matters: a faint howl is only a few dB over the floor in one
//! band, so an 80 ms window holds too little of it for a cross-node TDOA.
//! The call span (first to last call-level frame) is kept here until the
//! dispatch takes it (`take_sustained_narrowband_solve_window`), and the solve
//! reads the whole call plus the layout's cross-node lag, so correlation
//! integrates over seconds.
//!
//! Same-event state is per family gate key
//! (`detector_family_gate_key(gate_key, SustainedNarrowband)`): every node of
//! a cluster buffer runs its own detector, and a call that closes on a second
//! node within the family cooldown plus the nodes' travel time of the first
//! node's span is the same call, not a second solve. Whether a call is open
//! on a gate is what `dsp_continuous_source_cadence.rs` reads
//! (`sustained_narrowband_call_is_open`).

use std::collections::HashMap;

use super::*;
use minimappr_core::detector_families::sustained_narrowband_detector::{
    SustainedNarrowbandDetector, SustainedNarrowbandDetectorConfiguration, SustainedNarrowbandEvent,
};
use minimappr_core::detector_families::{DetectorFamilyPolicy, SolveSpanPolicy};
use minimappr_core::localization_event_timing::DerivedEventTiming;

const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;
/// Feeds of one node further apart than this restart its detector's analysis
/// window (a delivery gap or timeline re-anchor): reading the whole gap back
/// would feed zero-filled holes as audio. Also the first feed's history.
const MAX_CONTIGUOUS_FEED_SECONDS: f64 = 1.0;

/// One closed call, on the buffer timeline.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SustainedNarrowbandCall {
    pub(crate) node_id: String,
    pub(crate) start_ns: i128,
    pub(crate) end_ns: i128,
    pub(crate) band_low_hz: f64,
    pub(crate) band_high_hz: f64,
    pub(crate) reached_max_open_seconds: bool,
}

/// Where the sustained solve reads: the call plus the cross-node lag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SustainedNarrowbandSolveWindow {
    pub(crate) center_time_ns: i128,
    pub(crate) window_seconds: f64,
}

/// One node's detector and where its feed stands on the buffer timeline.
struct NodeDetectorFeed {
    detector: SustainedNarrowbandDetector,
    sample_rate_hz: u32,
    fed_until_ns: i128,
    /// Detector sample index of the sample at `fed_until_ns`.
    next_sample_index: u64,
}

impl NodeDetectorFeed {
    /// Anchored on the newest feed, so rounding never accumulates.
    fn sample_time_ns(&self, sample_index: u64) -> i128 {
        let samples_before_end = self.next_sample_index as f64 - sample_index as f64;
        self.fed_until_ns
            - (samples_before_end / f64::from(self.sample_rate_hz) * NANOSECONDS_PER_SECOND_F64)
                .round() as i128
    }
}

#[derive(Default)]
pub(crate) struct SustainedNarrowbandFamilyState {
    /// Keyed by (family gate key, node id).
    feeds: HashMap<(String, String), NodeDetectorFeed>,
    /// The last call whose solve the dispatch took, per family gate key.
    last_admitted_call_by_gate: HashMap<String, SustainedNarrowbandCall>,
    /// Admitted calls the dispatch has not taken yet, per family gate key.
    /// A call becomes the same-event anchor only when taken: one that lost
    /// its frame to an earlier source was never solved, so the same call
    /// closing on another node must still open a solve (Python parity).
    pending_call_by_gate: HashMap<String, SustainedNarrowbandCall>,
}

impl SustainedNarrowbandFamilyState {
    /// Drops every family entry under a purged rate gate key.
    pub(crate) fn forget_gate(&mut self, gate_key: &str) {
        self.feeds
            .retain(|(family_gate_key, _), _| !family_gate_key.starts_with(gate_key));
        self.last_admitted_call_by_gate
            .retain(|family_gate_key, _| !family_gate_key.starts_with(gate_key));
        self.pending_call_by_gate
            .retain(|family_gate_key, _| !family_gate_key.starts_with(gate_key));
    }

    /// Feeds the node's audio up to `audio_end_ns` and returns the calls that
    /// closed. `read_channels(seconds)` returns the node's channels for the
    /// `seconds` ending at `audio_end_ns`, or `None` unless every sample is
    /// real audio: a hole is skipped (the detector sees a discontinuity), never
    /// fed as zeros, which would drag the floor down. Python's ingest family
    /// skips a frame gap the same way.
    pub(crate) fn observe_node_audio(
        &mut self,
        family_gate_key: &str,
        node_id: &str,
        sample_rate_hz: u32,
        audio_end_ns: i128,
        detector_configuration: &SustainedNarrowbandDetectorConfiguration,
        read_channels: impl FnOnce(f64) -> Option<Vec<Vec<f32>>>,
    ) -> Result<Vec<SustainedNarrowbandCall>, String> {
        let key = (family_gate_key.to_string(), node_id.to_string());
        if self
            .feeds
            .get(&key)
            .is_some_and(|feed| feed.sample_rate_hz != sample_rate_hz)
        {
            self.feeds.remove(&key);
        }
        let feed = match self.feeds.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(NodeDetectorFeed {
                detector: SustainedNarrowbandDetector::new(
                    detector_configuration.clone(),
                    sample_rate_hz,
                )?,
                sample_rate_hz,
                fed_until_ns: audio_end_ns
                    - (MAX_CONTIGUOUS_FEED_SECONDS * NANOSECONDS_PER_SECOND_F64) as i128,
                next_sample_index: 0,
            }),
        };
        let new_seconds = (audio_end_ns - feed.fed_until_ns) as f64 / NANOSECONDS_PER_SECOND_F64;
        if new_seconds <= 0.0 {
            return Ok(Vec::new());
        }
        let feed_seconds = new_seconds.min(MAX_CONTIGUOUS_FEED_SECONDS);
        let samples_for = |seconds: f64| (seconds * f64::from(sample_rate_hz)).round() as u64;
        let channels = read_channels(feed_seconds).unwrap_or_default();
        let sample_count = channels.iter().map(Vec::len).min().unwrap_or(0);
        if sample_count == 0 {
            // Skipped audio: the next feed is a discontinuity and restarts the window.
            feed.next_sample_index += samples_for(new_seconds);
            feed.fed_until_ns = audio_end_ns;
            return Ok(Vec::new());
        }
        if new_seconds > MAX_CONTIGUOUS_FEED_SECONDS {
            feed.next_sample_index += samples_for(new_seconds - feed_seconds);
        }
        let newest: Vec<&[f32]> = channels
            .iter()
            .map(|channel| &channel[channel.len() - sample_count..])
            .collect();
        let events = feed.detector.process_block(feed.next_sample_index, &newest);
        feed.next_sample_index += sample_count as u64;
        feed.fed_until_ns = audio_end_ns;
        Ok(events
            .into_iter()
            .filter_map(|event| match event {
                SustainedNarrowbandEvent::Closed {
                    call_start_sample_index,
                    call_end_sample_index,
                    band_low_hz,
                    band_high_hz,
                    reached_max_open_seconds,
                    ..
                } => Some(SustainedNarrowbandCall {
                    node_id: node_id.to_string(),
                    start_ns: feed.sample_time_ns(call_start_sample_index),
                    end_ns: feed.sample_time_ns(call_end_sample_index),
                    band_low_hz,
                    band_high_hz,
                    reached_max_open_seconds,
                }),
                SustainedNarrowbandEvent::Opened { .. } => None,
            })
            .collect())
    }

    /// Admits `call` unless it is the last admitted call of this gate heard
    /// again (on another node, or re-detected): the gap between the two spans
    /// is under `same_event_window_seconds(last node)`. The next segment of a
    /// call capped at `max_solve_span_seconds` on the same node is always
    /// admitted. An admitted call waits for `take_pending_call`, which makes
    /// it the anchor. Python's `SameEventTriggerGate` applies the same rule.
    pub(crate) fn admit_call(
        &mut self,
        family_gate_key: &str,
        call: SustainedNarrowbandCall,
        same_event_window_seconds: impl Fn(&str) -> f64,
    ) -> bool {
        let same_event_as_last = self
            .last_admitted_call_by_gate
            .get(family_gate_key)
            .is_some_and(|last| {
                // A capped segment's continuation is a new solve of the same
                // call (the next span), never suppressed.
                let continuation = last.reached_max_open_seconds && last.node_id == call.node_id;
                let window_ns = (same_event_window_seconds(&last.node_id).max(0.0)
                    * NANOSECONDS_PER_SECOND_F64)
                    .round() as i128;
                let gap_ns = (call.start_ns - last.end_ns)
                    .max(last.start_ns - call.end_ns)
                    .max(0);
                !continuation && gap_ns < window_ns
            });
        if same_event_as_last {
            return false;
        }
        self.pending_call_by_gate
            .insert(family_gate_key.to_string(), call);
        true
    }

    /// The pending call, now solved: it becomes the gate's same-event anchor.
    pub(crate) fn take_pending_call(
        &mut self,
        family_gate_key: &str,
    ) -> Option<SustainedNarrowbandCall> {
        let call = self.pending_call_by_gate.remove(family_gate_key)?;
        self.last_admitted_call_by_gate
            .insert(family_gate_key.to_string(), call.clone());
        Some(call)
    }

    /// Drops a pending call whose frame an earlier source won (never solved).
    pub(crate) fn discard_pending_call(&mut self, family_gate_key: &str) {
        self.pending_call_by_gate.remove(family_gate_key);
    }

    /// A call is open on any node of this family gate key.
    pub(crate) fn call_is_open(&self, family_gate_key: &str) -> bool {
        self.feeds
            .iter()
            .any(|((gate_key, _), feed)| gate_key == family_gate_key && feed.detector.is_open())
    }
}

/// The detector configuration the family policy implies: the call closes at
/// the policy's `max_solve_span_seconds` (required for `trigger_open_to_close`).
pub(crate) fn sustained_narrowband_detector_configuration(
    policy: &DetectorFamilyPolicy,
) -> SustainedNarrowbandDetectorConfiguration {
    let defaults = SustainedNarrowbandDetectorConfiguration::default();
    SustainedNarrowbandDetectorConfiguration {
        max_open_seconds: policy
            .max_solve_span_seconds
            .unwrap_or(defaults.max_open_seconds),
        ..defaults
    }
}

/// The solve window of an admitted call. `trigger_open_to_close`: the call
/// (its newest `max_solve_span_seconds` if longer) plus the layout's
/// cross-node padding (`event_span - node_local_window`), so every node's
/// arrival of the whole call is read. Other span policies: the family's
/// fixed window plus the same padding, centred on the call. Never longer
/// than the buffer holds.
pub(crate) fn sustained_narrowband_solve_window(
    call: &SustainedNarrowbandCall,
    policy: &DetectorFamilyPolicy,
    event_timing: &DerivedEventTiming,
    node_local_window_seconds: f64,
    max_buffer_seconds: f64,
) -> SustainedNarrowbandSolveWindow {
    let cross_node_padding_seconds =
        (event_timing.event_span_seconds - node_local_window_seconds).max(0.0);
    let call_seconds = (call.end_ns - call.start_ns).max(0) as f64 / NANOSECONDS_PER_SECOND_F64;
    let (span_start_ns, span_seconds) = match policy.solve_span_policy {
        SolveSpanPolicy::TriggerOpenToClose => {
            let span_seconds = policy
                .max_solve_span_seconds
                .map_or(call_seconds, |cap| call_seconds.min(cap));
            let start_ns =
                call.end_ns - (span_seconds * NANOSECONDS_PER_SECOND_F64).round() as i128;
            (start_ns, span_seconds)
        }
        SolveSpanPolicy::FixedWindow | SolveSpanPolicy::OnsetCentred => {
            let span_seconds = policy.effective_solve_window_seconds(node_local_window_seconds);
            let call_center_ns = call.start_ns + (call.end_ns - call.start_ns) / 2;
            (
                call_center_ns - (span_seconds * NANOSECONDS_PER_SECOND_F64 / 2.0).round() as i128,
                span_seconds,
            )
        }
    };
    SustainedNarrowbandSolveWindow {
        center_time_ns: span_start_ns
            + (span_seconds * NANOSECONDS_PER_SECOND_F64 / 2.0).round() as i128,
        window_seconds: (span_seconds + cross_node_padding_seconds).min(max_buffer_seconds),
    }
}

impl DspWorker {
    /// Feeds the reporting node's new audio to its detector; opens a
    /// sustained-narrowband solve when a call closed and is not the gate's
    /// last call heard again. Call site: `resolve_buffered_manifest_timing_gates`.
    pub(super) fn sustained_narrowband_family_trigger_opening(
        &mut self,
        gate_key: &str,
        audio_end_ns: u128,
        evidence: LocalizationTriggerEvidence<'_>,
    ) -> Option<LocalizationTriggerSource> {
        let layout = evidence.layout;
        let node_channel_indices: Vec<usize> = layout
            .sensors
            .iter()
            .enumerate()
            .filter(|(index, sensor)| {
                sensor.node_id == layout.reporting_node_id
                    && !layout
                        .excluded_sensors
                        .iter()
                        .any(|excluded| excluded.sensor_index == *index)
            })
            .map(|(index, _)| index)
            .collect();
        if node_channel_indices.is_empty() {
            return None;
        }
        let family_gate_key =
            detector_family_gate_key(gate_key, DetectorFamily::SustainedNarrowband);
        let policy = self
            .config
            .detector_families
            .policies
            .policy(DetectorFamily::SustainedNarrowband);
        let detector_configuration = sustained_narrowband_detector_configuration(policy);
        let buffers = self
            .buffers
            .get(buffer_key_of_dispatch_gate_key(gate_key))?;
        let audio_end_ns = audio_end_ns as i128;
        let read_channels = |seconds: f64| {
            node_channel_indices
                .iter()
                .map(|&index| {
                    let buffer = buffers.get(index)?;
                    let fully_covered = buffer
                        .coverage_ending_at(audio_end_ns, seconds)
                        .is_some_and(|coverage| coverage.coverage_ratio >= 1.0);
                    fully_covered
                        .then(|| buffer.window_ending_at(audio_end_ns, seconds))
                        .flatten()
                })
                .collect::<Option<Vec<Vec<f32>>>>()
        };
        let calls = match self.sustained_narrowband_family.observe_node_audio(
            &family_gate_key,
            &layout.reporting_node_id,
            layout.solve_sample_rate_hz,
            audio_end_ns,
            &detector_configuration,
            read_channels,
        ) {
            Ok(calls) => calls,
            Err(error) => {
                warn!(node_id = %layout.reporting_node_id, %error, "sustained narrowband detector unavailable at this sample rate");
                return None;
            }
        };
        let family_cooldown_seconds =
            policy.effective_cooldown_seconds(self.config.trigger_cooldown_seconds);
        let mut admitted = false;
        for call in calls {
            let same_event_window = |last_node_id: &str| {
                family_same_event_window_seconds(
                    layout,
                    &self.config,
                    family_cooldown_seconds,
                    evidence.sound_speed_mps,
                    last_node_id,
                    |node_id| {
                        self.node_clock_quality
                            .assessment(node_id)
                            .timing_uncertainty_seconds
                    },
                )
            };
            if self.sustained_narrowband_family.admit_call(
                &family_gate_key,
                call,
                same_event_window,
            ) {
                admitted = true;
            }
        }
        admitted.then_some(LocalizationTriggerSource::SustainedNarrowband)
    }

    /// The solve window of the call that opened this frame's sustained solve
    /// (`None` when none is pending). Integrator call site:
    /// `dispatch_buffered_manifest`, when the event trigger is
    /// `SustainedNarrowband`.
    pub(super) fn take_sustained_narrowband_solve_window(
        &mut self,
        gate_key: &str,
        layout: &SolveSensorLayout,
        sound_speed_mps: f32,
    ) -> Option<SustainedNarrowbandSolveWindow> {
        let family_gate_key =
            detector_family_gate_key(gate_key, DetectorFamily::SustainedNarrowband);
        let call = self
            .sustained_narrowband_family
            .take_pending_call(&family_gate_key)?;
        let event_timing = derived_event_timing(layout, &self.config, sound_speed_mps);
        Some(sustained_narrowband_solve_window(
            &call,
            self.config
                .detector_families
                .policies
                .policy(DetectorFamily::SustainedNarrowband),
            &event_timing,
            self.config.window_seconds,
            self.config.max_buffer_seconds,
        ))
    }

    /// Moves the buffered localization window onto `window` (its length, not
    /// the node-local window) and returns the channels it covers; `None`
    /// when the buffer has gone.
    pub(super) fn recenter_sustained_narrowband_window(
        &self,
        owned: &OwnedManifestAudio,
        buffered: &mut BufferedManifestAudio,
        window: SustainedNarrowbandSolveWindow,
    ) -> Option<Vec<usize>> {
        let buffers = self.buffers.get(&owned.buffer_key)?;
        let mut channel_states = localization_channel_states_centered(
            buffers,
            window.center_time_ns,
            window.window_seconds,
        );
        owned
            .sensor_layout
            .clear_solve_excluded_channels(&mut channel_states);
        let active_channels =
            eligible_localization_channels(&channel_states, self.config.min_coverage_ratio);
        buffered.localization_center_time_ns = window.center_time_ns;
        buffered.channel_states = channel_states;
        Some(active_channels)
    }

    /// Drops this rate gate's pending sustained call (its frame went to an
    /// earlier source; see `discard_pending_call`).
    pub(super) fn discard_pending_sustained_narrowband_call(&mut self, gate_key: &str) {
        self.sustained_narrowband_family.discard_pending_call(&detector_family_gate_key(
            gate_key,
            DetectorFamily::SustainedNarrowband,
        ));
    }

    /// Whether a sustained call is open on any node of this rate gate key
    /// (OR'd into plan 2D's continuous-source cadence open evidence).
    pub(super) fn sustained_narrowband_call_is_open(&self, gate_key: &str) -> bool {
        self.sustained_narrowband_family
            .call_is_open(&detector_family_gate_key(
                gate_key,
                DetectorFamily::SustainedNarrowband,
            ))
    }
}

/// `same_event_window_seconds` with the family's cooldown in place of the
/// broadband one (the travel-time part is the same geometry).
fn family_same_event_window_seconds(
    layout: &SolveSensorLayout,
    config: &DspWorkerConfig,
    family_cooldown_seconds: f64,
    sound_speed_mps: f32,
    last_trigger_node_id: &str,
    node_clock_uncertainty_seconds: impl Fn(&str) -> f64,
) -> f64 {
    // Cloned once per closed call (rare), not per frame.
    let family_config = DspWorkerConfig {
        trigger_cooldown_seconds: family_cooldown_seconds,
        ..config.clone()
    };
    same_event_window_seconds(
        layout,
        &family_config,
        sound_speed_mps,
        last_trigger_node_id,
        &layout.reporting_node_id,
        node_clock_uncertainty_seconds,
    )
}

#[cfg(test)]
#[path = "dsp_sustained_narrowband_family_tests.rs"]
mod dsp_sustained_narrowband_family_tests;
