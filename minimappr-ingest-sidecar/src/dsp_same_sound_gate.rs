//! Holds back a broadband trigger until the reporting node's microphones agree
//! they hear the same sound (`minimappr_core::stage1::cross_channel_similarity`).
//! Twin of Python ingest's `core/ingest_same_sound_gate.py`.
//!
//! Runs after the level, same-event and cadence tests, so the correlation is
//! paid only for frames that would open a solve, at most once per frame. A
//! rejected frame is not committed, so it starts no cooldown. Detector
//! families read the raw level. Nodes with one or two microphones are not
//! checked.
//!
//! On a wide array a short call reaches the last microphone after the loud
//! frame has ended, so a loud frame stays a candidate for the array's crossing
//! time and a later frame, once every microphone has the call, opens the
//! trigger. That trigger is still the loud frame's own: placed from the later
//! frame, the solve window would miss the first arrivals.

use std::collections::HashMap;

use super::*;
use crate::dsp_detection_funnel_counters::TriggerRejectionReason;
use minimappr_core::stage1::cross_channel_similarity::{
    pair_max_lag_seconds, similarity_window_bounds, CrossChannelSimilarity, MINIMUM_COMPARED_CHANNELS,
    SIMILARITY_WINDOW_SECONDS,
};
#[cfg(test)]
use minimappr_core::stage1::cross_channel_similarity::SimilarityDecision;

/// Below this crossing time the loud frame itself holds nearly all of a call
/// on every microphone (2 ms: about 60 cm), so waiting a frame gains nothing.
const MIN_CROSSING_SECONDS_TO_HOLD: f64 = 0.002;
/// Far under the shortest packet, far over timestamp rounding and rate fits.
const CONTIGUOUS_AUDIO_TOLERANCE_NS: u128 = 2_000_000;

/// The longest a sound can take to cross the reporting node's array; 0 for a
/// small one, whose triggers and solve windows ignore it.
pub(crate) fn array_crossing_seconds(layout: &SolveSensorLayout) -> f64 {
    let positions_m: Vec<[f64; 3]> = layout
        .sensors
        .iter()
        .filter(|sensor| sensor.node_id == layout.reporting_node_id)
        .map(|sensor| sensor.position_m)
        .collect();
    let longest = positions_m
        .iter()
        .enumerate()
        .flat_map(|(index, first)| {
            positions_m[index + 1..].iter().map(|second| pair_max_lag_seconds(*first, *second))
        })
        .fold(0.0, f64::max);
    if longest >= MIN_CROSSING_SECONDS_TO_HOLD { longest } else { 0.0 }
}

/// A loud frame and its place in the node's stream, in samples since tracking began.
#[derive(Clone, Copy)]
struct Candidate {
    opened: OpenedLocalizationTrigger,
    start_sample: usize,
    end_sample: usize,
}

#[derive(Default)]
struct NodeRecentAudio {
    sample_rate_hz: u32,
    /// Channels the layout places, and their positions; equal lengths.
    channels: Vec<Vec<f32>>,
    positions_m: Vec<[f64; 3]>,
    first_sample: usize,
    newest_frame_samples: usize,
    end_time_ns: Option<i128>,
    hold_seconds: f64,
    /// Loud frames whose sound may still be crossing the array, oldest first.
    candidates: Vec<Candidate>,
}

impl NodeRecentAudio {
    fn end_sample(&self) -> usize {
        self.first_sample + self.channels.first().map_or(0, Vec::len)
    }
}

#[derive(Default)]
pub(crate) struct SameSoundGate {
    similarity: CrossChannelSimilarity,
    audio_by_node: HashMap<String, NodeRecentAudio>,
    /// The scores behind the last answer (noise replay report).
    #[cfg(test)]
    pub(crate) last_decision: Option<SimilarityDecision>,
}

impl SameSoundGate {
    /// Feeds the reporter's newly decoded audio, once per frame.
    pub(crate) fn observe_node_audio(
        &mut self,
        channels: &[Vec<f32>],
        sample_rate_hz: u32,
        layout: &SolveSensorLayout,
        frame_end_time_ns: i128,
    ) {
        let node_id = &layout.reporting_node_id;
        let (placed_channels, positions_m): (Vec<&Vec<f32>>, Vec<[f64; 3]>) = layout
            .sensors
            .iter()
            .filter(|sensor| sensor.node_id == *node_id)
            .filter_map(|sensor| Some((channels.get(sensor.node_channel_index)?, sensor.position_m)))
            .unzip();
        let frame_samples = placed_channels.iter().map(|channel| channel.len()).max().unwrap_or(0);
        if frame_samples == 0 || sample_rate_hz == 0 {
            return;
        }
        if placed_channels.len() < MINIMUM_COMPARED_CHANNELS {
            self.audio_by_node.remove(node_id);
            return;
        }
        let audio = self.audio_by_node.entry(node_id.clone()).or_default();
        if audio.sample_rate_hz != sample_rate_hz || audio.channels.len() != placed_channels.len() {
            *audio = NodeRecentAudio {
                sample_rate_hz,
                channels: vec![Vec::new(); placed_channels.len()],
                ..NodeRecentAudio::default()
            };
        }
        // Audio from after a packet gap or a clock step must not vouch for a
        // frame before it. The samples stay: joining them puts no sound that
        // was not there on two microphones.
        let frame_ns = frame_samples as i128 * 1_000_000_000 / i128::from(sample_rate_hz);
        let contiguous = audio.end_time_ns.is_some_and(|end_time_ns| {
            (frame_end_time_ns - frame_ns - end_time_ns).unsigned_abs() <= CONTIGUOUS_AUDIO_TOLERANCE_NS
        });
        if !contiguous {
            audio.candidates.clear();
        }
        audio.end_time_ns = Some(frame_end_time_ns);
        audio.hold_seconds = array_crossing_seconds(layout);
        audio.newest_frame_samples = frame_samples;
        audio.positions_m = positions_m;
        // What the window of the oldest candidate, or of this frame, can still reach back to.
        let oldest_needed = audio
            .candidates
            .iter()
            .map(|candidate| candidate.start_sample)
            .fold(audio.end_sample(), usize::min)
            .saturating_sub((SIMILARITY_WINDOW_SECONDS * f64::from(sample_rate_hz)).round() as usize);
        let unneeded = oldest_needed.saturating_sub(audio.first_sample);
        audio.first_sample += unneeded;
        for (recent, channel) in audio.channels.iter_mut().zip(placed_channels) {
            recent.drain(..unneeded);
            recent.extend_from_slice(channel);
            recent.resize(recent.len() + frame_samples - channel.len(), 0.0);
        }
    }

    /// Whether this node is checked; a node with one or two microphones is not.
    pub(crate) fn checks_node(&self, node_id: &str) -> bool {
        self.audio_by_node.contains_key(node_id)
    }

    /// The newest frame cleared a level gate: it may open once its sound is
    /// known to be shared.
    pub(crate) fn add_candidate(&mut self, node_id: &str, opened: OpenedLocalizationTrigger) {
        if let Some(audio) = self.audio_by_node.get_mut(node_id) {
            let end_sample = audio.end_sample();
            audio.candidates.push(Candidate {
                opened,
                start_sample: end_sample - audio.newest_frame_samples,
                end_sample,
            });
        }
    }

    /// Drops the candidates `may_still_open` refuses (same event, cadence);
    /// true when one is left to judge.
    pub(crate) fn keep_candidates(
        &mut self,
        node_id: &str,
        may_still_open: impl Fn(&OpenedLocalizationTrigger) -> bool,
    ) -> bool {
        self.audio_by_node.get_mut(node_id).is_some_and(|audio| {
            audio.candidates.retain(|candidate| may_still_open(&candidate.opened));
            !audio.candidates.is_empty()
        })
    }

    /// The oldest candidate's trigger if the microphones agree on its sound.
    /// One judgement per frame: noise gets no second try, a younger candidate
    /// waits its turn.
    pub(crate) fn open_oldest_candidate(
        &mut self,
        node_id: &str,
    ) -> Result<OpenedLocalizationTrigger, TriggerRejectionReason> {
        let Some((audio, candidate)) = self
            .audio_by_node
            .get_mut(node_id)
            .and_then(|audio| audio.candidates.first().copied().map(|candidate| (audio, candidate)))
        else {
            return Err(TriggerRejectionReason::DifferentSounds);
        };
        let sample_rate_hz = f64::from(audio.sample_rate_hz);
        let scored = similarity_window_bounds(
            &audio.channels,
            sample_rate_hz,
            candidate.start_sample - audio.first_sample..candidate.end_sample - audio.first_sample,
            audio.hold_seconds,
        );
        let window: Vec<Vec<f32>> = audio.channels.iter().map(|channel| channel[scored.clone()].to_vec()).collect();
        let decision = self.similarity.decide_same_sound(&window, sample_rate_hz, &audio.positions_m);
        #[cfg(test)]
        {
            self.last_decision = Some(decision);
        }
        if decision.same_sound {
            audio.candidates.clear();
            return Ok(candidate.opened);
        }
        let heard_everywhere_sample = candidate.end_sample as f64 + audio.hold_seconds * sample_rate_hz;
        if audio.end_sample() as f64 >= heard_everywhere_sample {
            audio.candidates.remove(0);
        }
        Err(if decision.live_channel_count < 2 {
            TriggerRejectionReason::FewerThanTwoLiveMicrophones
        } else {
            TriggerRejectionReason::DifferentSounds
        })
    }

    pub(crate) fn forget_node(&mut self, node_id: &str) {
        self.audio_by_node.remove(node_id);
    }
}

#[cfg(test)]
#[path = "dsp_same_sound_gate_tests.rs"]
mod dsp_same_sound_gate_tests;
#[cfg(test)]
#[path = "dsp_same_sound_gate_noise_replay_tests.rs"]
mod dsp_same_sound_gate_noise_replay_tests;
