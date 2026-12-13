//! Per-source rescoring for the host's attribution (package 10, additive to
//! FFI surface 8). The host asks the phone that hears a source most clearly
//! to score one classifier window as heard and with the other sources'
//! onsets noise-filled (`LocoOcclusionRequest`). The device hands the request
//! out as `FieldDeviceAction::RescoreSourceWindow`; the shell's classifier
//! thread (never the capture thread) fetches both copies with
//! `rescore_window_pcm_le_f32_for_model`, runs the species model on each and
//! answers with `report_window_rescore` (or `report_window_rescore_failed`).

use std::ops::Range;

use minimappr_core::classifier_chain::FieldPhoneClassifierBackend;
use minimappr_core::mesh::node_state_machine::NodeInput;
use minimappr_core::mesh::node_window_rescore::failed_rescore;
use minimappr_core::protocol::detection_messages::{LocoOcclusionRequest, LocoRescoredSpecies};
use minimappr_core::protocol::wire_codes::{RescoreOutcomeCode, SpeciesScore};
use minimappr_core::stage1::noise_fill::{blank_span_with_noise_fill, DeterministicNoiseSource, DEFAULT_NOISE_FILL_CONFIGURATION};

use crate::error::FieldFfiError;
use crate::mesh_device::{FieldDeviceAction, FieldMeshDevice};
use crate::mesh_device_classification::{little_endian_f32_bytes, validate_label_space, FieldSpeciesScore};

/// A span of this phone's device samples (48 kHz).
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FieldDeviceSampleSpan {
    pub first_device_sample_index: u64,
    pub sample_count: u32,
}

/// Both copies of a rescore window as model input (little-endian f32).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldRescoreWindowPcm {
    pub unmasked_pcm_le_f32: Vec<u8>,
    /// Empty when the request masks nothing.
    pub masked_pcm_le_f32: Vec<u8>,
    /// Share of the window the spans covered.
    pub masked_fraction: f32,
}

/// Why a rescore could not be scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldRescoreFailure {
    WindowNotBuffered,
    ModelUnavailable,
    /// The classifier's rescore queue was full.
    Busy,
}

impl From<FieldRescoreFailure> for RescoreOutcomeCode {
    fn from(failure: FieldRescoreFailure) -> Self {
        match failure {
            FieldRescoreFailure::WindowNotBuffered => Self::WindowNotBuffered,
            FieldRescoreFailure::ModelUnavailable => Self::ModelUnavailable,
            FieldRescoreFailure::Busy => Self::Busy,
        }
    }
}

pub(crate) fn rescore_source_window_action(request: LocoOcclusionRequest) -> FieldDeviceAction {
    FieldDeviceAction::RescoreSourceWindow {
        request_id: request.request_id,
        classifier_model_id: request.classifier_model_id,
        first_device_sample_index: request.window_first_device_sample_index,
        sample_count: request.window_sample_count,
        masked_spans: request
            .masked_spans
            .iter()
            .map(|span| FieldDeviceSampleSpan { first_device_sample_index: span.first_device_sample_index, sample_count: span.sample_count })
            .collect(),
    }
}

/// The spans as index ranges into the window, clipped, sorted and merged.
fn window_ranges(first_device_sample_index: u64, sample_count: u32, spans: &[FieldDeviceSampleSpan]) -> Vec<Range<usize>> {
    let window_end = first_device_sample_index + u64::from(sample_count);
    let mut ranges: Vec<Range<usize>> = spans
        .iter()
        .filter_map(|span| {
            let start = span.first_device_sample_index.max(first_device_sample_index);
            let end = span.first_device_sample_index.saturating_add(u64::from(span.sample_count)).min(window_end);
            (end > start).then(|| (start - first_device_sample_index) as usize..(end - first_device_sample_index) as usize)
        })
        .collect();
    ranges.sort_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

/// `window` with `ranges` noise-filled at the Stage-1 floor; deterministic per request.
pub(crate) fn noise_filled_copy(window: &[f32], ranges: &[Range<usize>], noise_floor_rms: f32, request_id: u32) -> Vec<f32> {
    let mut masked = window.to_vec();
    let mut noise = DeterministicNoiseSource::from_seed(u64::from(request_id));
    for range in ranges {
        blank_span_with_noise_fill(&mut masked, range.clone(), noise_floor_rms, &DEFAULT_NOISE_FILL_CONFIGURATION, &mut noise);
    }
    masked
}

fn wire_scores(scores: &[FieldSpeciesScore]) -> Vec<SpeciesScore> {
    let mut wire: Vec<SpeciesScore> = scores.iter().map(|score| SpeciesScore { label_id: score.label_id, score: score.score }).collect();
    wire.sort_by(|a, b| b.score.total_cmp(&a.score));
    wire
}

#[uniffi::export]
impl FieldMeshDevice {
    /// Both copies of a `RescoreSourceWindow` as the species model's input:
    /// as heard, and with `masked_spans` noise-filled at the Stage-1 noise
    /// floor. Species models only (BirdNET, 3). Errors when the window is
    /// no longer wholly buffered. Copies under the lock; fills and resamples
    /// on the caller.
    pub fn rescore_window_pcm_le_f32_for_model(
        &self,
        request_id: u32,
        first_device_sample_index: u64,
        sample_count: u32,
        classifier_model_id: u16,
        masked_spans: Vec<FieldDeviceSampleSpan>,
    ) -> Result<FieldRescoreWindowPcm, FieldFfiError> {
        let backend = FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id)
            .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        if backend != FieldPhoneClassifierBackend::Birdnet {
            return Err(FieldFfiError::InvalidArgument { detail: format!("model {classifier_model_id} does not name species: no rescore") });
        }
        let (window, resampler, noise_floor_rms) = {
            let state = self.lock();
            let window = state.buffer.copy_window_as_f32(first_device_sample_index, sample_count as usize).ok_or_else(|| FieldFfiError::InvalidArgument {
                detail: format!("rescore window {first_device_sample_index}+{sample_count} not buffered"),
            })?;
            (window, state.classification.resampler.clone(), state.buffer.noise_fill_rms())
        };
        let ranges = window_ranges(first_device_sample_index, sample_count, &masked_spans);
        let masked_samples: usize = ranges.iter().map(|range| range.len()).sum();
        let masked_pcm_le_f32 = if ranges.is_empty() {
            Vec::new()
        } else {
            let noise_floor_rms = noise_floor_rms
                .ok_or_else(|| FieldFfiError::InvalidArgument { detail: "no stage-1 noise floor to fill the masked spans".into() })?;
            little_endian_f32_bytes(&resampler.resample(&noise_filled_copy(&window, &ranges, noise_floor_rms, request_id)))
        };
        Ok(FieldRescoreWindowPcm {
            unmasked_pcm_le_f32: little_endian_f32_bytes(&resampler.resample(&window)),
            masked_pcm_le_f32,
            masked_fraction: masked_samples as f32 / window.len().max(1) as f32,
        })
    }

    /// The species model's ranked scores for both copies (below the report
    /// gate too: LOCO compares a label before and after masking). Every
    /// label must be a session label id of `classifier_model_id`.
    pub fn report_window_rescore(
        &self,
        local_now_ns: i64,
        request_id: u32,
        unmasked_scores: Vec<FieldSpeciesScore>,
        masked_scores: Vec<FieldSpeciesScore>,
        masked_fraction: f32,
        classifier_model_id: u16,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let all_finite = unmasked_scores.iter().chain(&masked_scores).all(|score| score.score.is_finite()) && masked_fraction.is_finite();
        if !all_finite {
            return Err(FieldFfiError::InvalidArgument { detail: "rescore scores and fraction must be finite".into() });
        }
        validate_label_space(classifier_model_id, &unmasked_scores)?;
        validate_label_space(classifier_model_id, &masked_scores)?;
        let answer = LocoRescoredSpecies {
            unmasked_scores: wire_scores(&unmasked_scores),
            masked_scores: wire_scores(&masked_scores),
            masked_fraction,
            ..self.unscored_answer(request_id, RescoreOutcomeCode::Scored)
        };
        self.deliver_rescore(local_now_ns, answer)
    }

    /// The rescore could not run: the host stops waiting on it at once.
    pub fn report_window_rescore_failed(&self, local_now_ns: i64, request_id: u32, failure: FieldRescoreFailure) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        self.deliver_rescore(local_now_ns, self.unscored_answer(request_id, failure.into()))
    }
}

impl FieldMeshDevice {
    fn unscored_answer(&self, request_id: u32, outcome: RescoreOutcomeCode) -> LocoRescoredSpecies {
        let node_id = self.lock().node_id;
        let request = LocoOcclusionRequest {
            request_id,
            target_node_id: node_id,
            classifier_model_id: 0,
            window_first_device_sample_index: 0,
            window_sample_count: 0,
            masked_spans: Vec::new(),
        };
        failed_rescore(&request, outcome)
    }

    fn deliver_rescore(&self, local_now_ns: i64, answer: LocoRescoredSpecies) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let mut state = self.lock();
        let Some(session_ms) = state.session_ms(local_now_ns) else {
            return Err(FieldFfiError::NotInSession { detail: "session clock not aligned".into() });
        };
        if state.node.is_none() {
            return Err(FieldFfiError::NotInSession { detail: "no node yet (joining)".into() });
        }
        let node_actions = state.step_node(session_ms, NodeInput::WindowRescored(answer));
        Ok(state.apply_actions(session_ms, node_actions, Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_copy_differs_only_inside_the_spans() {
        let window: Vec<f32> = (0..4_800).map(|index| (index as f32 * 0.01).sin() * 0.5).collect();
        let spans = [
            FieldDeviceSampleSpan { first_device_sample_index: 1_000 + 900, sample_count: 400 },
            FieldDeviceSampleSpan { first_device_sample_index: 1_000 + 1_200, sample_count: 400 },
            FieldDeviceSampleSpan { first_device_sample_index: 1_000 + 4_700, sample_count: 1_000 },
        ];
        let ranges = window_ranges(1_000, 4_800, &spans);
        assert_eq!(ranges, vec![900..1_600, 4_700..4_800], "overlaps merge, the tail is clipped");
        let masked = noise_filled_copy(&window, &ranges, 1e-3, 7);
        for (index, (before, after)) in window.iter().zip(&masked).enumerate() {
            let inside = ranges.iter().any(|range| range.contains(&index));
            if !inside {
                assert_eq!(before, after, "sample {index} outside every span changed");
            }
        }
        let changed = window.iter().zip(&masked).filter(|(before, after)| before != after).count();
        assert!(changed > 700, "the spans were filled ({changed} samples changed)");
        assert_eq!(masked, noise_filled_copy(&window, &ranges, 1e-3, 7), "deterministic per request");
    }
}
