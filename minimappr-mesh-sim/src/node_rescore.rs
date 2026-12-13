//! A simulated phone answering the host's rescore request
//! (`ClassifierPlacement::NodeRescore`, package 10): the classifier stand-in
//! on the calls its window held, once as heard and once with every call whose
//! onset falls inside a requested span removed (the noise fill). The answer
//! comes from this device's truth, as a phone's would from its own audio.

use minimappr_core::onset_clustering::attribution_decision::ClassifierAnswer;
use minimappr_core::protocol::detection_messages::{LocoOcclusionRequest, LocoRescoredSpecies};
use minimappr_core::protocol::wire_codes::{RescoreOutcomeCode, SpeciesScore};

use crate::acoustic_world::AcousticWorld;
use crate::audio_clip_localizer::truth_arrivals;
use crate::synthetic_clip::SyntheticArrival;
use crate::synthetic_clusters::classify_arrivals_masked_by;

fn wire_scores(answer: Option<&(ClassifierAnswer, f64)>) -> Vec<SpeciesScore> {
    answer
        .map(|(answer, _)| answer.scores.iter().filter_map(|(label, score)| Some(SpeciesScore { label_id: label.parse().ok()?, score: *score as f32 })).collect())
        .unwrap_or_default()
}

pub fn rescore_from_truth(world: &AcousticWorld, device: usize, request: &LocoOcclusionRequest) -> LocoRescoredSpecies {
    let truth = &world.devices[device];
    let first = request.window_first_device_sample_index as f64;
    let start_s = truth.true_time_of_sample(first);
    let end_s = truth.true_time_of_sample(first + f64::from(request.window_sample_count));
    let arrivals = truth_arrivals(world, device, start_s, end_s);
    let detection_snr_db = world.config.classifier_detection_snr_db;
    let in_masked_span = |arrival: &SyntheticArrival| {
        request.masked_spans.iter().any(|span| {
            let span_first = span.first_device_sample_index as f64;
            (span_first..span_first + f64::from(span.sample_count)).contains(&arrival.arrival_device_sample)
        })
    };
    let unmasked = classify_arrivals_masked_by(&arrivals, detection_snr_db, |_| false);
    let masked = (!request.masked_spans.is_empty()).then(|| classify_arrivals_masked_by(&arrivals, detection_snr_db, in_masked_span)).flatten();
    LocoRescoredSpecies {
        request_id: request.request_id,
        node_id: request.target_node_id,
        outcome: RescoreOutcomeCode::Scored,
        unmasked_scores: wire_scores(unmasked.as_ref()),
        masked_scores: wire_scores(masked.as_ref()),
        masked_fraction: masked.as_ref().map_or(0.0, |(_, fraction)| *fraction as f32),
    }
}

/// A phone whose classifier queue is full: it refuses the rescore at once.
pub fn busy_answer(request: &LocoOcclusionRequest) -> LocoRescoredSpecies {
    LocoRescoredSpecies {
        request_id: request.request_id,
        node_id: request.target_node_id,
        outcome: RescoreOutcomeCode::Busy,
        unmasked_scores: Vec::new(),
        masked_scores: Vec::new(),
        masked_fraction: 0.0,
    }
}
