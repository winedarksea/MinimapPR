//! Checks a peer's `DetectionEvent` before it is shown. Everything in it was
//! written by another device, so nothing is taken on trust.

use minimappr_core::classifier_chain::decode_session_label_id;
use minimappr_core::protocol::detection_messages::DetectionEvent;

use super::field_configuration::{
    is_reportable_score, BIRDNET_V3_CLASSIFIER_MODEL_ID, MAXIMUM_RECEIVED_SPECIES_SCORES,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckedPeerCall {
    pub label_row: u32,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerDetectionRefusal {
    NamesAnotherSender,
    EmptyWindow,
    NoScores,
    TooManyScores,
    ScoreOutOfRange,
    ClassifierNotKnownHere,
    LabelNotKnownHere,
    BelowReportThreshold,
}

impl PeerDetectionRefusal {
    pub fn text(self) -> &'static str {
        match self {
            Self::NamesAnotherSender => "it names another sender",
            Self::EmptyWindow => "it covers no audio",
            Self::NoScores => "it has no scores",
            Self::TooManyScores => "it has too many scores",
            Self::ScoreOutOfRange => "a score is not between 0 and 1",
            Self::ClassifierNotKnownHere => "this page does not know its classifier",
            Self::LabelNotKnownHere => "this page does not know its label",
            Self::BelowReportThreshold => "its score is below the reporting threshold",
        }
    }
}

/// `label_count` is `None` until the label table has loaded.
pub fn check_peer_detection(
    sender_peer_id: u32,
    detection: &DetectionEvent,
    label_count: Option<u32>,
) -> Result<CheckedPeerCall, PeerDetectionRefusal> {
    if detection.node_id.0 != sender_peer_id {
        return Err(PeerDetectionRefusal::NamesAnotherSender);
    }
    if detection.window_sample_count == 0 {
        return Err(PeerDetectionRefusal::EmptyWindow);
    }
    if detection.species_scores.len() > MAXIMUM_RECEIVED_SPECIES_SCORES {
        return Err(PeerDetectionRefusal::TooManyScores);
    }
    // Before picking the best: a NaN would win or lose the comparison silently.
    if !detection.species_scores.iter().all(|species| (0.0..=1.0).contains(&species.score)) {
        return Err(PeerDetectionRefusal::ScoreOutOfRange);
    }
    let best = detection
        .species_scores
        .iter()
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .ok_or(PeerDetectionRefusal::NoScores)?;
    if detection.classifier_model_id != BIRDNET_V3_CLASSIFIER_MODEL_ID {
        return Err(PeerDetectionRefusal::ClassifierNotKnownHere);
    }
    let label = decode_session_label_id(best.label_id).map_err(|_| PeerDetectionRefusal::LabelNotKnownHere)?;
    if label.classifier_model_id != BIRDNET_V3_CLASSIFIER_MODEL_ID || label_count.is_some_and(|count| label.row >= count) {
        return Err(PeerDetectionRefusal::LabelNotKnownHere);
    }
    if !is_reportable_score(best.score) {
        return Err(PeerDetectionRefusal::BelowReportThreshold);
    }
    Ok(CheckedPeerCall { label_row: label.row, score: best.score })
}

#[cfg(test)]
mod tests {
    use minimappr_core::protocol::wire_codes::SpeciesScore;
    use minimappr_core::protocol::NodeId;

    use super::*;

    const SENDER: u32 = 9;
    const LABEL_COUNT: Option<u32> = Some(500);

    fn detection(scores: &[(u32, f32)]) -> DetectionEvent {
        DetectionEvent {
            node_id: NodeId(SENDER),
            local_sequence: 1,
            window_first_device_sample_index: 48_000,
            window_sample_count: 144_000,
            classifier_model_id: BIRDNET_V3_CLASSIFIER_MODEL_ID,
            species_scores: scores.iter().map(|&(label_id, score)| SpeciesScore { label_id, score }).collect(),
            stage1_contrast_db: 12.0,
            stage1_active_band: None,
            anchor_onset_device_sample_index: None,
            onset_device_sample_indices: None,
            regionally_unlikely_in: None,
        }
    }

    fn refusal(detection: &DetectionEvent) -> PeerDetectionRefusal {
        check_peer_detection(SENDER, detection, LABEL_COUNT).unwrap_err()
    }

    #[test]
    fn the_best_score_names_the_call() {
        let checked = check_peer_detection(SENDER, &detection(&[(1, 0.2), (42, 0.6)]), LABEL_COUNT);
        assert_eq!(checked, Ok(CheckedPeerCall { label_row: 42, score: 0.6 }));
    }

    #[test]
    fn scores_no_classifier_can_give_are_refused() {
        for score in [7.5, -0.1, f32::NAN, f32::INFINITY] {
            assert_eq!(refusal(&detection(&[(1, 0.6), (2, score)])), PeerDetectionRefusal::ScoreOutOfRange);
        }
        assert_eq!(refusal(&detection(&[])), PeerDetectionRefusal::NoScores);
        assert_eq!(refusal(&detection(&vec![(1, 0.6); MAXIMUM_RECEIVED_SPECIES_SCORES + 1])), PeerDetectionRefusal::TooManyScores);
    }

    #[test]
    fn labels_outside_the_table_are_refused() {
        let other_model_label = (1 << 24) | 5;
        for label_id in [500, 99_999_999, u32::MAX, other_model_label] {
            assert_eq!(refusal(&detection(&[(label_id, 0.6)])), PeerDetectionRefusal::LabelNotKnownHere);
        }
    }

    #[test]
    fn a_wrong_sender_window_or_classifier_is_refused() {
        let good = detection(&[(1, 0.6)]);
        assert_eq!(refusal(&DetectionEvent { node_id: NodeId(SENDER + 1), ..good.clone() }), PeerDetectionRefusal::NamesAnotherSender);
        assert_eq!(refusal(&DetectionEvent { window_sample_count: 0, ..good.clone() }), PeerDetectionRefusal::EmptyWindow);
        assert_eq!(refusal(&DetectionEvent { classifier_model_id: 99, ..good }), PeerDetectionRefusal::ClassifierNotKnownHere);
    }

    #[test]
    fn the_report_threshold_is_the_same_as_for_calls_heard_here() {
        assert_eq!(refusal(&detection(&[(1, 0.10)])), PeerDetectionRefusal::BelowReportThreshold);
        assert!(check_peer_detection(SENDER, &detection(&[(1, 0.25)]), LABEL_COUNT).is_ok());
    }
}
