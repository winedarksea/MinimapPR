//! The shared fixture (tests/fixtures/classifier_chain/), also checked by
//! tests/test_field_phone_classifier_chain_fixture.py against the Python
//! routing parser, DroneHeadClassifier and apply_bounded_rms_gain.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use super::*;

const FIELD_PHONE_CHAIN_JSON: &str = include_str!("../../../tests/fixtures/classifier_chain/field_phone_chain_v1.json");
const DECISION_VECTORS_JSON: &str =
    include_str!("../../../tests/fixtures/classifier_chain/classifier_chain_decision_vectors_v1.json");

#[derive(Deserialize)]
struct DecisionVectors {
    classifier_model_ids: BTreeMap<String, u16>,
    session_label_ids: Vec<SessionLabelIdCase>,
    routing_validation_cases: Vec<RoutingValidationCase>,
    embedding_head_frame_vote_cases: Vec<FrameVoteCase>,
    yamnet_bounded_rms_gain_profile: GainProfile,
    yamnet_bounded_rms_gain_cases: Vec<GainCase>,
}

#[derive(Deserialize)]
struct SessionLabelIdCase {
    classifier_model_id: u16,
    row: u32,
    label_id: u32,
}

#[derive(Deserialize)]
struct RoutingValidationCase {
    name: String,
    document: Value,
    accepted: bool,
}

#[derive(Deserialize)]
struct FrameVoteConfig {
    min_confidence: f64,
    min_frame_fraction: f64,
    ambient_margin: f64,
    min_mean_confidence: f64,
    /// Absent in cases from before plan 3E: the backend default.
    #[serde(default = "default_min_winning_frame_count")]
    min_winning_frame_count: u32,
}

fn default_min_winning_frame_count() -> u32 {
    EmbeddingHeadClipDecisionConfig::default().min_winning_frame_count
}

#[derive(Deserialize)]
struct FrameVoteCase {
    name: String,
    labels: Vec<String>,
    negative_label: Option<String>,
    config: FrameVoteConfig,
    frame_probabilities: Vec<Vec<f32>>,
    expected_label: String,
    expected_confidence: f64,
    expected_frame_fractions: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct GainProfile {
    mean_center: bool,
    target_rms_dbfs: f64,
    max_gain_db: f64,
    peak_ceiling_dbfs: f64,
    boost_only: bool,
}

#[derive(Deserialize)]
struct GainCase {
    name: String,
    input: Vec<f32>,
    expected_applied_gain_db: f64,
    expected_output: Vec<f32>,
}

fn decision_vectors() -> DecisionVectors {
    serde_json::from_str(DECISION_VECTORS_JSON).expect("decision vectors parse")
}

#[test]
fn default_field_phone_chain_json_equals_the_shared_fixture() {
    let produced: Value = serde_json::from_str(&default_field_phone_classifier_chain_json()).unwrap();
    let fixture: Value = serde_json::from_str(FIELD_PHONE_CHAIN_JSON).unwrap();
    assert_eq!(produced, fixture);
    let parsed = FieldPhoneClassifierChain::from_json(FIELD_PHONE_CHAIN_JSON).unwrap();
    assert_eq!(parsed, FieldPhoneClassifierChain::default_chain());
}

#[test]
fn routing_validation_accepts_and_rejects_the_same_documents_as_python() {
    for case in decision_vectors().routing_validation_cases {
        let result = parse_classifier_routing_document(&case.document.to_string());
        assert_eq!(result.is_ok(), case.accepted, "{}: {result:?}", case.name);
    }
}

#[test]
fn classifier_model_ids_and_session_label_ids_match_the_fixture() {
    let vectors = decision_vectors();
    for backend in FieldPhoneClassifierBackend::ALL {
        assert_eq!(vectors.classifier_model_ids[backend.backend_name()], backend.classifier_model_id());
    }
    for case in vectors.session_label_ids {
        assert_eq!(session_label_id(case.classifier_model_id, case.row).unwrap(), case.label_id);
        let decoded = decode_session_label_id(case.label_id).unwrap();
        assert_eq!((decoded.classifier_model_id, decoded.row), (case.classifier_model_id, case.row));
    }
}

#[test]
fn embedding_head_frame_vote_matches_drone_head_classifier() {
    for case in decision_vectors().embedding_head_frame_vote_cases {
        let labels = EmbeddingHeadLabelSet::resolve(case.labels.clone(), case.negative_label.as_deref()).unwrap();
        let config = EmbeddingHeadClipDecisionConfig {
            min_confidence: case.config.min_confidence,
            min_frame_fraction: case.config.min_frame_fraction,
            ambient_margin: case.config.ambient_margin,
            min_mean_confidence: case.config.min_mean_confidence,
            min_winning_frame_count: case.config.min_winning_frame_count,
        };
        let flat: Vec<f32> = case.frame_probabilities.concat();
        let decision = embedding_head_clip_decision(&flat, &labels, &config).unwrap();
        assert_eq!(decision.label, case.expected_label, "{}", case.name);
        assert_eq!(decision.confidence, case.expected_confidence, "{}", case.name);
        for (label, expected_fraction) in &case.expected_frame_fractions {
            let index = case.labels.iter().position(|candidate| candidate == label).unwrap();
            assert_eq!(decision.frame_fractions[index], Some(*expected_fraction), "{} {label}", case.name);
        }
        assert_eq!(decision.frame_fractions[labels.negative_index], None, "{}", case.name);
    }
}

#[test]
fn yamnet_gain_profile_equals_the_server_profile_in_the_fixture() {
    let profile = decision_vectors().yamnet_bounded_rms_gain_profile;
    let config = BoundedRmsGainConfig::yamnet_server_profile();
    assert_eq!(config.target_rms_dbfs, profile.target_rms_dbfs);
    assert_eq!(config.max_gain_db, profile.max_gain_db);
    assert_eq!(config.peak_ceiling_dbfs, profile.peak_ceiling_dbfs);
    assert_eq!(config.mean_center, profile.mean_center);
    assert_eq!(config.boost_only, profile.boost_only);
}

#[test]
fn bounded_rms_gain_matches_the_levels_module() {
    // Mean centring sums in f64 here and pairwise f32 in numpy: outputs may
    // differ by an ulp-scale amount, gains agree far tighter than any audible step.
    const OUTPUT_TOLERANCE: f32 = 1e-6;
    const GAIN_DB_TOLERANCE: f64 = 1e-6;
    let config = BoundedRmsGainConfig::yamnet_server_profile();
    for case in decision_vectors().yamnet_bounded_rms_gain_cases {
        let mut samples = case.input.clone();
        let report = apply_bounded_rms_gain(&mut samples, &config).unwrap();
        let applied_gain_db = 20.0 * report.applied_gain.max(1e-12).log10();
        assert!(
            (applied_gain_db - case.expected_applied_gain_db).abs() < GAIN_DB_TOLERANCE,
            "{}: {applied_gain_db} vs {}",
            case.name,
            case.expected_applied_gain_db
        );
        for (actual, expected) in samples.iter().zip(&case.expected_output) {
            assert!((actual - expected).abs() <= OUTPUT_TOLERANCE, "{}: {actual} vs {expected}", case.name);
        }
    }
}
