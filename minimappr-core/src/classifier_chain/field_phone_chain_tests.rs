use super::field_phone_chain_defaults::{BIRDNET_MEMBER_ID, DRONE_HEAD_MEMBER_ID, YAMNET_MEMBER_ID};
use super::*;

fn member<'a>(members: &'a [FieldPhoneChainMember], member_id: &str) -> &'a FieldPhoneChainMember {
    members.iter().find(|member| member.member_id == member_id).unwrap()
}

#[test]
fn default_chain_runs_birdnet_at_the_phone_threshold_only() {
    let chain = FieldPhoneClassifierChain::default_chain();
    let enabled = chain.enabled_members();
    assert_eq!(enabled.len(), 1);
    assert_eq!(enabled[0].member_id, BIRDNET_MEMBER_ID);
    assert_eq!(enabled[0].classifier_model_id, BIRDNET_CLASSIFIER_MODEL_ID);
    assert_eq!(enabled[0].min_confidence, 0.25);
    // The member spec keeps the server's 0.40; only field_phone overrides it.
    assert_eq!(chain.document().classifiers[BIRDNET_MEMBER_ID].min_confidence, 0.40);
    assert_eq!(chain.enabled_classifier_model_ids(), vec![BIRDNET_CLASSIFIER_MODEL_ID]);
}

#[test]
fn members_list_run_entries_followed_by_their_chain_stages() {
    let members = FieldPhoneClassifierChain::default_chain().members();
    let ids: Vec<&str> = members.iter().map(|member| member.member_id.as_str()).collect();
    assert_eq!(ids, [BIRDNET_MEMBER_ID, YAMNET_MEMBER_ID, DRONE_HEAD_MEMBER_ID]);
    let drone_head = member(&members, DRONE_HEAD_MEMBER_ID);
    assert_eq!(drone_head.parent_member_id.as_deref(), Some(YAMNET_MEMBER_ID));
    assert_eq!(drone_head.input, ChainMemberInput::Embedding);
    assert_eq!(drone_head.classifier_model_id, DRONE_HEAD_CLASSIFIER_MODEL_ID);
    assert!(!drone_head.switched_on && !drone_head.enabled);
}

#[test]
fn drone_head_needs_yamnet_switched_on_too() {
    let mut chain = FieldPhoneClassifierChain::default_chain();
    chain.set_member_enabled(DRONE_HEAD_MEMBER_ID, true).unwrap();
    let drone_head = member(&chain.members(), DRONE_HEAD_MEMBER_ID).clone();
    assert!(drone_head.switched_on && !drone_head.enabled);

    chain.set_member_enabled(YAMNET_MEMBER_ID, true).unwrap();
    let enabled_ids: Vec<String> = chain.enabled_members().into_iter().map(|member| member.member_id).collect();
    assert_eq!(enabled_ids, [BIRDNET_MEMBER_ID, YAMNET_MEMBER_ID, DRONE_HEAD_MEMBER_ID]);
    assert_eq!(
        chain.enabled_classifier_model_ids(),
        vec![BIRDNET_CLASSIFIER_MODEL_ID, YAMNET_CLASSIFIER_MODEL_ID, DRONE_HEAD_CLASSIFIER_MODEL_ID]
    );
}

#[test]
fn set_member_enabled_is_idempotent_and_survives_json() {
    let json = default_field_phone_classifier_chain_json();
    let once = set_chain_member_enabled_json(&json, BIRDNET_MEMBER_ID, false).unwrap();
    let twice = set_chain_member_enabled_json(&once, BIRDNET_MEMBER_ID, false).unwrap();
    assert_eq!(once, twice);
    let chain = FieldPhoneClassifierChain::from_json(&twice).unwrap();
    assert!(chain.enabled_members().is_empty());
    let disabled = &chain.document().contexts[CONTEXT_FIELD_PHONE].disabled_members;
    assert_eq!(disabled.iter().filter(|id| *id == BIRDNET_MEMBER_ID).count(), 1);
}

#[test]
fn unknown_member_and_missing_context_are_errors() {
    let mut chain = FieldPhoneClassifierChain::default_chain();
    assert_eq!(
        chain.set_member_enabled("stt", true),
        Err(ClassifierChainError::UnknownChainMember { member_id: "stt".to_string() })
    );
    let without_context = r#"{"version": 1, "classifiers": {"birdnet": {"backend": "birdnet"}}, "contexts": {}}"#;
    assert_eq!(FieldPhoneClassifierChain::from_json(without_context), Err(ClassifierChainError::MissingFieldPhoneContext));
    assert!(matches!(FieldPhoneClassifierChain::from_json("{"), Err(ClassifierChainError::MalformedJson { .. })));
}

#[test]
fn drone_head_clip_config_fills_unset_gates_with_backend_defaults() {
    let members = FieldPhoneClassifierChain::default_chain().members();
    let config = member(&members, DRONE_HEAD_MEMBER_ID).embedding_head_clip_decision_config();
    assert_eq!(
        config,
        EmbeddingHeadClipDecisionConfig {
            min_confidence: 0.5,
            min_frame_fraction: 0.2,
            ambient_margin: 0.0,
            min_mean_confidence: 0.0,
            min_winning_frame_count: 2,
        }
    );
}

#[test]
fn session_label_ids_reject_unknown_models_spaces_and_oversized_rows() {
    assert_eq!(session_label_id(BIRDNET_CLASSIFIER_MODEL_ID, 42), Ok(42));
    assert!(matches!(session_label_id(9, 0), Err(ClassifierChainError::UnknownClassifierModelId { .. })));
    assert!(matches!(
        session_label_id(YAMNET_CLASSIFIER_MODEL_ID, 1 << 24),
        Err(ClassifierChainError::LabelRowOutOfRange { .. })
    ));
    assert!(matches!(decode_session_label_id(7 << 24), Err(ClassifierChainError::UnknownLabelSpace { label_space: 7 })));
}

#[test]
fn bounded_rms_gain_rejects_non_finite_samples_and_passes_empty_windows() {
    let config = BoundedRmsGainConfig::default();
    assert!(apply_bounded_rms_gain(&mut [0.1, f32::NAN], &config).is_err());
    assert_eq!(apply_bounded_rms_gain(&mut [], &config).unwrap().applied_gain, 1.0);
}

#[test]
fn embedding_head_rejects_ragged_frames_and_single_labels() {
    let labels = EmbeddingHeadLabelSet::resolve(vec!["ambient".into(), "drone".into()], None).unwrap();
    let config = EmbeddingHeadClipDecisionConfig::default();
    assert!(embedding_head_clip_decision(&[0.5, 0.5, 0.1], &labels, &config).is_err());
    assert!(embedding_head_clip_decision(&[], &labels, &config).is_err());
    assert!(EmbeddingHeadLabelSet::resolve(vec!["drone".into()], None).is_err());
}

#[test]
fn member_min_confidence_edit_round_trips_and_rejects_out_of_range_values() {
    let edited_json = set_chain_member_min_confidence_json(&default_field_phone_classifier_chain_json(), "birdnet", 0.6)
        .expect("valid threshold edit");
    let edited_chain = FieldPhoneClassifierChain::from_json(&edited_json).expect("edited chain parses");
    let birdnet_member = edited_chain.members().into_iter().find(|member| member.member_id == "birdnet").expect("birdnet");
    assert!((birdnet_member.min_confidence - 0.6).abs() < 1e-12);
    assert!(set_chain_member_min_confidence_json(&edited_json, "birdnet", 1.5).is_err());
    assert!(matches!(
        set_chain_member_min_confidence_json(&edited_json, "no_such_member", 0.5),
        Err(ClassifierChainError::UnknownChainMember { .. })
    ));
}
