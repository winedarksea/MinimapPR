use super::*;
use crate::protocol::session_settings_messages::{SessionRegion, SessionSettings};
use crate::protocol::NodeId;

pub(in crate::mesh) const VAGRANT: u32 = 2;
const ROBIN: u32 = 1;

pub(in crate::mesh) fn report(label_id: u32, score: f32, regionally_unlikely: bool) -> FieldMessage {
    FieldMessage::DetectionEvent(DetectionEvent {
        node_id: NodeId(1),
        local_sequence: 1,
        window_first_device_sample_index: 0,
        window_sample_count: 1,
        classifier_model_id: 3,
        species_scores: vec![SpeciesScore { label_id, score }],
        stage1_contrast_db: 0.0,
        stage1_active_band: None,
        anchor_onset_device_sample_index: None,
        onset_device_sample_indices: None,
        regionally_unlikely,
    })
}

fn settings(region: Option<SessionRegion>) -> FieldMessage {
    let chirp = crate::mesh::session_settings_application::session_chirp_settings_from_scheduler(&Default::default(), 20.0).unwrap();
    FieldMessage::SessionSettings(SessionSettings { settings_epoch: 1, chirp, reportable_sound_categories: Vec::new(), classifier_members: Vec::new(), region })
}

pub(in crate::mesh) fn shared_region() -> FieldMessage {
    settings(Some(SessionRegion { latitude_degrees: 45.0, longitude_degrees: -93.0, birdnet_week: 45 }))
}

#[test]
fn a_mark_speaks_for_its_label_and_only_the_score_decides_the_rest() {
    let mut labels = RegionallyUncertainLabels::default();
    labels.observe_logged_record(&shared_region());
    assert!(labels.observe_logged_record(&report(VAGRANT, 0.9, true)));
    assert!(!labels.observe_logged_record(&report(VAGRANT, 0.4, true)), "already known");
    assert!(labels.is_uncertain_label(VAGRANT, 0.69) && !labels.is_uncertain_label(VAGRANT, 0.7));
    assert!(!labels.is_uncertain_label(ROBIN, 0.3));
    labels.observe_logged_record(&report(VAGRANT, 0.4, false));
    assert!(labels.is_unlikely_label(VAGRANT), "a report without the mark takes none away");
}

#[test]
fn a_new_own_list_keeps_the_marks_of_others_and_withdrawing_the_region_ends_them() {
    let mut labels = RegionallyUncertainLabels::default();
    labels.observe_logged_record(&shared_region());
    labels.observe_logged_record(&report(VAGRANT, 0.4, true));
    labels = labels.with_own_labels_of(RegionallyUncertainLabels::new([ROBIN], 0.7));
    assert!(labels.is_unlikely_label(VAGRANT) && labels.is_unlikely_label(ROBIN));
    assert!(labels.observe_logged_record(&settings(None)));
    assert!(!labels.is_unlikely_label(VAGRANT));
    assert!(!labels.observe_logged_record(&report(VAGRANT, 0.4, true)), "a late mark after the switch went off");
}
