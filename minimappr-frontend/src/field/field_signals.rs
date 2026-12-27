//! Reactive state of the Field PWA page (capture, classifier, relay).
//! Accepted calls are listed in `results` and mirrored to the shared
//! `AppState` feed through the local shim.

use std::collections::VecDeque;

use leptos::prelude::{RwSignal, Set, Update, WithUntracked};

use super::browser_bindings::{BirdnetLoadReport, NegotiatedCaptureSettings};
use super::field_configuration::RELAY_MESSAGE_LOG_CAPACITY;
use super::field_results::FieldResultList;
use super::group_coverage::GroupMembers;
use super::join_code_state::JoinCodeState;
use super::phone_names::PhoneNumbers;
use super::session_notice::UnsentSounds;
use super::session_phase::SessionPhase;

/// Why calls are not being identified now.
#[derive(Debug, Clone, PartialEq)]
pub enum IdentificationProblem {
    ModelUnavailable(String),
    InferenceFailed(String),
}

impl IdentificationProblem {
    pub fn text(&self) -> String {
        match self {
            Self::ModelUnavailable(error) => {
                format!("Model unavailable: {error}. This phone cannot identify sounds. Sounds from other phones are still listed.")
            }
            Self::InferenceFailed(error) => {
                format!("Inference failed: {error}. The last sound was not identified. The next one is tried again.")
            }
        }
    }
}

/// The classifier's best answer for the last window, whatever its score. Only
/// for Diagnostics: it may be below the reporting threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct LatestClassification {
    pub common_name: String,
    pub scientific_name: String,
    pub score: f32,
    pub inference_milliseconds: f64,
    pub window_first_device_sample_index: u64,
}

#[derive(Clone, Copy)]
pub struct FieldSignals {
    pub capture_status: RwSignal<String>,
    /// Why the last tap on Start did not open the microphone.
    pub microphone_failure: RwSignal<Option<String>>,
    pub capture_running: RwSignal<bool>,
    /// Between a tap on Start or Stop and its end.
    pub capture_changing: RwSignal<bool>,
    /// Counts up at each Start; 0 before the first.
    pub listening_run: RwSignal<u32>,
    pub results: RwSignal<FieldResultList>,
    pub capture_settings: RwSignal<Option<NegotiatedCaptureSettings>>,
    pub capture_route_change_count: RwSignal<u32>,
    pub stage1_trigger_count: RwSignal<u64>,
    pub stage1_onset_count: RwSignal<u64>,
    pub stage1_trigger_open: RwSignal<bool>,
    pub stage1_last_contrast_db: RwSignal<f64>,
    pub capture_gap_count: RwSignal<u64>,
    pub windows_dropped_count: RwSignal<u64>,
    pub birdnet_status: RwSignal<String>,
    pub birdnet_load_report: RwSignal<Option<BirdnetLoadReport>>,
    pub birdnet_label_count: RwSignal<Option<u32>>,
    pub identification_problem: RwSignal<Option<IdentificationProblem>>,
    pub model_loading: RwSignal<bool>,
    pub slow_model_load: RwSignal<Option<String>>,
    pub latest_classification: RwSignal<Option<LatestClassification>>,
    pub classification_count: RwSignal<u64>,
    pub last_clip_bytes: RwSignal<Option<usize>>,
    pub session_phase: RwSignal<SessionPhase>,
    pub group_members: RwSignal<GroupMembers>,
    pub join_code: RwSignal<JoinCodeState>,
    pub phone_numbers: RwSignal<PhoneNumbers>,
    pub unsent_sounds: RwSignal<UnsentSounds>,
    pub relay_message_log: RwSignal<VecDeque<String>>,
    pub relay_sealed_messages_received: RwSignal<u64>,
}

impl FieldSignals {
    pub fn new() -> Self {
        Self {
            capture_status: RwSignal::new("Microphone off".to_string()),
            microphone_failure: RwSignal::new(None),
            capture_running: RwSignal::new(false),
            capture_changing: RwSignal::new(false),
            listening_run: RwSignal::new(0),
            results: RwSignal::new(FieldResultList::default()),
            capture_settings: RwSignal::new(None),
            capture_route_change_count: RwSignal::new(0),
            stage1_trigger_count: RwSignal::new(0),
            stage1_onset_count: RwSignal::new(0),
            stage1_trigger_open: RwSignal::new(false),
            stage1_last_contrast_db: RwSignal::new(0.0),
            capture_gap_count: RwSignal::new(0),
            windows_dropped_count: RwSignal::new(0),
            birdnet_status: RwSignal::new("Model not loaded".to_string()),
            birdnet_load_report: RwSignal::new(None),
            birdnet_label_count: RwSignal::new(None),
            identification_problem: RwSignal::new(None),
            model_loading: RwSignal::new(false),
            slow_model_load: RwSignal::new(None),
            latest_classification: RwSignal::new(None),
            classification_count: RwSignal::new(0),
            last_clip_bytes: RwSignal::new(None),
            session_phase: RwSignal::new(SessionPhase::default()),
            group_members: RwSignal::new(GroupMembers::default()),
            join_code: RwSignal::new(JoinCodeState::default()),
            phone_numbers: RwSignal::new(PhoneNumbers::default()),
            unsent_sounds: RwSignal::new(UnsentSounds::default()),
            relay_message_log: RwSignal::new(VecDeque::new()),
            relay_sealed_messages_received: RwSignal::new(0),
        }
    }

    /// Only for the listening run it happened in; a missing model stays.
    pub fn clear_inference_problem(&self) {
        let inference_failed =
            self.identification_problem.with_untracked(|problem| matches!(problem, Some(IdentificationProblem::InferenceFailed(_))));
        if inference_failed {
            self.identification_problem.set(None);
        }
    }

    pub fn log_relay(&self, line: String) {
        self.relay_message_log.update(|log| {
            log.push_front(line);
            log.truncate(RELAY_MESSAGE_LOG_CAPACITY);
        });
    }
}
