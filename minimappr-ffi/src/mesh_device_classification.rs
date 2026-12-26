//! On-phone classification seam of `FieldMeshDevice` (FFI surface v4; the
//! window's call onset and onset list since v5):
//!
//! 1. `push_capture_block` also runs the shared window scheduler
//!    (`minimappr_core::field_classification`, the PWA's own) and emits
//!    `FieldStage1Event::ClassificationWindowReady` with the rota duty
//!    (per model: `off_duty_classifier_model_ids`);
//! 2. the shell's classifier thread (never the capture thread) fetches the
//!    window as 32 kHz float PCM (`classification_window_pcm_le_f32`, 96 000
//!    samples for 3 s as little-endian bytes) and runs BirdNET; for YAMNet
//!    (v6) `classification_window_pcm_le_f32_for_model(.., 4)` gives 16 kHz
//!    input conditioned like the server's routed `yamnet` profile;
//! 3. `report_classification` hands the scores to the node as
//!    `NodeInput::ClassifierFired`, which becomes a `DetectionEvent` to the
//!    host (and, once logged, in every phone's session picture). v6: the
//!    report names its model; label ids are session label ids of that model.
//! 4. `report_classifier_model_load_failed` (v8): a declared model that
//!    failed to load leaves the phone's runnable list, which the heartbeat
//!    carries to the host so it re-deals that model's rota duty.

use minimappr_core::classifier_chain::{
    apply_bounded_rms_gain, decode_session_label_id, BoundedRmsGainConfig, FieldPhoneClassifierBackend,
};
use minimappr_core::field_classification::{
    ClassificationReportConfig, ClassificationWindowConfig, ClassificationWindowScheduler, WindowedSincResampler,
    BIRDNET_INPUT_SAMPLE_RATE_HZ,
};
use minimappr_core::mesh::node_state_machine::{LocalClassification, NodeInput};
use minimappr_core::protocol::wire_codes::{FrequencyBandHz, SpeciesScore};

use crate::error::FieldFfiError;
use crate::mesh_device::{DeviceState, FieldDeviceAction, FieldMeshDevice};
use crate::stage1_detector::FieldStage1Event;

/// YAMNet's waveform input rate (raw 16 kHz mono float, any length).
pub const YAMNET_INPUT_SAMPLE_RATE_HZ: u32 = 16_000;

/// One species score: `label_id` is a session label id
/// (`session_label_id(model, row)`; for BirdNET the V3 labels CSV row),
/// `score` in [0, 1].
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FieldSpeciesScore {
    pub label_id: u32,
    pub score: f32,
}

/// The window a classification belongs to, as `ClassificationWindowReady`
/// announced it (device clock, 48 kHz samples). The shell echoes every
/// field back unchanged: the onset fields are what the host matches phones
/// on and centres the call's clip at.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldClassificationWindow {
    pub first_device_sample_index: u64,
    pub sample_count: u32,
    pub stage1_contrast_db: f32,
    pub active_band_low_hz: f32,
    pub active_band_high_hz: f32,
    /// v5: `ClassificationWindowReady.anchor_onset_device_sample_index`.
    pub anchor_onset_device_sample_index: Option<u64>,
    /// v5: `ClassificationWindowReady.onset_device_sample_indices`.
    pub onset_device_sample_indices: Vec<u64>,
}

/// Scheduler, resampler and counters for the classification seam.
pub(crate) struct DeviceClassification {
    pub scheduler: ClassificationWindowScheduler,
    pub resampler: WindowedSincResampler,
    pub yamnet_resampler: WindowedSincResampler,
    /// The server's routed `yamnet` profile (what the drone head trained on).
    pub yamnet_conditioning: BoundedRmsGainConfig,
    pub report_config: ClassificationReportConfig,
    /// Buffer gap count already applied to the scheduler.
    pub observed_capture_gaps: u64,
    pub windows_announced: u64,
    pub classifications_reported: u64,
    /// Declared models that failed to load (`report_classifier_model_load_failed`):
    /// kept off the node's runnable list, also for a node created later.
    pub load_failed_classifier_model_ids: Vec<u16>,
}

impl DeviceClassification {
    pub fn new(capture_sample_rate_hz: u32) -> Self {
        Self {
            scheduler: ClassificationWindowScheduler::new(capture_sample_rate_hz, &ClassificationWindowConfig::default()),
            resampler: WindowedSincResampler::new(capture_sample_rate_hz, BIRDNET_INPUT_SAMPLE_RATE_HZ),
            yamnet_resampler: WindowedSincResampler::new(capture_sample_rate_hz, YAMNET_INPUT_SAMPLE_RATE_HZ),
            yamnet_conditioning: BoundedRmsGainConfig::yamnet_server_profile(),
            report_config: ClassificationReportConfig::default(),
            observed_capture_gaps: 0,
            windows_announced: 0,
            classifications_reported: 0,
            load_failed_classifier_model_ids: Vec::new(),
        }
    }
}

impl DeviceState {
    /// Buffer + Stage-1, then at most one due classification window.
    pub(crate) fn push_capture_block_scheduling_windows(&mut self, first_device_sample_index: u64, samples: &[i16]) -> Vec<FieldStage1Event> {
        let stage1_events = self.buffer.push_capture_block(first_device_sample_index, samples);
        if self.buffer.capture_gap_count() != self.classification.observed_capture_gaps {
            self.classification.observed_capture_gaps = self.buffer.capture_gap_count();
            self.classification.scheduler.on_capture_gap();
        }
        self.classification.scheduler.observe_stage1_events(&stage1_events);
        let mut events: Vec<FieldStage1Event> = stage1_events.into_iter().map(FieldStage1Event::from).collect();
        let due = self.classification.scheduler.take_due_window(
            self.buffer.first_buffered_device_sample_index(),
            self.buffer.next_device_sample_index(),
            self.buffer.stage1_trigger_is_open(),
        );
        if let Some(mut window) = due {
            let window_end = window.first_device_sample_index + window.sample_count as u64;
            let onsets = self.buffer.stage1_onsets_in_device_range(window.first_device_sample_index, window_end);
            self.classification.scheduler.attach_stage1_onsets(&mut window, &onsets);
            self.classification.windows_announced += 1;
            // No node yet (joiner before clock lock) means no rota: classify.
            let duty = self.node.as_ref().map(|node| node.classification_duty(window.first_device_sample_index));
            let (on_duty, off_duty_classifier_model_ids) =
                duty.map_or((true, Vec::new()), |duty| (duty.on_duty, duty.off_duty_classifier_model_ids));
            events.push(FieldStage1Event::ClassificationWindowReady {
                first_device_sample_index: window.first_device_sample_index,
                sample_count: window.sample_count as u32,
                stage1_contrast_db: window.stage1_contrast_db,
                active_band_low_hz: window.stage1_active_band_hz.0,
                active_band_high_hz: window.stage1_active_band_hz.1,
                on_duty,
                off_duty_classifier_model_ids,
                anchor_onset_device_sample_index: window.anchor_onset_device_sample_index,
                onset_device_sample_indices: window.onset_device_sample_indices,
            });
        }
        events
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// The window as BirdNET input: 48 kHz device samples resampled to 32 kHz
    /// float PCM in [-1, 1] (3 s → 96 000 samples). Errors when the window
    /// is no longer (or not yet) wholly in the rolling buffer. Kotlin sees a
    /// boxed `List<Float>`; shells use `classification_window_pcm_le_f32`.
    pub fn classification_window_pcm(&self, first_device_sample_index: u64, sample_count: u32) -> Result<Vec<f32>, FieldFfiError> {
        self.resampled_classification_window(first_device_sample_index, sample_count)
    }

    /// `classification_window_pcm` as little-endian f32 bytes (4 per sample):
    /// one `ByteArray` across uniffi instead of 96 000 boxed floats. Meant for
    /// the classifier thread (copy, resample and encode all run on the caller).
    pub fn classification_window_pcm_le_f32(&self, first_device_sample_index: u64, sample_count: u32) -> Result<Vec<u8>, FieldFfiError> {
        let samples = self.resampled_classification_window(first_device_sample_index, sample_count)?;
        Ok(little_endian_f32_bytes(&samples))
    }

    /// The window as `classifier_model_id`'s input, little-endian f32:
    /// BirdNET (3) exactly as `classification_window_pcm_le_f32`; YAMNet (4)
    /// resampled to 16 kHz, then the bounded RMS gain of the server's routed
    /// `yamnet` profile (mean-centre, -20 dBFS target, ≤ 32x, 0.98 peak,
    /// boost only). The drone head (5) reads YAMNet's embeddings, not audio.
    pub fn classification_window_pcm_le_f32_for_model(
        &self,
        first_device_sample_index: u64,
        sample_count: u32,
        classifier_model_id: u16,
    ) -> Result<Vec<u8>, FieldFfiError> {
        let backend = FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id)
            .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        match backend {
            FieldPhoneClassifierBackend::Birdnet => self.classification_window_pcm_le_f32(first_device_sample_index, sample_count),
            FieldPhoneClassifierBackend::Yamnet => {
                let (window, (resampler, conditioning)) = self.copy_window(first_device_sample_index, sample_count, |classification| {
                    (classification.yamnet_resampler.clone(), classification.yamnet_conditioning)
                })?;
                let mut samples = resampler.resample(&window);
                apply_bounded_rms_gain(&mut samples, &conditioning).map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
                Ok(little_endian_f32_bytes(&samples))
            }
            FieldPhoneClassifierBackend::DroneHead => Err(FieldFfiError::InvalidArgument {
                detail: "the drone head reads YAMNet embeddings: fetch the YAMNet (4) window".into(),
            }),
        }
    }
}

pub(crate) fn little_endian_f32_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|sample| sample.to_le_bytes()).collect()
}

impl FieldMeshDevice {
    fn resampled_classification_window(&self, first_device_sample_index: u64, sample_count: u32) -> Result<Vec<f32>, FieldFfiError> {
        let (window, resampler) = self.copy_window(first_device_sample_index, sample_count, |classification| classification.resampler.clone())?;
        // Resampled outside the lock: the capture thread keeps pushing.
        Ok(resampler.resample(&window))
    }

    /// Copies the capture-rate window and `take`s what processing needs
    /// under the lock; the caller processes outside it.
    fn copy_window<T>(
        &self,
        first_device_sample_index: u64,
        sample_count: u32,
        take: impl FnOnce(&DeviceClassification) -> T,
    ) -> Result<(Vec<f32>, T), FieldFfiError> {
        let state = self.lock();
        let window = state.buffer.copy_window_as_f32(first_device_sample_index, sample_count as usize).ok_or_else(|| {
            FieldFfiError::InvalidArgument {
                detail: format!(
                    "window {first_device_sample_index}+{sample_count} not buffered (buffer {}..{})",
                    state.buffer.first_buffered_device_sample_index(),
                    state.buffer.next_device_sample_index()
                ),
            }
        })?;
        Ok((window, take(&state.classification)))
    }
}

/// Every label must belong to the reporting model's label space.
pub(crate) fn validate_label_space(classifier_model_id: u16, species_scores: &[FieldSpeciesScore]) -> Result<(), FieldFfiError> {
    FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id).map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
    for species in species_scores {
        let decoded = decode_session_label_id(species.label_id).map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        if decoded.classifier_model_id != classifier_model_id {
            return Err(FieldFfiError::InvalidArgument {
                detail: format!("label {} belongs to model {}, not {classifier_model_id}", species.label_id, decoded.classifier_model_id),
            });
        }
    }
    Ok(())
}

#[uniffi::export]
impl FieldMeshDevice {
    /// The classifier's scores for one window. The node keeps the
    /// `reported_species_count` highest and sends a `DetectionEvent` to the
    /// host. The shell decides whether a window is worth reporting (its
    /// report threshold); this call never filters by score.
    /// `classifier_model_id` (v6, default BirdNET 3): every `label_id` must
    /// be a session label id of that model.
    #[uniffi::method(default(classifier_model_id = 3))]
    pub fn report_classification(
        &self,
        local_now_ns: i64,
        window: FieldClassificationWindow,
        species_scores: Vec<FieldSpeciesScore>,
        classifier_model_id: u16,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        if species_scores.is_empty() || species_scores.iter().any(|species| !species.score.is_finite()) {
            return Err(FieldFfiError::InvalidArgument { detail: "species scores must be non-empty and finite".into() });
        }
        validate_label_space(classifier_model_id, &species_scores)?;
        let mut state = self.lock();
        let Some(session_ms) = state.session_ms(local_now_ns) else {
            return Err(FieldFfiError::NotInSession { detail: "session clock not aligned".into() });
        };
        if state.node.is_none() {
            return Err(FieldFfiError::NotInSession { detail: "no node yet (joining)".into() });
        }
        let mut scores: Vec<SpeciesScore> = species_scores.iter().map(|species| SpeciesScore { label_id: species.label_id, score: species.score }).collect();
        scores.sort_by(|a, b| b.score.total_cmp(&a.score));
        scores.truncate(state.classification.report_config.reported_species_count);
        let regionally_unlikely = state.picture.regionally_uncertain_labels.is_led_by_unlikely_label(&scores);
        let classification = LocalClassification {
            window_first_device_sample_index: window.first_device_sample_index,
            window_sample_count: window.sample_count,
            classifier_model_id,
            species_scores: scores,
            stage1_contrast_db: window.stage1_contrast_db,
            stage1_active_band: Some(FrequencyBandHz { low_hz: window.active_band_low_hz, high_hz: window.active_band_high_hz }),
            anchor_onset_device_sample_index: window.anchor_onset_device_sample_index,
            onset_device_sample_indices: window.onset_device_sample_indices,
            regionally_unlikely,
        };
        state.classification.classifications_reported += 1;
        let node_actions = state.step_node(session_ms, NodeInput::ClassifierFired(classification));
        Ok(state.apply_actions(session_ms, node_actions, Vec::new()))
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// A declared model failed to load and will not be retried: the node
    /// stops counting it as runnable and the next heartbeat tells the host,
    /// so its rota duty goes to clump partners that hold it.
    pub fn report_classifier_model_load_failed(&self, classifier_model_id: u16) -> Result<(), FieldFfiError> {
        FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id).map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        let mut state = self.lock();
        if !state.classification.load_failed_classifier_model_ids.contains(&classifier_model_id) {
            state.classification.load_failed_classifier_model_ids.push(classifier_model_id);
        }
        if let Some(node) = state.node.as_mut() {
            node.mark_classifier_model_unavailable(classifier_model_id);
        }
        Ok(())
    }
}
