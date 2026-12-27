//! The server configuration, in groups that are saved separately.

use super::cleanup_state::CleanupStateLine;
use super::config_fields::{ConfigDays, ConfigFlag, ConfigNumber, ConfigSelect, RetentionField};
use super::config_form::{ConfigForm, ConfigFormFooter, WhenConfigLoaded};
use super::recording_retention_text::recording_retention_text;
use crate::components::number_rules::NumberRules;
use crate::state::AppState;
use leptos::prelude::*;

const NOT_NEGATIVE: NumberRules = NumberRules::required().at_least(0.0);
const POSITIVE: NumberRules = NumberRules::required().above(0.0);
const FRACTION: NumberRules = NumberRules::required().between(0.0, 1.0);
/// The server starts this many workers at once; its `MAX_FUSION_WORKER_COUNT`.
const WORKER_COUNT: NumberRules = NumberRules::required().whole().between(1.0, 64.0);

#[component]
pub fn ConfigPane() -> impl IntoView {
    view! {
        <div class="tab-pane">
            <p class="config-notice">
                "What you save here is kept after a restart (in data/config.yml), and is used instead of \
                 environment variables."
            </p>
            <WhenConfigLoaded>
                <AudioTriggerGroup />
                <LocalizationGroup />
                <ClassificationGroup />
                <TrackingFusionGroup />
            </WhenConfigLoaded>
        </div>
    }
}

#[component]
fn ConfigGroup(title: &'static str, form: ConfigForm, children: Children) -> impl IntoView {
    // First: the fields register themselves, and the dot follows those it finds.
    let fields = children();
    view! {
        <div class="config-group" role="group" aria-label=title>
            <div class="config-group-header">
                {title}
                <span class="dirty-dot" class:visible=move || form.is_changed()></span>
            </div>
            <div class="config-fields">{fields}</div>
            <ConfigFormFooter form=form />
        </div>
    }
}

#[component]
fn AudioTriggerGroup() -> impl IntoView {
    let form = ConfigForm::new();
    view! {
        <ConfigGroup title="Audio & Trigger" form>
            <ConfigNumber form setting="trigger_rms" rules=POSITIVE read=|c| c.trigger_rms
                label="Quietest sound that starts a detection (RMS)" />
            <ConfigNumber form setting="trigger_cooldown_seconds" rules=NOT_NEGATIVE read=|c| c.trigger_cooldown_seconds
                label="Within this time, sounds found by the same kind of detector count as one (s)" />
            <ConfigFlag form setting="preprocess_enabled" read=|c| c.preprocess_enabled
                label="Filter the audio before detection" />
            <ConfigNumber form setting="audio_highpass_hz" rules=NOT_NEGATIVE read=|c| c.audio_highpass_hz
                label="Remove sound below (Hz)" />
            <ConfigNumber form setting="audio_lowpass_hz" rules=NOT_NEGATIVE read=|c| c.audio_lowpass_hz
                label="Remove sound above (Hz, 0 = off)" />
        </ConfigGroup>
    }
}

#[component]
fn LocalizationGroup() -> impl IntoView {
    let form = ConfigForm::new();
    view! {
        <ConfigGroup title="Localization" form>
            <ConfigNumber form setting="localization_window_seconds" rules=POSITIVE read=|c| c.localization_window_seconds
                label="Length of sound compared between microphones (s)" />
            <ConfigSelect form setting="localization_algorithm" read=|c| c.localization_algorithm.clone()
                label="Way to compare arrival times" options=&["gcc_phat", "srp_phat", "music", "esprit"] />
            <ConfigSelect form setting="localization_strategy" read=|c| c.localization_strategy.clone()
                label="How the way is chosen" options=&["fixed", "geometry_aware", "cascade"] />
            <ConfigNumber form setting="localization_band_min_hz" rules=NOT_NEGATIVE read=|c| c.localization_band_min_hz
                label="Lowest frequency used to locate (Hz)" />
            <ConfigNumber form setting="localization_band_max_hz" rules=NOT_NEGATIVE read=|c| c.localization_band_max_hz
                label="Highest frequency used within one microphone array (Hz, 0 = set by its size)" />
        </ConfigGroup>
    }
}

#[component]
fn ClassificationGroup() -> impl IntoView {
    let form = ConfigForm::new();
    let config = use_context::<AppState>().expect("AppState").config;
    view! {
        <ConfigGroup title="Classifier Services" form>
            <div class="config-routing-note">
                <strong>"YAMNet is always active."</strong>
                " Use the service switches below for common controls. Advanced per-context routing is managed through the classifier-routing API and requires restart."
            </div>
            <div class="config-subsection">"Detection models"</div>
            <ConfigFlag form setting="birdnet_enabled" read=|c| c.birdnet_enabled label="Name bird and wildlife calls (BirdNET)" />
            <ConfigFlag form setting="drone_head_enabled" read=|c| c.drone_head_enabled label="Listen for drones" />
            <ConfigNumber form setting="drone_head_min_confidence" rules=FRACTION read=|c| c.drone_head_min_confidence
                label="Lowest score for a drone alert (0 to 1)" />
            <ConfigNumber form setting="drone_head_min_frame_fraction" rules=FRACTION read=|c| c.drone_head_min_frame_fraction
                label="Share of the sound that must be a drone (0 to 1)" />
            <div class="config-subsection">"Speech capture"</div>
            <ConfigFlag form setting="stt_enabled" read=|c| c.stt_enabled label="Transcribe speech" />
            <ConfigNumber form setting="stt_trigger_min_confidence" rules=FRACTION read=|c| c.stt_trigger_min_confidence
                label="Lowest speech score to transcribe (0 to 1)" />
            <ConfigDays form setting="transcript_retention_seconds" read_seconds=|c| c.transcript_retention_seconds
                label="Keep transcripts for (days)" />
            <div class="config-subsection">"How long to keep recordings"</div>
            <CleanupStateLine />
            <div class="retention-settings" aria-label="Audio and detection retention">
                <RetentionField form setting="retention_yamnet_audio_seconds" read_seconds=|c| c.retention_yamnet_audio_seconds
                    label="General sounds (YAMNet)" description="Audio only" />
                <RetentionField form setting="retention_birdnet_audio_seconds" read_seconds=|c| c.retention_birdnet_audio_seconds
                    label="Bird and wildlife calls (BirdNET)" description="Audio only" />
                <RetentionField form setting="retention_drone_audio_seconds" read_seconds=|c| c.retention_drone_audio_seconds
                    label="Drones" description="Audio only; checks that found no drone are never stored" />
                <RetentionField form setting="retention_alert_audio_seconds" read_seconds=|c| c.retention_alert_audio_seconds
                    label="Sounds with an alert" description="Audio only; used instead of the times above" />
                <RetentionField form setting="retention_detection_metadata_seconds"
                    read_seconds=|c| c.retention_detection_metadata_seconds
                    label="List of detections" description="What, where and when, without audio" />
            </div>
            <div class="retention-protection-note">
                <strong>"Recordings you start: "</strong>
                {move || config.with(|config| config.as_ref().map(recording_retention_text))}
                " For single labels, the rules in the retention policy file are used instead of the times above."
            </div>
            <div class="config-subsection">"Continuous listening"</div>
            <ConfigFlag form setting="omni_scan_enabled" read=|c| c.omni_scan_enabled label="Listen continuously" />
            <ConfigNumber form setting="omni_scan_interval_seconds" rules=POSITIVE read=|c| c.omni_scan_interval_seconds
                label="Time between two checks (s)" />
            <ConfigNumber form setting="omni_scan_window_seconds" rules=POSITIVE read=|c| c.omni_scan_window_seconds
                label="Audio in one check (s)" />
            <ConfigNumber form setting="omni_scan_min_rms" rules=NOT_NEGATIVE read=|c| c.omni_scan_min_rms
                label="Quietest audio to check (RMS)" />
            <div class="config-subsection">"Audio and model thresholds"</div>
            <ConfigSelect form setting="classification_audio_source" read=|c| c.classification_audio_source.clone()
                label="Audio given to the models" options=&["beamformed", "omni", "nearest_node_omni"] />
            <ConfigNumber form setting="min_localization_confidence" rules=FRACTION read=|c| c.min_localization_confidence
                label="Lowest location score to choose the audio by location (0 to 1)" />
            <ConfigFlag form setting="birdnet_chunked_dispatch_enabled" read=|c| c.birdnet_chunked_dispatch_enabled
                label="Send long sounds to BirdNET in parts" />
            <ConfigNumber form setting="birdnet_trigger_min_confidence" rules=FRACTION read=|c| c.birdnet_trigger_min_confidence
                label="Lowest BirdNET score for a call (0 to 1)" />
            <ConfigNumber form setting="birdnet_geo_min_confidence" rules=FRACTION read=|c| c.birdnet_geo_min_confidence
                label="How likely a species must be here to be named (0 to 1)" />
            <ConfigNumber form setting="yamnet_min_confidence" rules=FRACTION read=|c| c.yamnet_min_confidence
                label="Lowest YAMNet score (0 to 1)" />
            <ConfigNumber form setting="detection_min_confidence" rules=FRACTION read=|c| c.detection_min_confidence
                label="Lowest score for the live lists, for second names of a sound and for the review queue (0 to 1)" />
            <ConfigSelect form setting="beamformer_type" read=|c| c.beamformer_type.clone()
                label="Beamformer"
                options=&["delay_and_sum", "freq_domain_das", "band_split_das", "superdirective", "gevd"] />
        </ConfigGroup>
    }
}

#[component]
fn TrackingFusionGroup() -> impl IntoView {
    let form = ConfigForm::new();
    view! {
        <ConfigGroup title="Tracking & Fusion" form>
            <ConfigSelect form setting="tracking_filter" read=|c| c.tracking_filter.clone()
                label="Smoothing of tracks" options=&["linear", "kalman"] />
            <ConfigNumber form setting="fusion_worker_count" rules=WORKER_COUNT read=|c| c.fusion_worker_count
                label="Sounds processed at the same time" />
            <ConfigSelect form setting="coordinate_mode" read=|c| c.coordinate_mode.clone()
                label="Map coordinates" options=&["flat", "geodetic"] />
        </ConfigGroup>
    }
}
