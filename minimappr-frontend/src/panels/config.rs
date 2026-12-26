//! The server configuration, in groups that are saved separately.

use super::config_form::{ConfigFlag, ConfigForm, ConfigFormFooter, ConfigNumber, ConfigSelect, WhenConfigLoaded};
use crate::components::draft::NumberDraft;
use crate::components::number_field::NumberField;
use crate::components::number_rules::NumberRules;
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
            <div class="config-notice">
                "Saved settings persist across restarts (written to data/config.yml) and \
                 take precedence over environment variables."
            </div>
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
    view! {
        <div class="config-group" role="group" aria-label=title>
            <div class="config-group-header">
                {title}
                <span class="dirty-dot" class:visible=move || form.is_changed()></span>
            </div>
            <div class="config-fields">{children()}</div>
            <ConfigFormFooter form=form />
        </div>
    }
}

/// A retention control carries its data scope beside the number so operators
/// do not have to infer whether a value deletes audio or lightweight history.
#[component]
fn RetentionField(draft: NumberDraft, description: &'static str) -> impl IntoView {
    view! {
        <div class="retention-field">
            <label>
                <span class="retention-field-title">{draft.label}</span>
                <span class="retention-field-description">{description}</span>
            </label>
            <div class="retention-input-wrap">
                <NumberField draft=draft />
                <span aria-hidden="true">"days"</span>
            </div>
        </div>
    }
}

#[component]
fn AudioTriggerGroup() -> impl IntoView {
    let form = ConfigForm::new();
    let trigger_rms = form.number("trigger_rms", "Trigger RMS", POSITIVE, |c| c.trigger_rms);
    let cooldown = form.number("trigger_cooldown_seconds", "Cooldown (s)", NOT_NEGATIVE, |c| c.trigger_cooldown_seconds);
    let preprocess = form.flag("preprocess_enabled", |c| c.preprocess_enabled);
    let highpass = form.number("audio_highpass_hz", "Highpass (Hz)", NOT_NEGATIVE, |c| c.audio_highpass_hz);
    let lowpass = form.number("audio_lowpass_hz", "Lowpass (Hz)", NOT_NEGATIVE, |c| c.audio_lowpass_hz);
    view! {
        <ConfigGroup title="Audio & Trigger" form=form>
            <ConfigNumber draft=trigger_rms />
            <ConfigNumber draft=cooldown />
            <ConfigFlag label="Preprocess Enabled" draft=preprocess />
            <ConfigNumber draft=highpass />
            <ConfigNumber draft=lowpass />
        </ConfigGroup>
    }
}

#[component]
fn LocalizationGroup() -> impl IntoView {
    let form = ConfigForm::new();
    let window = form.number("localization_window_seconds", "Window (s)", POSITIVE, |c| c.localization_window_seconds);
    let algorithm = form.text("localization_algorithm", |c| c.localization_algorithm.clone());
    let strategy = form.text("localization_strategy", |c| c.localization_strategy.clone());
    let band_min = form.number("localization_band_min_hz", "Band Min (Hz)", NOT_NEGATIVE, |c| c.localization_band_min_hz);
    let band_max = form.number(
        "localization_band_max_hz",
        "Array Band Max (Hz, 0 = c/2d per array)",
        NOT_NEGATIVE,
        |c| c.localization_band_max_hz,
    );
    view! {
        <ConfigGroup title="Localization" form=form>
            <ConfigNumber draft=window />
            <ConfigSelect label="Algorithm" draft=algorithm options=&["gcc_phat", "srp_phat", "music", "esprit"] />
            <ConfigSelect label="Strategy" draft=strategy options=&["fixed", "geometry_aware", "cascade"] />
            <ConfigNumber draft=band_min />
            <ConfigNumber draft=band_max />
        </ConfigGroup>
    }
}

#[component]
fn ClassificationGroup() -> impl IntoView {
    let form = ConfigForm::new();
    let birdnet = form.flag("birdnet_enabled", |c| c.birdnet_enabled);
    let drone_head = form.flag("drone_head_enabled", |c| c.drone_head_enabled);
    let drone_confidence =
        form.number("drone_head_min_confidence", "Drone alert confidence", FRACTION, |c| c.drone_head_min_confidence);
    let drone_frame_fraction = form.number(
        "drone_head_min_frame_fraction",
        "Drone min frame fraction",
        FRACTION,
        |c| c.drone_head_min_frame_fraction,
    );
    let speech = form.flag("stt_enabled", |c| c.stt_enabled);
    let speech_confidence =
        form.number("stt_trigger_min_confidence", "Speech trigger confidence", FRACTION, |c| c.stt_trigger_min_confidence);
    let transcript_days =
        form.days("transcript_retention_seconds", "Transcript retention (days)", |c| c.transcript_retention_seconds);
    let yamnet_days =
        form.days("retention_yamnet_audio_seconds", "YAMNet detections", |c| c.retention_yamnet_audio_seconds);
    let birdnet_days =
        form.days("retention_birdnet_audio_seconds", "BirdNET detections", |c| c.retention_birdnet_audio_seconds);
    let drone_days =
        form.days("retention_drone_audio_seconds", "Positive drone detections", |c| c.retention_drone_audio_seconds);
    let alert_days = form.days("retention_alert_audio_seconds", "Alerted audio", |c| c.retention_alert_audio_seconds);
    let metadata_days = form.days("retention_detection_metadata_seconds", "Detection metadata", |c| {
        c.retention_detection_metadata_seconds
    });
    let omni_scan = form.flag("omni_scan_enabled", |c| c.omni_scan_enabled);
    let omni_interval =
        form.number("omni_scan_interval_seconds", "Scan interval (s)", POSITIVE, |c| c.omni_scan_interval_seconds);
    let omni_window =
        form.number("omni_scan_window_seconds", "Audio window (s)", POSITIVE, |c| c.omni_scan_window_seconds);
    let omni_min_rms = form.number("omni_scan_min_rms", "Minimum RMS", NOT_NEGATIVE, |c| c.omni_scan_min_rms);
    let audio_source = form.text("classification_audio_source", |c| c.classification_audio_source.clone());
    let localization_confidence = form.number(
        "min_localization_confidence",
        "Min Localization Confidence",
        FRACTION,
        |c| c.min_localization_confidence,
    );
    let chunked = form.flag("birdnet_chunked_dispatch_enabled", |c| c.birdnet_chunked_dispatch_enabled);
    let birdnet_trigger = form.number(
        "birdnet_trigger_min_confidence",
        "BirdNET Trigger Confidence",
        FRACTION,
        |c| c.birdnet_trigger_min_confidence,
    );
    let birdnet_geo =
        form.number("birdnet_geo_min_confidence", "BirdNET Geo Confidence", FRACTION, |c| c.birdnet_geo_min_confidence);
    let yamnet = form.number("yamnet_min_confidence", "YAMNet Min Confidence", FRACTION, |c| c.yamnet_min_confidence);
    let detection =
        form.number("detection_min_confidence", "Detection Min Confidence", FRACTION, |c| c.detection_min_confidence);
    let beamformer = form.text("beamformer_type", |c| c.beamformer_type.clone());

    view! {
        <ConfigGroup title="Classifier Services" form=form>
            <div class="config-routing-note">
                <strong>"YAMNet is always active."</strong>
                " Use the service switches below for common controls. Advanced per-context routing is managed through the classifier-routing API and requires restart."
            </div>
            <div class="config-subsection">"Detection models"</div>
            <ConfigFlag label="Run BirdNET" draft=birdnet />
            <ConfigFlag label="Run drone detector" draft=drone_head />
            <ConfigNumber draft=drone_confidence />
            <ConfigNumber draft=drone_frame_fraction />
            <div class="config-subsection">"Speech capture"</div>
            <ConfigFlag label="Transcribe YAMNet speech" draft=speech />
            <ConfigNumber draft=speech_confidence />
            <ConfigNumber draft=transcript_days />
            <div class="config-subsection">"Audio retention"</div>
            <div class="retention-settings" aria-label="Audio and detection retention">
                <RetentionField draft=yamnet_days description="Detection audio only" />
                <RetentionField draft=birdnet_days description="Detection audio only" />
                <RetentionField draft=drone_days description="Negative drone results are never written" />
                <RetentionField draft=alert_days description="Overrides classifier and label retention" />
                <RetentionField draft=metadata_days description="Minimal what / where / when history" />
            </div>
            <div class="retention-protection-note">
                <strong>"Always kept: "</strong>
                "IAMF and calibration recordings remain until explicitly deleted or included in a full purge. Label-specific overrides are managed in the retention policy."
            </div>
            <div class="config-subsection">"Continuous omni scan"</div>
            <ConfigFlag label="Scan omni nodes continuously" draft=omni_scan />
            <ConfigNumber draft=omni_interval />
            <ConfigNumber draft=omni_window />
            <ConfigNumber draft=omni_min_rms />
            <div class="config-subsection">"Audio and model thresholds"</div>
            <ConfigSelect label="Audio Source" draft=audio_source options=&["beamformed", "omni", "nearest_node_omni"] />
            <ConfigNumber draft=localization_confidence />
            <ConfigFlag label="BirdNET Chunked Dispatch" draft=chunked />
            <ConfigNumber draft=birdnet_trigger />
            <ConfigNumber draft=birdnet_geo />
            <ConfigNumber draft=yamnet />
            <ConfigNumber draft=detection />
            <ConfigSelect
                label="Beamformer"
                draft=beamformer
                options=&["delay_and_sum", "freq_domain_das", "band_split_das", "superdirective", "gevd"]
            />
        </ConfigGroup>
    }
}

#[component]
fn TrackingFusionGroup() -> impl IntoView {
    let form = ConfigForm::new();
    let filter = form.text("tracking_filter", |c| c.tracking_filter.clone());
    let workers = form.number("fusion_worker_count", "Fusion Workers", WORKER_COUNT, |c| c.fusion_worker_count);
    let coordinates = form.text("coordinate_mode", |c| c.coordinate_mode.clone());
    view! {
        <ConfigGroup title="Tracking & Fusion" form=form>
            <ConfigSelect label="Tracking Filter" draft=filter options=&["linear", "kalman"] />
            <ConfigNumber draft=workers />
            <ConfigSelect label="Coordinate Mode" draft=coordinates options=&["flat", "geodetic"] />
        </ConfigGroup>
    }
}
