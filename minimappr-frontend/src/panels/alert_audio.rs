//! What an alert offers to play: the sound of the call that raised it, or why there is none.

use crate::audio::clip_name::local_time_text;
use crate::audio::detection_actions::{open_audio_download, DetectionAudioActions};
use crate::audio::shared_player::PlayClipButton;
use crate::state::Alert;
use leptos::prelude::*;

fn alert_audio_url(alert_id: &str) -> String {
    format!(
        "/api/v1/alerts/{}/audio",
        js_sys::encode_uri_component(alert_id)
    )
}

/// Reasons are `core/alert_evidence.py`'s and the store's; an unlisted one is shown as it is.
fn unavailable_text(reason: Option<&str>) -> String {
    let text = match reason {
        None => return "Clip unavailable".to_string(),
        Some("speech_audio_not_kept") => "speech audio is not kept",
        Some("audio_not_kept_for_this_label") => "audio of this label is not kept",
        Some("below_display_threshold") => "the label was too uncertain",
        Some("suppressed_by_zone") => "heard in an excluded zone",
        Some("disabled") => "alert audio is turned off",
        Some("quota_full") => "today's limit is used up",
        Some("expired_or_replaced") => "deleted by age or by the daily limit",
        Some("disk_space_low") => "the disk is nearly full",
        Some("retention_policy_unreadable") => "the retention policy file cannot be read",
        Some("memory_limit" | "too_many_waiting") => "too many calls at once",
        Some("server_stopped" | "interrupted") => "the server stopped before it was saved",
        Some(privacy) if privacy.starts_with("skip_") => "a no-recording zone applies",
        Some(other) => other,
    };
    format!("Clip unavailable: {text}")
}

/// What the player calls the alert's own clip.
fn alert_clip_name(alert: &Alert) -> String {
    match alert.payload.pointer("/evidence/label").and_then(|value| value.as_str()) {
        Some(label) => format!("{label}, call of an alert"),
        None => "the call of an alert".to_string(),
    }
}

/// "coyote 80% · bearing 26° · call at 10:21:07", from the alert's own snapshot.
fn call_summary(alert: &Alert) -> Option<String> {
    let evidence = alert.payload.get("evidence")?;
    let mut parts = Vec::new();
    if let Some(label) = evidence.get("label").and_then(|value| value.as_str()) {
        let confidence = evidence
            .get("label_confidence")
            .and_then(|value| value.as_f64());
        parts.push(match confidence {
            Some(confidence) => format!("{label} {:.0}%", confidence * 100.0),
            None => label.to_string(),
        });
    }
    if let Some(bearing) = evidence
        .pointer("/direction/bearing_deg")
        .and_then(|value| value.as_f64())
    {
        parts.push(format!("bearing {bearing:.0}°"));
    }
    if let Some(event_time_ns) = evidence
        .get("event_time_ns")
        .and_then(|value| value.as_i64())
    {
        parts.push(format!("call at {}", local_time_text(event_time_ns)));
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

#[component]
pub fn AlertAudio(alert: Alert) -> impl IntoView {
    let summary = call_summary(&alert)
        .map(|text| view! { <span class="alert-evidence-missing">{text}</span> });
    // A server from before alert evidence sends no source: its alerts are the old kind.
    let source = alert.audio_source.clone().unwrap_or_else(|| {
        if alert.detection_id.is_some() {
            "detection"
        } else {
            "none"
        }
        .to_string()
    });
    let actions = match (source.as_str(), alert.detection_id.clone()) {
        ("evidence", _) => {
            let play_url = alert_audio_url(&alert.alert_id);
            let download_url = format!("{play_url}?download=true");
            view! {
                <PlayClipButton url=play_url name=alert_clip_name(&alert) title="Play the call that raised this alert" />
                <button class="btn-sm" on:click=move |_| open_audio_download(&download_url)>
                    "Download"
                </button>
            }
            .into_any()
        }
        ("pending", _) => {
            view! { <span class="alert-evidence-missing">"Saving the call's audio…"</span> }
                .into_any()
        }
        ("detection", Some(detection_id)) => view! {
            <DetectionAudioActions event_id=detection_id name_elsewhere=Some(alert_clip_name(&alert)) />
            <span class="alert-evidence-missing">
                "Older alert: the detection's audio, maybe of a later call"
            </span>
        }
        .into_any(),
        _ => {
            let text = unavailable_text(alert.audio_unavailable_reason.as_deref());
            view! { <span class="alert-evidence-missing">{text}</span> }.into_any()
        }
    };
    view! {
        <div class="alert-audio-actions" on:click=move |event| event.stop_propagation()>
            {actions}
            {summary}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::unavailable_text;

    #[test]
    fn every_zone_rule_reads_the_same_and_unknown_reasons_are_shown() {
        assert_eq!(
            unavailable_text(Some("skip_unknown_direction_near_deny_zone")),
            "Clip unavailable: a no-recording zone applies"
        );
        assert_eq!(unavailable_text(Some("new_reason")), "Clip unavailable: new_reason");
        assert_eq!(unavailable_text(None), "Clip unavailable");
    }
}
