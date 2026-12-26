//! What depends on a zone, in sentences for someone about to delete or move it.

use crate::api::{get_zone_usage, SoundsDiscarded, SpeechCaptureInZone, ZoneUsage};
use leptos::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedChange {
    Delete,
    NewOutline,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageSentence {
    pub text: String,
    /// A protection ends or moves: a camera, a microphone, or something unknown.
    pub is_warning: bool,
}

fn warning(text: String) -> UsageSentence {
    UsageSentence { text, is_warning: true }
}

fn note(text: String) -> UsageSentence {
    UsageSentence { text, is_warning: false }
}

/// Protections first. Empty: nothing uses the zone.
fn usage_sentences(usage: &ZoneUsage, change: PlannedChange) -> Vec<UsageSentence> {
    let pick = |deleted: &'static str, moved: &'static str| match change {
        PlannedChange::Delete => deleted,
        PlannedChange::NewOutline => moved,
    };
    let mut sentences = vec![];
    if !usage.no_go_node_ids.is_empty() {
        let is_one = usage.no_go_node_ids.len() == 1;
        sentences.push(warning(format!(
            "Camera no-go zone: {} {} may not aim into it. {}",
            if is_one { "the camera" } else { "the cameras" },
            usage.no_go_node_ids.join(", "),
            pick(
                "Once it is deleted, the camera can aim at this area.",
                "Once the new outline is saved, the camera can aim at everything outside it.",
            )
        )));
    }
    match usage.speech_capture {
        Some(SpeechCaptureInZone::Denied) => sentences.push(warning(format!(
            "Speech is never captured in it. {}",
            pick(
                "Once it is deleted, speech in this area can be captured.",
                "Once the new outline is saved, speech outside it can be captured.",
            )
        ))),
        Some(SpeechCaptureInZone::Allowed) => sentences.push(note(format!(
            "Speech capture is allowed in it. {}",
            pick(
                "Once it is deleted, speech in this area is no longer captured.",
                "Once the new outline is saved, speech capture is allowed inside that one.",
            )
        ))),
        None => {}
    }
    match usage.discards_sounds {
        SoundsDiscarded::None => {}
        discarded => sentences.push(note(format!(
            "{} located in it are discarded. {}",
            if discarded == SoundsDiscarded::All { "Sounds" } else { "Some sounds" },
            pick("Once it is deleted, they are reported again.", "That will apply to the new outline.")
        ))),
    }
    if usage.has_sounds_reported_only_inside {
        sentences.push(note(format!(
            "Some sounds are reported only when they are located in it. {}",
            pick("Once it is deleted, they are reported from everywhere.", "That will apply to the new outline.")
        )));
    }
    for rule in &usage.rules {
        sentences.push(note(format!(
            "The alert rule “{}”{} reacts only to sounds in the zones it lists. {}",
            rule.id,
            if rule.enabled { "" } else { " (switched off)" },
            pick("It will no longer react to sounds in this area.", "It will follow the new outline.")
        )));
    }
    sentences
}

/// A failed check is something to know, not "nothing uses it".
pub async fn check_usage(zone_id: &str, change: PlannedChange) -> Vec<UsageSentence> {
    match get_zone_usage(zone_id).await {
        Ok(usage) => usage_sentences(&usage, change),
        Err(reason) => vec![warning(format!(
            "Could not check what uses this zone ({reason}). It may keep a camera or speech capture out of the area."
        ))],
    }
}

#[component]
pub fn UsageList(sentences: Vec<UsageSentence>) -> impl IntoView {
    view! {
        <ul class="zone-usage">
            {sentences.into_iter().map(|sentence| view! {
                <li class:zone-usage-warning=sentence.is_warning>{sentence.text}</li>
            }).collect_view()}
        </ul>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(changes: serde_json::Value) -> ZoneUsage {
        let mut answer = serde_json::json!({
            "zone_id": "zone-pond", "no_go_node_ids": [], "speech_capture": null, "rules": [],
            "discards_sounds": "none", "has_sounds_reported_only_inside": false,
        });
        answer.as_object_mut().unwrap().extend(changes.as_object().unwrap().clone());
        serde_json::from_value(answer).unwrap()
    }

    #[test]
    fn an_unused_zone_needs_no_words() {
        assert_eq!(usage_sentences(&usage(serde_json::json!({})), PlannedChange::Delete), vec![]);
    }

    #[test]
    fn a_camera_no_go_zone_is_the_first_warning() {
        let used = usage(serde_json::json!({
            "no_go_node_ids": ["porch"], "speech_capture": "denied", "discards_sounds": "all",
            "has_sounds_reported_only_inside": true, "rules": [{"id": "drone", "enabled": false}],
        }));
        let deleted = usage_sentences(&used, PlannedChange::Delete);
        assert_eq!(deleted.len(), 5);
        assert!(deleted[0].is_warning && deleted[1].is_warning && !deleted[4].is_warning);
        assert_eq!(
            deleted[0].text,
            "Camera no-go zone: the camera porch may not aim into it. Once it is deleted, the camera can aim at this area."
        );
        assert!(deleted[4].text.contains("“drone” (switched off)"));
        let moved = usage_sentences(&used, PlannedChange::NewOutline);
        assert!(moved[0].text.contains("everything outside it"));
        assert!(moved.iter().all(|sentence| !sentence.text.contains("deleted")));
    }
}
