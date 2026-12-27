//! The words for an action: what it will do, and what became of it.

use crate::api::{ActionAnswer, ActionOffer, ActionRecord, AimedAt};
use crate::camera_movements::FOLLOW_TEXT;
use crate::event_text::age_text;

pub const CAMERA_DESTINATION: &str = "camera";
pub const FOLLOW_ACTION: &str = "follow_with_camera";
const PHOTO_ACTION: &str = "point_camera_and_save_photo";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeTone {
    Good,
    Bad,
    Unknown,
    /// It has begun well and goes on.
    Running,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutcomeText {
    pub tone: OutcomeTone,
    /// "Refused"
    pub verdict: &'static str,
    /// Whole sentences, or empty.
    pub explanation: String,
}

/// "Point camera: Barn camera"
pub fn offer_name(offer: &ActionOffer) -> String {
    name_with_target(&offer.label, offer.target_name.as_deref().or(offer.target_id.as_deref()))
}

fn name_with_target(action: &str, target: Option<&str>) -> String {
    match target {
        Some(target) => format!("{action}: {target}"),
        None => action.to_string(),
    }
}

pub fn record_action_words(record: &ActionRecord) -> String {
    match record.action.as_str() {
        "point_camera" => "Point camera".to_string(),
        PHOTO_ACTION => "Point camera and save photo".to_string(),
        FOLLOW_ACTION => FOLLOW_TEXT.to_string(),
        "send_to_home_assistant" => "Send to Home Assistant".to_string(),
        other => other.replace('_', " "),
    }
}

/// A row of the history does not have the label of its time, which depends on where the camera pointed.
pub fn record_name(record: &ActionRecord, offers: &[ActionOffer]) -> String {
    name_with_target(&record_action_words(record), record_target_name(record, offers).as_deref())
}

pub fn record_target_name(record: &ActionRecord, offers: &[ActionOffer]) -> Option<String> {
    let target_id = record.target_id.as_ref()?;
    let offered_name = offers.iter().find(|offer| offer.target_id.as_ref() == Some(target_id)).and_then(|offer| offer.target_name.clone());
    Some(offered_name.unwrap_or_else(|| target_id.clone()))
}

/// For the camera strip.
pub fn offer_movement_text(offer: &ActionOffer) -> String {
    if offer.action == FOLLOW_ACTION { FOLLOW_TEXT.to_string() } else { offer.label.clone() }
}

/// What will move and to where, before anybody presses it.
pub fn offer_effect(offer: &ActionOffer, now_ms: f64) -> Option<String> {
    if offer.destination != CAMERA_DESTINATION {
        return (offer.action == "send_to_home_assistant")
            .then(|| "Sends this alert to Home Assistant, also if it has it already.".to_string());
    }
    let camera = offer.target_name.as_deref().or(offer.target_id.as_deref()).unwrap_or("the camera");
    if offer.action == FOLLOW_ACTION {
        let what = offer.aimed_at.as_ref().and_then(|aimed_at| aimed_at.label.as_deref()).unwrap_or("the sound");
        let heard = age_text(offer.aimed_at.as_ref().and_then(|aimed_at| aimed_at.heard_ns), now_ms);
        return Some(format!(
            "Keeps {camera} on {what}, last heard {heard}, until somebody stops it, the track is lost or the time is over."
        ));
    }
    let turn = match &offer.aimed_at {
        Some(aimed_at) => format!("Turns {camera} {}", direction_text(aimed_at, now_ms)),
        None => format!("Turns {camera}."),
    };
    let photo = if offer.action == PHOTO_ACTION { " Then it saves one photo." } else { "" };
    Some(format!("{turn}{photo}"))
}

fn direction_text(aimed_at: &AimedAt, now_ms: f64) -> String {
    let what = aimed_at.label.as_deref().unwrap_or("the sound");
    let heard = age_text(aimed_at.heard_ns, now_ms);
    match aimed_at.basis.as_str() {
        "live_track" => format!("to the present position of {what}, last heard {heard}."),
        "where_heard" => format!("to where {what} was heard {heard}. It may have moved since."),
        "direction_heard" => {
            let node = aimed_at.heard_from_node_id.as_deref().unwrap_or("the microphone");
            let bearing = aimed_at.bearing_deg.map(|bearing| format!("{bearing:.0}° ")).unwrap_or_default();
            format!("in the direction {bearing}from {node}, where {what} was heard {heard}. The distance is unknown.")
        }
        other => format!("({}).", other.replace('_', " ")),
    }
}

pub fn answer_text(answer: &ActionAnswer, is_camera: bool) -> OutcomeText {
    match answer {
        ActionAnswer::Recorded(record) => record_text(record),
        ActionAnswer::NotAccepted(reason) => {
            OutcomeText { tone: OutcomeTone::Bad, verdict: "Refused", explanation: format!("{reason}.") }
        }
        ActionAnswer::Unknown(reason) => unknown(&format!("The server gave no result: {reason}."), is_camera),
    }
}

fn unknown(why: &str, is_camera: bool) -> OutcomeText {
    let consequence = if is_camera { " The camera may have moved." } else { " It may have been sent." };
    OutcomeText { tone: OutcomeTone::Unknown, verdict: "Outcome unknown", explanation: format!("{why}{consequence}") }
}

/// Endings that say nothing against the request, only that something came between.
const ENDED_FROM_OUTSIDE: [&str; 9] = [
    "manual_move", "calibration", "disarmed", "camera_reconnected", "camera_replaced", "camera_removed",
    "server_shutdown", "replaced_by_follow", "follow_time_limit",
];

/// Tone, verdict and what comes before the reason, for a Follow that is over. None: as for any action.
fn follow_ending(record: &ActionRecord) -> Option<(OutcomeTone, &'static str)> {
    if record.action != FOLLOW_ACTION {
        return None;
    }
    let failure_class = record.failure_class.as_deref().unwrap_or_default();
    match record.status.as_str() {
        "COMPLETED" => Some((OutcomeTone::Good, "")),
        "REJECTED" | "FAILED" if record.detail.as_deref() == Some("followed_until_refused") => {
            Some((OutcomeTone::Bad, "The next aim was not possible. "))
        }
        "REJECTED" if ENDED_FROM_OUTSIDE.contains(&failure_class) => {
            Some((OutcomeTone::Bad, "It had not aimed yet. "))
        }
        _ => None,
    }
}

pub fn record_text(record: &ActionRecord) -> OutcomeText {
    let reason = record
        .reason
        .clone()
        .or_else(|| record.failure_class.clone())
        .unwrap_or_else(|| "No reason was recorded.".to_string());
    let (tone, verdict, explanation) = match (follow_ending(record), record.status.as_str()) {
        (Some((tone, before)), _) => (tone, "Ended", format!("{before}{reason}")),
        (None, "COMPLETED") => {
            let remark = match record.detail.as_deref() {
                Some("camera_moved_during_still") => "The camera was moved while the photo was taken.",
                Some("handed_to_bridge") => "Handed over; Home Assistant does not confirm that it arrived.",
                _ => "",
            };
            (OutcomeTone::Good, "Done", remark.to_string())
        }
        (None, "REJECTED" | "FAILED") => {
            let half_done = match record.detail.as_deref() {
                Some("aimed_without_still") => "The camera turned, but no photo was saved. ",
                Some("not_aimed") => "No photo was taken. ",
                _ => "",
            };
            // The camera may have turned part of the way, so "refused" would be wrong.
            let verdict = match (record.failure_class.as_deref(), record.status.as_str()) {
                (Some("stopped" | "superseded"), _) => "Stopped",
                (Some(reason), _) if ENDED_FROM_OUTSIDE.contains(&reason) => "Stopped",
                (_, "REJECTED") => "Refused",
                _ => "Failed",
            };
            (OutcomeTone::Bad, verdict, format!("{half_done}{reason}"))
        }
        (None, "UNFINISHED") if record.running => {
            let verdict = if record.action == FOLLOW_ACTION { "Following" } else { "Still running" };
            (OutcomeTone::Running, verdict, String::new())
        }
        _ => return unknown("The server ended before it stored a result.", record.destination == CAMERA_DESTINATION),
    };
    let unstored = if record.recorded { "" } else { " The server could not store this result." };
    OutcomeText { tone, verdict, explanation: format!("{explanation}{unstored}").trim().to_string() }
}

/// Photos the action saved.
pub fn saved_photo_ids(record: &ActionRecord) -> &[String] {
    if record.action == PHOTO_ACTION { &record.result_refs } else { &[] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn record(changes: Value) -> ActionRecord {
        let mut row = json!({"id": "act", "action": "point_camera", "destination": "camera", "target_id": "cam-1", "status": "COMPLETED"});
        row.as_object_mut().unwrap().extend(changes.as_object().unwrap().clone());
        serde_json::from_value(row).unwrap()
    }

    fn said(changes: Value) -> String {
        let text = record_text(&record(changes));
        format!("{}|{}", text.verdict, text.explanation)
    }

    #[test]
    fn every_outcome_has_its_own_words() {
        assert_eq!(said(json!({})), "Done|");
        assert_eq!(said(json!({"recorded": false})), "Done|The server could not store this result.");
        assert_eq!(said(json!({"status": "REJECTED", "reason": "Disarmed."})), "Refused|Disarmed.");
        assert_eq!(said(json!({"status": "REJECTED", "failure_class": "stopped", "reason": "It was stopped."})), "Stopped|It was stopped.");
        assert_eq!(said(json!({"status": "REJECTED", "failure_class": "manual_move", "reason": "Someone."})), "Stopped|Someone.");
        assert_eq!(said(json!({"status": "FAILED", "failure_class": "new"})), "Failed|new");
        assert_eq!(said(json!({"status": "UNFINISHED", "running": true})), "Still running|");
        assert!(said(json!({"status": "UNFINISHED"})).starts_with("Outcome unknown|"));
        // A status this page does not know is not a success either.
        assert!(said(json!({"status": "PAUSED"})).starts_with("Outcome unknown|"));
        let unknown = answer_text(&ActionAnswer::Unknown("HTTP 502".into()), true);
        assert!(unknown.explanation.contains("may have moved"));
    }

    #[test]
    fn an_ended_follow_says_why_and_is_never_just_done() {
        let follow = |changes: Value| {
            let mut row = json!({"action": "follow_with_camera", "reason": "Why."});
            row.as_object_mut().unwrap().extend(changes.as_object().unwrap().clone());
            said(row)
        };
        assert_eq!(follow(json!({"detail": "stopped"})), "Ended|Why.");
        assert_eq!(follow(json!({"detail": "new", "reason": null})), "Ended|No reason was recorded.");
        assert_eq!(
            follow(json!({"status": "FAILED", "failure_class": "timeout", "detail": "followed_until_refused"})),
            "Ended|The next aim was not possible. Why."
        );
        assert_eq!(follow(json!({"status": "REJECTED", "failure_class": "disarmed"})), "Ended|It had not aimed yet. Why.");
        assert_eq!(follow(json!({"status": "REJECTED", "failure_class": "stopped"})), "Stopped|Why.");
        assert_eq!(follow(json!({"status": "REJECTED", "failure_class": "track_lost"})), "Refused|Why.");
        assert_eq!(follow(json!({"status": "UNFINISHED", "running": true})), "Following|");
        assert!(follow(json!({"status": "UNFINISHED"})).starts_with("Outcome unknown|"));
    }

    #[test]
    fn an_offer_says_what_will_turn_and_how_sure_the_place_is() {
        let effect = |basis: &str| {
            let offer: ActionOffer = serde_json::from_value(json!({
                "action": "point_camera", "destination": "camera", "label": "Point", "target_id": "cam-1", "available": true,
                "aimed_at": {"basis": basis, "label": "coyote", "position_m": null, "heard_from_node_id": "creek",
                             "bearing_deg": 26.4, "heard_ns": 1_000_000_000_i64, "age_seconds": 60.0},
            }))
            .unwrap();
            assert_eq!(offer_name(&offer), "Point: cam-1");
            offer_effect(&offer, 61_000.0).unwrap()
        };
        assert_eq!(effect("live_track"), "Turns cam-1 to the present position of coyote, last heard 1 min ago.");
        assert!(effect("where_heard").contains("was heard 1 min ago"));
        assert_eq!(
            effect("direction_heard"),
            "Turns cam-1 in the direction 26° from creek, where coyote was heard 1 min ago. The distance is unknown."
        );
    }
}
