//! What became of a request whose answer never came.
//!
//! The clocks of the browser and the server can differ, so nothing here compares their times:
//! what counts is what was not there yet when the button was pressed.

use super::action_text::FOLLOW_ACTION;
use super::work::RequestedAction;
use crate::api::ActionRecord;
use crate::ptz_messages::describe_ptz_failure;
use crate::state::PtzFollowData;

/// What was known of the alert and the camera before the request.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct KnownBefore {
    pub row_ids: Vec<String>,
    pub follow: FollowBefore,
}

/// The camera's latest Follow as its status had it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) enum FollowBefore {
    /// Without a status nobody can tell later whether a Follow is new.
    #[default]
    NotKnown,
    None,
    StartedAt(Option<i64>),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum LostRequest {
    /// Nothing tells about it yet.
    StillUnknown,
    Found(ActionRecord),
    /// Several rows could be its own, but none of them runs any more.
    EndedSomehow,
}

/// `taken_row_ids`: those of requests that had an answer.
pub(super) fn look_up_in_history(
    request: &RequestedAction,
    history: &[ActionRecord],
    taken_row_ids: &[String],
) -> LostRequest {
    let candidates: Vec<&ActionRecord> = history
        .iter()
        .filter(|row| row.action == request.action)
        .filter(|row| !request.is_camera || row.target_id == request.camera_id)
        .filter(|row| !request.known_before.row_ids.contains(&row.id) && !taken_row_ids.contains(&row.id))
        .collect();
    match candidates.as_slice() {
        [] => LostRequest::StillUnknown,
        [row] => LostRequest::Found((*row).clone()),
        // Another browser asked for the same meanwhile.
        rows if rows.iter().any(|row| row.running) => LostRequest::StillUnknown,
        _ => LostRequest::EndedSomehow,
    }
}

/// For Follow, when the history cannot be loaded: the camera's status names the alert it is for.
pub(super) fn ending_by_camera_status(
    request: &RequestedAction,
    alert_id: &str,
    follow: Option<&PtzFollowData>,
) -> Option<ActionRecord> {
    let follow = follow.filter(|follow| {
        request.action == FOLLOW_ACTION
            && !follow.active
            && follow.alert_id.as_deref() == Some(alert_id)
            && follow.started_ns.is_some()
            && request.known_before.follow != FollowBefore::NotKnown
            && request.known_before.follow != FollowBefore::StartedAt(follow.started_ns)
    })?;
    let reason = follow
        .ended_reason_text
        .clone()
        .or_else(|| follow.ended_reason.as_deref().map(describe_ptz_failure));
    Some(ActionRecord {
        id: String::new(),
        action: request.action.clone(),
        destination: super::action_text::CAMERA_DESTINATION.to_string(),
        target_id: request.camera_id.clone(),
        requested_ns: follow.started_ns,
        status: "COMPLETED".to_string(),
        failure_class: None,
        reason,
        detail: follow.ended_reason.clone(),
        result_refs: Vec::new(),
        running: false,
        recorded: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request() -> RequestedAction {
        RequestedAction {
            action: FOLLOW_ACTION.to_string(),
            is_camera: true,
            camera_id: Some("cam-1".to_string()),
            known_before: KnownBefore { row_ids: vec!["old".to_string()], follow: FollowBefore::StartedAt(Some(1)) },
            ..RequestedAction::default()
        }
    }

    fn row(id: &str, camera_id: &str, running: bool) -> ActionRecord {
        serde_json::from_value(json!({
            "id": id, "action": FOLLOW_ACTION, "destination": "camera", "target_id": camera_id,
            "status": "UNFINISHED", "running": running,
        }))
        .unwrap()
    }

    #[test]
    fn only_a_single_new_row_of_the_same_action_and_camera_is_its_own() {
        let look_up = |history: &[ActionRecord]| look_up_in_history(&request(), history, &["answered".to_string()]);
        let others = [row("old", "cam-1", false), row("answered", "cam-1", true), row("else", "cam-2", true)];
        assert_eq!(look_up(&others), LostRequest::StillUnknown);
        let mut history = others.to_vec();
        history.push(row("new", "cam-1", true));
        assert_eq!(look_up(&history), LostRequest::Found(row("new", "cam-1", true)));
        history.push(row("newer", "cam-1", false));
        assert_eq!(look_up(&history), LostRequest::StillUnknown, "one of the two still runs");
        history[3].running = false;
        assert_eq!(look_up(&history), LostRequest::EndedSomehow);
    }

    #[test]
    fn a_camera_status_counts_only_for_a_new_follow_of_this_alert_that_is_over() {
        let ending_after = |before: FollowBefore, active: bool, alert_id: &str, started_ns: i64| {
            let follow: PtzFollowData = serde_json::from_value(json!({
                "active": active, "alert_id": alert_id, "started_ns": started_ns, "ended_reason": "interlock:no_go_zone",
            }))
            .unwrap();
            let request = RequestedAction { known_before: KnownBefore { follow: before, ..Default::default() }, ..request() };
            ending_by_camera_status(&request, "alr-1", Some(&follow))
        };
        let ending = |active, alert_id, started_ns| ending_after(FollowBefore::StartedAt(Some(1)), active, alert_id, started_ns);
        assert!(ending_after(FollowBefore::None, false, "alr-1", 2).is_some());
        assert_eq!(ending_after(FollowBefore::NotKnown, false, "alr-1", 2), None, "it may be an old one");
        assert_eq!(ending(false, "alr-1", 2).unwrap().reason.as_deref(), Some("That point is in a no-go zone."));
        assert_eq!(ending(true, "alr-1", 2), None);
        assert_eq!(ending(false, "alr-2", 2), None);
        assert_eq!(ending(false, "alr-1", 1), None, "it was over before the request");
        assert_eq!(ending_by_camera_status(&request(), "alr-1", None), None);
    }
}
