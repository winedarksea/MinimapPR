//! Every camera that follows a track, as its own status says: also when another browser asked
//! for it, or this page before it was reloaded. It only shows; the server alone aims.

use super::board::{CameraMovement, MovementPhase};
use super::stopping::CameraMovements;
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, PolledFeed, PtzStatusData};
use leptos::prelude::*;
use std::collections::BTreeMap;

/// The same words wherever it is known from, so that the strip has it once.
pub const FOLLOW_TEXT: &str = "Follow";

/// None: it follows nothing.
fn follow_phase(status: Option<&PtzStatusData>, is_status_outdated: bool) -> Option<MovementPhase> {
    let is_following = status.and_then(|status| status.follow.as_ref()).is_some_and(|follow| follow.active);
    is_following.then_some(if is_status_outdated { MovementPhase::Unknown } else { MovementPhase::Running })
}

pub(super) fn show_running_follows(movements: CameraMovements) {
    let state = use_context::<AppState>().expect("AppState");
    let nodes_feed = state.feed_health.availability(PolledFeed::Nodes);
    let phases = Memo::new(move |_| {
        let is_outdated =
            nodes_feed.with(|feed| matches!(feed, FeedAvailability::Stale { .. } | FeedAvailability::Failed { .. }));
        state.ptz_nodes.with(|nodes| {
            nodes
                .iter()
                .filter_map(|node| Some((node.node_id.clone(), follow_phase(node.ptz_status.as_ref(), is_outdated)?)))
                .collect::<BTreeMap<_, _>>()
        })
    });
    let key_of = |camera_id: &str| format!("follow-{camera_id}");
    Effect::new(move |previous: Option<BTreeMap<String, MovementPhase>>| {
        let current = phases.get();
        for camera_id in previous.unwrap_or_default().keys().filter(|id| !current.contains_key(*id)) {
            movements.end(&key_of(camera_id));
        }
        for (camera_id, phase) in &current {
            movements.show(CameraMovement {
                key: key_of(camera_id),
                camera_id: camera_id.clone(),
                camera_name: camera_id.clone(),
                text: FOLLOW_TEXT.to_string(),
                phase: *phase,
            });
        }
        current
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_active_follow_runs_and_an_old_status_is_no_proof() {
        let phase = |status: &str, is_outdated| {
            follow_phase(Some(&serde_json::from_str::<PtzStatusData>(status).unwrap()), is_outdated)
        };
        assert_eq!(phase(r#"{"follow": {"active": true}}"#, false), Some(MovementPhase::Running));
        assert_eq!(phase(r#"{"follow": {"active": true}}"#, true), Some(MovementPhase::Unknown));
        assert_eq!(phase(r#"{"follow": {"active": false, "ended_reason": "stopped"}}"#, false), None);
        assert_eq!(phase(r#"{"state": "idle", "follow": null}"#, false), None);
        assert_eq!(follow_phase(None, false), None);
    }
}
