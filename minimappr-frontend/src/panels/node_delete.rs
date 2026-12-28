//! Deleting a stale node or a camera: the button, its confirmation and the server's refusal.
//! Used by the node pane and by the Nodes settings page.

use crate::api::{delete_node, readable_refusal};
use crate::node_health::NodeHealth;
use crate::state::{AppState, NodeStatus};
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DeletionStep {
    #[default]
    NotAsked,
    AwaitingConfirmation,
    Deleting,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct NodeDeletion {
    step: DeletionStep,
    refusal: Option<String>,
}

/// Deletions being asked for or carried out, by node id.
#[derive(Debug, Default)]
struct NodeDeletions(HashMap<String, NodeDeletion>);

impl NodeDeletions {
    fn of(&self, node_id: &str) -> NodeDeletion {
        self.0.get(node_id).cloned().unwrap_or_default()
    }

    fn ask(&mut self, node_id: &str) {
        let asked = NodeDeletion { step: DeletionStep::AwaitingConfirmation, refusal: None };
        self.0.insert(node_id.to_string(), asked);
    }

    /// Whether to send the request: only once per confirmation.
    fn confirm(&mut self, node_id: &str) -> bool {
        match self.0.get_mut(node_id) {
            Some(deletion) if deletion.step == DeletionStep::AwaitingConfirmation => {
                deletion.step = DeletionStep::Deleting;
                true
            }
            _ => false,
        }
    }

    fn refused(&mut self, node_id: &str, reason: String) {
        let refused = NodeDeletion { step: DeletionStep::NotAsked, refusal: Some(reason) };
        self.0.insert(node_id.to_string(), refused);
    }

    fn forget(&mut self, node_id: &str) {
        self.0.remove(node_id);
    }
}

/// Outside the component, because the node pane builds its cards anew on every poll:
/// an open confirmation has to survive that.
static NODE_DELETIONS: LazyLock<ArcRwSignal<NodeDeletions>> =
    LazyLock::new(|| ArcRwSignal::new(NodeDeletions::default()));

/// What to call the node when it is asked for, and what deleting it does.
fn deletion_question(node: Option<&NodeStatus>, node_id: &str) -> String {
    let Some(camera) = node.filter(|node| node.is_camera_only()) else {
        return format!("Delete {node_id} and its records?");
    };
    let is_moving = camera.ptz_status.as_ref().is_some_and(|status| {
        status.state == "slewing" || status.follow.as_ref().is_some_and(|follow| follow.active)
    });
    let answers = matches!(NodeHealth::of(camera), NodeHealth::Online | NodeHealth::Degraded);
    let what_happens = if is_moving || answers { "Stop and remove" } else { "Delete" };
    format!("{what_happens} the camera {node_id} and its records?")
}

/// The server refuses (409) a node whose sensors still report; the reason is shown here.
#[component]
pub fn NodeDeleteControl(node_id: String, button_text: &'static str) -> impl IntoView {
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    let node_id = StoredValue::new(node_id);
    let deletion = Memo::new(move |_| {
        let deletions = NODE_DELETIONS.clone();
        node_id.with_value(|id| deletions.with(|all| all.of(id)))
    });
    let step = Memo::new(move |_| deletion.with(|deletion| deletion.step));
    let record = Memo::new(move |_| {
        nodes.with(|nodes| node_id.with_value(|id| nodes.iter().find(|node| node.node_id == *id).cloned()))
    });
    let is_camera = Memo::new(move |_| record.with(|node| node.as_ref().is_some_and(NodeStatus::is_camera_only)));
    let button_text = move || if is_camera.get() { "Delete camera" } else { button_text };

    let ask = move |_| node_id.with_value(|id| NODE_DELETIONS.update(|all| all.ask(id)));
    let cancel = move |_| node_id.with_value(|id| NODE_DELETIONS.update(|all| all.forget(id)));
    let confirm = move |_| {
        let id = node_id.get_value();
        if NODE_DELETIONS.try_update(|all| all.confirm(&id)) != Some(true) {
            return;
        }
        spawn_local(async move {
            match delete_node(&id).await {
                Ok(()) => {
                    nodes.update(|list| list.retain(|node| node.node_id != id));
                    NODE_DELETIONS.update(|all| all.forget(&id));
                }
                Err(reason) => {
                    let refusal = format!("Not deleted: {}", readable_refusal(&reason));
                    NODE_DELETIONS.update(|all| all.refused(&id, refusal));
                }
            }
        });
    };

    view! {
        <div class="node-delete-row">
            {move || if step.get() == DeletionStep::NotAsked {
                view! {
                    <button
                        class="btn-sm btn-sm--danger"
                        aria-label=move || format!("{} {}", button_text(), node_id.get_value())
                        on:click=ask
                    >{button_text}</button>
                }.into_any()
            } else {
                let is_deleting = move || step.get() == DeletionStep::Deleting;
                view! {
                    <div class="row-actions" role="group" aria-label=format!("Delete {}?", node_id.get_value())>
                        <span>{move || record.with(|node| node_id.with_value(|id| deletion_question(node.as_ref(), id)))}</span>
                        <button class="btn-sm btn-sm--danger" disabled=is_deleting on:click=confirm>
                            {move || if is_deleting() { "Deleting…" } else { "Confirm delete" }}
                        </button>
                        <button class="btn-sm" disabled=is_deleting on:click=cancel>"Cancel"</button>
                    </div>
                }.into_any()
            }}
            {move || deletion.get().refusal.map(|reason| view! { <p class="row-error" role="alert">{reason}</p> })}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_confirmation_belongs_to_one_node_and_sends_once() {
        let mut deletions = NodeDeletions::default();
        assert!(!deletions.confirm("ridge"), "nothing was asked yet");
        deletions.ask("ridge");
        assert_eq!(deletions.of("ridge").step, DeletionStep::AwaitingConfirmation);
        assert_eq!(deletions.of("creek"), NodeDeletion::default());
        assert!(deletions.confirm("ridge"));
        assert!(!deletions.confirm("ridge"), "a second click must not send again");
    }

    #[test]
    fn the_question_says_that_a_camera_in_use_is_stopped() {
        let question = |health: &str, capabilities: &[&str], state: &str| {
            let node = serde_json::json!({
                "id": "a", "health_status": health, "capabilities": capabilities, "ptz_status": {"state": state},
            });
            deletion_question(Some(&serde_json::from_value(node).unwrap()), "a")
        };
        assert_eq!(question("online", &["ptz_camera"], "idle"), "Stop and remove the camera a and its records?");
        assert_eq!(question("offline", &["ptz_camera"], "slewing"), "Stop and remove the camera a and its records?");
        assert_eq!(question("offline", &["ptz_camera"], "offline"), "Delete the camera a and its records?");
        assert_eq!(question("offline", &["ptz_camera", "audio"], "idle"), "Delete a and its records?");
        assert_eq!(deletion_question(None, "a"), "Delete a and its records?");
    }

    #[test]
    fn a_refusal_stays_until_the_next_attempt() {
        let mut deletions = NodeDeletions::default();
        deletions.ask("ridge");
        deletions.confirm("ridge");
        deletions.refused("ridge", "still active".to_string());
        assert_eq!(deletions.of("ridge").refusal.as_deref(), Some("still active"));
        assert_eq!(deletions.of("ridge").step, DeletionStep::NotAsked);
        deletions.ask("ridge");
        assert_eq!(deletions.of("ridge").refusal, None);
        deletions.forget("ridge");
        assert_eq!(deletions.of("ridge"), NodeDeletion::default());
    }
}
