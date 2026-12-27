//! One request that sends a camera somewhere, from the press to its answer.

use super::board::{CameraMovement, MovementPhase, Refusal};
use super::stopping::CameraMovements;
use crate::api::MoveFailure;
use gloo_timers::future::TimeoutFuture;
use leptos::task::spawn_local;
use std::future::Future;

/// Why nothing new is asked of a camera until its Stop is over.
pub const BEING_STOPPED_TEXT: &str = "Not now: this camera is being stopped.";
/// The person may look elsewhere: an aim can take many seconds.
const REFUSAL_SHOWN_MS: u32 = 10_000;

impl CameraMovements {
    /// Sends `request` and shows it in the strip, as `text`, until it has ended. Returns whether the
    /// camera arrived. `tell_where_asked` shows why it did not, next to the button that was pressed,
    /// and returns false when that place is gone: then the strip says it.
    pub async fn request_move(
        self,
        camera_id: &str,
        text: &str,
        request: impl Future<Output = Result<(), MoveFailure>>,
        tell_where_asked: impl FnOnce(String) -> bool,
    ) -> bool {
        if self.is_stopping_untracked(camera_id) {
            tell_where_asked(BEING_STOPPED_TEXT.to_string());
            return false;
        }
        let movement = CameraMovement {
            key: format!("asked-{}", self.next_press_number()),
            camera_id: camera_id.to_string(),
            camera_name: camera_id.to_string(),
            text: text.to_string(),
            phase: MovementPhase::Running,
        };
        self.change(|board| board.forget_refusal(camera_id, None));
        self.show(movement.clone());
        match request.await {
            Ok(()) => {
                self.end(&movement.key);
                true
            }
            Err(MoveFailure::NotDone { reason, is_moved_by_another }) => {
                self.end(&movement.key);
                if !tell_where_asked(reason.clone()) {
                    let text = format!("Not done: {text}. {reason}");
                    self.show_refusal(camera_id, Refusal { text, is_moved_by_another });
                }
                false
            }
            Err(MoveFailure::OutcomeUnknown(reason)) => {
                // Its line stays in the strip, so nothing is lost with the place.
                tell_where_asked(format!("Outcome unknown: {}. The camera may still turn.", reason.trim_end_matches('.')));
                self.show(CameraMovement { phase: MovementPhase::Unknown, ..movement });
                false
            }
        }
    }

    fn show_refusal(self, camera_id: &str, refusal: Refusal) {
        let number = self.next_press_number();
        self.change(|board| board.show_refusal(number, camera_id, refusal));
        let camera_id = camera_id.to_string();
        spawn_local(async move {
            TimeoutFuture::new(REFUSAL_SHOWN_MS).await;
            self.change(|board| board.forget_refusal(&camera_id, Some(number)));
        });
    }
}
