//! Sends Stop, and keeps sending it.

use super::board::{CameraLine, CameraMovement, MovementBoard, StopState};
use super::known_cameras::{with_known_cameras, KnownCameras};
use crate::api::stop_ptz_node;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// A Stop can reach the server before the movement it is meant for, or get lost.
const STOP_REPEAT_MS: u32 = 1_000;
/// The server gives the camera 1.5 s to answer.
const STOP_CONFIRMATION_EXPECTED_MS: u32 = 2_000;
/// With `STOP_REPEAT_MS`, longer than an action can take (`ACTION_TIMEOUT_MS` in `api/alert_actions.rs`).
const MAX_STOP_ATTEMPTS: u32 = 180;
/// The end of a held move. The server ends it by itself 0.9 s after the last renewal.
const MAX_RELEASE_ATTEMPTS: u32 = 5;
/// A line does not vanish at once, or a further press on Stop would hit what lies below it.
const LINGER_MS: u32 = 1_500;

#[derive(Clone, Copy)]
pub struct CameraMovements {
    board: RwSignal<MovementBoard>,
    press_count: StoredValue<u32>,
    pub(super) known_cameras: KnownCameras,
}

/// Call once in the app; views get it with `use_camera_movements`.
pub fn provide_camera_movements() {
    provide_context(CameraMovements {
        board: RwSignal::new(MovementBoard::default()),
        press_count: StoredValue::new(0),
        known_cameras: KnownCameras::load(),
    });
}

pub fn use_camera_movements() -> CameraMovements {
    use_context::<CameraMovements>().expect("CameraMovements")
}

impl CameraMovements {
    fn change<T>(self, change: impl FnOnce(&mut MovementBoard) -> T) -> T {
        self.board.try_update(change).expect("the board lives as long as the page")
    }

    /// While `is_state_unknown` also the cameras of which nothing is known but the name.
    pub(super) fn lines(self, is_state_unknown: Memo<bool>) -> Memo<Vec<CameraLine>> {
        Memo::new(move |_| {
            let lines = self.board.with(MovementBoard::lines);
            if !is_state_unknown.get() {
                return lines;
            }
            let mut lines = with_known_cameras(lines, self.known_cameras.names());
            for line in lines.iter_mut().filter(|line| line.stop.is_none()) {
                line.stop = self.board.with(|board| board.stop_state(&line.camera_id));
            }
            lines
        })
    }

    /// For its Stop while the list of devices is missing.
    pub fn remember_camera(self, camera_id: &str, camera_name: &str) {
        self.known_cameras.remember(camera_id, camera_name);
    }

    pub fn show(self, movement: CameraMovement) {
        self.change(|board| board.show(movement));
    }

    /// Goes on as `movement`, without a moment in which it is not shown.
    pub fn take_over(self, key: &str, movement: CameraMovement) {
        self.change(|board| board.take_over(key, movement));
    }

    /// Known to have ended. Nothing happens for a key that is not shown.
    pub fn end(self, key: &str) {
        if !self.is_shown(key) {
            return;
        }
        self.change(|board| board.end(key));
        let key = key.to_string();
        spawn_local(async move {
            TimeoutFuture::new(LINGER_MS).await;
            self.change(|board| board.drop_ended(&key));
        });
    }

    pub fn is_shown(self, key: &str) -> bool {
        self.board.with_untracked(|board| board.is_open(key))
    }

    /// Reactive. While true, nothing new should be asked of the camera.
    pub fn is_stopping(self, camera_id: &str) -> bool {
        self.board.with(|board| board.is_stopping(camera_id))
    }

    pub fn is_stopping_untracked(self, camera_id: &str) -> bool {
        self.board.with_untracked(|board| board.is_stopping(camera_id))
    }

    pub fn stop_state(self, camera_id: &str) -> Memo<Option<StopState>> {
        let camera_id = camera_id.to_string();
        Memo::new(move |_| self.board.with(|board| board.stop_state(&camera_id)))
    }

    /// Stops the camera now, then again each second; see the module. A further press starts anew.
    pub fn stop(self, camera_id: &str, camera_name: &str) {
        self.press_count.update_value(|count| *count = count.wrapping_add(1));
        let number = self.press_count.get_value();
        self.change(|board| board.press_stop(number, camera_id, camera_name));

        let late_camera_id = camera_id.to_string();
        spawn_local(async move {
            TimeoutFuture::new(STOP_CONFIRMATION_EXPECTED_MS).await;
            self.change(|board| board.stop_is_late(&late_camera_id, number));
        });

        let camera_id = camera_id.to_string();
        spawn_local(async move {
            for attempt in 1..=MAX_STOP_ATTEMPTS {
                self.send_stop(camera_id.clone(), number, attempt);
                TimeoutFuture::new(STOP_REPEAT_MS).await;
                if !self.board.with_untracked(|board| board.needs_another_stop(&camera_id, number)) {
                    break;
                }
            }
            self.change(|board| board.end_stop(&camera_id, number));
        });
    }

    /// On its own, so that one without an answer does not hold back the next.
    fn send_stop(self, camera_id: String, number: u32, attempt: u32) {
        spawn_local(async move {
            let answer = stop_ptz_node(&camera_id, None).await;
            let ended_keys = self.change(|board| board.stop_answered(&camera_id, number, attempt, answer));
            for key in ended_keys {
                self.end(&key);
            }
        });
    }

    /// Ends one held move and nothing else. `report` gets the problem when no attempt was confirmed.
    pub fn release_held_move(self, camera_id: String, hold_id: String, report: impl Fn(String) + 'static) {
        let is_confirmed = StoredValue::new(false);
        let problem = StoredValue::new("no answer".to_string());
        spawn_local(async move {
            for _ in 0..MAX_RELEASE_ATTEMPTS {
                let (camera_id, hold_id) = (camera_id.clone(), hold_id.clone());
                spawn_local(async move {
                    match stop_ptz_node(&camera_id, Some(&hold_id)).await {
                        Ok(()) => is_confirmed.set_value(true),
                        Err(reason) => problem.set_value(reason),
                    }
                });
                TimeoutFuture::new(STOP_REPEAT_MS).await;
                if is_confirmed.get_value() {
                    return;
                }
            }
            report(format!("Stop not confirmed: {}", problem.get_value()));
        });
    }

    pub fn give_way_to_held_move(self, camera_id: &str) {
        if self.board.with_untracked(|board| board.stop_state(camera_id).is_some()) {
            self.change(|board| board.give_way_to_held_move(camera_id));
        }
    }
}
