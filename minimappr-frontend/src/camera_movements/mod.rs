//! Which cameras a person has set in motion from this page, and stopping them.
//!
//! Kept for the whole page and shown in a strip above every view, so that Stop is in reach
//! whatever list, filter or page is open. To use it, take `use_camera_movements()` in a
//! component body. For one request that sends a camera somewhere, `request_move(..)` does it all.
//! For anything else:
//!
//! - `show(CameraMovement { .. })` when a camera starts to turn, and again with the same `key`
//!   to change its text or phase;
//! - `end(key)` when it is known to have ended. An outcome that nobody knows is
//!   `MovementPhase::Unknown` instead: it stays until a Stop is confirmed.
//!
//! The strip has one Stop per camera. Stop is repeated until it is confirmed and every movement
//! that was shown when it was pressed has ended.

mod board;
mod follow;
mod held_move;
mod known_cameras;
mod requested_move;
mod stopping;
mod strip;

pub use board::{CameraMovement, MovementPhase, StopState};
pub use follow::FOLLOW_TEXT;
pub use requested_move::BEING_STOPPED_TEXT;
pub use stopping::{provide_camera_movements, use_camera_movements, CameraMovements};
pub use strip::{StopCameraButton, CameraStrip};
