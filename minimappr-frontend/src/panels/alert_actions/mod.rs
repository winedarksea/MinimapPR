//! What a person can do with an alert. `menu` shows it, `work` sends it and keeps what
//! became of it for as long as the page is open, `action_text` puts it in words.
//!
//! Actions come from the server (`GET /api/v1/alerts/{id}/actions`), so a new one needs
//! nothing here but its words in `action_text`. A row of the history that is `running`
//! shows Stop when its destination is a camera.

mod action_text;
mod lost_answers;
mod menu;
mod work;

pub use menu::AlertActionMenu;
pub use work::{provide_alert_work, use_alert_work, StatusChange};
