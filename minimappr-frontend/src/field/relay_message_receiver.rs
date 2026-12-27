//! What happens to messages from peers: accepted detections go to the
//! results, everything goes to the relay log, nothing else is acted on.

use leptos::prelude::{GetUntracked, Update, WithUntracked};
use minimappr_core::protocol::detection_messages::DetectionEvent;
use minimappr_core::protocol::FieldMessage;
use minimappr_transport::relay_client_events::RelayClientInboundStatistics;

use super::field_results::{FieldResult, ResultSource};
use super::field_signals::FieldSignals;
use super::peer_detection_check::check_peer_detection;
use super::relay_message_presenter::describe_field_message;
use super::results_feed::list_result;
use crate::state::AppState;

pub fn receive_peer_message(sender_peer_id: u32, message: &FieldMessage, signals: FieldSignals, app_state: &AppState) {
    signals.relay_sealed_messages_received.update(|count| *count += 1);
    signals.log_relay(format!("sealed from {sender_peer_id}: {}", describe_field_message(message)));
    if let FieldMessage::DetectionEvent(detection) = message {
        list_peer_detection(sender_peer_id, detection, signals, app_state);
    }
}

fn list_peer_detection(sender_peer_id: u32, detection: &DetectionEvent, signals: FieldSignals, app_state: &AppState) {
    let is_host = signals.group_members.with_untracked(|members| members.is_host(sender_peer_id));
    // Also for a detection that is refused: numbers only have to stay the same.
    let phone_number = signals.phone_numbers.try_update(|numbers| numbers.number_of(sender_peer_id)).unwrap_or_default();
    match check_peer_detection(sender_peer_id, detection, signals.birdnet_label_count.get_untracked()) {
        Ok(call) => {
            let result = FieldResult {
                listening_run: signals.listening_run.get_untracked(),
                source: ResultSource::Peer { peer_id: sender_peer_id, is_host, phone_number },
                sequence: detection.local_sequence,
                window_first_device_sample_index: detection.window_first_device_sample_index,
                label_row: call.label_row,
                score: call.score,
                unix_milliseconds: js_sys::Date::now(),
            };
            list_result(result, false, signals, app_state);
        }
        Err(refusal) => signals.log_relay(format!("detection from {sender_peer_id} not shown: {}", refusal.text())),
    }
}

/// The transport drops messages it cannot open or decode and only counts
/// them; this turns new ones into a log line.
#[derive(Default)]
pub struct UnreadableMessageLog {
    already_logged: u64,
}

impl UnreadableMessageLog {
    pub fn line_for_new(&mut self, statistics: &RelayClientInboundStatistics) -> Option<String> {
        let unreadable = statistics.undecodable_field_frames
            + statistics.malformed_relay_frames
            + statistics.authentication_failures
            + statistics.sender_mismatches
            + statistics.clip_chunks_rejected;
        let new = unreadable.saturating_sub(self.already_logged);
        self.already_logged = unreadable;
        (new > 0).then(|| format!("{new} unreadable message(s) dropped"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_unreadable_message_is_logged_once() {
        let mut log = UnreadableMessageLog::default();
        let mut statistics = RelayClientInboundStatistics::default();
        assert_eq!(log.line_for_new(&statistics), None);
        statistics.undecodable_field_frames = 2;
        assert_eq!(log.line_for_new(&statistics).as_deref(), Some("2 unreadable message(s) dropped"));
        assert_eq!(log.line_for_new(&statistics), None);
    }
}
