//! Who this phone exchanges calls with, counted and said in words.
//!
//! The star is the reason for the wording: a joiner sends to the host only,
//! the host sends its own calls to everyone and passes no joiner's calls on.

use std::collections::BTreeSet;

use super::session_phase::{SessionPhase, SessionRole};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupMembers {
    connected_peer_ids: BTreeSet<u32>,
    host_peer_id: Option<u32>,
    /// Host only: peers that proved the code. They keep the key when their
    /// connection drops, so this outlives `connected_peer_ids`.
    peer_ids_with_session_key: BTreeSet<u32>,
}

impl GroupMembers {
    pub fn on_connected(&mut self, connected_peer_ids: &[u32], host_peer_id: Option<u32>) {
        self.connected_peer_ids = connected_peer_ids.iter().copied().chain(host_peer_id).collect();
        self.host_peer_id = host_peer_id;
    }

    pub fn on_peer_joined(&mut self, peer_id: u32, is_host: bool) {
        self.connected_peer_ids.insert(peer_id);
        if is_host {
            self.host_peer_id = Some(peer_id);
        }
    }

    pub fn on_peer_left(&mut self, peer_id: u32) {
        self.connected_peer_ids.remove(&peer_id);
    }

    pub fn on_peer_received_session_key(&mut self, peer_id: u32) {
        self.peer_ids_with_session_key.insert(peer_id);
    }

    fn joined_peer_count(&self) -> usize {
        self.connected_peer_ids.intersection(&self.peer_ids_with_session_key).count()
    }

    fn host_is_connected(&self) -> bool {
        self.host_peer_id.is_some_and(|host| self.connected_peer_ids.contains(&host))
    }

    /// Peers this phone exchanges calls with now, for Diagnostics.
    pub fn reachable_peer_count(&self, phase: SessionPhase) -> usize {
        match phase {
            SessionPhase::InSession { role: SessionRole::Host, relay_connected: true, .. } => self.joined_peer_count(),
            SessionPhase::InSession { role: SessionRole::Joiner, relay_connected: true, .. } => usize::from(self.host_is_connected()),
            _ => 0,
        }
    }

    pub fn coverage_text(&self, phase: SessionPhase) -> String {
        match phase {
            SessionPhase::Solo => "On your own. Host a session or join one to share calls with other phones.".to_string(),
            SessionPhase::Entering { .. } | SessionPhase::Failed { .. } => "No calls are shared with other phones yet.".to_string(),
            SessionPhase::InSession { relay_connected: false, .. } => {
                "The connection is lost, so no calls are shared now. Reconnecting.".to_string()
            }
            SessionPhase::InSession { role: SessionRole::Host, .. } => match self.reachable_peer_count(phase) {
                0 => "Nobody has joined with the code, or they are not connected.".to_string(),
                1 => "1 phone has joined. You get its calls, and it gets yours.".to_string(),
                count => format!("{count} phones have joined. You get the calls of all of them, and they get yours, but not each other's."),
            },
            SessionPhase::InSession { role: SessionRole::Joiner, .. } if self.host_is_connected() => {
                "You share calls with the host only, not with others who joined.".to_string()
            }
            SessionPhase::InSession { role: SessionRole::Joiner, .. } => {
                "The host is not connected, so no calls are shared now.".to_string()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOSTING: SessionPhase = SessionPhase::InSession { role: SessionRole::Host, peer_id: 1, relay_connected: true };
    const JOINED: SessionPhase = SessionPhase::InSession { role: SessionRole::Joiner, peer_id: 50, relay_connected: true };

    #[test]
    fn a_host_counts_only_connected_peers_that_proved_the_code() {
        let mut members = GroupMembers::default();
        members.on_connected(&[], Some(1));
        members.on_peer_joined(50, false);
        assert_eq!(members.reachable_peer_count(HOSTING), 0);
        members.on_peer_received_session_key(50);
        assert_eq!(members.reachable_peer_count(HOSTING), 1);
        members.on_peer_left(50);
        assert_eq!(members.reachable_peer_count(HOSTING), 0);
        members.on_peer_joined(50, false);
        assert_eq!(members.reachable_peer_count(HOSTING), 1);
        members.on_peer_joined(51, false);
        members.on_peer_received_session_key(51);
        let text = members.coverage_text(HOSTING);
        assert!(text.starts_with("2 phones") && text.contains("not each other's"), "{text}");
    }

    #[test]
    fn a_joiner_counts_the_host_not_the_others_on_the_relay() {
        let mut members = GroupMembers::default();
        members.on_connected(&[1, 51, 52], Some(1));
        assert_eq!(members.reachable_peer_count(JOINED), 1);
        members.on_peer_left(1);
        assert_eq!(members.reachable_peer_count(JOINED), 0);
    }

    /// "Peer" is Diagnostics' word. No calls can arrive while the relay is lost.
    #[test]
    fn the_group_card_speaks_of_phones_and_a_lost_relay_reaches_nobody() {
        let mut members = GroupMembers::default();
        members.on_connected(&[50], Some(1));
        members.on_peer_received_session_key(50);
        let lost = |role| SessionPhase::InSession { role, peer_id: 1, relay_connected: false };
        for phase in [SessionPhase::Solo, HOSTING, JOINED, lost(SessionRole::Host), lost(SessionRole::Joiner)] {
            let text = members.coverage_text(phase);
            assert!(!text.contains("peer") && !text.contains("relay"), "{phase:?}: {text}");
        }
        assert_eq!(members.reachable_peer_count(lost(SessionRole::Host)), 0);
        assert_eq!(members.reachable_peer_count(lost(SessionRole::Joiner)), 0);
    }
}
