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

    pub fn coverage_text(&self, phase: SessionPhase) -> String {
        match phase {
            SessionPhase::Solo | SessionPhase::Entering { .. } | SessionPhase::Failed { .. } => {
                "0 peers. No calls from other phones arrive now.".to_string()
            }
            SessionPhase::InSession { relay_connected: false, .. } => {
                "0 peers reachable while the relay connection is lost. No calls arrive now.".to_string()
            }
            SessionPhase::InSession { role: SessionRole::Host, .. } => match self.joined_peer_count() {
                0 => "0 peers. Nobody has joined with the code, or they are not connected.".to_string(),
                1 => "1 peer joined and connected. This phone lists the calls it sends, and sends its own calls to it.".to_string(),
                count => format!(
                    "{count} peers joined and connected. This phone lists the calls each one sends, and sends its own calls to all. \
                     Peers do not get each other's calls."
                ),
            },
            SessionPhase::InSession { role: SessionRole::Joiner, .. } if self.host_is_connected() => {
                "1 peer: the host. This phone exchanges calls with the host only; calls from others who joined do not arrive here.".to_string()
            }
            SessionPhase::InSession { role: SessionRole::Joiner, .. } => {
                "0 peers. The host is not connected, so no calls are exchanged.".to_string()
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
        assert!(members.coverage_text(HOSTING).starts_with("0 peers"));
        members.on_peer_received_session_key(50);
        assert!(members.coverage_text(HOSTING).starts_with("1 peer "));
        members.on_peer_left(50);
        assert!(members.coverage_text(HOSTING).starts_with("0 peers"));
        members.on_peer_joined(50, false);
        assert!(members.coverage_text(HOSTING).starts_with("1 peer "));
        members.on_peer_joined(51, false);
        members.on_peer_received_session_key(51);
        let text = members.coverage_text(HOSTING);
        assert!(text.starts_with("2 peers") && text.contains("do not get each other's calls"), "{text}");
    }

    #[test]
    fn a_joiner_counts_the_host_not_the_others_on_the_relay() {
        let mut members = GroupMembers::default();
        members.on_connected(&[1, 51, 52], Some(1));
        assert!(members.coverage_text(JOINED).starts_with("1 peer: the host"));
        members.on_peer_left(1);
        assert!(members.coverage_text(JOINED).starts_with("0 peers"));
    }
}
