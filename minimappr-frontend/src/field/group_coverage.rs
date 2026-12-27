//! Who this phone exchanges calls with, counted and said in words.
//!
//! The star is the reason for the wording: a joiner sends to the host only,
//! the host sends its own calls to everyone and passes no joiner's calls on.
//! The phone app uses the same relay and codes but another message format, so
//! a phone that runs it can join and still exchanges no calls with this page.

use std::collections::{BTreeMap, BTreeSet};

use super::session_phase::{SessionPhase, SessionRole};

const NOTHING_SHARED_WITH_THE_PHONE_APP: &str = "This page does not share identified sounds with the phone app yet.";

/// What a peer's first message showed. Until then it may be either.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerProgram {
    ThisPage,
    PhoneApp,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupMembers {
    connected_peer_ids: BTreeSet<u32>,
    host_peer_id: Option<u32>,
    /// Host only: peers that proved the code. They keep the key when their
    /// connection drops, so this outlives `connected_peer_ids`.
    peer_ids_with_session_key: BTreeSet<u32>,
    peer_programs: BTreeMap<u32, PeerProgram>,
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

    /// True when this is news. The first answer stands: a phone does not
    /// change its program under one peer id.
    pub fn on_peer_program_known(&mut self, peer_id: u32, program: PeerProgram) -> bool {
        let is_news = !self.peer_programs.contains_key(&peer_id);
        self.peer_programs.entry(peer_id).or_insert(program);
        is_news
    }

    pub fn host_peer_id(&self) -> Option<u32> {
        self.host_peer_id
    }

    pub fn is_host(&self, peer_id: u32) -> bool {
        self.host_peer_id == Some(peer_id)
    }

    fn joined_peer_count(&self) -> usize {
        self.connected_peer_ids.intersection(&self.peer_ids_with_session_key).count()
    }

    fn joined_peer_count_running(&self, program: PeerProgram) -> usize {
        let joined = self.connected_peer_ids.intersection(&self.peer_ids_with_session_key);
        joined.filter(|peer_id| self.peer_programs.get(peer_id) == Some(&program)).count()
    }

    fn host_program(&self) -> Option<PeerProgram> {
        self.host_peer_id.and_then(|host| self.peer_programs.get(&host).copied())
    }

    pub fn host_is_connected(&self) -> bool {
        self.host_peer_id.is_some_and(|host| self.connected_peer_ids.contains(&host))
    }

    /// A joiner that has not seen yet whether its host is this page or the app.
    pub fn awaits_what_the_host_runs(&self, phase: SessionPhase) -> bool {
        matches!(phase, SessionPhase::InSession { role: SessionRole::Joiner, relay_connected: true, .. })
            && self.host_is_connected()
            && self.host_program().is_none()
    }

    /// Peers this phone exchanges calls with now, for Diagnostics.
    pub fn reachable_peer_count(&self, phase: SessionPhase) -> usize {
        match phase {
            SessionPhase::InSession { role: SessionRole::Host, relay_connected: true, .. } => self.joined_peer_count_running(PeerProgram::ThisPage),
            SessionPhase::InSession { role: SessionRole::Joiner, relay_connected: true, .. } => {
                usize::from(self.host_is_connected() && self.host_program() == Some(PeerProgram::ThisPage))
            }
            _ => 0,
        }
    }

    pub fn coverage_text(&self, phase: SessionPhase) -> String {
        match phase {
            SessionPhase::Solo => "On your own. Host a session or join one to share identified sounds with other phones that have this page open.".to_string(),
            SessionPhase::Entering { .. } | SessionPhase::Failed { .. } => "Nothing is shared with other phones yet.".to_string(),
            SessionPhase::InSession { relay_connected: false, .. } => {
                "The connection is lost, so nothing is shared now. Reconnecting.".to_string()
            }
            SessionPhase::InSession { role: SessionRole::Host, .. } => self.host_coverage_text(),
            SessionPhase::InSession { role: SessionRole::Joiner, .. } if self.host_is_connected() => match self.host_program() {
                Some(PeerProgram::ThisPage) => "You share identified sounds with the host only, not with others who joined.".to_string(),
                Some(PeerProgram::PhoneApp) => format!("You have joined. The host uses the phone app. {NOTHING_SHARED_WITH_THE_PHONE_APP}"),
                None => format!("You have joined, but nothing is shared with the host so far. {NOTHING_SHARED_WITH_THE_PHONE_APP}"),
            },
            SessionPhase::InSession { role: SessionRole::Joiner, .. } => {
                "The host is not connected, so nothing is shared now.".to_string()
            }
        }
    }

    fn host_coverage_text(&self) -> String {
        let joined = self.joined_peer_count();
        let have_joined = if joined == 1 { "1 phone has joined".to_string() } else { format!("{joined} phones have joined") };
        let with_this_page = self.joined_peer_count_running(PeerProgram::ThisPage);
        let with_the_phone_app = self.joined_peer_count_running(PeerProgram::PhoneApp);
        if joined == 0 {
            "Nobody has joined with the code, or they are not connected.".to_string()
        } else if with_the_phone_app == joined {
            format!("{have_joined} with the phone app. {NOTHING_SHARED_WITH_THE_PHONE_APP}")
        } else if with_this_page == 0 {
            format!("{have_joined}, but nothing is shared so far.")
        } else if with_this_page < joined {
            format!("{have_joined}. You share identified sounds with {with_this_page} of them. {NOTHING_SHARED_WITH_THE_PHONE_APP}")
        } else if joined == 1 {
            format!("{have_joined}. You get the sounds it identifies, and it gets yours.")
        } else {
            format!("{have_joined}. You get the sounds all of them identify, and they get yours, but not each other's.")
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
        members.on_peer_program_known(50, PeerProgram::ThisPage);
        assert_eq!(members.reachable_peer_count(HOSTING), 0);
        members.on_peer_received_session_key(50);
        assert_eq!(members.reachable_peer_count(HOSTING), 1);
        members.on_peer_left(50);
        assert_eq!(members.reachable_peer_count(HOSTING), 0);
        members.on_peer_joined(50, false);
        assert_eq!(members.reachable_peer_count(HOSTING), 1);
        members.on_peer_joined(51, false);
        members.on_peer_received_session_key(51);
        members.on_peer_program_known(51, PeerProgram::ThisPage);
        let text = members.coverage_text(HOSTING);
        assert!(text.starts_with("2 phones") && text.contains("not each other's"), "{text}");
    }

    #[test]
    fn a_joiner_counts_the_host_not_the_others_on_the_relay() {
        let mut members = GroupMembers::default();
        members.on_connected(&[1, 51, 52], Some(1));
        members.on_peer_program_known(1, PeerProgram::ThisPage);
        members.on_peer_program_known(51, PeerProgram::ThisPage);
        assert_eq!(members.reachable_peer_count(JOINED), 1);
        members.on_peer_left(1);
        assert_eq!(members.reachable_peer_count(JOINED), 0);
    }

    #[test]
    fn a_phone_app_is_never_said_to_exchange_calls() {
        const APP_HOST: u32 = 0x1111_0001;
        let mut hosting = GroupMembers::default();
        hosting.on_connected(&[50], Some(1));
        hosting.on_peer_received_session_key(50);
        let not_known_yet = hosting.coverage_text(HOSTING);
        assert!(not_known_yet.contains("nothing is shared so far"), "{not_known_yet}");
        assert!(hosting.on_peer_program_known(50, PeerProgram::PhoneApp));
        assert!(!hosting.on_peer_program_known(50, PeerProgram::PhoneApp));
        let app_only = hosting.coverage_text(HOSTING);
        assert!(app_only.contains(NOTHING_SHARED_WITH_THE_PHONE_APP) && !app_only.contains("You"), "{app_only}");
        assert_eq!(hosting.reachable_peer_count(HOSTING), 0);
        hosting.on_peer_joined(51, false);
        hosting.on_peer_received_session_key(51);
        hosting.on_peer_program_known(51, PeerProgram::ThisPage);
        let mixed = hosting.coverage_text(HOSTING);
        assert!(mixed.contains("You share identified sounds with 1 of them") && mixed.contains(NOTHING_SHARED_WITH_THE_PHONE_APP), "{mixed}");

        let mut joined = GroupMembers::default();
        joined.on_connected(&[], Some(APP_HOST));
        assert!(joined.is_host(APP_HOST) && !joined.is_host(1));
        for _ in 0..2 {
            let text = joined.coverage_text(JOINED);
            assert_eq!(joined.awaits_what_the_host_runs(JOINED), joined.host_program().is_none());
            assert!(!joined.awaits_what_the_host_runs(HOSTING));
            assert!(text.contains(NOTHING_SHARED_WITH_THE_PHONE_APP) && !text.contains("You share"), "{text}");
            assert_eq!(joined.reachable_peer_count(JOINED), 0);
            joined.on_peer_program_known(APP_HOST, PeerProgram::PhoneApp);
        }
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
