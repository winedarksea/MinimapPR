//! What is wrong with the session now, for the top of the page: next to the
//! badge, which has room for two words only.

use super::join_code_state::JoinCodeState;
use super::session_phase::SessionPhase;

/// This phone's identified sounds that the others in the session did not get.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnsentSounds {
    pub not_sent: u32,
    /// The relay dropped something this phone sent and does not say what.
    pub relay_dropped_a_message: bool,
}

impl UnsentSounds {
    fn text(self) -> Option<String> {
        match self {
            Self { not_sent: 0, relay_dropped_a_message: false } => None,
            Self { not_sent: 0, relay_dropped_a_message: true } => {
                Some("The relay did not pass on everything this phone sent. The other phones may miss a sound.".to_string())
            }
            Self { not_sent: 1, .. } => Some("1 sound this phone identified did not reach the other phones.".to_string()),
            Self { not_sent, .. } => Some(format!("{not_sent} sounds this phone identified did not reach the other phones.")),
        }
    }
}

pub fn session_notice_texts(phase: SessionPhase, join_code: &JoinCodeState, unsent: UnsentSounds) -> Vec<String> {
    let connection_lost = phase
        .relay_reconnecting()
        .then(|| "The connection to the relay is lost. Reconnecting. Until then nothing is shared with the other phones.".to_string());
    let code_used_up = matches!(join_code, JoinCodeState::UsedUp { .. })
        .then(|| "The join code no longer works: too many wrong tries. Make a new code below.".to_string());
    [connection_lost, code_used_up, unsent.text()].into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::super::session_phase::SessionRole;
    use super::*;

    const fn hosting(relay_connected: bool) -> SessionPhase {
        SessionPhase::InSession { role: SessionRole::Host, peer_id: 1, relay_connected }
    }

    #[test]
    fn nothing_is_said_while_all_is_well() {
        assert!(session_notice_texts(hosting(true), &JoinCodeState::Usable("K7QX-731904".to_string()), UnsentSounds::default()).is_empty());
    }

    #[test]
    fn every_problem_is_said_and_no_code_is_shown() {
        let used_up = JoinCodeState::UsedUp { renewing: false, renewal_failure: None };
        let unsent = UnsentSounds { not_sent: 2, relay_dropped_a_message: true };
        let texts = session_notice_texts(hosting(false), &used_up, unsent);
        assert_eq!(texts.len(), 3);
        assert!(texts[0].contains("relay is lost") && texts[1].contains("no longer works") && texts[2].starts_with("2 sounds"), "{texts:?}");
        let dropped = UnsentSounds { not_sent: 0, relay_dropped_a_message: true };
        assert!(session_notice_texts(hosting(true), &JoinCodeState::None, dropped)[0].contains("may miss"));
    }
}
