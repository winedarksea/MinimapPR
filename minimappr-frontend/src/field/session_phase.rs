//! Where this page is with a relay session, and the words for it. One value,
//! so the badge, the status line and the buttons cannot contradict each other.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRole {
    Host,
    Joiner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEntryStep {
    AskingRelay,
    OpeningConnection,
    /// Joiner only: the relay is connected, the host is not.
    WaitingForHost,
    /// Joiner only: the key exchange runs.
    CheckingCode,
}

/// Holds no server or browser error text: that can contain a role token
/// (the connect address) or a code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEntryFailure {
    NotAJoinCode,
    CodeUnknown,
    CodeExpired,
    CodeUsedUp,
    RelayUnreachable,
    RelayRefused { status_code: u16 },
    RelayAnswerNotUnderstood,
    CodeRefusedByHost,
    CodeCheckFailed,
    BrowserHasNoWebCrypto,
    TimedOut(SessionEntryStep),
}

impl SessionEntryFailure {
    pub fn text(self) -> String {
        match self {
            Self::NotAJoinCode => "This is not a join code. A code has 4 letters or digits, then 6 digits, like K7QX-731904.".to_string(),
            Self::CodeUnknown => "The relay does not know this code. Check it, or ask the host for a new one.".to_string(),
            Self::CodeExpired => "This code has expired. Ask the host for a new one.".to_string(),
            Self::CodeUsedUp => "This code has been used too often. Ask the host for a new one.".to_string(),
            Self::RelayUnreachable => "The relay cannot be reached. Check the internet connection.".to_string(),
            Self::RelayRefused { status_code } => format!("The relay could not do this (HTTP {status_code})."),
            Self::RelayAnswerNotUnderstood => "The relay sent an answer this page does not understand.".to_string(),
            Self::CodeRefusedByHost => {
                "The host refused this code. Check the last 6 digits. After several wrong tries a code stops working; then ask the host for a new one.".to_string()
            }
            Self::CodeCheckFailed => "The code could not be checked with the host.".to_string(),
            Self::BrowserHasNoWebCrypto => "This browser cannot encrypt a session here. Open the page over https.".to_string(),
            Self::TimedOut(SessionEntryStep::AskingRelay | SessionEntryStep::OpeningConnection) => {
                "The relay did not answer in time.".to_string()
            }
            Self::TimedOut(SessionEntryStep::WaitingForHost) => "The host is not connected to the relay.".to_string(),
            Self::TimedOut(SessionEntryStep::CheckingCode) => "The host did not answer in time.".to_string(),
        }
    }

    pub fn from_relay_status(role: SessionRole, status_code: u16) -> Self {
        match (role, status_code) {
            (SessionRole::Joiner, 404) => Self::CodeUnknown,
            (SessionRole::Joiner, 410) => Self::CodeExpired,
            (SessionRole::Joiner, 429) => Self::CodeUsedUp,
            // A proxy or the Worker platform answers these when the relay is down.
            (_, 502..=504) => Self::RelayUnreachable,
            _ => Self::RelayRefused { status_code },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SessionPhase {
    #[default]
    Solo,
    Entering { role: SessionRole, step: SessionEntryStep },
    /// Only with the session key installed.
    InSession { role: SessionRole, peer_id: u32, relay_connected: bool },
    Failed { role: SessionRole, failure: SessionEntryFailure },
}

impl SessionPhase {
    /// Hosting or joining may start.
    pub fn may_enter(self) -> bool {
        matches!(self, Self::Solo | Self::Failed { .. })
    }

    pub fn session_key_installed(self) -> bool {
        matches!(self, Self::InSession { .. })
    }

    pub fn is_joined_to_a_host(self) -> bool {
        matches!(self, Self::InSession { role: SessionRole::Joiner, .. })
    }

    pub fn relay_connected(self) -> bool {
        matches!(self, Self::InSession { relay_connected: true, .. })
    }

    pub fn relay_reconnecting(self) -> bool {
        matches!(self, Self::InSession { relay_connected: false, .. })
    }

    pub fn failure(self) -> Option<(SessionRole, SessionEntryFailure)> {
        match self {
            Self::Failed { role, failure } => Some((role, failure)),
            _ => None,
        }
    }

    pub fn badge_text(self) -> &'static str {
        match self {
            Self::Solo => "Solo",
            Self::Entering { role: SessionRole::Host, .. } => "Starting session",
            Self::Entering { role: SessionRole::Joiner, .. } => "Joining",
            Self::InSession { relay_connected: true, .. } => "Relay online",
            Self::InSession { relay_connected: false, .. } => "Relay reconnecting",
            Self::Failed { role: SessionRole::Host, .. } => "Session failed",
            Self::Failed { role: SessionRole::Joiner, .. } => "Join failed",
        }
    }

    /// For the person waiting: only while hosting or joining is under way.
    pub fn progress_text(self) -> String {
        match self {
            Self::Entering { .. } => self.status_text(),
            _ => String::new(),
        }
    }

    /// For Diagnostics.
    pub fn status_text(self) -> String {
        match self {
            Self::Solo => "Not connected".to_string(),
            Self::Entering { step: SessionEntryStep::AskingRelay, .. } => "Asking the relay".to_string(),
            Self::Entering { step: SessionEntryStep::OpeningConnection, .. } => "Opening the relay connection".to_string(),
            Self::Entering { step: SessionEntryStep::WaitingForHost, .. } => "Waiting for the host".to_string(),
            Self::Entering { step: SessionEntryStep::CheckingCode, .. } => "Checking the code with the host".to_string(),
            Self::InSession { relay_connected: true, peer_id, .. } => format!("Connected as peer {peer_id}"),
            Self::InSession { relay_connected: false, .. } => "Relay connection lost; reconnecting".to_string(),
            Self::Failed { .. } => "Not connected".to_string(),
        }
    }

    pub fn role_text(self) -> &'static str {
        match self {
            Self::InSession { role: SessionRole::Host, .. } => "This phone is the host.",
            Self::InSession { role: SessionRole::Joiner, .. } => "Joined the host's session.",
            _ => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_says_joined_or_online_before_the_key_is_installed() {
        let steps = [
            SessionEntryStep::AskingRelay,
            SessionEntryStep::OpeningConnection,
            SessionEntryStep::WaitingForHost,
            SessionEntryStep::CheckingCode,
        ];
        let before_the_key = steps
            .into_iter()
            .map(|step| SessionPhase::Entering { role: SessionRole::Joiner, step })
            .chain(steps.into_iter().map(|step| SessionPhase::Failed {
                role: SessionRole::Joiner,
                failure: SessionEntryFailure::TimedOut(step),
            }))
            .chain([SessionPhase::Solo]);
        for phase in before_the_key {
            assert!(!phase.session_key_installed() && !phase.relay_connected());
            for text in [phase.badge_text().to_string(), phase.status_text(), phase.role_text().to_string()] {
                let text = text.to_lowercase();
                assert!(!text.contains("joined") && !text.contains("online") && !text.starts_with("connected"), "{phase:?}: {text}");
            }
        }
    }

    #[test]
    fn a_second_entry_waits_until_the_first_has_ended() {
        let entering = SessionPhase::Entering { role: SessionRole::Joiner, step: SessionEntryStep::AskingRelay };
        assert!(!entering.may_enter());
        assert!(SessionPhase::Failed { role: SessionRole::Joiner, failure: SessionEntryFailure::CodeUnknown }.may_enter());
    }

    #[test]
    fn relay_answers_map_to_what_the_person_can_do() {
        assert_eq!(SessionEntryFailure::from_relay_status(SessionRole::Joiner, 404), SessionEntryFailure::CodeUnknown);
        assert_eq!(SessionEntryFailure::from_relay_status(SessionRole::Joiner, 410), SessionEntryFailure::CodeExpired);
        assert_eq!(SessionEntryFailure::from_relay_status(SessionRole::Joiner, 429), SessionEntryFailure::CodeUsedUp);
        assert_eq!(SessionEntryFailure::from_relay_status(SessionRole::Joiner, 502), SessionEntryFailure::RelayUnreachable);
        assert_eq!(SessionEntryFailure::from_relay_status(SessionRole::Joiner, 500), SessionEntryFailure::RelayRefused { status_code: 500 });
        // A host typed no code, so no answer may blame one.
        assert_eq!(
            SessionEntryFailure::from_relay_status(SessionRole::Host, 404),
            SessionEntryFailure::RelayRefused { status_code: 404 }
        );
    }
}
