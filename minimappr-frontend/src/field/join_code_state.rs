//! The host's join code as shown: usable, or used up and waiting for a new one.

use super::session_phase::SessionEntryFailure;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum JoinCodeState {
    #[default]
    None,
    Usable(String),
    /// Too many wrong tries: every join with it is refused, a right one too.
    UsedUp { renewing: bool, renewal_failure: Option<SessionEntryFailure> },
}

impl JoinCodeState {
    pub fn usable_code(&self) -> Option<&str> {
        match self {
            Self::Usable(code) => Some(code),
            Self::None | Self::UsedUp { .. } => None,
        }
    }

    pub fn used_up_text(&self) -> Option<String> {
        let Self::UsedUp { renewing, renewal_failure } = self else { return None };
        let step = match (renewing, renewal_failure) {
            (true, _) => " Getting a new code.".to_string(),
            (false, Some(failure)) => format!(" No new code: {}", failure.text()),
            (false, None) => String::new(),
        };
        Some(format!("The join code no longer works: too many wrong tries. Phones that joined stay in the session.{step}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_used_up_code_is_never_offered() {
        assert_eq!(JoinCodeState::Usable("K7QX-731904".to_string()).usable_code(), Some("K7QX-731904"));
        let failed = JoinCodeState::UsedUp { renewing: false, renewal_failure: Some(SessionEntryFailure::RelayUnreachable) };
        assert_eq!(failed.usable_code(), None);
        assert!(failed.used_up_text().unwrap().contains("cannot be reached"));
    }
}
