//! The host's join code as shown: usable, or ended and waiting for a new one.

use super::session_phase::SessionEntryFailure;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinCodeEnd {
    /// Every join with it is refused, a right one too.
    TooManyWrongTries,
    /// The relay no longer knows it.
    RanOut,
}

impl JoinCodeEnd {
    pub fn text(self) -> &'static str {
        match self {
            Self::TooManyWrongTries => "The join code no longer works: too many wrong tries.",
            Self::RanOut => "The join code has run out: a code works for a few minutes only.",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum JoinCodeState {
    #[default]
    None,
    Usable(String),
    Ended { end: JoinCodeEnd, renewing: bool, renewal_failure: Option<SessionEntryFailure> },
}

impl JoinCodeState {
    pub fn usable_code(&self) -> Option<&str> {
        match self {
            Self::Usable(code) => Some(code),
            Self::None | Self::Ended { .. } => None,
        }
    }

    pub fn ended_because(&self) -> Option<JoinCodeEnd> {
        match self {
            Self::Ended { end, .. } => Some(*end),
            Self::None | Self::Usable(_) => None,
        }
    }

    pub fn ended_text(&self) -> Option<String> {
        let Self::Ended { end, renewing, renewal_failure } = self else { return None };
        let step = match (renewing, renewal_failure) {
            (true, _) => " Getting a new code.".to_string(),
            (false, Some(failure)) => format!(" No new code: {}", failure.text()),
            (false, None) => String::new(),
        };
        Some(format!("{} Phones that joined stay in the session.{step}", end.text()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ended_code_is_never_offered() {
        assert_eq!(JoinCodeState::Usable("K7QX-731904".to_string()).usable_code(), Some("K7QX-731904"));
        let failed = JoinCodeState::Ended { end: JoinCodeEnd::RanOut, renewing: false, renewal_failure: Some(SessionEntryFailure::RelayUnreachable) };
        assert_eq!(failed.usable_code(), None);
        let text = failed.ended_text().unwrap();
        assert!(text.contains("has run out") && text.contains("cannot be reached"), "{text}");
    }
}
