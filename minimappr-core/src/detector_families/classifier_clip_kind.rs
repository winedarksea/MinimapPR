//! What kind of audio clip a classifier was given (an event clip around a
//! trigger, a continuous-source clip, ...), as a wire enum. The string
//! spellings are shared with the reference Python implementation in the MinimapPR repository, so
//! renaming a variant is a wire break.

use serde::{Deserialize, Serialize};

/// Absent on the wire = `survey` (every render before the event clips).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierClipKind {
    /// The scheduled long render (`classification_window_seconds`).
    #[default]
    Survey,
    /// A short clip around one triggered event's onset.
    Event,
    /// A short clip on a continuous-source cadence solve.
    Continuous,
}

impl ClassifierClipKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Survey => "survey",
            Self::Event => "event",
            Self::Continuous => "continuous",
        }
    }
}
