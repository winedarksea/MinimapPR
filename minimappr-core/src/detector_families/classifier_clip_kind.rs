//! What a classifier render's audio is: `classifier_render.clip_kind` on the
//! sidecar manifest. Mirrors `minimappr/api/classifier_render_clip_contract.py`.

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
