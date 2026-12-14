//! How a classifier turns per-frame / per-segment scores into one result
//! (mean, frame maximum, or one row per segment). Mirrors
//! the reference Python implementation in the MinimapPR repository.
//!
//! Why selectable: mean pooling over a 30 s render dilutes a 30 ms gunshot
//! or a 2 s call to nothing; an impulse clip wants the frame maximum, a bird
//! chorus wants one row per segment so labels stay bound to their time.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierScorePooling {
    /// Today's behaviour: scores averaged over the whole clip.
    #[default]
    Mean,
    /// Each class keeps its highest frame score (short transients).
    MaxOverFrames,
    /// One scored row per classifier segment, with its time span.
    PerSegment,
}

impl ClassifierScorePooling {
    pub const ALL: [ClassifierScorePooling; 3] = [
        ClassifierScorePooling::Mean,
        ClassifierScorePooling::MaxOverFrames,
        ClassifierScorePooling::PerSegment,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::MaxOverFrames => "max_over_frames",
            Self::PerSegment => "per_segment",
        }
    }

    pub fn from_wire_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|pooling| pooling.as_str() == name)
    }
}
