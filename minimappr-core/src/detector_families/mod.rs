//! Detector families: which kind of acoustic event opened a solve, and the
//! per-family policy (solve span, cooldown, classifier clip, score pooling)
//! that shapes everything downstream of the trigger.
//!
//! Why families: one class-blind trigger (full-band RMS, 0.8 s cooldown, one
//! 80 ms solve) fails each use case differently. A gunshot needs a tight
//! onset-centred solve and a max-over-frames clip; a faint howl needs a solve
//! spanning the whole call; a drone needs a fix every cadence. `broadband` is
//! today's trigger and its policy inherits every existing Settings value, so
//! the default configuration behaves exactly as before.
//!
//! Mirrors `minimappr/core/detector_family_config.py`; both languages read
//! `tests/fixtures/detector_family_policy_cases.json`.

pub mod classifier_clip_kind;
pub mod classifier_score_pooling;
pub mod continuous_source_cadence;
pub mod policy;
pub mod sustained_narrowband_detector;

use serde::{Deserialize, Serialize};

pub use classifier_clip_kind::ClassifierClipKind;
pub use classifier_score_pooling::ClassifierScorePooling;
pub use policy::{
    builtin_detector_family_policy, detector_family_policy_overrides_from_value,
    parse_detector_family_policy_overrides, resolve_detector_family_policies,
    DetectorFamilyEnables, DetectorFamilyPolicy, DetectorFamilyPolicyOverride,
    DetectorFamilyPolicyOverrides, DetectorFamilyPolicySet, SolveSpanPolicy,
};

/// The detector that opened a solve. Absent on the wire = `broadband`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectorFamily {
    /// Today's trigger: absolute RMS gate or noise-floor-relative excess.
    #[default]
    Broadband,
    /// Short transient (gunshot, clap): short-block excess decision.
    Impulse,
    /// Long faint narrowband call (howl): long integration in one band.
    SustainedNarrowband,
    /// A source that keeps sounding (drone): solve every cadence while open.
    ContinuousSource,
}

impl DetectorFamily {
    pub const ALL: [DetectorFamily; 4] = [
        DetectorFamily::Broadband,
        DetectorFamily::Impulse,
        DetectorFamily::SustainedNarrowband,
        DetectorFamily::ContinuousSource,
    ];

    /// The wire spelling (also the key in `localization_detector_family_policies`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Broadband => "broadband",
            Self::Impulse => "impulse",
            Self::SustainedNarrowband => "sustained_narrowband",
            Self::ContinuousSource => "continuous_source",
        }
    }

    pub fn from_wire_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|family| family.as_str() == name)
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
