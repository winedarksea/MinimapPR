//! Detector-family, event-clip and score-pooling settings forwarded from
//! Python (use-case plan 0A). Settings key `foo` arrives as env
//! `MINIMAPPR_FOO` (`minimappr/core/detector_family_settings.py`,
//! `ingest_sidecar_runtime.py`). Defaults equal the Python `Settings`
//! defaults (clap literals stay greppable for
//! `tests/test_detector_family_settings.py`); every new behaviour is off by
//! default. One exception: the recent-event solve ledger (default 16
//! entries) replaces the single remembered event, so a scheduled render whose
//! span misses the newest event now repeats the newest event it does cover
//! (`dsp_covered_event_solve.rs`) instead of solving its own trailing window.
//!
//! A malformed policy JSON fails startup: silently solving with a policy
//! Python did not ask for would publish solves Python cannot explain.

use minimappr_core::detector_families::{
    parse_detector_family_policy_overrides, resolve_detector_family_policies,
    ClassifierScorePooling, DetectorFamilyEnables, DetectorFamilyPolicyOverrides,
    DetectorFamilyPolicySet,
};

/// Per-event short classifier clips (plan 1E); off = survey render only.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifierEventClipConfig {
    pub enabled: bool,
    /// Global clip length; a family policy's `classifier_clip_seconds` wins.
    pub clip_seconds: f64,
    /// Audio kept before the onset; a family policy's value wins.
    pub pre_onset_seconds: f64,
    /// Minimum audio time between two event clips of one dispatch gate.
    pub min_interval_seconds: f64,
}

impl Default for ClassifierEventClipConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            clip_seconds: 3.0,
            pre_onset_seconds: 0.5,
            min_interval_seconds: 0.5,
        }
    }
}

/// Continuous-source classifier clips (plan 3E); off = cadence solves are
/// never classified. Needs the continuous-source family enabled too.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifierContinuousClipConfig {
    pub enabled: bool,
    /// Minimum clip-end time between two continuous clips of one dispatch gate.
    pub min_interval_seconds: f64,
}

impl Default for ClassifierContinuousClipConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_interval_seconds: 2.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DetectorFamilyLaunchConfig {
    /// Every family's resolved policy (enable flags applied).
    pub policies: DetectorFamilyPolicySet,
    pub classifier_event_clip: ClassifierEventClipConfig,
    pub classifier_continuous_clip: ClassifierContinuousClipConfig,
    /// Global pooling; a family policy's `classifier_score_pooling` wins.
    pub classifier_score_pooling: ClassifierScorePooling,
    /// Event solves a buffer remembers for covering renders (plan 1E ledger).
    pub localization_recent_event_solve_ledger_max_entries: usize,
    /// Ask the helper for per-segment rows on every render (survey and
    /// event clips) so Python can bind time-bound labels to onset clusters
    /// (plan 1F). Python forwards `onset_attribution_enabled`.
    pub classifier_include_segment_rows: bool,
}

impl Default for DetectorFamilyLaunchConfig {
    fn default() -> Self {
        Self {
            policies: DetectorFamilyPolicySet::default(),
            classifier_event_clip: ClassifierEventClipConfig::default(),
            classifier_continuous_clip: ClassifierContinuousClipConfig::default(),
            classifier_score_pooling: ClassifierScorePooling::Mean,
            localization_recent_event_solve_ledger_max_entries: 16,
            classifier_include_segment_rows: false,
        }
    }
}

#[derive(clap::Args, Clone, Debug)]
pub struct DetectorFamilyArgs {
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES",
        default_value = "{}",
        value_parser = parse_detector_family_policy_overrides
    )]
    localization_detector_family_policies: DetectorFamilyPolicyOverrides,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_IMPULSE_FAMILY_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_impulse_family_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_sustained_narrowband_family_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_continuous_source_cadence_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_EVENT_CLIP_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    classifier_event_clip_enabled: bool,

    #[arg(long, env = "MINIMAPPR_CLASSIFIER_EVENT_CLIP_SECONDS", default_value_t = 3.0)]
    classifier_event_clip_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS",
        default_value_t = 0.5
    )]
    classifier_event_clip_pre_onset_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS",
        default_value_t = 0.5
    )]
    classifier_event_clip_min_interval_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    classifier_continuous_clip_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS",
        default_value_t = 2.0
    )]
    classifier_continuous_clip_min_interval_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_SCORE_POOLING",
        default_value = "mean",
        value_parser = parse_classifier_score_pooling
    )]
    classifier_score_pooling: ClassifierScorePooling,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES",
        default_value_t = 16
    )]
    localization_recent_event_solve_ledger_max_entries: usize,

    #[arg(
        long,
        env = "MINIMAPPR_ONSET_ATTRIBUTION_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    onset_attribution_enabled: bool,
}

impl DetectorFamilyArgs {
    /// Resolves the policy overrides against the enable flags; an override
    /// that resolves to an invalid policy fails startup.
    pub fn into_config(self) -> Result<DetectorFamilyLaunchConfig, String> {
        let enables = DetectorFamilyEnables {
            impulse: self.localization_impulse_family_enabled,
            sustained_narrowband: self.localization_sustained_narrowband_family_enabled,
            continuous_source: self.localization_continuous_source_cadence_enabled,
        };
        let policies =
            resolve_detector_family_policies(&self.localization_detector_family_policies, enables)?;
        Ok(DetectorFamilyLaunchConfig {
            policies,
            classifier_event_clip: ClassifierEventClipConfig {
                enabled: self.classifier_event_clip_enabled,
                clip_seconds: self.classifier_event_clip_seconds,
                pre_onset_seconds: self.classifier_event_clip_pre_onset_seconds,
                min_interval_seconds: self.classifier_event_clip_min_interval_seconds,
            },
            classifier_continuous_clip: ClassifierContinuousClipConfig {
                enabled: self.classifier_continuous_clip_enabled,
                min_interval_seconds: self.classifier_continuous_clip_min_interval_seconds,
            },
            classifier_score_pooling: self.classifier_score_pooling,
            localization_recent_event_solve_ledger_max_entries: self
                .localization_recent_event_solve_ledger_max_entries
                .max(1),
            classifier_include_segment_rows: self.onset_attribution_enabled,
        })
    }
}

fn parse_classifier_score_pooling(raw: &str) -> Result<ClassifierScorePooling, String> {
    ClassifierScorePooling::from_wire_name(raw).ok_or_else(|| {
        let allowed: Vec<&str> = ClassifierScorePooling::ALL
            .iter()
            .map(|pooling| pooling.as_str())
            .collect();
        format!("unknown classifier score pooling {raw:?}; expected one of {allowed:?}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use minimappr_core::detector_families::DetectorFamily;

    #[derive(Parser)]
    struct DetectorFamilyCli {
        #[command(flatten)]
        detector_families: DetectorFamilyArgs,
    }

    #[test]
    fn cli_defaults_equal_config_defaults() {
        let cli = DetectorFamilyCli::try_parse_from(["sidecar"]).unwrap();
        assert_eq!(
            cli.detector_families.into_config().unwrap(),
            DetectorFamilyLaunchConfig::default()
        );
    }

    #[test]
    fn policies_and_enables_parse_from_flags() {
        let cli = DetectorFamilyCli::try_parse_from([
            "sidecar",
            "--localization-detector-family-policies",
            r#"{"impulse": {"cooldown_seconds": 0.1}}"#,
            "--localization-impulse-family-enabled",
            "true",
            "--classifier-score-pooling",
            "max_over_frames",
        ])
        .unwrap();
        let config = cli.detector_families.into_config().unwrap();
        let impulse = config.policies.policy(DetectorFamily::Impulse);
        assert!(impulse.enabled);
        assert_eq!(impulse.cooldown_seconds, Some(0.1));
        assert_eq!(
            config.classifier_score_pooling,
            ClassifierScorePooling::MaxOverFrames
        );
    }

    #[test]
    fn malformed_policies_fail_at_parse_or_resolution() {
        assert!(DetectorFamilyCli::try_parse_from([
            "sidecar",
            "--localization-detector-family-policies",
            r#"{"gunshot": {}}"#,
        ])
        .is_err());
        let cli = DetectorFamilyCli::try_parse_from([
            "sidecar",
            "--localization-detector-family-policies",
            r#"{"impulse": {"cadence_seconds": 0.5}}"#,
        ])
        .unwrap();
        assert!(cli.detector_families.into_config().is_err());
        assert!(parse_classifier_score_pooling("median").is_err());
    }
}
