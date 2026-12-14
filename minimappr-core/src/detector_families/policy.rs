//! Per-family detector policy (solve window, cooldown, classifier clip
//! length and pre-onset, score pooling) parsed from a JSON object keyed by
//! family, each value a partial override of that family's built-in policy,
//! plus per-family enable flags. In MinimapPR these come from the Settings
//! key `localization_detector_family_policies` and the
//! `localization_<family>_family_enabled` booleans.
//!
//! `null` in a resolved policy means "inherit the caller's global value"
//! (localization window, trigger cooldown, event clip length and pre-onset,
//! score pooling), so `broadband` (all `null`) reproduces the class-blind
//! trigger and existing global settings keep their meaning.
//!
//! The enable flag is not part of the JSON: the per-family booleans are the
//! single kill switch, and `broadband` is always enabled.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use super::{ClassifierScorePooling, DetectorFamily};

// --- built-in family defaults (plan Waves 1-3; gates may retune them) ---
/// Impulse: a ~30 ms shot plus onset uncertainty; a longer window dilutes the
/// transient with noise (the solver energy-floor dilution 2A investigates).
const IMPULSE_SOLVE_WINDOW_SECONDS: f64 = 0.04;
/// Impulse: a volley's shots are ~0.1-0.3 s apart; 0.8 s would merge them.
const IMPULSE_COOLDOWN_SECONDS: f64 = 0.2;
/// Impulse: YAMNet's 0.96 s frame holds the shot and its reverberant tail.
const IMPULSE_CLASSIFIER_CLIP_SECONDS: f64 = 1.0;
const IMPULSE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS: f64 = 0.1;
/// Sustained narrowband: bounds memory and latency of an open-to-close solve
/// (a howl lasts 1-3 s).
const SUSTAINED_NARROWBAND_MAX_SOLVE_SPAN_SECONDS: f64 = 4.0;
/// Sustained narrowband: one BirdNET-length segment covers most of a howl.
const SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_SECONDS: f64 = 3.0;
const SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_PRE_ONSET_SECONDS: f64 = 0.5;
/// Continuous source: long enough to integrate a drone's harmonics, short
/// against its motion (25 m/s moves 6 m).
const CONTINUOUS_SOURCE_SOLVE_WINDOW_SECONDS: f64 = 0.25;
/// Continuous source: two fixes a second (target: update interval <= cadence x 1.5).
const CONTINUOUS_SOURCE_CADENCE_SECONDS: f64 = 0.5;
/// Continuous source: the ~2 s drone-head clip.
const CONTINUOUS_SOURCE_CLASSIFIER_CLIP_SECONDS: f64 = 2.0;
const CONTINUOUS_SOURCE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS: f64 = 0.0;

/// How long a family's solve window is and where it sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveSpanPolicy {
    /// `solve_window_seconds` centred as today (event onset or frame centre).
    FixedWindow,
    /// `solve_window_seconds` centred tightly on the detected onset.
    OnsetCentred,
    /// From trigger open to close, capped at `max_solve_span_seconds`.
    TriggerOpenToClose,
}

/// One family's resolved policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectorFamilyPolicy {
    pub enabled: bool,
    pub solve_span_policy: SolveSpanPolicy,
    /// `null` = `localization_window_seconds`.
    pub solve_window_seconds: Option<f64>,
    /// Cap of a `trigger_open_to_close` span; required for that policy.
    pub max_solve_span_seconds: Option<f64>,
    /// `null` = `trigger_cooldown_seconds`.
    pub cooldown_seconds: Option<f64>,
    /// Solve period while open; only (and always) for `continuous_source`.
    pub cadence_seconds: Option<f64>,
    /// `null` = `classifier_event_clip_seconds`.
    pub classifier_clip_seconds: Option<f64>,
    /// `null` = `classifier_event_clip_pre_onset_seconds`.
    pub classifier_clip_pre_onset_seconds: Option<f64>,
    /// `null` = `classifier_score_pooling`.
    pub classifier_score_pooling: Option<ClassifierScorePooling>,
    /// A solve of this family may start a track (else update only).
    pub may_start_track: bool,
}

impl DetectorFamilyPolicy {
    pub fn effective_solve_window_seconds(&self, global_window_seconds: f64) -> f64 {
        self.solve_window_seconds.unwrap_or(global_window_seconds)
    }

    pub fn effective_cooldown_seconds(&self, global_cooldown_seconds: f64) -> f64 {
        self.cooldown_seconds.unwrap_or(global_cooldown_seconds)
    }

    pub fn effective_classifier_clip_seconds(&self, global_clip_seconds: f64) -> f64 {
        self.classifier_clip_seconds.unwrap_or(global_clip_seconds)
    }

    pub fn effective_classifier_clip_pre_onset_seconds(&self, global_pre_onset_seconds: f64) -> f64 {
        self.classifier_clip_pre_onset_seconds
            .unwrap_or(global_pre_onset_seconds)
    }

    pub fn effective_classifier_score_pooling(
        &self,
        global_pooling: ClassifierScorePooling,
    ) -> ClassifierScorePooling {
        self.classifier_score_pooling.unwrap_or(global_pooling)
    }
}

/// Built-in policy of `family` (enable flag false; resolution sets it).
pub fn builtin_detector_family_policy(family: DetectorFamily) -> DetectorFamilyPolicy {
    let inherit_everything = DetectorFamilyPolicy {
        enabled: false,
        solve_span_policy: SolveSpanPolicy::FixedWindow,
        solve_window_seconds: None,
        max_solve_span_seconds: None,
        cooldown_seconds: None,
        cadence_seconds: None,
        classifier_clip_seconds: None,
        classifier_clip_pre_onset_seconds: None,
        classifier_score_pooling: None,
        may_start_track: true,
    };
    match family {
        DetectorFamily::Broadband => inherit_everything,
        DetectorFamily::Impulse => DetectorFamilyPolicy {
            solve_span_policy: SolveSpanPolicy::OnsetCentred,
            solve_window_seconds: Some(IMPULSE_SOLVE_WINDOW_SECONDS),
            cooldown_seconds: Some(IMPULSE_COOLDOWN_SECONDS),
            classifier_clip_seconds: Some(IMPULSE_CLASSIFIER_CLIP_SECONDS),
            classifier_clip_pre_onset_seconds: Some(IMPULSE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS),
            classifier_score_pooling: Some(ClassifierScorePooling::MaxOverFrames),
            ..inherit_everything
        },
        DetectorFamily::SustainedNarrowband => DetectorFamilyPolicy {
            solve_span_policy: SolveSpanPolicy::TriggerOpenToClose,
            max_solve_span_seconds: Some(SUSTAINED_NARROWBAND_MAX_SOLVE_SPAN_SECONDS),
            classifier_clip_seconds: Some(SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_SECONDS),
            classifier_clip_pre_onset_seconds: Some(
                SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_PRE_ONSET_SECONDS,
            ),
            classifier_score_pooling: Some(ClassifierScorePooling::Mean),
            ..inherit_everything
        },
        DetectorFamily::ContinuousSource => DetectorFamilyPolicy {
            solve_window_seconds: Some(CONTINUOUS_SOURCE_SOLVE_WINDOW_SECONDS),
            cadence_seconds: Some(CONTINUOUS_SOURCE_CADENCE_SECONDS),
            classifier_clip_seconds: Some(CONTINUOUS_SOURCE_CLASSIFIER_CLIP_SECONDS),
            classifier_clip_pre_onset_seconds: Some(
                CONTINUOUS_SOURCE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS,
            ),
            classifier_score_pooling: Some(ClassifierScorePooling::PerSegment),
            may_start_track: false,
            ..inherit_everything
        },
    }
}

/// `Some(None)` = explicit JSON `null` (inherit); `None` = key absent (keep).
fn explicit_nullable<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// One family's partial override as written in the Settings JSON.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectorFamilyPolicyOverride {
    #[serde(default)]
    pub solve_span_policy: Option<SolveSpanPolicy>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub solve_window_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub max_solve_span_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub cooldown_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub cadence_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub classifier_clip_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub classifier_clip_pre_onset_seconds: Option<Option<f64>>,
    #[serde(default, deserialize_with = "explicit_nullable")]
    pub classifier_score_pooling: Option<Option<ClassifierScorePooling>>,
    #[serde(default)]
    pub may_start_track: Option<bool>,
}

impl DetectorFamilyPolicyOverride {
    fn apply_to(&self, policy: &mut DetectorFamilyPolicy) {
        fn set<T: Clone>(target: &mut T, value: &Option<T>) {
            if let Some(value) = value {
                *target = value.clone();
            }
        }
        set(&mut policy.solve_span_policy, &self.solve_span_policy);
        set(&mut policy.solve_window_seconds, &self.solve_window_seconds);
        set(&mut policy.max_solve_span_seconds, &self.max_solve_span_seconds);
        set(&mut policy.cooldown_seconds, &self.cooldown_seconds);
        set(&mut policy.cadence_seconds, &self.cadence_seconds);
        set(&mut policy.classifier_clip_seconds, &self.classifier_clip_seconds);
        set(
            &mut policy.classifier_clip_pre_onset_seconds,
            &self.classifier_clip_pre_onset_seconds,
        );
        set(&mut policy.classifier_score_pooling, &self.classifier_score_pooling);
        set(&mut policy.may_start_track, &self.may_start_track);
    }
}

pub type DetectorFamilyPolicyOverrides = BTreeMap<DetectorFamily, DetectorFamilyPolicyOverride>;

/// The per-family Settings enable flags (`broadband` is always on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectorFamilyEnables {
    pub impulse: bool,
    pub sustained_narrowband: bool,
    pub continuous_source: bool,
}

impl DetectorFamilyEnables {
    pub fn is_enabled(&self, family: DetectorFamily) -> bool {
        match family {
            DetectorFamily::Broadband => true,
            DetectorFamily::Impulse => self.impulse,
            DetectorFamily::SustainedNarrowband => self.sustained_narrowband,
            DetectorFamily::ContinuousSource => self.continuous_source,
        }
    }
}

/// Every family's resolved policy.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DetectorFamilyPolicySet {
    pub policies: BTreeMap<DetectorFamily, DetectorFamilyPolicy>,
}

impl DetectorFamilyPolicySet {
    pub fn policy(&self, family: DetectorFamily) -> &DetectorFamilyPolicy {
        &self.policies[&family]
    }

    pub fn is_enabled(&self, family: DetectorFamily) -> bool {
        self.policy(family).enabled
    }
}

impl Default for DetectorFamilyPolicySet {
    /// Built-ins with every optional family off: today's behaviour.
    fn default() -> Self {
        resolve_detector_family_policies(
            &DetectorFamilyPolicyOverrides::new(),
            DetectorFamilyEnables::default(),
        )
        .expect("built-in detector family policies are valid")
    }
}

/// Parses the Settings JSON (`{}` = no overrides).
pub fn parse_detector_family_policy_overrides(
    raw_json: &str,
) -> Result<DetectorFamilyPolicyOverrides, String> {
    let value: serde_json::Value = serde_json::from_str(raw_json)
        .map_err(|error| format!("detector family policies are not valid JSON: {error}"))?;
    detector_family_policy_overrides_from_value(&value)
}

pub fn detector_family_policy_overrides_from_value(
    value: &serde_json::Value,
) -> Result<DetectorFamilyPolicyOverrides, String> {
    let Some(by_family) = value.as_object() else {
        return Err("detector family policies must be a JSON object".to_string());
    };
    let mut overrides = DetectorFamilyPolicyOverrides::new();
    for (family_name, override_value) in by_family {
        let family = DetectorFamily::from_wire_name(family_name)
            .ok_or_else(|| format!("unknown detector family {family_name:?}"))?;
        let family_override: DetectorFamilyPolicyOverride =
            serde_json::from_value(override_value.clone())
                .map_err(|error| format!("{family_name}: {error}"))?;
        overrides.insert(family, family_override);
    }
    Ok(overrides)
}

/// Applies overrides and enables to the built-ins, then validates.
pub fn resolve_detector_family_policies(
    overrides: &DetectorFamilyPolicyOverrides,
    enables: DetectorFamilyEnables,
) -> Result<DetectorFamilyPolicySet, String> {
    let mut policies = BTreeMap::new();
    for family in DetectorFamily::ALL {
        let mut policy = builtin_detector_family_policy(family);
        if let Some(family_override) = overrides.get(&family) {
            family_override.apply_to(&mut policy);
        }
        policy.enabled = enables.is_enabled(family);
        validate_detector_family_policy(family, &policy)?;
        policies.insert(family, policy);
    }
    Ok(DetectorFamilyPolicySet { policies })
}

fn validate_detector_family_policy(
    family: DetectorFamily,
    policy: &DetectorFamilyPolicy,
) -> Result<(), String> {
    let name = family.as_str();
    let positive = |field: &str, value: Option<f64>| match value {
        Some(seconds) if !(seconds.is_finite() && seconds > 0.0) => {
            Err(format!("{name}.{field} must be a finite value > 0 or null"))
        }
        _ => Ok(()),
    };
    let non_negative = |field: &str, value: Option<f64>| match value {
        Some(seconds) if !(seconds.is_finite() && seconds >= 0.0) => {
            Err(format!("{name}.{field} must be a finite value >= 0 or null"))
        }
        _ => Ok(()),
    };
    positive("solve_window_seconds", policy.solve_window_seconds)?;
    positive("max_solve_span_seconds", policy.max_solve_span_seconds)?;
    non_negative("cooldown_seconds", policy.cooldown_seconds)?;
    positive("cadence_seconds", policy.cadence_seconds)?;
    positive("classifier_clip_seconds", policy.classifier_clip_seconds)?;
    non_negative(
        "classifier_clip_pre_onset_seconds",
        policy.classifier_clip_pre_onset_seconds,
    )?;
    if policy.solve_span_policy == SolveSpanPolicy::TriggerOpenToClose
        && policy.max_solve_span_seconds.is_none()
    {
        return Err(format!(
            "{name}.max_solve_span_seconds is required for solve_span_policy trigger_open_to_close"
        ));
    }
    let is_continuous = family == DetectorFamily::ContinuousSource;
    if is_continuous && policy.cadence_seconds.is_none() {
        return Err(format!("{name}.cadence_seconds is required for continuous_source"));
    }
    if !is_continuous && policy.cadence_seconds.is_some() {
        return Err(format!(
            "{name}.cadence_seconds applies only to continuous_source; use null"
        ));
    }
    if let (Some(clip_seconds), Some(pre_onset_seconds)) = (
        policy.classifier_clip_seconds,
        policy.classifier_clip_pre_onset_seconds,
    ) {
        if pre_onset_seconds >= clip_seconds {
            return Err(format!(
                "{name}.classifier_clip_pre_onset_seconds must be < classifier_clip_seconds"
            ));
        }
    }
    Ok(())
}
