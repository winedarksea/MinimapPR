//! Python `onset_*` Settings forwarded as ONE JSON env var,
//! `MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON`: the Python
//! `OnsetSrpClusteringConfig` as a dict
//! (`minimappr/core/onset_clustering_sidecar_forwarding.py`). One variable
//! instead of ~55 so the two sides cannot drift key by key.
//!
//! The clustering tunables share field names with
//! `minimappr_core::onset_clustering::OnsetClusteringConfig` (flattened); the
//! sidecar-only fields (master flag, analysis span, buffer wait, dedupe TTL)
//! live here. Absent env = every default = clustering off (today's
//! behaviour). Every field is validated at parse time with the same rule
//! table as Python (`onset_clustering_launch_config_validation.rs`); a bad
//! value fails sidecar startup. Field-by-field parity with the Python dict:
//! `onset_clustering_launch_config_tests.rs` reads
//! `tests/fixtures/onset_clustering_forwarding_cases.json`.

use minimappr_core::onset_clustering::OnsetClusteringConfig;
use serde::{Deserialize, Serialize};

#[path = "onset_clustering_launch_config_validation.rs"]
mod onset_clustering_launch_config_validation;
use onset_clustering_launch_config_validation::{
    ordering_errors, raw_clustering_enabled, raw_field_errors,
};

/// Defaults equal the Python `Settings` `onset_*` defaults (config.py).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OnsetClusteringLaunchConfig {
    /// `localization_onset_clustering_enabled`.
    pub enabled: bool,
    /// Audio kept before the trigger's window centre.
    pub analysis_pre_trigger_seconds: f64,
    /// Audio after the trigger.
    pub analysis_post_trigger_seconds: f64,
    /// Max wait without buffer progress for every node to cover the span.
    pub buffer_wait_max_seconds: f64,
    /// Hard cap on that wait (Python: `max(buffer_wait_max_seconds,
    /// SPAN_WAIT_STAGE_TIMEOUT_FRACTION * classifier_stage_timeout_seconds)`,
    /// computed and forwarded by Python).
    pub buffer_wait_total_cap_seconds: f64,
    /// Consumed onsets are remembered this long (`consumed_onset_memory`).
    pub dedupe_ttl_seconds: f64,
    /// Report band-distinct tentative clusters too (Python:
    /// `onset_attribution_enabled and
    /// onset_attribution_promote_band_distinct_tentative`, derived and
    /// forwarded by Python).
    pub promote_band_distinct_tentative: bool,
    #[serde(flatten)]
    pub clustering: OnsetClusteringConfig,
}

impl Default for OnsetClusteringLaunchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            analysis_pre_trigger_seconds: 0.3,
            analysis_post_trigger_seconds: 1.2,
            buffer_wait_max_seconds: 3.0,
            // max(3.0, 0.5 * classifier_stage_timeout_seconds = 30.0).
            buffer_wait_total_cap_seconds: 15.0,
            dedupe_ttl_seconds: 6.0,
            promote_band_distinct_tentative: false,
            clustering: OnsetClusteringConfig::default(),
        }
    }
}

#[derive(clap::Args, Clone, Debug)]
pub struct OnsetClusteringLaunchArgs {
    #[arg(
        long,
        env = "MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON",
        value_parser = parse_onset_clustering_launch_config_json
    )]
    onset_clustering_config_json: Option<OnsetClusteringLaunchConfig>,
}

impl OnsetClusteringLaunchArgs {
    pub fn into_config(self) -> OnsetClusteringLaunchConfig {
        self.onset_clustering_config_json.unwrap_or_default()
    }
}

/// A malformed or (with clustering enabled) out-of-range value fails startup
/// rather than silently running defaults or a policy nobody configured.
pub(crate) fn parse_onset_clustering_launch_config_json(
    raw: &str,
) -> Result<OnsetClusteringLaunchConfig, String> {
    let invalid = |detail: String| format!("invalid onset clustering config: {detail}");
    let raw_object: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(raw).map_err(|error| invalid(error.to_string()))?;
    let clustering_enabled = raw_clustering_enabled(&raw_object);
    let field_errors = raw_field_errors(&raw_object);
    if !field_errors.is_empty() {
        return Err(invalid(field_errors.join("; ")));
    }
    let config: OnsetClusteringLaunchConfig =
        serde_json::from_value(serde_json::Value::Object(raw_object))
            .map_err(|error| invalid(error.to_string()))?;
    let serde_json::Value::Object(complete) =
        serde_json::to_value(&config).map_err(|error| invalid(error.to_string()))?
    else {
        return Err(invalid("config did not serialize to an object".to_string()));
    };
    // Like the field values, ordering only matters while clustering is on.
    let ordering = if clustering_enabled {
        ordering_errors(&complete)
    } else {
        Vec::new()
    };
    if !ordering.is_empty() {
        return Err(invalid(ordering.join("; ")));
    }
    Ok(config)
}

#[cfg(test)]
#[path = "onset_clustering_launch_config_tests.rs"]
mod onset_clustering_launch_config_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct OnsetClusteringCli {
        #[command(flatten)]
        onset_clustering: OnsetClusteringLaunchArgs,
    }

    #[test]
    fn absent_env_is_clustering_off_with_defaults() {
        let cli = OnsetClusteringCli::try_parse_from(["sidecar"]).unwrap();
        assert_eq!(
            cli.onset_clustering.into_config(),
            OnsetClusteringLaunchConfig::default()
        );
    }

    #[test]
    fn python_dict_shape_parses_into_both_layers() {
        let cli = OnsetClusteringCli::try_parse_from([
            "sidecar",
            "--onset-clustering-config-json",
            r#"{"enabled": true, "analysis_post_trigger_seconds": 1.5,
                "buffer_wait_max_seconds": 2.0, "cluster_max_count": 6,
                "frame_seconds": 0.06}"#,
        ])
        .unwrap();
        let config = cli.onset_clustering.into_config();
        assert!(config.enabled);
        assert_eq!(config.analysis_post_trigger_seconds, 1.5);
        assert_eq!(config.analysis_pre_trigger_seconds, 0.3);
        assert_eq!(config.clustering.cluster_max_count, 6);
        assert_eq!(config.clustering.frame_seconds, 0.06);
        assert!(parse_onset_clustering_launch_config_json("[]").is_err());
    }
}
