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
//! behaviour). Plan package 1C owns validation and the field-by-field parity
//! test; package 1A/1B read this config.

use minimappr_core::onset_clustering::OnsetClusteringConfig;
use serde::{Deserialize, Serialize};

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
    /// Consumed onsets are remembered this long (`consumed_onset_memory`).
    pub dedupe_ttl_seconds: f64,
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
            dedupe_ttl_seconds: 6.0,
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

/// A malformed value fails startup rather than silently running defaults.
fn parse_onset_clustering_launch_config_json(raw: &str) -> Result<OnsetClusteringLaunchConfig, String> {
    serde_json::from_str(raw).map_err(|error| format!("invalid onset clustering config: {error}"))
}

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
