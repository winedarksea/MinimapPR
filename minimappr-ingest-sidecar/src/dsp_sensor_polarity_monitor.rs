//! Inverted-mic check on the sidecar path. Mirrors the Python
//! `core/sensor_polarity.py` (`SensorPolarityMonitor`) with the same three
//! Settings thresholds.
//!
//! Intra-array pairs search only the positive correlation lobe
//! (`localization_band_policy::PairFrontEnd::positive_peak_only`), which
//! assumes one array's mics share polarity. Each such pair reports
//! |most negative| / most positive correlation in its lag window
//! (`TdoaResult::negative_to_positive_peak_ratio`). A broadband source gives a
//! decisive ratio, far above 1 for an inverted pair and far below for a normal
//! one; tones sit near 1 and are not counted. A sensor whose decisive pairs are
//! mostly inverted over enough pairs is flagged: every pair it joins inverts,
//! while its array-mates invert only in the pairs they share with it.
//!
//! A sensor's counts restart when the operator's `sensor_polarity` flip of it
//! changes (`follow_operator_flips`), so a fixed mic clears on its next solves
//! instead of waiting to be outvoted. An all-zero lag window (a dead channel)
//! reports `NaN` and counts for nothing.
//!
//! Recording takes a short mutex once per published solve (never per sample);
//! the flagged set is surfaced on `/api/v1/dsp/status` `sensor_polarity`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;

use serde::Serialize;
use tracing::warn;

use minimappr_core::gcc_phat::PairTdoa;

use crate::dsp_geometry_config::array_overrides::MAX_POLARITY_OVERRIDE_CHANNELS;
use crate::dsp_worker::sensor_id_for_node_channel;

/// Python `SensorPolarityCheckConfig`; defaults are the Settings defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorPolarityCheckConfig {
    /// A pair counts once |neg|/pos >= this (inverted) or <= its inverse (normal).
    pub decisive_lobe_ratio: f64,
    /// Decisive pairs a sensor needs before it can be flagged.
    pub min_decisive_pairs: u64,
    /// Share of a sensor's decisive pairs that must be inverted to flag it.
    pub inverted_fraction: f64,
}

impl Default for SensorPolarityCheckConfig {
    fn default() -> Self {
        Self {
            decisive_lobe_ratio: 2.0,
            min_decisive_pairs: 30,
            inverted_fraction: 0.8,
        }
    }
}

impl SensorPolarityCheckConfig {
    /// Same bounds as the Python `Settings` validation, so a launch config
    /// Python accepted is never refused here.
    pub fn validated(self) -> Result<Self, String> {
        if !(self.decisive_lobe_ratio.is_finite() && self.decisive_lobe_ratio > 1.0) {
            return Err(format!(
                "localization_polarity_check_decisive_lobe_ratio must be > 1 (got {})",
                self.decisive_lobe_ratio
            ));
        }
        if self.min_decisive_pairs < 1 {
            return Err("localization_polarity_check_min_decisive_pairs must be >= 1".to_string());
        }
        if !(self.inverted_fraction > 0.5 && self.inverted_fraction <= 1.0) {
            return Err(format!(
                "localization_polarity_check_inverted_fraction must be in (0.5, 1] (got {})",
                self.inverted_fraction
            ));
        }
        Ok(self)
    }
}

/// One positive-lobe pair's lobe ratio, by sensor id.
#[derive(Clone, Debug, PartialEq)]
pub struct PairPolarityCheck {
    pub sensor_a: String,
    pub sensor_b: String,
    pub negative_to_positive_peak_ratio: f32,
}

/// The positive-lobe pairs of one solve (`ratio` set) with their sensor ids;
/// `sensor_ids` is indexed by buffer channel.
pub fn pair_polarity_checks(pair_tdoas: &[PairTdoa], sensor_ids: &[&str]) -> Vec<PairPolarityCheck> {
    pair_tdoas
        .iter()
        .filter_map(|pair| {
            let ratio = pair.tdoa.negative_to_positive_peak_ratio?;
            Some(PairPolarityCheck {
                sensor_a: (*sensor_ids.get(pair.ch_a)?).to_string(),
                sensor_b: (*sensor_ids.get(pair.ch_b)?).to_string(),
                negative_to_positive_peak_ratio: ratio,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
struct SensorCounts {
    decisive_pairs: u64,
    inverted_pairs: u64,
}

/// Python `SensorPolarityMonitor`: accumulates lobe ratios across solves.
#[derive(Debug, Default)]
pub struct SensorPolarityMonitor {
    config: SensorPolarityCheckConfig,
    counts: HashMap<String, SensorCounts>,
    suspected: BTreeSet<String>,
    /// Sensors ingest currently negates (operator `sensor_polarity`).
    operator_flipped: HashSet<String>,
    decisive_pair_count: u64,
    inverted_pair_count: u64,
}

/// `/api/v1/dsp/status` `sensor_polarity`; field names match Python
/// `FusionMetrics` (`sensors_suspected_inverted_polarity`,
/// `localization_polarity_*_pair_count`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SensorPolaritySnapshot {
    pub sensors_suspected_inverted_polarity: Vec<String>,
    pub localization_polarity_decisive_pair_count: u64,
    pub localization_polarity_inverted_pair_count: u64,
}

impl SensorPolarityMonitor {
    pub fn new(config: SensorPolarityCheckConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    pub fn record(&mut self, checks: &[PairPolarityCheck]) {
        let decisive = self.config.decisive_lobe_ratio;
        let mut touched: BTreeSet<&str> = BTreeSet::new();
        for check in checks {
            let ratio = f64::from(check.negative_to_positive_peak_ratio);
            let inverted = if ratio.is_nan() {
                continue;
            } else if ratio >= decisive {
                true
            } else if ratio <= 1.0 / decisive {
                false
            } else {
                continue;
            };
            self.decisive_pair_count += 1;
            self.inverted_pair_count += u64::from(inverted);
            for sensor_id in [&check.sensor_a, &check.sensor_b] {
                let counts = match self.counts.get_mut(sensor_id.as_str()) {
                    Some(counts) => counts,
                    None => self.counts.entry(sensor_id.clone()).or_default(),
                };
                counts.decisive_pairs += 1;
                counts.inverted_pairs += u64::from(inverted);
                touched.insert(sensor_id);
            }
        }
        for sensor_id in touched {
            self.update_suspicion(sensor_id);
        }
    }

    /// `flipped_channel_mask` bit `c`: ingest now negates `node_id` channel
    /// `c`. Pairs counted under another flip describe other audio, so those
    /// sensors start over (and lose any flag).
    pub fn follow_operator_flips(&mut self, node_id: &str, channel_count: usize, flipped_channel_mask: u64) {
        for channel in 0..channel_count.min(MAX_POLARITY_OVERRIDE_CHANNELS) {
            let flipped = flipped_channel_mask & (1u64 << channel) != 0;
            let sensor_id = sensor_id_for_node_channel(node_id, channel);
            if self.operator_flipped.contains(&sensor_id) == flipped {
                continue;
            }
            self.counts.remove(&sensor_id);
            self.suspected.remove(&sensor_id);
            if flipped {
                self.operator_flipped.insert(sensor_id);
            } else {
                self.operator_flipped.remove(&sensor_id);
            }
        }
    }

    fn update_suspicion(&mut self, sensor_id: &str) {
        let counts = self.counts[sensor_id];
        if counts.decisive_pairs < self.config.min_decisive_pairs {
            return;
        }
        let fraction = counts.inverted_pairs as f64 / counts.decisive_pairs as f64;
        if fraction >= self.config.inverted_fraction {
            if self.suspected.insert(sensor_id.to_string()) {
                warn!(
                    sensor_id,
                    inverted_pairs = counts.inverted_pairs,
                    decisive_pairs = counts.decisive_pairs,
                    "sensor looks polarity-inverted: most decisive intra-array GCC-PHAT pairs peak \
                     negative, so positive-lobe TDOAs on its pairs are unreliable; check the mic \
                     wiring or set overrides.sensor_polarity"
                );
            }
        } else {
            self.suspected.remove(sensor_id);
        }
    }

    pub fn suspected_inverted_sensors(&self) -> Vec<String> {
        self.suspected.iter().cloned().collect()
    }

    pub fn snapshot(&self) -> SensorPolaritySnapshot {
        SensorPolaritySnapshot {
            sensors_suspected_inverted_polarity: self.suspected_inverted_sensors(),
            localization_polarity_decisive_pair_count: self.decisive_pair_count,
            localization_polarity_inverted_pair_count: self.inverted_pair_count,
        }
    }
}

/// The process-wide monitor, owned by `IngestDiagnostics`.
#[derive(Debug, Default)]
pub struct SharedSensorPolarityMonitor(Mutex<SensorPolarityMonitor>);

impl SharedSensorPolarityMonitor {
    pub fn new(config: SensorPolarityCheckConfig) -> Self {
        Self(Mutex::new(SensorPolarityMonitor::new(config)))
    }

    pub fn record(&self, checks: &[PairPolarityCheck]) {
        if checks.is_empty() {
            return;
        }
        // A poisoned lock only means another recorder panicked mid-update;
        // the counts stay usable.
        let mut monitor = self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        monitor.record(checks);
    }

    pub fn follow_operator_flips(&self, node_id: &str, channel_count: usize, flipped_channel_mask: u64) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .follow_operator_flips(node_id, channel_count, flipped_channel_mask);
    }

    pub fn snapshot(&self) -> SensorPolaritySnapshot {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .snapshot()
    }
}

#[cfg(test)]
#[path = "dsp_sensor_polarity_monitor_tests.rs"]
mod dsp_sensor_polarity_monitor_tests;
