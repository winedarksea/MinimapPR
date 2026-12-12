//! The joint-coverage pair rule and coverage pair weights of one solve
//! (pair rule 1b, `docs/localization_solve_contract.md` §6.1; Python
//! `minimappr/core/localization_pair_coverage.py`).
//!
//! The whole-channel gate (`eligible_localization_channels`) admits each
//! channel on its own coverage. Two channels can each pass it with disjoint
//! gaps and still share too little real audio, so once the solve's windows
//! exist every still-admitted pair is judged on its joint covered fraction:
//! below `localization_pair_min_covered_fraction` it is excluded
//! (`CoverageBelowThreshold`), otherwise SRP weights it by that fraction.
//! `compute()` also runs before any window is cut (dispatch templates), so
//! the rule cannot live there.

use minimappr_core::localization_pair_coverage::{PairCoveragePolicy, SensorPairCoverage};
use minimappr_core::localization_sensor_entry::{ExcludedSensorPair, SolveExclusionReason};

use super::{reporter_connected_sensor_indices, SolvePairAdmission};
use crate::{
    dsp_worker::{LocalizationChannelState, SolveSensorLayout},
    localization_solve_config::LocalizationSolveConfig,
};

impl SolvePairAdmission {
    /// Applies the joint-coverage rule to `channel_states` (indexed by
    /// buffer channel = layout sensor) and recomputes the solve's connected
    /// sensors. A solve whose windows have no gap is left exactly as it was.
    pub(crate) fn exclude_low_joint_coverage_pairs(
        &mut self,
        layout: &SolveSensorLayout,
        channel_states: &[LocalizationChannelState],
        config: &LocalizationSolveConfig,
        sample_rate_hz: u32,
    ) {
        let coverage_masks: Vec<&[bool]> = channel_states
            .iter()
            .take(layout.sensor_count())
            .map(|state| state.coverage_mask.as_slice())
            .collect();
        self.pair_coverage = SensorPairCoverage::from_coverage_masks(
            pair_coverage_policy(config),
            &coverage_masks,
            sample_rate_hz,
        );
        let Some(pair_coverage) = self.pair_coverage.as_ref() else {
            return;
        };
        let active = &self.admitted_active_sensor_indices;
        let mut low_coverage_pairs = Vec::new();
        for (left_position, &sensor_index_a) in active.iter().enumerate() {
            for &sensor_index_b in &active[left_position + 1..] {
                if self.admits_pair(sensor_index_a, sensor_index_b)
                    && !pair_coverage.admits_pair(sensor_index_a, sensor_index_b)
                {
                    low_coverage_pairs.push(ExcludedSensorPair {
                        sensor_index_a,
                        sensor_index_b,
                        reason: SolveExclusionReason::CoverageBelowThreshold,
                    });
                }
            }
        }
        self.coverage_excluded_pair_count = low_coverage_pairs.len();
        if low_coverage_pairs.is_empty() {
            return;
        }
        self.excluded_pairs.extend(low_coverage_pairs);
        let connected = reporter_connected_sensor_indices(layout, active, &self.excluded_pairs);
        self.solve_sensor_indices = self.sensors_with_an_admitted_pair(connected);
    }

    /// `sensors` without any that shares no admitted pair with another of
    /// them, repeated until stable. The connectivity walk keeps every
    /// reporter sensor as a seed, so a reporter channel whose pairs all
    /// failed would otherwise stay in the solve (and its tier count); Python
    /// `coverage_admitted_sensor_ids` applies the same rule.
    fn sensors_with_an_admitted_pair(&self, mut sensors: Vec<usize>) -> Vec<usize> {
        loop {
            let paired: Vec<usize> = sensors
                .iter()
                .copied()
                .filter(|&sensor| {
                    sensors
                        .iter()
                        .any(|&partner| partner != sensor && self.admits_pair(sensor, partner))
                })
                .collect();
            if paired.len() == sensors.len() {
                return sensors;
            }
            sensors = paired;
        }
    }

    /// `(pairs_coverage_excluded, pairs_coverage_downweighted)` as Python's
    /// `LocalizationResult` reports them: `None` when no window had a gap.
    /// Down-weighted pairs are the admitted pairs among the solve's sensors
    /// whose joint fraction is below 1.
    pub(crate) fn pair_coverage_counts(&self) -> Option<(usize, usize)> {
        let pair_coverage = self.pair_coverage.as_ref()?;
        let solve = &self.solve_sensor_indices;
        let downweighted = solve
            .iter()
            .enumerate()
            .flat_map(|(left, &a)| solve[left + 1..].iter().map(move |&b| (a, b)))
            .filter(|&(a, b)| self.admits_pair(a, b) && pair_coverage.pair_weight(a, b) < 1.0)
            .count();
        Some((self.coverage_excluded_pair_count, downweighted))
    }

    /// SRP weight of an admitted pair: its joint covered fraction below full
    /// coverage, exactly 1.0 otherwise (and for every pair of a gapless solve).
    pub(crate) fn pair_weight(&self, sensor_index_a: usize, sensor_index_b: usize) -> f32 {
        self.pair_coverage.as_ref().map_or(1.0, |coverage| {
            coverage.pair_weight(sensor_index_a, sensor_index_b) as f32
        })
    }
}

fn pair_coverage_policy(config: &LocalizationSolveConfig) -> PairCoveragePolicy {
    PairCoveragePolicy {
        minimum_pair_covered_fraction: config.localization_pair_min_covered_fraction,
        gap_dilation_seconds: config.localization_pair_coverage_gap_dilation_seconds,
    }
}

#[cfg(test)]
#[path = "dsp_solve_pair_coverage_tests.rs"]
mod dsp_solve_pair_coverage_tests;
