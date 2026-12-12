//! Per-pair window coverage of a localization solve: the joint-coverage pair
//! rule and the linear pair weight. Mirrors Python
//! `minimappr/core/localization_pair_coverage.py` line for line (the parity
//! fixtures in `tests/test_localization_pair_coverage_rust_parity.py` pin the
//! two together).
//!
//! Lost packets stay zero-filled in `SensorStreamBuffer` and each window's
//! coverage mask says which samples are real. GCC-PHAT cannot tell zero fill
//! from audio, so a pair is judged by the fraction of the window where *both*
//! sensors hold real audio (the joint fraction): below
//! `minimum_pair_covered_fraction` it is not measured; otherwise its weight
//! scales by that fraction (a pair keeping a fraction f of the window keeps
//! ~f of its correlated energy, and the TDOA variance bound scales with
//! 1 / energy). Two channels can each pass the whole-channel coverage gate
//! with disjoint gaps and still share too little audio; this rule catches it.
//!
//! Defaults and their measurements: see the Python module docstring.

/// Python `DEFAULT_MINIMUM_PAIR_COVERED_FRACTION`.
pub const DEFAULT_MINIMUM_PAIR_COVERED_FRACTION: f64 = 0.85;
/// Python `DEFAULT_GAP_DILATION_SECONDS`.
pub const DEFAULT_GAP_DILATION_SECONDS: f64 = 0.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairCoveragePolicy {
    pub minimum_pair_covered_fraction: f64,
    /// Each gap is extended this long past its end (a causal filter's ring).
    pub gap_dilation_seconds: f64,
}

impl Default for PairCoveragePolicy {
    fn default() -> Self {
        Self {
            minimum_pair_covered_fraction: DEFAULT_MINIMUM_PAIR_COVERED_FRACTION,
            gap_dilation_seconds: DEFAULT_GAP_DILATION_SECONDS,
        }
    }
}

impl PairCoveragePolicy {
    /// Python `int(round(max(0, seconds) * rate))`: round half to even.
    pub fn gap_dilation_samples(&self, sample_rate_hz: u32) -> usize {
        (self.gap_dilation_seconds.max(0.0) * f64::from(sample_rate_hz)).round_ties_even() as usize
    }
}

/// Coverage with every gap extended `dilation_samples` past its end: sample
/// `i` stays covered only when `[i - dilation, i]` holds no gap.
pub fn dilate_gaps_forward(coverage_mask: &[bool], dilation_samples: usize) -> Vec<bool> {
    if dilation_samples == 0 || coverage_mask.iter().all(|covered| *covered) {
        return coverage_mask.to_vec();
    }
    let mut gap_counts = Vec::with_capacity(coverage_mask.len() + 1);
    gap_counts.push(0_usize);
    for covered in coverage_mask {
        gap_counts.push(gap_counts.last().copied().unwrap_or(0) + usize::from(!covered));
    }
    (0..coverage_mask.len())
        .map(|sample_index| {
            let window_start = sample_index.saturating_sub(dilation_samples);
            gap_counts[sample_index + 1] == gap_counts[window_start]
        })
        .collect()
}

/// Effective (optionally dilated) coverage masks of one solve's channels,
/// indexed by buffer channel. A channel without a mask, or whose mask has no
/// gap, counts as fully covered.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorPairCoverage {
    policy: PairCoveragePolicy,
    gapped_masks: Vec<Option<Vec<bool>>>,
}

impl SensorPairCoverage {
    /// `None` when no mask has a gap: a fully covered solve keeps the
    /// unweighted path byte for byte. An empty mask is a channel without a
    /// window and counts as no gap (it is not active in the solve anyway).
    pub fn from_coverage_masks(
        policy: PairCoveragePolicy,
        coverage_masks: &[&[bool]],
        sample_rate_hz: u32,
    ) -> Option<Self> {
        if coverage_masks
            .iter()
            .all(|mask| mask.iter().all(|covered| *covered))
        {
            return None;
        }
        let dilation_samples = policy.gap_dilation_samples(sample_rate_hz);
        let gapped_masks = coverage_masks
            .iter()
            .map(|mask| {
                (!mask.iter().all(|covered| *covered))
                    .then(|| dilate_gaps_forward(mask, dilation_samples))
            })
            .collect();
        Some(Self {
            policy,
            gapped_masks,
        })
    }

    pub fn policy(&self) -> PairCoveragePolicy {
        self.policy
    }

    fn gapped_mask(&self, channel: usize) -> Option<&[bool]> {
        self.gapped_masks.get(channel)?.as_deref()
    }

    pub fn sensor_covered_fraction(&self, channel: usize) -> f64 {
        match self.gapped_mask(channel) {
            Some(mask) if !mask.is_empty() => {
                covered_count(mask.iter().copied()) as f64 / mask.len() as f64
            }
            _ => 1.0,
        }
    }

    /// Fraction of the window where both channels hold real audio.
    pub fn pair_covered_fraction(&self, channel_a: usize, channel_b: usize) -> f64 {
        let (Some(mask_a), Some(mask_b)) =
            (self.gapped_mask(channel_a), self.gapped_mask(channel_b))
        else {
            return self
                .sensor_covered_fraction(channel_a)
                .min(self.sensor_covered_fraction(channel_b));
        };
        let common_length = mask_a.len().min(mask_b.len());
        if common_length == 0 {
            return 1.0;
        }
        let jointly_covered = mask_a[..common_length]
            .iter()
            .zip(&mask_b[..common_length])
            .map(|(covered_a, covered_b)| *covered_a && *covered_b);
        covered_count(jointly_covered) as f64 / common_length as f64
    }

    /// A pair sharing no real audio is never admitted, even under a 0.0
    /// floor (its weight would be 0), as in Python.
    pub fn admits_pair(&self, channel_a: usize, channel_b: usize) -> bool {
        let covered_fraction = self.pair_covered_fraction(channel_a, channel_b);
        covered_fraction > 0.0 && covered_fraction >= self.policy.minimum_pair_covered_fraction
    }

    /// The linear coverage weight: exactly 1.0 at full joint coverage (so
    /// the weighted solve is the unweighted one), the joint fraction below.
    pub fn pair_weight(&self, channel_a: usize, channel_b: usize) -> f64 {
        let covered_fraction = self.pair_covered_fraction(channel_a, channel_b);
        if covered_fraction >= 1.0 {
            return 1.0;
        }
        covered_fraction
    }
}

fn covered_count(mask: impl Iterator<Item = bool>) -> usize {
    mask.filter(|covered| *covered).count()
}

#[cfg(test)]
#[path = "localization_pair_coverage_tests.rs"]
mod localization_pair_coverage_tests;
