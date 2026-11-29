//! Sample index <-> packet time of one buffer: one straight line through an
//! origin (packet time at a sample index) with a fitted rate offset.
//!
//! The node's audio is counted on its own crystal; `rate_offset_ppb` is how
//! much longer (positive) than nominal one of its samples lasts on the packet
//! clock, as fitted by `timeline_rate_fit.rs`. All arithmetic is integer and
//! rounds half away from zero. At `rate_offset_ppb == 0` both directions
//! reduce exactly to the nominal-rate arithmetic the buffers used before the
//! fit existed: the numerator and denominator carry the same extra factor
//! `PARTS_PER_BILLION` (even), so every rounding boundary stays put. The
//! Python mirror is `minimappr/core/sample_timeline_mapping.py`; both are
//! pinned by `tests/fixtures/timeline_rate_fit_parity_cases.json`.

pub const NANOSECONDS_PER_SECOND: i128 = 1_000_000_000;
pub const PARTS_PER_BILLION: i128 = 1_000_000_000;

/// Integer division rounding half away from zero (`denominator > 0`).
pub fn round_divide_half_away_from_zero(numerator: i128, denominator: i128) -> i128 {
    let half = denominator / 2;
    if numerator >= 0 {
        (numerator + half) / denominator
    } else {
        -((-numerator + half) / denominator)
    }
}

/// Packet-clock duration of `sample_index_delta` samples.
pub fn elapsed_ns_for_sample_delta(
    sample_index_delta: i64,
    sample_rate_hz: u32,
    rate_offset_ppb: i64,
) -> i128 {
    let sample_rate_hz = i128::from(sample_rate_hz.max(1));
    round_divide_half_away_from_zero(
        i128::from(sample_index_delta)
            * NANOSECONDS_PER_SECOND
            * (PARTS_PER_BILLION + i128::from(rate_offset_ppb)),
        sample_rate_hz * PARTS_PER_BILLION,
    )
}

/// Samples the node counts over `elapsed_ns` of packet time.
pub fn sample_delta_for_elapsed_ns(
    elapsed_ns: i128,
    sample_rate_hz: u32,
    rate_offset_ppb: i64,
) -> i64 {
    let sample_rate_hz = i128::from(sample_rate_hz.max(1));
    round_divide_half_away_from_zero(
        elapsed_ns * sample_rate_hz * PARTS_PER_BILLION,
        NANOSECONDS_PER_SECOND * (PARTS_PER_BILLION + i128::from(rate_offset_ppb)),
    ) as i64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleTimelineMapping {
    pub origin_time_ns: i128,
    pub origin_sample_index: i64,
    pub sample_rate_hz: u32,
    pub rate_offset_ppb: i64,
}

impl SampleTimelineMapping {
    /// The nominal-rate line through one origin (no fitted rate yet).
    pub fn nominal(origin_time_ns: i128, origin_sample_index: i64, sample_rate_hz: u32) -> Self {
        Self {
            origin_time_ns,
            origin_sample_index,
            sample_rate_hz,
            rate_offset_ppb: 0,
        }
    }

    pub fn time_at_sample_index_ns(&self, sample_index: i64) -> i128 {
        self.origin_time_ns
            + elapsed_ns_for_sample_delta(
                sample_index - self.origin_sample_index,
                self.sample_rate_hz,
                self.rate_offset_ppb,
            )
    }

    pub fn sample_index_at_time_ns(&self, time_ns: i128) -> i64 {
        self.origin_sample_index
            + sample_delta_for_elapsed_ns(
                time_ns - self.origin_time_ns,
                self.sample_rate_hz,
                self.rate_offset_ppb,
            )
    }

    /// Same line (up to rounding at the new origin) anchored at another index:
    /// how a rate change pivots around a recent sample instead of an old one.
    pub fn repivoted(&self, origin_sample_index: i64) -> Self {
        Self {
            origin_time_ns: self.time_at_sample_index_ns(origin_sample_index),
            origin_sample_index,
            ..*self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-fit buffer arithmetic, verbatim.
    fn legacy_time(origin_ns: i128, origin_index: i64, rate: u32, index: i64) -> i128 {
        origin_ns
            + round_divide_half_away_from_zero(
                i128::from(index - origin_index) * 1_000_000_000,
                i128::from(rate),
            )
    }

    fn legacy_index(origin_ns: i128, origin_index: i64, rate: u32, time_ns: i128) -> i64 {
        origin_index
            + round_divide_half_away_from_zero(
                (time_ns - origin_ns) * i128::from(rate),
                1_000_000_000,
            ) as i64
    }

    #[test]
    fn zero_rate_offset_is_exactly_the_legacy_arithmetic() {
        let origin_ns = 1_764_000_000_123_456_789_i128;
        for rate in [7_u32, 8_000, 11_025, 16_000, 44_100, 48_000, 96_000] {
            let mapping = SampleTimelineMapping::nominal(origin_ns, 1_000, rate);
            for index in (-50_000_i64..50_000).step_by(37) {
                assert_eq!(
                    mapping.time_at_sample_index_ns(index),
                    legacy_time(origin_ns, 1_000, rate, index)
                );
            }
            for delta_ns in (-3_000_000_017_i128..3_000_000_017).step_by(1_234_567) {
                let time_ns = origin_ns + delta_ns;
                assert_eq!(
                    mapping.sample_index_at_time_ns(time_ns),
                    legacy_index(origin_ns, 1_000, rate, time_ns)
                );
            }
        }
    }

    #[test]
    fn a_positive_rate_offset_stretches_elapsed_time() {
        // 20 ppm over 60 s of 16 kHz samples = 1.2 ms longer.
        let mapping = SampleTimelineMapping {
            rate_offset_ppb: 20_000,
            ..SampleTimelineMapping::nominal(0, 0, 16_000)
        };
        assert_eq!(mapping.time_at_sample_index_ns(960_000), 60_001_200_000);
        assert_eq!(mapping.sample_index_at_time_ns(60_001_200_000), 960_000);
        assert_eq!(mapping.time_at_sample_index_ns(-960_000), -60_001_200_000);
    }

    #[test]
    fn repivoting_keeps_the_line() {
        let mapping = SampleTimelineMapping {
            rate_offset_ppb: -37_123,
            ..SampleTimelineMapping::nominal(5_000_000_000, 0, 48_000)
        };
        let pivoted = mapping.repivoted(2_880_000);
        for index in [0_i64, 1_000_000, 2_880_000, 3_000_000] {
            let difference =
                pivoted.time_at_sample_index_ns(index) - mapping.time_at_sample_index_ns(index);
            assert!(difference.abs() <= 1, "index {index}: {difference} ns");
        }
    }
}
