//! Fitted sample rate of one node's buffer timeline (use-case plan 4F).
//!
//! The nominal-rate timeline drifts off the packet clock at the crystal's
//! rate error (20 ppm = 1.2 ms a minute), so today a 5 ms slew saws the
//! timeline back every few minutes. The fitter instead regresses packet time
//! on sample index over a sliding span and hands back a line whose slope is
//! the node's actual rate (`rate_offset_ppb`) and whose intercept is the
//! packet clock's best estimate at the newest bucket; the slew then only
//! fires if the fit is missing or wrong.
//!
//! - Frames are grouped in buckets of `bucket_duration_ns` on the node's own
//!   sample clock; each bucket keeps its lower-median frame (by residual
//!   against a nominal line through the bucket's first frame), so one
//!   late-stamped frame or a firmware jitter burst never moves the fit.
//! - The closed buckets of the last `fit_span_ns` feed an exact integer least
//!   squares fit (i128 sums, half-away rounding: both languages agree to the
//!   nanosecond). No fit until the buckets span `minimum_fit_span_ns`.
//! - A rate beyond `max_abs_rate_offset_ppb` (default ±200 ppm) is not a
//!   crystal but a timeline break the step detector missed: the fitter
//!   reports it and starts over.
//! - The caller resets the fitter on a confirmed step, a reboot, or audio
//!   that is not on packet time: points across a packet-clock jump do not lie
//!   on one line.
//!
//! The Python mirror is `minimappr/core/timeline_rate_fit.py`; both are
//! pinned by `tests/fixtures/timeline_rate_fit_parity_cases.json`.

use std::collections::VecDeque;

use crate::sample_timeline_mapping::{
    elapsed_ns_for_sample_delta, round_divide_half_away_from_zero, SampleTimelineMapping,
    NANOSECONDS_PER_SECOND,
};

const DEFAULT_BUCKET_DURATION_NS: i128 = NANOSECONDS_PER_SECOND;
const DEFAULT_FIT_SPAN_NS: i128 = 60 * NANOSECONDS_PER_SECOND;
const DEFAULT_MINIMUM_FIT_SPAN_NS: i128 = 30 * NANOSECONDS_PER_SECOND;
const DEFAULT_MINIMUM_BUCKET_COUNT: usize = 20;
/// ±200 ppm: well past any audio crystal (typically ±20-50 ppm).
const DEFAULT_MAX_ABS_RATE_OFFSET_PPB: i64 = 200_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelineRateFitPolicy {
    pub bucket_duration_ns: i128,
    pub fit_span_ns: i128,
    pub minimum_fit_span_ns: i128,
    pub minimum_bucket_count: usize,
    pub max_abs_rate_offset_ppb: i64,
}

impl Default for TimelineRateFitPolicy {
    fn default() -> Self {
        Self {
            bucket_duration_ns: DEFAULT_BUCKET_DURATION_NS,
            fit_span_ns: DEFAULT_FIT_SPAN_NS,
            minimum_fit_span_ns: DEFAULT_MINIMUM_FIT_SPAN_NS,
            minimum_bucket_count: DEFAULT_MINIMUM_BUCKET_COUNT,
            max_abs_rate_offset_ppb: DEFAULT_MAX_ABS_RATE_OFFSET_PPB,
        }
    }
}

/// Result of the fit attempted when a bucket closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineRateFitOutcome {
    /// Too few buckets, or they span too little time, to fit yet.
    InsufficientSpan,
    /// The fitted timeline, anchored at the newest bucket's median frame.
    Fitted(SampleTimelineMapping),
    /// The fit exceeded the plausible crystal range; the fitter restarted.
    RejectedRateOffset { rate_offset_ppb: i64 },
}

/// One frame on both clocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TimelinePoint {
    sample_index: i64,
    packet_timestamp_ns: i128,
}

#[derive(Clone, Debug)]
struct OpenBucket {
    bucket_index: i64,
    points: Vec<TimelinePoint>,
}

fn samples_in_duration(duration_ns: i128, sample_rate_hz: u32) -> i64 {
    round_divide_half_away_from_zero(
        duration_ns * i128::from(sample_rate_hz),
        NANOSECONDS_PER_SECOND,
    )
    .max(1) as i64
}

/// Packet time minus the nominal-rate line through `reference`.
fn nominal_residual_ns(
    point: &TimelinePoint,
    reference: &TimelinePoint,
    sample_rate_hz: u32,
) -> i128 {
    point.packet_timestamp_ns
        - reference.packet_timestamp_ns
        - elapsed_ns_for_sample_delta(
            point.sample_index - reference.sample_index,
            sample_rate_hz,
            0,
        )
}

/// Lower-median point by residual against the bucket's first frame; ties go
/// to the lower sample index so both languages pick the same frame.
fn bucket_median_point(points: &[TimelinePoint], sample_rate_hz: u32) -> TimelinePoint {
    let reference = points[0];
    let mut ranked: Vec<(i128, i64, TimelinePoint)> = points
        .iter()
        .map(|point| {
            (
                nominal_residual_ns(point, &reference, sample_rate_hz),
                point.sample_index,
                *point,
            )
        })
        .collect();
    ranked.sort_unstable_by_key(|(residual_ns, sample_index, _)| (*residual_ns, *sample_index));
    ranked[(ranked.len() - 1) / 2].2
}

#[derive(Clone, Debug)]
pub struct TimelineRateFitter {
    policy: TimelineRateFitPolicy,
    sample_rate_hz: u32,
    bucket_samples: i64,
    fit_span_samples: i64,
    minimum_fit_span_samples: i64,
    bucket_anchor_sample_index: Option<i64>,
    open_bucket: Option<OpenBucket>,
    closed_bucket_medians: VecDeque<TimelinePoint>,
}

impl TimelineRateFitter {
    pub fn new(policy: TimelineRateFitPolicy, sample_rate_hz: u32) -> Self {
        let sample_rate_hz = sample_rate_hz.max(1);
        Self {
            policy,
            sample_rate_hz,
            bucket_samples: samples_in_duration(policy.bucket_duration_ns, sample_rate_hz),
            fit_span_samples: samples_in_duration(policy.fit_span_ns, sample_rate_hz),
            minimum_fit_span_samples: samples_in_duration(
                policy.minimum_fit_span_ns,
                sample_rate_hz,
            ),
            bucket_anchor_sample_index: None,
            open_bucket: None,
            closed_bucket_medians: VecDeque::new(),
        }
    }

    pub fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Forget every point (step, reboot, receipt-time audio).
    pub fn reset(&mut self) {
        self.bucket_anchor_sample_index = None;
        self.open_bucket = None;
        self.closed_bucket_medians.clear();
    }

    /// One frame, in arrival order. Returns the fit attempted when this frame
    /// closed the previous bucket; `None` otherwise. A frame late for an
    /// already closed bucket is ignored.
    pub fn observe_frame(
        &mut self,
        sample_index: i64,
        packet_timestamp_ns: i128,
    ) -> Option<TimelineRateFitOutcome> {
        let point = TimelinePoint {
            sample_index,
            packet_timestamp_ns,
        };
        let anchor = *self.bucket_anchor_sample_index.get_or_insert(sample_index);
        let bucket_index = (sample_index - anchor).div_euclid(self.bucket_samples);
        let Some(open_bucket) = self.open_bucket.as_mut() else {
            self.open_bucket = Some(OpenBucket {
                bucket_index,
                points: vec![point],
            });
            return None;
        };
        if bucket_index == open_bucket.bucket_index {
            open_bucket.points.push(point);
            return None;
        }
        if bucket_index < open_bucket.bucket_index {
            return None;
        }
        let closed = std::mem::replace(
            open_bucket,
            OpenBucket {
                bucket_index,
                points: vec![point],
            },
        );
        self.closed_bucket_medians
            .push_back(bucket_median_point(&closed.points, self.sample_rate_hz));
        self.evict_buckets_outside_the_span();
        Some(self.fit())
    }

    fn evict_buckets_outside_the_span(&mut self) {
        let Some(newest) = self.closed_bucket_medians.back().copied() else {
            return;
        };
        while self
            .closed_bucket_medians
            .front()
            .is_some_and(|oldest| newest.sample_index - oldest.sample_index > self.fit_span_samples)
        {
            self.closed_bucket_medians.pop_front();
        }
    }

    fn fit(&mut self) -> TimelineRateFitOutcome {
        let bucket_count = self.closed_bucket_medians.len();
        let (Some(first), Some(newest)) = (
            self.closed_bucket_medians.front().copied(),
            self.closed_bucket_medians.back().copied(),
        ) else {
            return TimelineRateFitOutcome::InsufficientSpan;
        };
        if bucket_count < self.policy.minimum_bucket_count.max(2)
            || newest.sample_index - first.sample_index < self.minimum_fit_span_samples
        {
            return TimelineRateFitOutcome::InsufficientSpan;
        }
        // Exact sums of x (samples since the first bucket) and r (residual
        // against the nominal line through it).
        let count = bucket_count as i128;
        let (mut sum_x, mut sum_r, mut sum_xx, mut sum_xr) = (0_i128, 0_i128, 0_i128, 0_i128);
        for point in &self.closed_bucket_medians {
            let x = i128::from(point.sample_index - first.sample_index);
            let r = nominal_residual_ns(point, &first, self.sample_rate_hz);
            sum_x += x;
            sum_r += r;
            sum_xx += x * x;
            sum_xr += x * r;
        }
        let denominator = count * sum_xx - sum_x * sum_x;
        if denominator <= 0 {
            return TimelineRateFitOutcome::InsufficientSpan;
        }
        let slope_numerator = count * sum_xr - sum_x * sum_r;
        // Slope is ns of residual per sample; per nominal ns it is that times
        // rate / 1e9, so in ppb it is exactly slope * rate.
        let rate_offset_ppb = round_divide_half_away_from_zero(
            slope_numerator * i128::from(self.sample_rate_hz),
            denominator,
        );
        if rate_offset_ppb.abs() > i128::from(self.policy.max_abs_rate_offset_ppb) {
            self.reset();
            return TimelineRateFitOutcome::RejectedRateOffset {
                rate_offset_ppb: rate_offset_ppb.clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                    as i64,
            };
        }
        let pivot_x = i128::from(newest.sample_index - first.sample_index);
        let fitted_residual_at_pivot_ns = round_divide_half_away_from_zero(
            sum_r * denominator + slope_numerator * (count * pivot_x - sum_x),
            count * denominator,
        );
        TimelineRateFitOutcome::Fitted(SampleTimelineMapping {
            origin_time_ns: first.packet_timestamp_ns
                + elapsed_ns_for_sample_delta(
                    newest.sample_index - first.sample_index,
                    self.sample_rate_hz,
                    0,
                )
                + fitted_residual_at_pivot_ns,
            origin_sample_index: newest.sample_index,
            sample_rate_hz: self.sample_rate_hz,
            rate_offset_ppb: rate_offset_ppb as i64,
        })
    }
}

#[cfg(test)]
#[path = "timeline_rate_fit_tests.rs"]
mod timeline_rate_fit_tests;
