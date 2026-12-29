//! One node's buffer timeline control: step re-anchor, fitted rate and drift
//! slew (`minimappr_core::{timeline_discipline, timeline_rate_fit}`), split
//! out of the clock evidence tracker (`dsp_node_clock_quality.rs`, which keeps
//! the residual window and the assessment).
//!
//! Per frame, in this order (the Python mirror, `BufferTimelineDiscipline` in
//! `minimappr/core/timeline_discipline.py`, keeps the same order):
//! 0. the first packet time after audio placed by receipt moves the timeline
//!    onto it (`move_onto_packet_time`);
//! 1. step re-anchor on a confirmed timestamp step (the fitter restarts: its
//!    points straddle a packet-clock jump);
//! 2. the caller records the frame's residual;
//! 3. rate fit (flag `localization_timeline_rate_fit_enabled`, use-case plan
//!    4F): each closed 1 s bucket refits, and a fit replaces the whole line
//!    (origin at the newest bucket, slope = crystal rate), so steady drift
//!    never builds up a residual;
//! 4. drift slew, now only a safety net for a missing or wrong fit.
//!
//! Every change is reported through `NodeTimelineCorrections`, which the
//! worker applies to each buffer channel of the node
//! (`NodeTimelineCorrections::apply_to_buffer`).

use minimappr_core::{
    timeline_discipline::{
        TimelineCorrection, TimelineCorrectionKind, TimelineDiscipline, TimelineDisciplinePolicy,
    },
    timeline_rate_fit::{TimelineRateFitOutcome, TimelineRateFitPolicy, TimelineRateFitter},
    timestamp_step_detector::{FrameTimelinePoint, SampleTimelineMapping},
};

use super::NodeTimelineCorrections;
use crate::{dsp::SensorStreamBuffer, localization_solve_config::LocalizationSolveConfig};

#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeTimelinePolicy {
    discipline: TimelineDisciplinePolicy,
    /// `None`: the rate fit is off and the timeline keeps the nominal rate.
    rate_fit: Option<TimelineRateFitPolicy>,
}

impl NodeTimelinePolicy {
    pub(crate) fn from_config(config: &LocalizationSolveConfig) -> Self {
        Self {
            discipline: TimelineDisciplinePolicy::from_seconds(
                config.localization_timeline_step_reanchor_enabled,
                config.localization_timestamp_step_threshold_seconds,
                config.localization_timestamp_step_confirm_frames,
                config.localization_timeline_drift_slew_fraction,
                config.localization_cross_node_max_timeline_residual_seconds,
            ),
            rate_fit: config
                .localization_timeline_rate_fit_enabled
                .then(TimelineRateFitPolicy::default),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NodeTimelineControl {
    policy: NodeTimelinePolicy,
    discipline: TimelineDiscipline,
    /// Created on the first frame (it needs the node's sample rate).
    rate_fitter: Option<TimelineRateFitter>,
    pub(crate) step_reanchor_count: u32,
    pub(crate) drift_slew_count: u32,
    pub(crate) rate_fit_count: u32,
}

impl NodeTimelineControl {
    pub(crate) fn new(policy: NodeTimelinePolicy) -> Self {
        Self {
            policy,
            discipline: TimelineDiscipline::new(policy.discipline),
            rate_fitter: None,
            step_reanchor_count: 0,
            drift_slew_count: 0,
            rate_fit_count: 0,
        }
    }

    /// A reboot or audio off packet time: no pending step or fitted span
    /// describes the node's next clock. The fitted rate already applied to
    /// the buffers stays (it is the crystal's) until a new fit replaces it.
    pub(crate) fn forget_clock(&mut self) {
        self.discipline.cancel_pending_step();
        if let Some(fitter) = self.rate_fitter.as_mut() {
            fitter.reset();
        }
    }

    /// First packet-time frame on a timeline placed by receipt: moves the
    /// timeline onto it. The offset is network delay, not clock evidence;
    /// left in, one under the residual limit would enter cross-node TDOA until
    /// the next rate fit.
    pub(crate) fn move_onto_packet_time(
        &mut self,
        timeline: &mut SampleTimelineMapping,
        point: &FrameTimelinePoint,
        corrections: &mut NodeTimelineCorrections,
    ) {
        let origin_shift_ns = timeline.residual_ns(point);
        if origin_shift_ns == 0 {
            return;
        }
        timeline.origin_time_ns += origin_shift_ns;
        self.step_reanchor_count = self.step_reanchor_count.saturating_add(1);
        corrections.add(TimelineCorrection {
            kind: TimelineCorrectionKind::StepReanchor,
            origin_shift_ns,
        });
    }

    /// Step phase. Returns whether the timeline was re-anchored (the
    /// caller's recorded residuals were on the old clock).
    pub(crate) fn reanchor_on_step(
        &mut self,
        timeline: &mut SampleTimelineMapping,
        point: &FrameTimelinePoint,
        detected_step_ns: Option<i128>,
        corrections: &mut NodeTimelineCorrections,
    ) -> bool {
        if detected_step_ns.is_some() && !self.policy.discipline.step_reanchor_enabled {
            // Nothing will confirm or size this step, so no fitted span may
            // straddle it.
            self.reset_rate_fitter();
        }
        let Some(correction) = self
            .discipline
            .observe_frame(timeline.residual_ns(point), detected_step_ns)
        else {
            return false;
        };
        timeline.origin_time_ns += correction.origin_shift_ns;
        self.reset_rate_fitter();
        self.step_reanchor_count = self.step_reanchor_count.saturating_add(1);
        corrections.add(correction);
        true
    }

    /// Rate phase. Returns the origin shift at this frame when a fit replaced
    /// the timeline (the caller's recorded residuals drop by it).
    pub(crate) fn refit_rate(
        &mut self,
        timeline: &mut SampleTimelineMapping,
        point: &FrameTimelinePoint,
        corrections: &mut NodeTimelineCorrections,
    ) -> Option<i128> {
        let fit_policy = self.policy.rate_fit?;
        let sample_rate_hz = timeline.sample_rate_hz;
        let fitter = match self.rate_fitter.as_mut() {
            Some(fitter) if fitter.sample_rate_hz() == sample_rate_hz => fitter,
            _ => self
                .rate_fitter
                .insert(TimelineRateFitter::new(fit_policy, sample_rate_hz)),
        };
        match fitter.observe_frame(point.start_sample_index, point.packet_timestamp_ns)? {
            TimelineRateFitOutcome::Fitted(fitted) => {
                let origin_shift_ns = fitted.time_at_sample_index_ns(point.start_sample_index)
                    - timeline.time_at_sample_index_ns(point.start_sample_index);
                *timeline = fitted;
                self.rate_fit_count = self.rate_fit_count.saturating_add(1);
                corrections.replace_timeline(fitted);
                Some(origin_shift_ns)
            }
            TimelineRateFitOutcome::RejectedRateOffset { rate_offset_ppb } => {
                tracing::warn!(
                    rate_offset_ppb,
                    "Node timeline rate fit rejected as implausible; refitting from scratch"
                );
                None
            }
            TimelineRateFitOutcome::InsufficientSpan => None,
        }
    }

    /// Slew phase on the caller's windowed residual (after this frame was
    /// recorded). Returns the applied shift.
    pub(crate) fn slew_drift(
        &mut self,
        timeline: &mut SampleTimelineMapping,
        windowed_residual_ns: Option<i128>,
        corrections: &mut NodeTimelineCorrections,
    ) -> Option<i128> {
        let correction = self.discipline.drift_slew(windowed_residual_ns)?;
        timeline.origin_time_ns += correction.origin_shift_ns;
        self.drift_slew_count = self.drift_slew_count.saturating_add(1);
        corrections.add(correction);
        Some(correction.origin_shift_ns)
    }

    /// The buffer re-anchored: keep the step state, drop the fitted span.
    pub(crate) fn forget_fitted_span(&mut self) {
        self.reset_rate_fitter();
    }

    fn reset_rate_fitter(&mut self) {
        if let Some(fitter) = self.rate_fitter.as_mut() {
            fitter.reset();
        }
    }
}

impl NodeTimelineCorrections {
    /// A fit replaced the line: shifts summed so far are folded into it.
    pub(crate) fn replace_timeline(&mut self, fitted: SampleTimelineMapping) {
        self.fitted_timeline = Some(fitted);
        self.origin_shift_ns = 0;
        self.rate_fits = self.rate_fits.saturating_add(1);
    }

    pub(crate) fn changes_timeline(&self) -> bool {
        self.fitted_timeline.is_some() || self.origin_shift_ns != 0
    }

    /// The timeline after this segment's corrections: the last fit (if any),
    /// then the origin shifts made after it. Test-only: the worker applies
    /// corrections to the buffer (`apply_to_buffer`); tests model the buffer's
    /// timeline with this.
    #[cfg(test)]
    pub(crate) fn apply_to_mapping(
        &self,
        timeline: SampleTimelineMapping,
    ) -> SampleTimelineMapping {
        let mut corrected = self.fitted_timeline.unwrap_or(timeline);
        corrected.origin_time_ns += self.origin_shift_ns;
        corrected
    }

    /// What the worker does to every buffer channel of the node.
    pub(crate) fn apply_to_buffer(&self, buffer: &mut SensorStreamBuffer) {
        if let Some(fitted) = self.fitted_timeline {
            buffer.apply_timeline_mapping(fitted);
        }
        if self.origin_shift_ns != 0 {
            buffer.shift_timeline_origin(self.origin_shift_ns);
        }
    }
}

/// The timeline `buffer` placed a just-appended segment on (its own line and
/// rate, anchored at the segment start as before the fit existed, so the
/// residuals stay bit-identical at a zero rate offset). `None` when the
/// buffer is not on packet time, so a residual against it would be
/// meaningless.
pub(crate) fn packet_time_buffer_timeline(
    buffer: &SensorStreamBuffer,
    segment_start_sample_index: Option<i64>,
    buffer_is_on_packet_time: bool,
) -> Option<SampleTimelineMapping> {
    if !buffer_is_on_packet_time {
        return None;
    }
    Some(
        buffer
            .timeline_mapping()?
            .repivoted(segment_start_sample_index?),
    )
}

#[cfg(test)]
#[path = "dsp_node_timeline_rate_tests.rs"]
mod dsp_node_timeline_rate_tests;
