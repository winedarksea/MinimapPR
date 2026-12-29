//! The (default-on) rate fit across a node's clock lifecycle: a reboot, audio
//! that falls off packet time, and an NTP-class node (no GPS, jittery stamps).
//! Each run applies the tracker's corrections back to the buffer timeline the
//! way the worker does (`dsp_manifest_buffering.rs`), including the full
//! re-anchor a reboot causes (new origin, the crystal's rate kept).

use super::*;

const RATE_HZ: u32 = 16_000;
const FRAME_SAMPLES: usize = 512;
const START_NS: i128 = 1_764_000_000_000_000_000;
const NOW_NS: u128 = 5_000_000_000;
const NODE: &str = "node-a";
const FRAMES_PER_UPLOAD: i64 = 25;
const DRIFT_PPB: i64 = 20_000;
/// The default fitter needs 30 s of closed 1 s buckets (and 20 of them).
const SECONDS_BEFORE_A_FIT_IS_POSSIBLE: f64 = 25.0;
const SECONDS_BY_WHICH_A_FIT_LANDS: f64 = 40.0;

fn frames_for_seconds(seconds: f64) -> i64 {
    (seconds * f64::from(RATE_HZ) / FRAME_SAMPLES as f64).ceil() as i64
}

/// Packet time of `frame` of a boot session whose frame 0 is stamped
/// `session_start_ns`, on a crystal `DRIFT_PPB` slow of the packet clock.
fn drifting_packet_ns(session_start_ns: i128, frame: i64) -> i128 {
    session_start_ns
        + minimappr_core::sample_timeline_mapping::elapsed_ns_for_sample_delta(
            frame * FRAME_SAMPLES as i64,
            RATE_HZ,
            DRIFT_PPB,
        )
}

struct LifecycleNode {
    tracker: NodeClockQualityTracker,
    buffer_timeline: SampleTimelineMapping,
    rate_fits: u32,
    drift_slews: u32,
    step_reanchors: u32,
    /// The buffer re-anchored itself since the last upload (the worker
    /// reports it with the next segment).
    buffer_reanchored: bool,
}

impl LifecycleNode {
    fn new(config: &LocalizationSolveConfig, first_packet_ns: i128) -> Self {
        Self {
            tracker: NodeClockQualityTracker::new(config),
            buffer_timeline: SampleTimelineMapping::nominal(first_packet_ns, 0, RATE_HZ),
            rate_fits: 0,
            drift_slews: 0,
            step_reanchors: 0,
            buffer_reanchored: false,
        }
    }

    /// Frames `[first, end)` of one boot session, in uploads.
    fn deliver(
        &mut self,
        first: i64,
        end: i64,
        boot_session: u32,
        time_quality: NodeTimeQuality,
        on_packet_time: bool,
        packet_ns: &impl Fn(i64) -> i128,
    ) {
        let mut upload_start = first;
        while upload_start < end {
            let upload_end = (upload_start + FRAMES_PER_UPLOAD).min(end);
            let frame_timing: Vec<PacketFrameTiming> = (upload_start..upload_end)
                .map(|frame| PacketFrameTiming {
                    sample_offset: (frame - upload_start) as usize * FRAME_SAMPLES,
                    packet_timestamp_ns: Some(packet_ns(frame)),
                    time_quality,
                    reported_clock_holdover: None,
                    sequence: None,
                    boot_session: Some(boot_session),
                    boot_id: None,
                })
                .collect();
            let corrections = self.tracker.observe(NodeFrameTimingObservation {
                node_id: NODE,
                frame_timing: &frame_timing,
                segment_start_sample_index: Some(upload_start * FRAME_SAMPLES as i64),
                sample_rate_hz: RATE_HZ,
                segment_on_packet_time: on_packet_time,
                segment_clock_skew_exceeds_trust: false,
                buffer_timeline: on_packet_time.then_some(self.buffer_timeline),
                buffer_reanchored: std::mem::take(&mut self.buffer_reanchored),
                now_ns: NOW_NS,
            });
            self.buffer_timeline = corrections.apply_to_mapping(self.buffer_timeline);
            self.rate_fits += corrections.rate_fits;
            self.drift_slews += corrections.drift_slews;
            self.step_reanchors += corrections.step_reanchors;
            upload_start = upload_end;
        }
    }

    /// What the buffer's full re-anchor on a reboot does: origin at the new
    /// session's first frame, sample index from 0, the fitted rate kept.
    fn reanchor_buffer(&mut self, first_packet_ns: i128) {
        self.buffer_timeline = SampleTimelineMapping {
            origin_time_ns: first_packet_ns,
            origin_sample_index: 0,
            ..self.buffer_timeline
        };
        self.buffer_reanchored = true;
    }

    fn residual_ns(&self, frame: i64, packet_ns: i128) -> i128 {
        packet_ns
            - self
                .buffer_timeline
                .time_at_sample_index_ns(frame * FRAME_SAMPLES as i64)
    }
}

#[test]
fn a_reboot_restarts_the_fit_on_the_new_session_and_keeps_the_crystal_rate() {
    let config = LocalizationSolveConfig::default();
    assert!(config.localization_timeline_rate_fit_enabled, "default on");
    let first_session = |frame| drifting_packet_ns(START_NS, frame);
    let mut node = LifecycleNode::new(&config, first_session(0));
    let first_session_frames = frames_for_seconds(90.0);
    node.deliver(
        0,
        first_session_frames,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &first_session,
    );
    assert!(node.rate_fits > 0);
    assert!((node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() <= 2);

    // Reboot: sample indices restart at 0, packet time carries on 7 s later.
    let second_start_ns = first_session(first_session_frames) + 7_000_000_000;
    let second_session = |frame| drifting_packet_ns(second_start_ns, frame);
    node.reanchor_buffer(second_session(0));
    let fits_before_reboot = node.rate_fits;
    node.deliver(
        0,
        frames_for_seconds(SECONDS_BEFORE_A_FIT_IS_POSSIBLE),
        4,
        NodeTimeQuality::GpsLocked,
        true,
        &second_session,
    );
    assert_eq!(
        node.rate_fits, fits_before_reboot,
        "no fit may straddle the reboot"
    );
    assert!(
        (node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() <= 2,
        "rate kept"
    );
    let probe = frames_for_seconds(SECONDS_BEFORE_A_FIT_IS_POSSIBLE) - 1;
    assert!(node.residual_ns(probe, second_session(probe)).abs() < 2_000);

    let end = frames_for_seconds(90.0);
    node.deliver(
        frames_for_seconds(SECONDS_BEFORE_A_FIT_IS_POSSIBLE),
        end,
        4,
        NodeTimeQuality::GpsLocked,
        true,
        &second_session,
    );
    assert!(node.rate_fits > fits_before_reboot);
    assert!((node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() <= 2);
    assert!(node.residual_ns(end - 1, second_session(end - 1)).abs() < 2_000);
    assert_eq!(node.drift_slews, 0);
}

/// Firmware that does not bump its boot session on a reboot: the restart
/// shows only as sample indices jumping back, which re-anchors the buffer.
/// The fitter must restart with it (as Python's buffer restart does), not sit
/// ignoring every frame as "late" until the new session's sample count passes
/// the old one.
#[test]
fn a_reboot_without_a_boot_session_change_restarts_the_fit_with_the_buffer() {
    let config = LocalizationSolveConfig::default();
    let first_session = |frame| drifting_packet_ns(START_NS, frame);
    let mut node = LifecycleNode::new(&config, first_session(0));
    let first_session_frames = frames_for_seconds(90.0);
    node.deliver(
        0,
        first_session_frames,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &first_session,
    );
    let fits_before_reboot = node.rate_fits;
    assert!(fits_before_reboot > 0);

    let second_start_ns = first_session(first_session_frames) + 7_000_000_000;
    let second_session = |frame| drifting_packet_ns(second_start_ns, frame);
    node.reanchor_buffer(second_session(0));
    let end = frames_for_seconds(SECONDS_BY_WHICH_A_FIT_LANDS);
    node.deliver(
        0,
        end,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &second_session,
    );
    assert!(
        node.rate_fits > fits_before_reboot,
        "the new session is fitted within {SECONDS_BY_WHICH_A_FIT_LANDS} s"
    );
    assert!((node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() <= 2);
    assert!(node.residual_ns(end - 1, second_session(end - 1)).abs() < 2_000);
}

#[test]
fn audio_off_packet_time_never_fits_and_breaks_the_fitted_span() {
    let config = LocalizationSolveConfig::default();
    let packet_ns = |frame| drifting_packet_ns(START_NS, frame);
    let mut node = LifecycleNode::new(&config, packet_ns(0));
    // Receipt-time alignment: there is no packet timeline to fit against.
    let off_end = frames_for_seconds(SECONDS_BY_WHICH_A_FIT_LANDS);
    node.deliver(
        0,
        off_end,
        3,
        NodeTimeQuality::FreeRunning,
        false,
        &packet_ns,
    );
    assert_eq!(node.rate_fits, 0);

    // 20 s on packet time, 2 s off, 20 s on: no 30 s span on one timeline.
    let segment = frames_for_seconds(20.0);
    let gap = frames_for_seconds(2.0);
    // Back on packet time the buffer re-anchors at that frame.
    node.buffer_timeline =
        SampleTimelineMapping::nominal(packet_ns(off_end), off_end * FRAME_SAMPLES as i64, RATE_HZ);
    node.deliver(
        off_end,
        off_end + segment,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &packet_ns,
    );
    let resumed = off_end + segment + gap;
    node.deliver(
        off_end + segment,
        resumed,
        3,
        NodeTimeQuality::GpsLocked,
        false,
        &packet_ns,
    );
    node.deliver(
        resumed,
        resumed + segment,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &packet_ns,
    );
    assert_eq!(
        node.rate_fits, 0,
        "the off-packet-time segment reset the span"
    );

    let end = resumed + frames_for_seconds(SECONDS_BY_WHICH_A_FIT_LANDS);
    node.deliver(
        resumed + segment,
        end,
        3,
        NodeTimeQuality::GpsLocked,
        true,
        &packet_ns,
    );
    assert!(node.rate_fits > 0);
    assert!((node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() <= 2);
}

/// Deterministic jitter in [-amplitude, amplitude] ns.
fn jitter(frame: i64, amplitude_ns: i128) -> i128 {
    let hashed = (frame as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let unit = (hashed >> 11) as f64 / (1_u64 << 53) as f64;
    ((unit * 2.0 - 1.0) * amplitude_ns as f64).round() as i128
}

#[test]
fn an_ntp_class_node_with_jittery_stamps_is_fitted_and_never_slewed() {
    // The S3 node has no GPS: NTP-disciplined stamps taken at DMA completion
    // jitter by up to ~0.9 ms around the crystal's line.
    const JITTER_AMPLITUDE_NS: i128 = 900_000;
    const FITTED_RATE_TOLERANCE_PPB: i64 = 1_000;
    const LINE_TOLERANCE_NS: i128 = 100_000;
    let config = LocalizationSolveConfig::default();
    let packet_ns =
        |frame| drifting_packet_ns(START_NS, frame) + jitter(frame, JITTER_AMPLITUDE_NS);
    let mut node = LifecycleNode::new(&config, packet_ns(0));
    let end = frames_for_seconds(10.0 * 60.0);
    node.deliver(0, end, 3, NodeTimeQuality::NtpDisciplined, true, &packet_ns);
    assert_eq!(node.drift_slews, 0);
    assert_eq!(node.step_reanchors, 0);
    assert!(node.rate_fits > 500, "{} fits", node.rate_fits);
    assert!(
        (node.buffer_timeline.rate_offset_ppb - DRIFT_PPB).abs() < FITTED_RATE_TOLERANCE_PPB,
        "fitted {} ppb",
        node.buffer_timeline.rate_offset_ppb
    );
    // The buffer line sits on the jitter-free crystal line, not on any frame.
    let truth_ns = drifting_packet_ns(START_NS, end - 1);
    assert!(node.residual_ns(end - 1, truth_ns).abs() < LINE_TOLERANCE_NS);
    let assessment = node.tracker.assessment(NODE);
    assert!(!assessment.residual_over_hard_limit);
}
