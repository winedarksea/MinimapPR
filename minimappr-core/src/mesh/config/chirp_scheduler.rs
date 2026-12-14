//! Chirp round scheduling tunables.

use crate::mesh::MeshMilliseconds;
use crate::sync::chirp_waveform::{ChirpWaveformKind, DEFAULT_CHIRP_DURATION_S};

/// Plan §Schedule: the two chirp schedules offered at session setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChirpScheduleMode {
    SilentUntilNeeded,
    Periodic,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChirpSchedulerConfig {
    pub mode: ChirpScheduleMode,
    /// Slow drift-tracking round (typically 60–120 s).
    pub heartbeat_round_interval_ms: MeshMilliseconds,
    /// Periodic baseline (typically 5–30 s).
    pub periodic_round_interval_ms: MeshMilliseconds,
    pub post_detection_round_delay_ms: MeshMilliseconds,
    /// Post-detection rounds start at least this far apart; detections in
    /// between wait for the gap. Without it a steady chorus chirps again
    /// 0.5 s after every round. 5 s is about two 6-phone rounds (lead + six
    /// 250 ms slots + tail ≈ 2.2 s), halving chirp airtime in a chorus. 8 s
    /// (the stillness gap) surfaced echoes as entities on 2 of 6 fresh
    /// rendered-audio flock_echo seeds; 5 s left that scene unchanged. A
    /// steady clock model stays under the clip clock-hold σ for a full 90 s
    /// heartbeat, so the gap never holds a call.
    pub post_detection_round_minimum_gap_ms: MeshMilliseconds,
    /// Rounds triggered by stillness or invalid clocks are spaced at least this.
    pub triggered_round_minimum_gap_ms: MeshMilliseconds,
    /// Joiners arriving together share one survey round.
    pub new_member_round_minimum_gap_ms: MeshMilliseconds,
    /// Plan: 0.20–0.25 s slots.
    pub slot_duration_ms: MeshMilliseconds,
    /// Lead time between sending the schedule and the first slot.
    pub schedule_lead_time_ms: MeshMilliseconds,
    /// Reverberation tail listened to after the last slot.
    pub round_listen_tail_ms: MeshMilliseconds,
    /// Reports later than this after the listen window are ignored.
    pub round_report_timeout_ms: MeshMilliseconds,
    pub chirp_band_hz: [f32; 2],
    /// Waveform every emitter plays (the band is `chirp_band_hz`).
    pub chirp_waveform_kind: ChirpWaveformKind,
    pub chirp_duration_s: f64,
    /// How far a node's slot estimate can be off: coarse session-clock error
    /// (lowest-RTT alignment, ≈ RTT/2) plus output-latency jitter. The
    /// listener widens each slot's search window by this on both sides.
    pub coarse_schedule_uncertainty_ms: MeshMilliseconds,
}

impl Default for ChirpSchedulerConfig {
    fn default() -> Self {
        Self {
            mode: ChirpScheduleMode::SilentUntilNeeded,
            heartbeat_round_interval_ms: 90_000,
            periodic_round_interval_ms: 15_000,
            post_detection_round_delay_ms: 500,
            post_detection_round_minimum_gap_ms: 5_000,
            triggered_round_minimum_gap_ms: 8_000,
            new_member_round_minimum_gap_ms: 1_500,
            // Phase 1 prestudy: 250 ms fits a 50 ms chirp, ~35 m of flight and
            // the ±coarse-uncertainty margin on both sides.
            slot_duration_ms: 250,
            schedule_lead_time_ms: 400,
            round_listen_tail_ms: 300,
            round_report_timeout_ms: 2_000,
            // 2026-11-26: 13–16 kHz left the Pixel 7a earpiece's pick 13 mm
            // placement-dependent (a second arrival ~18 samples late merges
            // into the 3 kHz main lobe); 12–18 kHz agreed within 0.2 mm across
            // placements and 1.0/1.8 m, and halves the Doppler coupling.
            chirp_band_hz: [12_000.0, 18_000.0],
            chirp_waveform_kind: ChirpWaveformKind::UpDownHyperbolic,
            chirp_duration_s: DEFAULT_CHIRP_DURATION_S,
            coarse_schedule_uncertainty_ms: 30,
        }
    }
}
