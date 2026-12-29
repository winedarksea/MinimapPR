//! Per-frame clock evidence kept from audio decode.
//!
//! Decode merges sample-contiguous frames into one segment so audio assembly is
//! simple, but each frame's own packet timestamp (nanoseconds), clock class
//! (GPS, NTP, free-running, …), holdover error and boot session are kept here:
//! a timestamp step inside one upload is only visible frame by frame. The
//! timeline modules ([`crate::timestamp_step_detector`],
//! [`crate::timeline_discipline`], [`crate::timeline_rate_fit`]) consume these
//! records.

use crate::localization_sensor_entry::NodeTimeQuality;

/// Timebase of firmware packet timestamps (UTC epoch nanoseconds).
pub const PACKET_TIMESTAMP_CLOCK_DOMAIN_UTC: &str = "utc";

/// Clock evidence of one decoded frame, in segment order.
#[derive(Clone, Debug, PartialEq)]
pub struct PacketFrameTiming {
    /// First sample of this frame, counted from the segment's first sample.
    pub sample_offset: usize,
    /// Packet timestamp of the frame's first sample; `None` when the frame
    /// carries none (a zero timestamp means "unset" on the wire).
    pub packet_timestamp_ns: Option<i128>,
    pub time_quality: NodeTimeQuality,
    /// The frame's clock holdover report (MMB3 clock holdover section, JSON
    /// `timing_diagnostics.clock_holdover`); `None` when it carries none.
    pub reported_clock_holdover: Option<ReportedClockHoldover>,
    /// Firmware frame counter; `None` when the frame carries none.
    pub sequence: Option<u64>,
    /// Firmware boot counter of the upload; `None` for transports without one.
    pub boot_session: Option<u32>,
    /// Random per firmware start (transport health section); a power cut
    /// restarts the boot counter but not this. `None` when not sent.
    pub boot_id: Option<u32>,
}

/// GPS holdover as one frame reports it. Firmware writes zero age and error
/// outside holdover, which means "not in holdover", not "no error": both are
/// `None` unless `active`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportedClockHoldover {
    pub active: bool,
    pub age_ms: Option<u32>,
    pub predicted_error_ns: Option<u32>,
}

impl ReportedClockHoldover {
    pub fn new(active: bool, age_ms: Option<u32>, predicted_error_ns: Option<u32>) -> Self {
        Self {
            active,
            age_ms: age_ms.filter(|_| active),
            predicted_error_ns: predicted_error_ns.filter(|_| active),
        }
    }

    /// Reads `clock_holdover` out of a JSON frame's `timing_diagnostics`;
    /// malformed diagnostics read as absent, never as a reason to drop audio.
    pub fn from_timing_diagnostics_json(timing_diagnostics: &serde_json::Value) -> Option<Self> {
        let holdover = timing_diagnostics.get("clock_holdover")?;
        let reported_u32 = |name: &str| {
            holdover
                .get(name)
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
        };
        Some(Self::new(
            holdover.get("holdover_active")?.as_bool()?,
            reported_u32("holdover_age_ms"),
            reported_u32("predicted_error_ns"),
        ))
    }
}

/// `transport_health.boot_id` of a JSON frame's `timing_diagnostics`; malformed reads as absent.
pub fn boot_id_from_timing_diagnostics_json(timing_diagnostics: &serde_json::Value) -> Option<u32> {
    let boot_id = timing_diagnostics.get("transport_health")?.get("boot_id")?.as_u64()?;
    u32::try_from(boot_id).ok()
}

impl PacketFrameTiming {
    /// Firmware-predicted clock error; `None` unless in active holdover.
    pub fn reported_holdover_error_ns(&self) -> Option<u64> {
        self.reported_clock_holdover?.predicted_error_ns.map(u64::from)
    }

    /// Absolute node sample index of the frame's first sample.
    pub fn start_sample_index(&self, segment_start_sample_index: i64) -> i64 {
        segment_start_sample_index.saturating_add(self.sample_offset as i64)
    }
}

/// Binary ingest `time_quality` wire code (firmware enum order).
pub fn time_quality_from_binary_wire_code(code: u8) -> NodeTimeQuality {
    match code {
        0 => NodeTimeQuality::GpsLocked,
        1 => NodeTimeQuality::GpsHoldover,
        2 => NodeTimeQuality::NtpDisciplined,
        3 => NodeTimeQuality::FreeRunning,
        _ => NodeTimeQuality::Unknown,
    }
}
