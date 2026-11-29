//! What the bundle records about the receiver front end (plan 4K): the PCM
//! word size the node captured at, and how its packet timestamps relate to
//! its sample clock. Defaults reproduce the pre-4K bundle byte for byte.

use serde::{Deserialize, Serialize};

pub const LEGACY_RECEIVER_BITS_PER_SAMPLE: u16 = 16;
pub const HIGH_RESOLUTION_RECEIVER_BITS_PER_SAMPLE: u16 = 24;
/// Firmware frame the replay bridge cuts audio into (`DEFAULT_LEGACY_FRAME_SAMPLES`).
pub const DEFAULT_PACKET_FRAME_SAMPLES: usize = 960;

/// How a node's packet timestamps are made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PacketTimestampMode {
    /// Packet clock = sample clock: one `audio_start_time_ns` and nominal-rate
    /// arithmetic describe every frame, so a crystal's drift is invisible to
    /// the server (and also uncorrected by it).
    #[default]
    SampleClock,
    /// GPS/PPS-disciplined packet clock: each frame carries the true time of
    /// its first sample (`ClockTruth::disciplined_packet_timestamp_ns`), so
    /// the device's drift appears as packet time running off the nominal
    /// sample count. Written as a per-node `frame_timing/{node}.json` table,
    /// which the replay bridge (`minimappr/sim/replay_frames.py`) sends verbatim.
    Disciplined,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BundleOutputConfig {
    /// 16 (legacy firmware) or 24 (packed pcm24, firmware wire mode 2).
    pub receiver_bits_per_sample: u16,
    pub packet_timestamps: PacketTimestampMode,
    /// Frame size of the disciplined frame timing table.
    pub packet_frame_samples: usize,
}

impl Default for BundleOutputConfig {
    fn default() -> Self {
        Self {
            receiver_bits_per_sample: LEGACY_RECEIVER_BITS_PER_SAMPLE,
            packet_timestamps: PacketTimestampMode::default(),
            packet_frame_samples: DEFAULT_PACKET_FRAME_SAMPLES,
        }
    }
}

impl BundleOutputConfig {
    pub fn validate(&self) -> Result<(), String> {
        if ![
            LEGACY_RECEIVER_BITS_PER_SAMPLE,
            HIGH_RESOLUTION_RECEIVER_BITS_PER_SAMPLE,
        ]
        .contains(&self.receiver_bits_per_sample)
        {
            return Err(format!(
                "bundle.receiver_bits_per_sample must be 16 or 24, got {}",
                self.receiver_bits_per_sample
            ));
        }
        if self.packet_frame_samples == 0 {
            return Err("bundle.packet_frame_samples must be positive".into());
        }
        Ok(())
    }
}
