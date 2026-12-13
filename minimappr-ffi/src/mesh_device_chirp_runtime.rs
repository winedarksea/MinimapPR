//! Everything a device derives from its chirp tuning: the core config, the
//! playback buffer, the detector, the listener geometry and the host's
//! localizer. Built once at construction and again whenever this phone
//! adopts the session's settings (`mesh_device_session_settings`), so the
//! host's chirp reaches every phone through one code path.

use std::sync::Arc;

use minimappr_core::mesh::config::MeshConfig;
use minimappr_core::mesh::onset_clip_set_localizer::{OnsetClipLocalizerConfig, OnsetClipSetLocalizer};
use minimappr_core::sync::chirp_waveform::StereoOutputChannel;

use crate::chirp_detector::FieldChirpDetector;
use crate::chirp_round_listener::ListenerGeometry;
use crate::chirp_waveforms::{chirp_waveform_from_spec, stereo_pcm16_from_waveform, FieldStereoChannel};
use crate::error::FieldFfiError;
use crate::mesh_tuning::FieldMeshTuning;

/// Rounds still waiting this long after their listen window are reported
/// with what is known (capture lagging, playback outcome lost).
const ROUND_ABANDON_AFTER_LISTEN_MS: u64 = 3_000;

pub(crate) struct ChirpRuntime {
    pub config: MeshConfig,
    pub chirp_playback_pcm: Vec<u8>,
    /// Shared so detection can run outside the device lock.
    pub detector: Arc<FieldChirpDetector>,
    pub geometry: ListenerGeometry,
    pub localizer: OnsetClipSetLocalizer,
}

impl ChirpRuntime {
    pub fn build(tuning: &FieldMeshTuning, platform_name: &str) -> Result<Self, FieldFfiError> {
        let config = tuning.mesh_config()?;
        let waveform = chirp_waveform_from_spec(&tuning.waveform)?;
        let sync = &config.island_sync;
        let channel = tuning.chirp_output_channel.unwrap_or_else(|| {
            match sync.chirp_output_channel_by_platform.get(platform_name).copied().unwrap_or(sync.default_chirp_output_channel) {
                StereoOutputChannel::Left => FieldStereoChannel::Left,
                StereoOutputChannel::Right => FieldStereoChannel::Right,
            }
        });
        let chirp_playback_pcm = stereo_pcm16_from_waveform(&waveform, channel, tuning.chirp_peak_dbfs)?;
        let detector = Arc::new(FieldChirpDetector::from_spec(&tuning.waveform, tuning.speed_of_sound_mps())?);
        let self_path_length_m = sync.self_path_length_by_platform_m.get(platform_name).copied().unwrap_or(sync.default_self_path_length_m);
        let geometry = ListenerGeometry {
            slot_duration_ms: config.scheduler.slot_duration_ms,
            coarse_schedule_uncertainty_ms: config.scheduler.coarse_schedule_uncertainty_ms,
            chirp_sample_count: waveform.samples.len(),
            self_path_length_m,
            abandon_after_listen_ms: ROUND_ABANDON_AFTER_LISTEN_MS,
        };
        let localizer =
            OnsetClipSetLocalizer::new(OnsetClipLocalizerConfig::for_phone_mesh(sync.sound_speed_mps, config.scheduler.chirp_band_hz));
        Ok(Self { config, chirp_playback_pcm, detector, geometry, localizer })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_tuning::default_field_mesh_tuning;

    /// The phone localizer is the phone-mesh one (pooled seed scoring and
    /// all-pair envelope correlation), not the server's parity defaults.
    #[test]
    fn the_device_localizer_uses_the_phone_mesh_config() {
        let tuning = default_field_mesh_tuning();
        let runtime = ChirpRuntime::build(&tuning, "synthetic").expect("runtime");
        let expected = OnsetClipLocalizerConfig::for_phone_mesh(runtime.config.island_sync.sound_speed_mps, runtime.config.scheduler.chirp_band_hz);
        let onset = &runtime.localizer.config.onset;
        assert!(onset.srp_pool_pair_curves_over_grid_cells);
        assert!(onset.envelope_correlation_on_all_cross_node_pairs);
        assert_eq!(onset.correlation_band_max_hz, expected.onset.correlation_band_max_hz, "correlates below the ranging chirps");
    }
}
