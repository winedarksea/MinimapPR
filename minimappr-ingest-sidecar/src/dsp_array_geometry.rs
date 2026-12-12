//! Sound-speed and buffer-timeline helpers ingest uses.

use super::*;

/// A partial reading fills the gap from the forwarded Settings defaults. With no
/// reading at all the worker's configured speed stands: main.rs sets it from
/// `minimappr_core::sound_speed::no_environment_sound_speed_mps`, i.e. the model
/// at the forwarded defaults when `shared_sound_speed_enabled` (default on), else legacy 343.2.
///
/// `temperature_override_c` (the pushed per-node override for this solve's
/// layout) replaces the temperature; humidity still comes from the reading or
/// the default, as on the Python path where it comes from the environment.
pub(super) fn resolve_effective_sound_speed_mps(
    config: &DspWorkerConfig,
    temperature_c: Option<f32>,
    humidity_fraction: Option<f32>,
    temperature_override_c: Option<f64>,
) -> f32 {
    if let Some(override_c) = temperature_override_c {
        return speed_of_sound_mps(
            override_c as f32,
            humidity_fraction.unwrap_or(config.default_humidity_fraction),
        );
    }
    if temperature_c.is_none() && humidity_fraction.is_none() {
        return config.sound_speed_mps;
    }
    speed_of_sound_mps(
        temperature_c.unwrap_or(config.default_temperature_c),
        humidity_fraction.unwrap_or(config.default_humidity_fraction),
    )
}

pub(super) fn resolve_buffer_start_time_ns(
    decoded: &DecodedAudioPayload,
    first_handle: &JournalPayloadHandle,
    sample_rate_hz: u32,
    now_ns: u128,
) -> i128 {
    // A zero packet time is an unset clock field, not the epoch (Python:
    // `frame.toa_ns or frame.start_time_ns`), so it counts as missing.
    let toa_ns = first_handle.toa_ns.filter(|toa_ns| *toa_ns > 0);
    let tor_ns = first_handle.tor_ns.filter(|tor_ns| *tor_ns > 0);
    let anchor_ns = toa_ns.unwrap_or_else(|| tor_ns.unwrap_or(now_ns as u64));
    decoded
        .start_time_ns
        .filter(|start_time_ns| *start_time_ns > 0)
        .or_else(|| toa_ns.map(i128::from))
        .or_else(|| {
            decoded.start_sample_index.map(|sample_index| {
                sample_index_to_absolute_time_from_now_ns(
                    sample_index,
                    sample_rate_hz,
                    anchor_ns.into(),
                )
            })
        })
        .or_else(|| {
            first_handle.sample_index_start.map(|sample_index| {
                sample_index_to_absolute_time_from_now_ns(
                    sample_index as i64,
                    sample_rate_hz,
                    anchor_ns.into(),
                )
            })
        })
        .or_else(|| tor_ns.map(i128::from))
        .unwrap_or(now_ns as i128)
}

pub(super) fn resolve_buffer_end_time_ns(
    buffers: &[SensorStreamBuffer],
    end_sample_index: Option<i64>,
    fallback_end_time_ns: i128,
    _sample_rate_hz: u32,
    reference_buffer_index: usize,
) -> i128 {
    // The buffer is anchored to the sample-index timeline, so windowing must
    // ride that timeline regardless of how far the publish-time TOA has drifted.
    // GPS-disciplined nodes recompute utcStart from a freshly-sampled clock
    // correction on every publish (NodeRunner::buildFrameForPacket), which can
    // shift consecutive packets' TOAs by tens of milliseconds while the sample
    // counter advances at a fixed rate. Trusting TOA here makes
    // coverage_centered_at / window_ending_at overshoot the buffer tail and
    // return None, which silently drops the entire classifier_render.
    end_sample_index
        .and_then(|sample_index| {
            buffers
                .get(reference_buffer_index)
                .or_else(|| buffers.first())
                .and_then(|buffer| buffer.time_for_sample_index(sample_index))
        })
        .unwrap_or(fallback_end_time_ns)
}

#[cfg(test)]
mod effective_sound_speed_tests {
    use super::*;
    use minimappr_core::sound_speed::{
        no_environment_sound_speed_mps, DEFAULT_SHARED_SOUND_SPEED_ENABLED, LEGACY_FIXED_SOUND_SPEED_MPS,
    };

    fn config_with_flag(shared_sound_speed_enabled: bool) -> DspWorkerConfig {
        let mut config = DspWorkerConfig::default();
        config.sound_speed_mps = no_environment_sound_speed_mps(
            shared_sound_speed_enabled,
            f64::from(config.default_temperature_c),
            f64::from(config.default_humidity_fraction),
        ) as f32;
        config
    }

    #[test]
    fn default_config_uses_the_shipped_no_environment_speed() {
        let config = DspWorkerConfig::default();
        assert_eq!(config.sound_speed_mps, config_with_flag(DEFAULT_SHARED_SOUND_SPEED_ENABLED).sound_speed_mps);
        assert!((resolve_effective_sound_speed_mps(&config, None, None, None) - 344.04).abs() < 1e-4);
    }

    #[test]
    fn flag_off_keeps_the_legacy_no_environment_constant() {
        let config = config_with_flag(false);
        assert_eq!(config.sound_speed_mps, LEGACY_FIXED_SOUND_SPEED_MPS as f32);
        assert_eq!(resolve_effective_sound_speed_mps(&config, None, None, None), 343.2_f32);
    }

    #[test]
    fn shared_flag_makes_no_environment_branch_match_python_default() {
        let config = config_with_flag(true);
        let no_environment = resolve_effective_sound_speed_mps(&config, None, None, None);
        // Python direct ingest evaluates the model at Settings defaults (20 °C, 0.5).
        let partial_reading = resolve_effective_sound_speed_mps(&config, Some(20.0), None, None);
        assert_eq!(no_environment, partial_reading);
        assert!((no_environment - 344.04).abs() < 1e-4);
    }

    #[test]
    fn live_reading_uses_the_shared_model_regardless_of_flag() {
        for flag in [false, true] {
            let config = config_with_flag(flag);
            let actual = resolve_effective_sound_speed_mps(&config, Some(35.0), Some(0.9), None);
            assert_eq!(actual, minimappr_core::sound_speed::speed_of_sound_mps_f32(35.0, 0.9));
        }
    }

    #[test]
    fn a_temperature_override_replaces_reading_and_legacy_constant() {
        let config = config_with_flag(false);
        let speed = minimappr_core::sound_speed::speed_of_sound_mps_f32;
        assert_eq!(
            resolve_effective_sound_speed_mps(&config, Some(5.0), Some(0.9), Some(22.0)),
            speed(22.0, 0.9)
        );
        // No reading: the override still applies, with the forwarded default humidity.
        assert_eq!(
            resolve_effective_sound_speed_mps(&config, None, None, Some(22.0)),
            speed(22.0, config.default_humidity_fraction)
        );
    }
}
