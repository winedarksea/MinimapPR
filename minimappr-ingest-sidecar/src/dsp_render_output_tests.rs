//! Tests for `dsp_render_output` (moved out to keep the module under 500 lines).

use super::*;

fn config_with_source(source: &str) -> DspWorkerConfig {
    DspWorkerConfig {
        classification_audio_source: source.to_string(),
        ..DspWorkerConfig::default()
    }
}

#[test]
fn nearest_node_omni_always_renders_omni_kind() {
    let config = config_with_source("nearest_node_omni");
    let channels = vec![
        vec![0.1_f32, -0.2, 0.3, -0.1],
        vec![0.2_f32, 0.1, -0.3, 0.0],
    ];
    let mic_positions_m = [[0.0_f32, 0.0, 0.0], [0.1, 0.0, 0.0]];
    let (bytes, meta) = compute_render_bytes(RenderComputeRequest {
        config: &config,
        sound_speed_mps: 343.0,
        channels: &channels,
        mic_positions_m: &mic_positions_m,
        sample_rate_hz: 16_000,
        localization: None,
        fallback_reason: None,
        render_start_ns: None,
        render_end_ns: None,
    });
    assert_eq!(meta.render_kind, "nearest_node_omni");
    assert!(meta.spatial_band.is_none());
    assert!(!bytes.is_empty());
}

#[test]
fn beamformed_source_falls_back_to_omni_without_localization() {
    let config = config_with_source("beamformed");
    let channels = vec![vec![0.1_f32, -0.2, 0.3, -0.1]];
    let mic_positions_m = [[0.0_f32, 0.0, 0.0]];
    let (_bytes, meta) = compute_render_bytes(RenderComputeRequest {
        config: &config,
        sound_speed_mps: 343.0,
        channels: &channels,
        mic_positions_m: &mic_positions_m,
        sample_rate_hz: 16_000,
        localization: None,
        fallback_reason: None,
        render_start_ns: None,
        render_end_ns: None,
    });
    assert_eq!(meta.render_kind, "birdnet_omni_fallback");
}

/// A 3 kHz tone from +x on four mics 0.4 m apart: far above the alias
/// cutoff, so the unsteered channel mean comb-filters it.
fn high_tone_on_spread_array() -> (Vec<Vec<f32>>, [[f32; 3]; 4]) {
    let sample_rate_hz = 16_000.0_f32;
    let mic_positions_m = [
        [0.0_f32, 0.0, 0.0],
        [0.4, 0.0, 0.0],
        [0.0, 0.4, 0.0],
        [0.4, 0.4, 0.0],
    ];
    let channels = mic_positions_m
        .iter()
        .map(|position| {
            let delay_s = -position[0] / 343.0;
            (0..1_600)
                .map(|index| {
                    let time_s = index as f32 / sample_rate_hz - delay_s;
                    0.3 * (std::f32::consts::TAU * 3_000.0 * time_s).sin()
                })
                .collect()
        })
        .collect();
    (channels, mic_positions_m)
}

fn render_with_reference_mic(
    enabled: bool,
    localization: Option<&SrpPhatLocalization>,
) -> (Vec<u8>, RenderMeta) {
    let config = DspWorkerConfig {
        classifier_render_high_band_reference_mic_enabled: enabled,
        ..config_with_source("beamformed")
    };
    let (channels, mic_positions_m) = high_tone_on_spread_array();
    compute_render_bytes(RenderComputeRequest {
        config: &config,
        sound_speed_mps: 343.0,
        channels: &channels,
        mic_positions_m: &mic_positions_m,
        sample_rate_hz: 16_000,
        localization,
        fallback_reason: None,
        render_start_ns: None,
        render_end_ns: None,
    })
}

#[test]
fn reference_mic_setting_changes_the_no_localization_render() {
    let (legacy_bytes, legacy_meta) = render_with_reference_mic(false, None);
    let (reference_bytes, reference_meta) = render_with_reference_mic(true, None);
    assert_eq!(legacy_meta.render_kind, "birdnet_omni_fallback");
    assert_eq!(reference_meta.render_kind, "birdnet_omni_fallback");
    assert_eq!(legacy_bytes.len(), reference_bytes.len());
    assert_ne!(legacy_bytes, reference_bytes);
}

#[test]
fn reference_mic_setting_changes_the_steered_render_high_band() {
    let localization = SrpPhatLocalization {
        attempted_algorithm: "srp_phat".to_string(),
        resolved_algorithm: "srp_phat".to_string(),
        steering_direction: [1.0, 0.0, 0.0],
        position_m: None,
        position_covariance_m2: None,
        range_observability: None,
        range_projection_mode: None,
        confidence: 0.9,
        residual_rms_seconds: 0.0,
        sound_speed_mps: 343.0,
        dominant_frequency_hz: None,
    };
    let (legacy_bytes, legacy_meta) = render_with_reference_mic(false, Some(&localization));
    let (reference_bytes, reference_meta) = render_with_reference_mic(true, Some(&localization));
    assert_eq!(legacy_meta.render_kind, "birdnet_band_split_das");
    assert_eq!(reference_meta.render_kind, "birdnet_band_split_das");
    assert_ne!(legacy_bytes, reference_bytes);
}

#[test]
fn empty_channels_drop_out_with_their_mic_positions() {
    let channels = vec![vec![0.1_f32, 0.2], Vec::new(), vec![0.3_f32]];
    let mic_positions_m = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let (kept_channels, kept_mic_positions) = channels_with_data(&channels, &mic_positions_m);
    assert_eq!(kept_channels.as_ref(), &[vec![0.1_f32, 0.2], vec![0.3_f32]]);
    assert_eq!(
        kept_mic_positions.as_ref(),
        &[[0.0_f32, 0.0, 0.0], [2.0, 0.0, 0.0]]
    );
    let all_empty = vec![Vec::new(), Vec::new()];
    let (passed_channels, passed_mic_positions) =
        channels_with_data(&all_empty, &mic_positions_m[..2]);
    assert!(matches!(passed_channels, Cow::Borrowed(_)) && passed_mic_positions.len() == 2);
}

/// Plan 4E: with `classifier_render_f32le_enabled` the render is the float
/// samples bit for bit (no 16-bit step) and the manifest says `f32le`.
#[test]
fn f32le_flag_publishes_the_float_render_unquantised() {
    let channels = vec![vec![1.0e-5_f32, -0.25, 0.3, -1.0e-6]];
    let mic_positions_m = [[0.0_f32, 0.0, 0.0]];
    let render = |f32le_enabled: bool| {
        let config = DspWorkerConfig {
            classifier_render_f32le_enabled: f32le_enabled,
            ..config_with_source("beamformed")
        };
        let (bytes, meta) = compute_render_bytes(RenderComputeRequest {
            config: &config,
            sound_speed_mps: 343.0,
            channels: &channels,
            mic_positions_m: &mic_positions_m,
            sample_rate_hz: 16_000,
            localization: None,
            fallback_reason: None,
            render_start_ns: None,
            render_end_ns: None,
        });
        let source = DspManifest {
            manifest_id: "m".to_string(),
            manifest_type: "raw_journal_append".to_string(),
            created_ns: 1,
            source_handles: vec![],
            derived_handle: None,
            localization: None,
            classifier_render: None,
            birdnet: None,
            coverage_stats: None,
            promotion_ready: false,
            env_samples: None,
            node_context: None,
            cluster_id: None,
            cluster_sensor_positions: None,
            raw_payload: None,
            raw_render_bytes: None,
            raw_audio_frame: None,
            raw_audio_bytes: None,
        };
        let result =
            build_render_result(&source, "node", bytes.clone(), meta, None, vec![], 1, 16_000);
        (bytes, result.pending_manifest.unwrap().classifier_render.unwrap())
    };
    let (float_bytes, float_payload) = render(true);
    assert_eq!(float_payload.sample_format, "f32le");
    assert_eq!(float_payload.sample_count, 4);
    let decoded = minimappr_core::pcm_sample_codec::decode_pcm_samples(
        &float_bytes,
        PcmSampleEncoding::F32Le,
    )
    .unwrap();
    assert_eq!(decoded, channels[0]);
    let (legacy_bytes, legacy_payload) = render(false);
    assert_eq!(legacy_payload.sample_format, "pcm16le");
    assert_eq!(legacy_payload.sample_count, 4);
    assert_eq!(
        legacy_bytes,
        classifier_render_sample_encoding::legacy_pcm16le(&channels[0])
    );
}
