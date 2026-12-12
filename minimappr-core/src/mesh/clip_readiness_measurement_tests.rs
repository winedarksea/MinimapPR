use super::*;
use crate::butterworth_biquad::butter_lowpass_sos;
use crate::mesh::config::{ClipFetchConfig, DEVICE_SAMPLE_RATE_HZ};
use crate::mesh::readiness_selection::{readiness_answer_is_usable, select_clip_nodes, ReadinessCandidate};
use crate::protocol::detection_messages::ReadinessAnswer;
use crate::protocol::NodeId;

const WINDOW_S: f64 = 1.5;
const CALL_FREQUENCY_HZ: f64 = 4_000.0;
const BIRD_BAND: FrequencyBandHz = FrequencyBandHz { low_hz: 1_500.0, high_hz: 10_000.0 };

fn sample_count() -> usize {
    (WINDOW_S * DEVICE_SAMPLE_RATE_HZ) as usize
}

/// Deterministic uniform white noise with the given RMS (full scale = 1).
fn white_noise(rms: f64, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let uniform_rms = 1.0 / 3.0_f64.sqrt();
    (0..sample_count())
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let uniform = (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            uniform / uniform_rms * rms
        })
        .collect()
}

/// A Hann-shaped tone call of `duration_s` centred in the window.
fn add_call(signal: &mut [f64], amplitude: f64, frequency_hz: f64, duration_s: f64) {
    let length = (duration_s * DEVICE_SAMPLE_RATE_HZ) as usize;
    let start = (signal.len() - length) / 2;
    for offset in 0..length {
        let envelope = (std::f64::consts::PI * offset as f64 / length as f64).sin().powi(2);
        let time_s = offset as f64 / DEVICE_SAMPLE_RATE_HZ;
        signal[start + offset] += amplitude * envelope * (2.0 * std::f64::consts::PI * frequency_hz * time_s).sin();
    }
}

/// A grip thump: a decaying 60 Hz knock with a short broadband click on
/// its leading edge, starting at sample `start`.
fn add_handling_thump_at(signal: &mut [f64], start: usize) {
    let knock_length = (0.08 * DEVICE_SAMPLE_RATE_HZ) as usize;
    for offset in 0..knock_length {
        let time_s = offset as f64 / DEVICE_SAMPLE_RATE_HZ;
        signal[start + offset] += 0.3 * (-time_s / 0.02).exp() * (2.0 * std::f64::consts::PI * 60.0 * time_s).sin();
    }
    for (offset, click) in white_noise(0.1, 99).into_iter().take((0.003 * DEVICE_SAMPLE_RATE_HZ) as usize).enumerate() {
        signal[start + offset] += click;
    }
}

fn to_pcm16(signal: &[f64]) -> Vec<i16> {
    signal.iter().map(|value| (value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16).collect()
}

fn measure(signal: &[f64]) -> WindowReadinessMeasurement {
    measure_readiness_window(&to_pcm16(signal), DEVICE_SAMPLE_RATE_HZ, BIRD_BAND, &ClipReadinessMeasurementConfig::default())
        .expect("window long enough")
}

fn clean_clip() -> Vec<f64> {
    let mut signal = white_noise(1e-3, 1);
    add_call(&mut signal, 0.05, CALL_FREQUENCY_HZ, 0.3);
    signal
}

fn buried_clip() -> Vec<f64> {
    let mut signal = white_noise(3e-2, 2);
    add_call(&mut signal, 0.05, CALL_FREQUENCY_HZ, 0.3);
    signal
}

fn handled_clip() -> Vec<f64> {
    let mut signal = clean_clip();
    let quarter_way_in = signal.len() / 4;
    add_handling_thump_at(&mut signal, quarter_way_in);
    signal
}

/// A long-range call: a few LSBs over a near-silent floor.
fn faint_long_range_clip() -> Vec<f64> {
    let mut signal = white_noise(3e-5, 4);
    add_call(&mut signal, 1.5e-4, CALL_FREQUENCY_HZ, 0.3);
    signal
}

fn answer_from(node: u32, measurement: &WindowReadinessMeasurement) -> ReadinessAnswer {
    ReadinessAnswer {
        query_id: node,
        node_id: NodeId(node),
        clock_in_sync: true,
        audio_still_buffered: true,
        speech: WindowContaminationCheck::NotMeasured,
        handling_noise: measurement.handling_noise,
        in_band_level_over_floor_db: Some(measurement.in_band_level_over_floor_db),
    }
}

#[test]
fn clean_clip_has_high_contrast_and_no_handling() {
    let clean = measure(&clean_clip());
    assert_eq!(clean.handling_noise, WindowContaminationCheck::Clear);
    assert!(clean.in_band_level_over_floor_db > 25.0, "{clean:?}");
}

#[test]
fn buried_clip_has_lower_contrast_than_clean() {
    let clean = measure(&clean_clip());
    let buried = measure(&buried_clip());
    assert_eq!(buried.handling_noise, WindowContaminationCheck::Clear);
    assert!(buried.in_band_level_over_floor_db < clean.in_band_level_over_floor_db - 15.0, "{buried:?} vs {clean:?}");
}

#[test]
fn handled_clip_is_detected() {
    assert_eq!(measure(&handled_clip()).handling_noise, WindowContaminationCheck::Detected);
}

#[test]
fn faint_long_range_clip_is_measured_clear_with_positive_contrast() {
    let faint = measure(&faint_long_range_clip());
    assert_eq!(faint.handling_noise, WindowContaminationCheck::Clear);
    assert!(faint.in_band_level_over_floor_db > 3.0, "{faint:?}");
}

#[test]
fn loud_close_call_and_steady_wind_are_not_handling() {
    let mut loud = white_noise(1e-3, 5);
    add_call(&mut loud, 0.8, 2_000.0, 0.3);
    assert_eq!(measure(&loud).handling_noise, WindowContaminationCheck::Clear);

    let mut windy = white_noise(1e-3, 6);
    for (index, value) in windy.iter_mut().enumerate() {
        let time_s = index as f64 / DEVICE_SAMPLE_RATE_HZ;
        *value += 0.2 * (2.0 * std::f64::consts::PI * 35.0 * time_s).sin() + 0.1 * (2.0 * std::f64::consts::PI * 90.0 * time_s + 1.0).sin();
    }
    add_call(&mut windy, 0.05, CALL_FREQUENCY_HZ, 0.3);
    assert_eq!(measure(&windy).handling_noise, WindowContaminationCheck::Clear);
}

#[test]
fn too_short_window_is_not_measured() {
    let config = ClipReadinessMeasurementConfig::default();
    assert!(measure_readiness_window(&[0; 100], DEVICE_SAMPLE_RATE_HZ, BIRD_BAND, &config).is_none());
    // Long enough for the minimum frame count but not for the signal span
    // plus a floor frame: not measured, never an index panic.
    let long_signal = ClipReadinessMeasurementConfig { signal_loudest_duration_s: 0.2, ..config };
    assert!(measure_readiness_window(&[0; 9_600], DEVICE_SAMPLE_RATE_HZ, BIRD_BAND, &long_signal).is_none());
}

#[test]
fn invalid_band_is_not_measured_never_clear() {
    let config = ClipReadinessMeasurementConfig::default();
    let pcm = to_pcm16(&clean_clip());
    let invalid_bands = [
        FrequencyBandHz { low_hz: f32::NAN, high_hz: 10_000.0 },
        FrequencyBandHz { low_hz: 1_500.0, high_hz: f32::INFINITY },
        FrequencyBandHz { low_hz: 10_000.0, high_hz: 1_500.0 },
        FrequencyBandHz { low_hz: 4_000.0, high_hz: 4_000.0 },
        FrequencyBandHz { low_hz: 0.0, high_hz: 4_000.0 },
        FrequencyBandHz { low_hz: 1_500.0, high_hz: 24_000.0 },
    ];
    for band in invalid_bands {
        assert!(measure_readiness_window(&pcm, DEVICE_SAMPLE_RATE_HZ, band, &config).is_none(), "{band:?}");
    }
}

/// A 30 ms note sets the level wherever it falls; one 3 ms click does not.
#[test]
fn thirty_ms_note_counts_and_a_single_click_does_not() {
    let mut note = white_noise(1e-3, 7);
    add_call(&mut note, 0.05, CALL_FREQUENCY_HZ, 0.030);
    let note = measure(&note);
    assert!(note.in_band_level_over_floor_db > 20.0, "{note:?}");

    let mut click = white_noise(1e-3, 8);
    let start = click.len() / 2 + 37;
    click[start..start + 144].iter_mut().zip(white_noise(0.05, 9)).for_each(|(value, burst)| *value += burst);
    let click = measure(&click);
    assert!(click.in_band_level_over_floor_db < note.in_band_level_over_floor_db - 8.0, "{click:?} vs {note:?}");
}

/// White noise low-passed at `cutoff_hz`, scaled to `rms` before filtering.
fn low_passed_noise(rms: f64, cutoff_hz: f64, seed: u64) -> Vec<f64> {
    let cascade = butter_lowpass_sos(cutoff_hz, DEVICE_SAMPLE_RATE_HZ as u32, 4);
    let mut states = vec![BiquadState::default(); cascade.len()];
    white_noise(rms, seed)
        .into_iter()
        .map(|sample| f64::from(cascade.iter().zip(states.iter_mut()).fold(sample as f32, |value, (section, state)| section.process(value, state))))
        .collect()
}

/// Adds `event` scaled by an envelope that ramps up over `rise_s` from
/// `start_s`, holds, and ramps down over `rise_s` before `end_s`.
fn add_enveloped(signal: &mut [f64], event: &[f64], start_s: f64, end_s: f64, rise_s: f64) {
    for (index, value) in signal.iter_mut().enumerate() {
        let time_s = index as f64 / DEVICE_SAMPLE_RATE_HZ;
        let gain = ((time_s - start_s) / rise_s).min((end_s - time_s) / rise_s).clamp(0.0, 1.0);
        *value += gain * event[index];
    }
}

/// A bird call centred in the window, starting at `call_start_s()`.
fn bird_call_over_quiet_floor(seed: u64) -> Vec<f64> {
    let mut signal = white_noise(1e-3, seed);
    add_call(&mut signal, 0.05, CALL_FREQUENCY_HZ, 0.3);
    signal
}

fn call_start_s() -> f64 {
    WINDOW_S / 2.0 - 0.15
}

#[test]
fn sudden_gust_under_a_bird_call_is_not_handling() {
    let mut signal = bird_call_over_quiet_floor(10);
    // A sharp-edged gust: 10 ms onset, energy below ~200 Hz, starting with the call.
    add_enveloped(&mut signal, &low_passed_noise(0.5, 200.0, 11), call_start_s(), call_start_s() + 0.4, 0.01);
    assert_ne!(measure(&signal).handling_noise, WindowContaminationCheck::Detected);
}

#[test]
fn bittern_boom_at_120_hz_under_a_bird_call_is_not_handling() {
    let mut signal = bird_call_over_quiet_floor(12);
    let boom: Vec<f64> = (0..signal.len())
        .map(|index| 0.5 * (2.0 * std::f64::consts::PI * 120.0 * index as f64 / DEVICE_SAMPLE_RATE_HZ).sin())
        .collect();
    add_enveloped(&mut signal, &boom, call_start_s() + 0.05, call_start_s() + 0.35, 0.01);
    assert_ne!(measure(&signal).handling_noise, WindowContaminationCheck::Detected);
}

#[test]
fn passing_engine_rumble_under_a_bird_call_is_not_handling() {
    let mut signal = bird_call_over_quiet_floor(13);
    // 40 Hz firing rate with harmonics to ~1 kHz, swelling over 0.5 s as
    // the vehicle approaches.
    let engine: Vec<f64> = (0..signal.len())
        .map(|index| {
            let time_s = index as f64 / DEVICE_SAMPLE_RATE_HZ;
            (1..=25).map(|harmonic| 0.3 / harmonic as f64 * (2.0 * std::f64::consts::PI * 40.0 * harmonic as f64 * time_s).sin()).sum()
        })
        .collect();
    add_enveloped(&mut signal, &engine, 0.2, WINDOW_S + 1.0, 0.5);
    assert_ne!(measure(&signal).handling_noise, WindowContaminationCheck::Detected);
}

/// A real handling knock is broadband: it reaches the requested band, so it
/// is detected even under a call.
#[test]
fn handling_knock_under_a_bird_call_is_detected() {
    let mut signal = bird_call_over_quiet_floor(14);
    let mid_call = ((call_start_s() + 0.1) * DEVICE_SAMPLE_RATE_HZ) as usize;
    add_handling_thump_at(&mut signal, mid_call);
    assert_eq!(measure(&signal).handling_noise, WindowContaminationCheck::Detected);
}

/// Equal geometry: clean outranks buried, handled is excluded, and a faint
/// long-range clip is never excluded.
#[test]
fn synthetic_clips_rank_clean_then_faint_then_buried_and_handled_is_excluded() {
    let answers = [
        answer_from(1, &measure(&buried_clip())),
        answer_from(2, &measure(&handled_clip())),
        answer_from(3, &measure(&clean_clip())),
        answer_from(4, &measure(&faint_long_range_clip())),
    ];
    let usable: Vec<ReadinessCandidate> = answers
        .iter()
        .filter(|answer| readiness_answer_is_usable(answer))
        .map(|answer| ReadinessCandidate {
            node_id: answer.node_id,
            in_band_level_over_floor_db: answer.in_band_level_over_floor_db,
            position_m: None,
        })
        .collect();
    let usable_nodes: Vec<NodeId> = usable.iter().map(|candidate| candidate.node_id).collect();
    assert_eq!(usable_nodes, vec![NodeId(1), NodeId(3), NodeId(4)]);

    let classifier = ReadinessCandidate { node_id: NodeId(0), in_band_level_over_floor_db: Some(f32::INFINITY), position_m: None };
    let selection = select_clip_nodes(&classifier, &usable, 4, &ClipFetchConfig::default());
    assert_eq!(selection.selected, vec![NodeId(0), NodeId(3), NodeId(4), NodeId(1)]);
}
