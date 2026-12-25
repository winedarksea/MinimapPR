//! The reporter's microphones must agree before a loud frame opens a trigger.
//! Score parity with Python lives in `minimappr-core`; this covers the gate.

use super::*;
use crate::dsp_detection_funnel_counters::TriggerRejectionReason;
use crate::dsp_worker::solve_layout_test_fixture::tetra_nodes_layout;
use minimappr_core::sirith_array_geometry::SIRITH_MIC_POSITIONS_M;

const NODE: &str = "node-a";
const SAMPLE_RATE_HZ: u32 = 48_000;
const FRAME_SAMPLES: usize = 960;
const CHANNEL_COUNT: usize = 4;
const NOISE_RMS: f32 = 1.0e-3;
/// The 15 cm fixture array times this: 18 m, 60 ms of travel.
const WIDE_ARRAY_SCALE: f64 = 120.0;

/// The trigger of the loud frame ending at `audio_end_ns`.
fn loud(audio_end_ns: u128) -> OpenedLocalizationTrigger {
    OpenedLocalizationTrigger {
        source: LocalizationTriggerSource::NoiseFloorRelative,
        frame: TriggerFrame { audio_end_ns, ..TriggerFrame::default() },
    }
}

fn noise(seed: u32, len: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 - 0.5) * 12f32.sqrt() * NOISE_RMS
        })
        .collect()
}

fn layout(scale: f64) -> SolveSensorLayout {
    let mut layout = tetra_nodes_layout(&[(NODE, [0.0, 0.0, 0.0])]);
    for sensor in &mut layout.sensors {
        sensor.position_m = sensor.position_m.map(|axis| axis * scale);
    }
    layout
}

/// Six frames of independent noise plus, when given, a 12 ms chip reaching
/// each microphone at its sample.
fn frames(chip_start_by_channel: Option<[usize; CHANNEL_COUNT]>) -> Vec<Vec<Vec<f32>>> {
    let total = 6 * FRAME_SAMPLES;
    let channels: Vec<Vec<f32>> = (0..CHANNEL_COUNT)
        .map(|channel| {
            let mut samples = noise(channel as u32 + 11, total);
            if let Some(starts) = chip_start_by_channel {
                for index in 0..576 {
                    let phase = std::f32::consts::TAU * 2_600.0 * index as f32 / SAMPLE_RATE_HZ as f32;
                    if let Some(sample) = samples.get_mut(starts[channel] + index) {
                        *sample += 6.0 * NOISE_RMS * phase.sin();
                    }
                }
            }
            samples
        })
        .collect();
    (0..6)
        .map(|frame| {
            channels
                .iter()
                .map(|channel| channel[frame * FRAME_SAMPLES..(frame + 1) * FRAME_SAMPLES].to_vec())
                .collect()
        })
        .collect()
}

/// The next 20 ms frame of a stream without gaps.
fn hear(gate: &mut SameSoundGate, frame: &[Vec<f32>], layout: &SolveSensorLayout) {
    let previous_end_ns = gate.audio_by_node.get(NODE).and_then(|audio| audio.end_time_ns).unwrap_or(0);
    gate.observe_node_audio(frame, SAMPLE_RATE_HZ, layout, previous_end_ns + 20_000_000);
}

#[test]
fn independent_noise_is_rejected_and_a_chip_on_every_microphone_passes() {
    let layout = layout(1.0);
    for (chip, expected) in [(None, false), (Some([4_000, 4_001, 4_003, 4_002]), true)] {
        let mut gate = SameSoundGate::default();
        for frame in frames(chip).iter().take(5) {
            hear(&mut gate, frame, &layout);
        }
        gate.add_candidate(NODE, loud(5));
        assert_eq!(gate.open_oldest_candidate(NODE).ok(), expected.then_some(loud(5)));
        // Five-centimetre spacing: a loud frame is judged once, never held.
        assert!(!gate.keep_candidates(NODE, |_| true));
    }
}

/// One upload segment, loud enough to trigger: does the gate open?
fn opens(channels: &[Vec<f32>], sample_rate_hz: u32) -> bool {
    let mut gate = SameSoundGate::default();
    gate.observe_node_audio(channels, sample_rate_hz, &layout(1.0), 0);
    gate.add_candidate(NODE, loud(1));
    gate.open_oldest_candidate(NODE).is_ok()
}

#[test]
fn a_short_faint_chip_passes_whatever_the_length_of_the_upload_it_came_in() {
    const CHIP_SAMPLES: usize = 192;
    let rate = 16_000_u32;
    for segment_ms in [80_usize, 112, 320, 1_000] {
        let len = segment_ms * rate as usize / 1_000;
        let passed = (0..50_u32)
            .filter(|trial| {
                let channels: Vec<Vec<f32>> = (0..4)
                    .map(|channel| {
                        let mut samples = noise(trial * 7 + channel + 1, len);
                        for (index, sample) in samples[len / 2..len / 2 + CHIP_SAMPLES].iter_mut().enumerate() {
                            let phase = std::f32::consts::TAU * 2_600.0 * index as f32 / rate as f32;
                            *sample += 2.0 * 2f32.sqrt() * NOISE_RMS * phase.sin();
                        }
                        samples
                    })
                    .collect();
                opens(&channels, rate)
            })
            .count();
        assert_eq!(passed, 50, "{segment_ms} ms segment");
    }
}

#[test]
fn one_very_loud_faulty_microphone_does_not_switch_the_check_off() {
    let quiet = |channel: u32| noise(channel + 3, 1_280).iter().map(|sample| sample * 0.1).collect::<Vec<f32>>();
    let mut channels: Vec<Vec<f32>> = (0..4).map(quiet).collect();
    channels[0] = noise(99, 1_280).iter().map(|sample| sample * 500.0).collect();
    assert!(!opens(&channels, 16_000));
}

#[test]
fn one_live_microphone_alone_is_no_agreement_and_has_its_own_reason() {
    for live_count in [0, 1, 2] {
        let mut channels = vec![vec![0.0; 1_280]; 4];
        for channel in 0..live_count {
            channels[channel] = noise(channel as u32 + 5, 1_280);
        }
        let mut gate = SameSoundGate::default();
        gate.observe_node_audio(&channels, 16_000, &layout(1.0), 0);
        gate.add_candidate(NODE, loud(1));
        let expected = if live_count < 2 {
            TriggerRejectionReason::FewerThanTwoLiveMicrophones
        } else {
            TriggerRejectionReason::DifferentSounds
        };
        assert_eq!(gate.open_oldest_candidate(NODE), Err(expected), "{live_count} live");
    }
}

#[test]
fn dead_microphones_do_not_block_the_node() {
    let layout = layout(1.0);
    // Digital silence, or a last bit that flickers now and then.
    for flicker in [0.0_f32, 1.0 / 32_768.0] {
        for dead_channels in [vec![1_usize], vec![1, 3]] {
            let mut gate = SameSoundGate::default();
            for mut frame in frames(Some([4_000, 4_001, 4_003, 4_002])).into_iter().take(5) {
                for &channel in &dead_channels {
                    for (index, sample) in frame[channel].iter_mut().enumerate() {
                        *sample = if index % (50 + channel) == 0 { flicker } else { 0.0 };
                    }
                }
                hear(&mut gate, &frame, &layout);
            }
            gate.add_candidate(NODE, loud(5));
            assert_eq!(gate.open_oldest_candidate(NODE), Ok(loud(5)), "{dead_channels:?} flicker {flicker}");
        }
    }
}

/// A wide array after five frames, the fifth loud: it holds the whole chip on
/// the first microphone only. Also returns the sixth, quiet frame.
fn wide_array_holding_a_loud_frame() -> (SameSoundGate, SolveSensorLayout, Vec<Vec<f32>>) {
    let layout = layout(WIDE_ARRAY_SCALE);
    let start = 5 * FRAME_SAMPLES - 576 - 10;
    let mut frames = frames(Some([start, start + 700, start + 750, start + 800]));
    let mut gate = SameSoundGate::default();
    for frame in frames.iter().take(5) {
        hear(&mut gate, frame, &layout);
    }
    gate.add_candidate(NODE, loud(5));
    assert_eq!(gate.open_oldest_candidate(NODE), Err(TriggerRejectionReason::DifferentSounds), "the last microphones have not heard it yet");
    (gate, layout, frames.remove(5))
}

#[test]
fn a_wide_array_opens_the_loud_frames_own_trigger_once_the_chip_has_crossed_it() {
    // The next frame is quiet, or loud itself: the trigger stays the first one's.
    for next_frame_is_loud in [false, true] {
        let (mut gate, layout, next_frame) = wide_array_holding_a_loud_frame();
        hear(&mut gate, &next_frame, &layout);
        if next_frame_is_loud {
            gate.add_candidate(NODE, loud(6));
        }
        assert!(gate.keep_candidates(NODE, |_| true));
        assert_eq!(gate.open_oldest_candidate(NODE), Ok(loud(5)));
        assert!(!gate.keep_candidates(NODE, |_| true), "the opened candidate is used up");
    }
}

#[test]
fn a_held_frame_is_dropped_once_its_sound_must_have_crossed_the_array() {
    let (mut gate, layout, _) = wide_array_holding_a_loud_frame();
    // 60 ms of travel plus a little: the third quiet frame may still complete it.
    for seed in 0..4 {
        let quiet: Vec<Vec<f32>> = (0..4).map(|channel| noise(500 + 10 * seed + channel, FRAME_SAMPLES)).collect();
        hear(&mut gate, &quiet, &layout);
        assert_eq!(gate.open_oldest_candidate(NODE), Err(TriggerRejectionReason::DifferentSounds));
    }
    assert!(!gate.keep_candidates(NODE, |_| true));
}

/// 1.2 m spacing, 4 ms to cross: noise on one microphone makes frame 5 loud,
/// a call begins 5 ms into frame 6.
#[test]
fn a_later_call_does_not_vouch_for_a_noise_frame_and_opens_as_itself() {
    let mut layout = layout(1.0);
    for (sensor, position) in layout.sensors.iter_mut().zip(SIRITH_MIC_POSITIONS_M) {
        sensor.position_m = position.map(|axis| f64::from(axis) * 24.0);
    }
    let start = 5 * FRAME_SAMPLES + 240;
    let mut frames = frames(Some([start, start + 80, start + 60, start + 100]));
    frames.push((0..4).map(|channel| noise(700 + channel, FRAME_SAMPLES)).collect());
    frames[4][0] = noise(900, FRAME_SAMPLES).iter().map(|sample| sample * 60.0).collect();
    let mut gate = SameSoundGate::default();
    let mut opened = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        hear(&mut gate, frame, &layout);
        if [4, 5].contains(&index) {
            gate.add_candidate(NODE, loud(index as u128 + 1));
        }
        if gate.keep_candidates(NODE, |_| true) {
            opened.extend(gate.open_oldest_candidate(NODE).ok());
        }
    }
    assert_eq!(opened, [loud(6)]);
}

#[test]
fn a_held_frame_is_dropped_at_a_packet_gap_or_a_clock_step() {
    for (step_ns, is_kept) in [(0, true), (1_000_000, true), (20_000_000, false), (-5_000_000, false)] {
        let (mut gate, layout, next_frame) = wide_array_holding_a_loud_frame();
        gate.observe_node_audio(&next_frame, SAMPLE_RATE_HZ, &layout, 6 * 20_000_000 + step_ns);
        assert_eq!(gate.keep_candidates(NODE, |_| true), is_kept, "{step_ns} ns");
    }
}

#[test]
fn a_held_frame_is_dropped_when_its_event_was_already_solved_or_its_node_restarted() {
    let (mut gate, layout, next_frame) = wide_array_holding_a_loud_frame();
    hear(&mut gate, &next_frame, &layout);
    assert!(!gate.keep_candidates(NODE, |opened| opened.frame.audio_end_ns != 5));
    let (mut gate, layout, next_frame) = wide_array_holding_a_loud_frame();
    gate.forget_node(NODE);
    hear(&mut gate, &next_frame, &layout);
    assert!(!gate.keep_candidates(NODE, |_| true));
}

#[test]
fn a_node_with_one_or_two_microphones_is_not_checked() {
    let mut gate = SameSoundGate::default();
    assert!(!gate.checks_node(NODE));
    for channel_count in [1, 2, 3] {
        let mut few_microphones = layout(1.0);
        few_microphones.sensors.truncate(channel_count);
        hear(&mut gate, &frames(None)[0][..channel_count], &few_microphones);
        assert_eq!(gate.checks_node(NODE), channel_count == 3);
    }
}

#[test]
fn rejection_reason_is_in_the_shared_vocabulary() {
    assert_eq!(TriggerRejectionReason::DifferentSounds.as_str(), "different_sounds");
}
