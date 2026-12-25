//! A short call takes up to ~20 ms to cross an array with metres between its
//! microphones. The solve window must hold it on every one of them, whatever
//! the upload length and wherever in an upload it begins.

use super::dsp_worker_coverage_race_tests::RaceHarness;
use super::dsp_worker_localization_trigger_tests::quiet_site_config;
use super::dsp_worker_solve_manifest_inspection::*;
use super::dsp_worker_test_node_fixtures::*;
use super::dsp_worker_tests::drain_published_manifests;
use super::*;

const AMBIENCE_RMS: f32 = 3.0e-4;
const CHIP_SAMPLES: usize = 192;
const CHIP_PEAK: f32 = 40.0 * AMBIENCE_RMS;
const NANOSECONDS_PER_SAMPLE: i64 = 1_000_000_000 / FIXTURE_SAMPLE_RATE_HZ as i64;
/// Past the relative trigger's 1 s warm-up.
const AMBIENCE_SAMPLES: usize = 2 * FIXTURE_SAMPLE_RATE_HZ as usize;

#[derive(Clone, Copy, Debug)]
enum ChipPlace {
    FrameStart,
    FrameMiddle,
    FrameEnd,
}

/// Where the call comes from: arrivals bunched after the first microphone, or
/// spread over the longest possible time.
#[derive(Clone, Copy, Debug)]
enum CallDirection {
    AlongAnEdge,
    OverAnApex,
}

#[derive(Clone, Copy, Debug)]
struct WideArrayCase {
    edge_m: f32,
    frame_samples: usize,
    place: ChipPlace,
    direction: CallDirection,
    /// Of the first microphone reached, against the others.
    first_microphone_gain: f32,
}

impl WideArrayCase {
    fn node(&self) -> FixtureNode {
        FixtureNode::wide_tetra("tetra-wide", [0.0, 0.0, 1.5], self.edge_m)
    }

    /// Per microphone, samples after the first arrival; microphone 0 is first.
    fn delay_samples(&self) -> Vec<usize> {
        let positions = self.node().body_offsets_m();
        let from = positions[0];
        let to: [f32; 3] = match self.direction {
            CallDirection::AlongAnEdge => positions[1],
            CallDirection::OverAnApex => {
                std::array::from_fn(|axis| (1..4).map(|other| positions[other][axis]).sum::<f32>() / 3.0)
            }
        };
        let travel: [f32; 3] = std::array::from_fn(|axis| to[axis] - from[axis]);
        let length = travel.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
        positions
            .iter()
            .map(|position| {
                let along: f32 = (0..3).map(|axis| (position[axis] - from[axis]) * travel[axis] / length).sum();
                (along / 343.0 * FIXTURE_SAMPLE_RATE_HZ as f32).round() as usize
            })
            .collect()
    }

    fn chip_offset_in_frame(&self) -> usize {
        match self.place {
            ChipPlace::FrameStart => 8,
            ChipPlace::FrameMiddle => (self.frame_samples - CHIP_SAMPLES) / 2,
            ChipPlace::FrameEnd => self.frame_samples - CHIP_SAMPLES - 8,
        }
    }
}

fn add_noise(samples: &mut [f32], mut state: u32, rms: f32) {
    for sample in samples {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *sample += (state as i32 as f32) / (i32::MAX as f32) * 3f32.sqrt() * rms;
    }
}

fn add_chip(channel: &mut [f32], first_sample: usize, peak: f32) {
    for (index, sample) in channel[first_sample..first_sample + CHIP_SAMPLES].iter_mut().enumerate() {
        *sample += peak * (std::f32::consts::TAU * 2_600.0 * index as f32 / FIXTURE_SAMPLE_RATE_HZ as f32).sin();
    }
}

fn ambience(channel_count: usize, sample_count: usize) -> Vec<Vec<f32>> {
    (0..channel_count as u32)
        .map(|channel| {
            let mut samples = vec![0.0; sample_count];
            add_noise(&mut samples, (channel + 5).wrapping_mul(2_654_435_761), AMBIENCE_RMS);
            samples
        })
        .collect()
}

/// `(start, end)` of every event solve's window, in samples of the stream.
/// Frames in `lost_frames` never arrive.
async fn event_solve_windows(
    mut config: DspWorkerConfig,
    node: &FixtureNode,
    audio: &[Vec<f32>],
    frame_samples: usize,
    lost_frames: &[usize],
) -> Vec<(i64, i64)> {
    // The deployed window; the fixtures' default is one 32 ms frame.
    config.window_seconds = 0.08;
    let frame_duration_ns = frame_samples as u64 * NANOSECONDS_PER_SAMPLE as u64;
    let mut harness = RaceHarness::new(config).await;
    for frame_index in 0..audio[0].len() / frame_samples {
        harness.advance_clock_ms(frame_duration_ns / 1_000_000);
        if lost_frames.contains(&frame_index) {
            continue;
        }
        let samples = frame_index * frame_samples..(frame_index + 1) * frame_samples;
        let manifest = fixture_manifest_of_duration(
            harness.storage_root(),
            node,
            frame_index,
            frame_duration_ns,
            FIXTURE_SAMPLE_RATE_HZ,
            audio.iter().map(|channel| channel[samples.clone()].to_vec()).collect(),
            &FixtureClusterGeometry::AutomaticGps,
        )
        .await;
        harness.deliver_manifest(manifest).await;
    }
    attempted_localization_results(&drain_published_manifests(&mut harness.events))
        .into_iter()
        .map(|manifest| solve_provenance(manifest))
        .filter(|provenance| {
            matches!(
                provenance.attempt_kind,
                SolveAttemptKind::EventTriggerAbsoluteRms | SolveAttemptKind::EventTriggerNoiseFloorRelative
            )
        })
        .map(|provenance| {
            let centre = provenance.window_center_time_ns - FIXTURE_STREAM_START_NS as i64;
            let half_window = (provenance.window_seconds * 0.5e9).round() as i64;
            ((centre - half_window) / NANOSECONDS_PER_SAMPLE, (centre + half_window) / NANOSECONDS_PER_SAMPLE)
        })
        .collect()
}

/// Two chips one trigger cooldown apart, so a cooldown that starts late
/// swallows the second. Returns what is wrong with the case, if anything.
async fn fault_of(config: DspWorkerConfig, case: WideArrayCase) -> Option<String> {
    let node = case.node();
    let delays = case.delay_samples();
    let cooldown_samples = (config.trigger_cooldown_seconds * f64::from(FIXTURE_SAMPLE_RATE_HZ)).ceil() as usize;
    let cooldown_frames = cooldown_samples.div_ceil(case.frame_samples);
    let first_chip_frame = AMBIENCE_SAMPLES.div_ceil(case.frame_samples);
    let first_arrivals = [first_chip_frame, first_chip_frame + cooldown_frames]
        .map(|frame| frame * case.frame_samples + case.chip_offset_in_frame());
    let tail_frames = 2 + (FIXTURE_SAMPLE_RATE_HZ as usize / 5).div_ceil(case.frame_samples);
    let mut audio =
        ambience(node.channel_count(), (first_chip_frame + cooldown_frames + tail_frames) * case.frame_samples);
    for (channel, (samples, delay)) in audio.iter_mut().zip(&delays).enumerate() {
        let gain = if channel == 0 { case.first_microphone_gain } else { 1.0 };
        for first_arrival in first_arrivals {
            add_chip(samples, first_arrival + delay, gain * CHIP_PEAK);
        }
    }
    let windows = event_solve_windows(config, &node, &audio, case.frame_samples, &[]).await;
    let relative: Vec<(i64, i64)> = windows
        .iter()
        .zip(first_arrivals)
        .map(|(&(start, end), arrival)| (start - arrival as i64, end - arrival as i64))
        .collect();
    let last_chip_end = (delays.iter().max().unwrap() + CHIP_SAMPLES) as i64;
    let every_microphone_is_covered = relative.iter().all(|&(start, end)| start <= 0 && end >= last_chip_end);
    (windows.len() != first_arrivals.len() || !every_microphone_is_covered)
        .then(|| format!("{case:?}: windows {relative:?} against arrivals {delays:?} + {CHIP_SAMPLES}"))
}

async fn assert_no_fault(config: impl Fn() -> DspWorkerConfig, cases: impl Iterator<Item = WideArrayCase>) {
    let mut faults = Vec::new();
    for case in cases {
        faults.extend(fault_of(config(), case).await);
    }
    assert!(faults.is_empty(), "{} faults\n{}", faults.len(), faults.join("\n"));
}

fn every_size_frame_length_and_place() -> Vec<WideArrayCase> {
    let mut cases = Vec::new();
    for edge_m in [1.2, 3.0, 6.0] {
        for frame_ms in [20, 64, 80, 112, 320] {
            for place in [ChipPlace::FrameStart, ChipPlace::FrameMiddle, ChipPlace::FrameEnd] {
                for direction in [CallDirection::AlongAnEdge, CallDirection::OverAnApex] {
                    cases.push(WideArrayCase {
                        edge_m,
                        frame_samples: frame_ms * FIXTURE_SAMPLE_RATE_HZ as usize / 1_000,
                        place,
                        direction,
                        first_microphone_gain: 1.0,
                    });
                }
            }
        }
    }
    cases
}

fn config_with_check(similarity_enabled: bool) -> DspWorkerConfig {
    let mut config = quiet_site_config(true);
    config.localization_solve.localization_trigger_cross_channel_similarity_enabled = similarity_enabled;
    config
}

#[tokio::test]
async fn a_chip_is_solved_on_every_microphone_of_a_wide_array() {
    assert_no_fault(|| config_with_check(true), every_size_frame_length_and_place().into_iter()).await;
}

#[tokio::test]
async fn without_the_same_sound_check_the_solve_window_is_as_wide() {
    assert_no_fault(|| config_with_check(false), every_size_frame_length_and_place().into_iter()).await;
}

#[tokio::test]
async fn the_first_microphone_need_not_be_the_loudest() {
    for first_microphone_gain in [0.4, 3.0] {
        let cases = every_size_frame_length_and_place().into_iter().filter(|case| case.edge_m == 6.0);
        assert_no_fault(|| config_with_check(true), cases.map(|case| WideArrayCase { first_microphone_gain, ..case })).await;
    }
}

/// Only the first microphone clears the absolute gate. If the chip ends an
/// upload longer than the gate's 80 ms, the others hear it when that gate has
/// closed again, so the upload must wait for them; it has no onset to place
/// the window by.
#[tokio::test]
async fn a_chip_only_the_first_microphone_hears_loudly_waits_for_the_others() {
    const GATE_SAMPLES: usize = 1_280;
    let others_gate_rms = CHIP_PEAK * (0.5 * CHIP_SAMPLES as f32 / GATE_SAMPLES as f32).sqrt();
    let config = || {
        let mut config = config_with_check(true);
        config.localization_rms_gate = 1.8 * others_gate_rms;
        config.localization_solve.localization_trigger_noise_floor_relative_enabled = false;
        config
    };
    let heard_by_the_gate =
        |case: &WideArrayCase| case.chip_offset_in_frame() + GATE_SAMPLES >= case.frame_samples;
    let cases = every_size_frame_length_and_place().into_iter().filter(heard_by_the_gate);
    assert_no_fault(config, cases.map(|case| WideArrayCase { first_microphone_gain: 3.0, ..case })).await;
}

const NOISE_FRAME: usize = 100;
const NOISE_FRAME_SAMPLES: usize = 320;

/// Loud noise on one microphone in `NOISE_FRAME`, then a call that begins
/// `call_delay_samples` after that frame's start; the start of its solve
/// window against its first arrival, if one opened.
async fn solve_start_after_noise(edge_m: f32, call_delay_samples: usize, lost_frames: &[usize]) -> Vec<i64> {
    let case = WideArrayCase {
        edge_m,
        frame_samples: NOISE_FRAME_SAMPLES,
        place: ChipPlace::FrameStart,
        direction: CallDirection::AlongAnEdge,
        first_microphone_gain: 1.0,
    };
    let node = case.node();
    let mut audio = ambience(node.channel_count(), (NOISE_FRAME + 30) * NOISE_FRAME_SAMPLES);
    let noise = NOISE_FRAME * NOISE_FRAME_SAMPLES..(NOISE_FRAME + 1) * NOISE_FRAME_SAMPLES;
    add_noise(&mut audio[0][noise], 77, 60.0 * AMBIENCE_RMS);
    let first_arrival = NOISE_FRAME * NOISE_FRAME_SAMPLES + call_delay_samples;
    for (samples, delay) in audio.iter_mut().zip(case.delay_samples()) {
        add_chip(samples, first_arrival + delay, CHIP_PEAK);
    }
    // The noise clears the absolute gate, the call only the relative one.
    let config = DspWorkerConfig {
        localization_rms_gate: 15.0 * AMBIENCE_RMS,
        ..config_with_check(true)
    };
    event_solve_windows(config, &node, &audio, NOISE_FRAME_SAMPLES, lost_frames)
        .await
        .into_iter()
        .map(|(start, _)| start - first_arrival as i64)
        .collect()
}

/// 25 ms: the crossing time of the widest array here and one onset block.
const EARLIEST_START_SAMPLES: i64 = -400;

#[tokio::test]
async fn a_call_after_rejected_noise_is_solved_as_itself() {
    // The next frame at 1.2 m (4 ms to cross), two frames on at 6 m (20 ms).
    for (edge_m, frames_later) in [(1.2, 1), (6.0, 2)] {
        let starts = solve_start_after_noise(edge_m, frames_later * NOISE_FRAME_SAMPLES + 40, &[]).await;
        assert_eq!(starts.len(), 1, "{edge_m} m: {starts:?}");
        assert!((EARLIEST_START_SAMPLES..=0).contains(&starts[0]), "{edge_m} m: {starts:?}");
    }
}

#[tokio::test]
async fn audio_after_a_packet_gap_does_not_vouch_for_the_noise_before_it() {
    let lost_frames: Vec<usize> = (NOISE_FRAME + 1..NOISE_FRAME + 10).collect();
    // The call began in the gap, so most microphones hear it as the stream resumes.
    let starts = solve_start_after_noise(6.0, 10 * NOISE_FRAME_SAMPLES - 200, &lost_frames).await;
    assert_eq!(starts.len(), 1, "{starts:?}");
    assert!((EARLIEST_START_SAMPLES..=0).contains(&starts[0]), "{starts:?}");
}
