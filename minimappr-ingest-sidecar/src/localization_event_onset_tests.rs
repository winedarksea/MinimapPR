use super::*;

const SAMPLE_RATE_HZ: u32 = 48_000;
const NOISE_RMS: f32 = 1.0e-4;
const NODE: &str = "tetra-a";
const WINDOW_SECONDS: f64 = 0.08;
const FRAME_SAMPLES: usize = 4_800;

fn noise(mut seed: u32, len: usize, rms: f32) -> Vec<f32> {
    let uniform_to_unit_rms = 3f32.sqrt();
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32) * uniform_to_unit_rms * rms
        })
        .collect()
}

/// A 100 ms tetra frame of ambient noise with a loud tone starting at `onset_sample`.
fn frame_with_onset(seed: u32, onset_sample: usize, tone_rms: f32) -> Vec<Vec<f32>> {
    (0..4)
        .map(|channel| {
            let mut samples = noise(seed.wrapping_add(channel * 7919), FRAME_SAMPLES, NOISE_RMS);
            for (index, sample) in samples.iter_mut().enumerate().skip(onset_sample) {
                let phase =
                    2.0 * std::f32::consts::PI * 1_500.0 * index as f32 / SAMPLE_RATE_HZ as f32;
                *sample += tone_rms * std::f32::consts::SQRT_2 * phase.sin();
            }
            samples
        })
        .collect()
}

fn settled_trigger() -> LocalizationEventTrigger {
    let mut trigger = LocalizationEventTrigger::new(&DspWorkerConfig::default());
    for frame in 0..100 {
        let quiet = frame_with_onset(frame, FRAME_SAMPLES, 0.0);
        assert!(
            !trigger
                .observe_node_frame(NODE, &quiet, SAMPLE_RATE_HZ, 0.0)
                .relatively_loud
        );
    }
    trigger
}

#[test]
fn onset_late_in_the_trigger_frame_is_located_to_a_block() {
    let mut trigger = settled_trigger();
    // The E5 100 m case: the burst reaches the array 8.5 ms before the frame ends.
    let onset_sample = FRAME_SAMPLES - 408;
    let node_frame = trigger.observe_node_frame(
        NODE,
        &frame_with_onset(9_001, onset_sample, 3.0e-3),
        SAMPLE_RATE_HZ,
        0.0,
    );
    assert!(node_frame.relatively_loud);
    let onset_seconds = node_frame.onset_offset_seconds.unwrap();
    let true_onset_seconds = onset_sample as f64 / f64::from(SAMPLE_RATE_HZ);
    assert!(
        (onset_seconds - true_onset_seconds).abs() <= ONSET_SCAN_BLOCK_SECONDS,
        "{onset_seconds}"
    );
}

/// Ambient noise, and a 12 ms tone at each microphone's arrival (and level).
fn tone_crossing_the_array(arrivals: [usize; 4], tone_rms: [f32; 4]) -> Vec<Vec<f32>> {
    const TONE_SAMPLES: usize = 576;
    let mut channels = frame_with_onset(9_002, FRAME_SAMPLES, 0.0);
    for ((channel, arrival), rms) in channels.iter_mut().zip(arrivals).zip(tone_rms) {
        let tone = frame_with_onset(0, 0, rms).swap_remove(0);
        channel[arrival..arrival + TONE_SAMPLES].copy_from_slice(&tone[..TONE_SAMPLES]);
    }
    channels
}

fn wide_array_onset_samples(channels: &[Vec<f32>], array_crossing_seconds: f64) -> f64 {
    let level_rms = 4.0 * f64::from(NOISE_RMS);
    event_onset_offset_seconds(channels, SAMPLE_RATE_HZ, level_rms, NodeLevelChannel::Median, array_crossing_seconds)
        .unwrap()
        * f64::from(SAMPLE_RATE_HZ)
}

/// 6 m between the microphones.
const WIDE_CROSSING_SECONDS: f64 = 0.02;

#[test]
fn the_onset_on_a_wide_array_is_no_later_than_the_first_microphones_arrival() {
    // The first microphone reached is the quietest or the loudest. In the third
    // case no moment is loud on three of them; in the last the others hear it
    // only after the whole crossing time, just before a block ends.
    let every_arrivals = [
        [1_000, 1_696, 1_749, 1_811],
        [1_811, 1_000, 1_749, 1_696],
        [1_000, 1_300, 1_960, 1_610],
        [1_198, 2_158, 2_158, 2_158],
    ];
    for arrivals in every_arrivals {
        let first_arrival = arrivals.into_iter().min().unwrap() as f64;
        for tone_rms in [[3.0e-3; 4], [1.0e-3, 3.0e-3, 3.0e-3, 3.0e-3], [3.0e-2, 3.0e-3, 3.0e-3, 3.0e-3]] {
            let onset = wide_array_onset_samples(&tone_crossing_the_array(arrivals, tone_rms), WIDE_CROSSING_SECONDS);
            // The crossing time and two blocks before it at the earliest.
            assert!((first_arrival - 960.0 - 480.0..=first_arrival).contains(&onset), "{arrivals:?} {tone_rms:?}: {onset}");
        }
    }
}

#[test]
fn an_arrival_in_the_frame_before_puts_the_onset_before_this_frame() {
    let arrivals_after_the_first = [0, 10, 50];
    let mut channels = tone_crossing_the_array([2_000; 4], [3.0e-3; 4]);
    let quiet = frame_with_onset(9_003, FRAME_SAMPLES, 0.0);
    channels[0].clone_from(&quiet[0]);
    for (channel, arrival) in channels[1..].iter_mut().zip(arrivals_after_the_first) {
        channel.rotate_left(2_000 - arrival);
    }
    // The first microphone heard it 14.5 ms (696 samples) before the frame.
    assert!(wide_array_onset_samples(&channels, WIDE_CROSSING_SECONDS) <= -696.0);
}

#[test]
fn a_click_on_one_microphone_before_the_call_does_not_take_its_onset() {
    let call = |arrivals: [usize; 4]| tone_crossing_the_array(arrivals, [3.0e-3; 4]);
    let with_click = |mut channels: Vec<Vec<f32>>, click_sample: usize| {
        channels[3][click_sample..click_sample + 240].copy_from_slice(&frame_with_onset(0, 0, 0.1)[0][..240]);
        channels
    };
    // A small array: 10 ms before the call.
    let small = call([3_000, 3_002, 3_003, 3_001]);
    assert_eq!(
        wide_array_onset_samples(&with_click(small.clone(), 2_520), 0.0),
        wide_array_onset_samples(&small, 0.0)
    );
    let wide = call([3_000, 3_696, 3_749, 3_811]);
    let without_click = wide_array_onset_samples(&wide, WIDE_CROSSING_SECONDS);
    // Longer before the call than a sound needs to cross the array.
    assert_eq!(wide_array_onset_samples(&with_click(wide.clone(), 1_440), WIDE_CROSSING_SECONDS), without_click);
    // Within that time the click could be the call's own arrival: the window
    // may start earlier, by less than the crossing time it is longer.
    let onset = wide_array_onset_samples(&with_click(wide, 2_640), WIDE_CROSSING_SECONDS);
    assert!((without_click - 960.0..=without_click).contains(&onset), "{onset} against {without_click}");
}

#[test]
fn triggered_window_starts_at_the_onset_instead_of_ending_at_the_frame() {
    let frame_end_ns: i128 = 10_000_000_000;
    let buffered_center_ns = frame_end_ns - 40_000_000;
    let node_frame = NodeFrameTrigger {
        relatively_loud: true,
        onset_offset_seconds: Some(0.0915),
        impulse_onset_offset_seconds: None,
        frame_seconds: 0.1,
        array_crossing_seconds: 0.0,
        relative_trigger_warming_up: false,
    };
    let center = event_window_center_time_ns(
        Some(LocalizationTriggerSource::NoiseFloorRelative),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        WINDOW_SECONDS,
        true,
    );
    // Window [onset, onset + 80 ms]: onset 8.5 ms before the frame end.
    assert_eq!(center, frame_end_ns - 8_500_000 + 40_000_000);

    // The absolute gate judged only the reporter's window; a cross-node
    // cluster's farther arrivals need the same onset placement.
    let absolute = event_window_center_time_ns(
        Some(LocalizationTriggerSource::AbsoluteRms),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        WINDOW_SECONDS,
        true,
    );
    assert_eq!(absolute, center);
    // A frame that located no onset (not above its floor) keeps the buffered window.
    let absolute_without_onset = event_window_center_time_ns(
        Some(LocalizationTriggerSource::AbsoluteRms),
        NodeFrameTrigger {
            relatively_loud: false,
            onset_offset_seconds: None,
            impulse_onset_offset_seconds: None,
            frame_seconds: 0.1,
            array_crossing_seconds: 0.0,
            relative_trigger_warming_up: false,
        },
        frame_end_ns,
        buffered_center_ns,
        WINDOW_SECONDS,
        true,
    );
    assert_eq!(absolute_without_onset, buffered_center_ns);
    // Without the coverage wait no later audio can be read.
    let no_wait = event_window_center_time_ns(
        Some(LocalizationTriggerSource::NoiseFloorRelative),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        WINDOW_SECONDS,
        false,
    );
    assert_eq!(no_wait, buffered_center_ns);
}

#[test]
fn reboot_and_silence_reset_the_node_floor() {
    let stale_after_ns: u128 = 3_600_000_000_000;
    let mut trigger = settled_trigger();
    trigger.observe_node_session(NODE, Some(4), 1_000, stale_after_ns);
    trigger.observe_node_session(NODE, Some(4), 2_000, stale_after_ns);
    assert!(trigger.node_floor_rms(NODE).is_some());

    trigger.observe_node_session(NODE, Some(5), 3_000, stale_after_ns);
    assert!(
        trigger.node_floor_rms(NODE).is_none(),
        "reboot keeps the old floor"
    );

    let mut trigger = settled_trigger();
    trigger.observe_node_session(NODE, Some(4), 1_000, stale_after_ns);
    trigger.observe_node_session(NODE, Some(4), 1_000 + stale_after_ns, stale_after_ns);
    assert!(
        trigger.node_floor_rms(NODE).is_none(),
        "silence keeps the old floor"
    );

    let mut trigger = settled_trigger();
    trigger.observe_node_session(NODE, None, 1_000, stale_after_ns);
    trigger.evict_stale_node_floors(1_000 + stale_after_ns, stale_after_ns);
    assert!(
        trigger.node_floor_rms(NODE).is_none(),
        "purge keeps the old floor"
    );
}
