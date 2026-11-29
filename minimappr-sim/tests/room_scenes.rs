//! M6: the shoebox room wired into scenario → plan → render. Room stems stay
//! additive, a rendered room impulse decays at the target RT60, the late
//! tail is coherent across a tetra's capsules like a diffuse field
//! (sinc(kd)), and room ground truth / validation behave.

mod common;

use std::path::Path;

use common::{band_limited_impulse, clean_scenario, ideal_receiver, push_emission, SAMPLE_RATE_HZ};
use minimappr_sim::bundle::ground_truth::build_ground_truth;
use minimappr_sim::bundle::site_frame;
use minimappr_sim::physics::geometry::{distance, Trajectory, Vec3};
use minimappr_sim::render::render_world;
use minimappr_sim::render::room_impulse_response::{
    diffuse_field_coherence, generate_diffuse_coherent_noise, measure_reverberation_time,
    DiffuseCoherentNoiseRequest, DiffuseFieldCoherenceConfig, LateTailOutcome,
};
use minimappr_sim::render::stems::{for_each_stem, render_pre_limiter_mixture};
use minimappr_sim::scenario::devices::{sirith_offsets_about_centroid_m, ClockConfig};
use minimappr_sim::scenario::RoomSpec;
use minimappr_sim::world::plan_world;
use minimappr_sim::world::room_render_planning::{plan_room_rendering, RoomRenderContext};
use minimappr_sim::Scenario;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

const MAXIMUM_STEM_SUM_RELATIVE_ERROR_DB: f64 = -80.0;
const TARGET_RT60_S: f64 = 0.5;
/// Rendered (moving early paths + static late IR) decay vs the target.
const MAXIMUM_RENDERED_RT60_RELATIVE_ERROR: f64 = 0.12;
const SPEED_OF_SOUND_MPS: f64 = 343.0;
const COHERENCE_SEGMENT_SAMPLES: usize = 1024;
const COHERENCE_BAND_WIDTH_HZ: f64 = 500.0;
const COHERENCE_TOP_FREQUENCY_HZ: f64 = 8_000.0;
/// Welch estimate over ~2.7 s of noise per pair: σ ≈ 0.03 per 500 Hz band.
const MAXIMUM_GENERATOR_COHERENCE_ERROR: f64 = 0.06;
/// 24 planned tails × ~60 segments each; observed worst 0.026.
const MAXIMUM_RENDERED_TAIL_COHERENCE_ERROR: f64 = 0.06;
const ROOM_SPEC_TOML: &str = "dimensions_m = [6.0, 5.0, 3.0]\norigin_m = [-3.0, -2.5, 0.0]\n\
                              [absorption]\nrt60_target_s = 0.5\n";

fn scenario(relative: &str) -> Scenario {
    Scenario::from_path(&Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)).unwrap()
}

fn relative_error_db(reference: &[Vec<f32>], estimate: &[Vec<f64>]) -> f64 {
    let (mut error, mut energy) = (0.0f64, 0.0f64);
    for (reference_channel, estimate_channel) in reference.iter().zip(estimate) {
        for (&r, &e) in reference_channel.iter().zip(estimate_channel) {
            error += (r as f64 - e).powi(2);
            energy += (r as f64).powi(2);
        }
    }
    10.0 * (error.max(f64::MIN_POSITIVE) / energy).log10()
}

#[test]
fn room_stems_sum_to_the_pre_limiter_mixture() {
    for relative in [
        "scenarios/separation/sep_two_birds_060deg_reverberant_room.toml",
        "scenarios/room/room_talker_and_music.toml",
    ] {
        let plan = plan_world(&scenario(relative)).unwrap();
        assert!(plan.room.is_some());
        let reference = render_pre_limiter_mixture(&plan);
        let mut sums: Vec<Vec<Vec<f64>>> = reference
            .iter()
            .map(|d| d.channels.iter().map(|c| vec![0.0; c.len()]).collect())
            .collect();
        for_each_stem(&plan, |_, stem_devices| {
            for (device_sum, device) in sums.iter_mut().zip(&stem_devices) {
                for (channel_sum, channel) in device_sum.iter_mut().zip(&device.channels) {
                    for (s, &v) in channel_sum.iter_mut().zip(channel) {
                        *s += v as f64;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        for (device, device_sum) in reference.iter().zip(&sums) {
            let error_db = relative_error_db(&device.channels, device_sum);
            eprintln!(
                "{relative} {}: room stem-sum error {error_db:.1} dB",
                device.device_id
            );
            assert!(
                error_db < MAXIMUM_STEM_SUM_RELATIVE_ERROR_DB,
                "{error_db:.1} dB"
            );
        }
    }
}

/// An ideal phone mic and a band-limited click in the 6 × 5 × 3 m room:
/// the rendered capture (direct + 24 moving early images + static late IR)
/// decays at the RT60 the absorption was derived from.
#[test]
fn rendered_room_impulse_decays_at_target_rt60() {
    for (label, source_m) in [("near", [1.2, 0.8, 1.6]), ("far", [-2.4, 2.0, 2.5])] {
        let mut scenario = clean_scenario(
            2.0,
            vec![ideal_receiver(
                "mic",
                [0.4, -0.6, 1.2],
                ClockConfig::Disciplined,
            )],
        );
        scenario.room = Some(RoomSpec::from_toml_str(ROOM_SPEC_TOML).unwrap());
        let mut plan = plan_world(&scenario).unwrap();
        let start_time_s = 0.1;
        push_emission(
            &mut plan,
            band_limited_impulse(64, 0.4),
            start_time_s,
            Trajectory::stationary(source_m),
        );
        plan.room = Some(
            plan_room_rendering(
                scenario.room.as_ref().unwrap(),
                &RoomRenderContext {
                    render: &scenario.render,
                    sample_rate_hz: SAMPLE_RATE_HZ,
                    speed_of_sound_mps: plan.speed_of_sound_mps,
                    scenario_seed: scenario.seed,
                },
                &plan.devices,
                &plan.emissions,
            )
            .unwrap(),
        );
        let rendered = render_world(&plan);
        let channel = &rendered[0].channels[0];
        let onset = (start_time_s * SAMPLE_RATE_HZ) as usize;
        let estimate = measure_reverberation_time(&channel[onset..], SAMPLE_RATE_HZ).unwrap();
        let predicted = plan.room.as_ref().unwrap().planned_room.predicted_rt60_s;
        eprintln!(
            "{label}: rendered T20 {:.4} s, T30 {:.4} s, predicted {predicted:.4} s",
            estimate.t20_s, estimate.t30_s
        );
        assert!((predicted - TARGET_RT60_S).abs() < 1e-9);
        for measured in [estimate.t20_s, estimate.t30_s] {
            let relative = (measured - TARGET_RT60_S).abs() / TARGET_RT60_S;
            assert!(
                relative <= MAXIMUM_RENDERED_RT60_RELATIVE_ERROR,
                "{label}: {measured:.4} s"
            );
        }
    }
}

/// Mean real coherence per band, Welch (Hann, 50 % overlap) over `segments`
/// of each pair, cross-spectra summed over all given segment sets.
fn banded_real_coherence(pairs: &[(&[f64], &[f64])], sample_rate_hz: f64) -> Vec<(f64, f64)> {
    let size = COHERENCE_SEGMENT_SAMPLES;
    let fft = FftPlanner::<f64>::new().plan_fft_forward(size);
    let window: Vec<f64> = (0..size)
        .map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / size as f64).cos())
        .collect();
    let spectrum = |segment: &[f64]| {
        let mut buffer: Vec<Complex64> = segment
            .iter()
            .zip(&window)
            .map(|(v, w)| Complex64::new(v * w, 0.0))
            .collect();
        fft.process(&mut buffer);
        buffer
    };
    let bins = size / 2;
    let (mut cross, mut auto_a, mut auto_b) = (vec![0.0; bins], vec![0.0; bins], vec![0.0; bins]);
    for (a, b) in pairs {
        let mut start = 0;
        while start + size <= a.len().min(b.len()) {
            let (spectrum_a, spectrum_b) = (
                spectrum(&a[start..start + size]),
                spectrum(&b[start..start + size]),
            );
            for bin in 0..bins {
                cross[bin] += (spectrum_a[bin] * spectrum_b[bin].conj()).re;
                auto_a[bin] += spectrum_a[bin].norm_sqr();
                auto_b[bin] += spectrum_b[bin].norm_sqr();
            }
            start += size / 2;
        }
    }
    let bin_hz = sample_rate_hz / size as f64;
    let band_count = (COHERENCE_TOP_FREQUENCY_HZ / COHERENCE_BAND_WIDTH_HZ) as usize;
    (0..band_count)
        .map(|band| {
            let low = band as f64 * COHERENCE_BAND_WIDTH_HZ;
            let range = ((low / bin_hz).ceil() as usize).max(1)
                ..((low + COHERENCE_BAND_WIDTH_HZ) / bin_hz).floor() as usize;
            let centre = low + 0.5 * COHERENCE_BAND_WIDTH_HZ;
            let (c, aa, bb) = range.fold((0.0, 0.0, 0.0), |acc, bin| {
                (acc.0 + cross[bin], acc.1 + auto_a[bin], acc.2 + auto_b[bin])
            });
            (centre, c / (aa * bb).sqrt())
        })
        .collect()
}

/// Model coherence averaged over the band like the estimate (sinc varies
/// across 500 Hz near its zero).
fn banded_model_coherence(separation_m: f64, centre_hz: f64) -> f64 {
    let steps = 50;
    (0..steps)
        .map(|k| {
            let f = centre_hz - 0.5 * COHERENCE_BAND_WIDTH_HZ
                + COHERENCE_BAND_WIDTH_HZ * (k as f64 + 0.5) / steps as f64;
            diffuse_field_coherence(separation_m, f, SPEED_OF_SOUND_MPS)
        })
        .sum::<f64>()
        / steps as f64
}

fn tetra_mic_positions() -> Vec<Vec3> {
    sirith_offsets_about_centroid_m()
}

fn assert_pairwise_coherence(
    label: &str,
    mics: &[Vec3],
    pair_signals: impl Fn(usize, usize) -> Vec<(Vec<f64>, Vec<f64>)>,
    tolerance: f64,
) {
    for i in 0..mics.len() {
        for j in i + 1..mics.len() {
            let separation = distance(mics[i], mics[j]);
            let owned = pair_signals(i, j);
            let borrowed: Vec<(&[f64], &[f64])> = owned
                .iter()
                .map(|(a, b)| (a.as_slice(), b.as_slice()))
                .collect();
            let mut worst: f64 = 0.0;
            for (centre_hz, measured) in banded_real_coherence(&borrowed, SAMPLE_RATE_HZ) {
                let model = banded_model_coherence(separation, centre_hz);
                worst = worst.max((measured - model).abs());
                assert!(
                    (measured - model).abs() <= tolerance,
                    "{label} mics {i}-{j} ({:.1} cm) at {centre_hz} Hz: {measured:.3} vs sinc {model:.3}",
                    100.0 * separation
                );
            }
            eprintln!(
                "{label} mics {i}-{j} ({:.2} cm): worst |coherence - sinc(kd)| {worst:.3}",
                100.0 * separation
            );
        }
    }
}

#[test]
fn coherent_tail_noise_matches_diffuse_sinc_coherence() {
    let mics = tetra_mic_positions();
    let noise = generate_diffuse_coherent_noise(&DiffuseCoherentNoiseRequest {
        mic_positions_m: &mics,
        sample_count: 1 << 17,
        sample_rate_hz: SAMPLE_RATE_HZ,
        speed_of_sound_mps: SPEED_OF_SOUND_MPS,
        scenario_seed: 11,
        stream_index: 5,
        coherence: DiffuseFieldCoherenceConfig::default(),
    })
    .unwrap();
    for channel in &noise {
        let variance = channel.iter().map(|v| v * v).sum::<f64>() / channel.len() as f64;
        assert!((variance - 1.0).abs() < 0.03, "variance {variance}");
    }
    assert_pairwise_coherence(
        "generator",
        &mics,
        |i, j| vec![(noise[i].clone(), noise[j].clone())],
        MAXIMUM_GENERATOR_COHERENCE_ERROR,
    );
}

/// The late tails actually planned for a tetra (one per emission, 24
/// emissions for averaging) keep the diffuse coherence across capsules.
#[test]
fn planned_tetra_late_tails_are_coherent_like_a_diffuse_field() {
    let mut scenario = scenario("scenarios/room/room_two_talkers.toml");
    scenario.sources.clear();
    let mut plan = plan_world(&scenario).unwrap();
    for index in 0..24 {
        let source = [
            -2.0 + 0.15 * index as f64,
            1.5 - 0.1 * index as f64,
            1.0 + 0.05 * index as f64,
        ];
        push_emission(
            &mut plan,
            vec![1.0; 16],
            0.1,
            Trajectory::stationary(source),
        );
    }
    let room = plan_room_rendering(
        scenario.room.as_ref().unwrap(),
        &RoomRenderContext {
            render: &scenario.render,
            sample_rate_hz: SAMPLE_RATE_HZ,
            speed_of_sound_mps: plan.speed_of_sound_mps,
            scenario_seed: scenario.seed,
        },
        &plan.devices,
        &plan.emissions,
    )
    .unwrap();
    let mics = plan.devices[0].mic_offsets_m.clone();
    let crossover_sample = |emission_id: &str, mic: usize| -> usize {
        let response = room.static_response(emission_id, 0, mic).unwrap().unwrap();
        let LateTailOutcome::Applied { crossover_s, .. } = response.late_tail else {
            panic!("late tail not applied: {:?}", response.late_tail);
        };
        (crossover_s * SAMPLE_RATE_HZ).round() as usize
    };
    // Pure tail on both mics (past both crossovers), at the same absolute
    // samples, envelope-flattened so later segments weigh as much as early ones.
    let decay_per_sample = 3.0 * std::f64::consts::LN_10 / (TARGET_RT60_S * SAMPLE_RATE_HZ);
    let tail_segment = |emission_id: &str, mic: usize, start: usize| -> Vec<f64> {
        let response = room.static_response(emission_id, 0, mic).unwrap().unwrap();
        response.samples[start..]
            .iter()
            .enumerate()
            .map(|(n, &v)| v as f64 * ((n + start) as f64 * decay_per_sample).exp())
            .collect()
    };
    assert_pairwise_coherence(
        "planned tails",
        &mics,
        |i, j| {
            plan.emissions
                .iter()
                .map(|e| {
                    let id = e.emission_id.as_str();
                    let start = crossover_sample(id, i).max(crossover_sample(id, j));
                    (tail_segment(id, i, start), tail_segment(id, j, start))
                })
                .collect()
        },
        MAXIMUM_RENDERED_TAIL_COHERENCE_ERROR,
    );
}

#[test]
fn room_ground_truth_and_validation() {
    let scenario = scenario("scenarios/room/room_two_talkers.toml");
    let plan = plan_world(&scenario).unwrap();
    let frame = site_frame(&scenario);
    let truth = build_ground_truth(&plan, &scenario, &frame);
    let room = &truth["room"];
    assert_eq!(room["absorption_source"]["kind"], "rt60_target");
    assert!((room["predicted_rt60_s"].as_f64().unwrap() - TARGET_RT60_S).abs() < 1e-9);
    assert_eq!(room["max_reflection_order"], 12);
    assert_eq!(room["moving_path_max_reflection_order"], 2);
    let crossover = room["late_tail_crossover_range_s"].as_array().unwrap();
    assert!(crossover[0].as_f64().unwrap() > 0.02 && crossover[1].as_f64().unwrap() < 0.75);
    assert_eq!(room["static_response_count"], 2 * 4);

    let open_air = plan_world(&self::scenario("scenarios/roundtrip_small.toml")).unwrap();
    assert!(build_ground_truth(&open_air, &scenario, &frame)
        .get("room")
        .is_none());

    let mut with_ground = scenario.clone();
    with_ground.ground.enabled = true;
    assert!(with_ground
        .validate()
        .unwrap_err()
        .contains("ground.enabled"));
    let mut outside = scenario.clone();
    outside.sources[0].position_m = [5.0, 0.0, 1.5];
    assert!(plan_world(&outside)
        .unwrap_err()
        .contains("outside the room"));
    let mut too_many_moving = scenario.clone();
    too_many_moving.render.room_moving_path_max_reflection_order = 13;
    assert!(too_many_moving.validate().is_err());
}

/// Same scenario + seed => bit-identical room render: the late tails are
/// seeded per (emission, device) and planned once, and the parallel render
/// must not make accumulation order (hence f32 rounding) run-dependent.
#[test]
fn room_render_is_bit_identical_for_the_same_seed() {
    let scenario = scenario("scenarios/separation/sep_two_birds_060deg_reverberant_room.toml");
    let first = render_world(&plan_world(&scenario).unwrap());
    let second = render_world(&plan_world(&scenario).unwrap());
    assert_eq!(first.len(), second.len());
    for (first_device, second_device) in first.iter().zip(&second) {
        for (first_channel, second_channel) in
            first_device.channels.iter().zip(&second_device.channels)
        {
            assert_eq!(first_channel.len(), second_channel.len());
            assert!(
                first_channel
                    .iter()
                    .zip(second_channel)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{}: room render differs between identical runs",
                first_device.device_id
            );
        }
    }
    let mut reseeded = scenario.clone();
    reseeded.seed += 1;
    let other_seed = render_world(&plan_world(&reseeded).unwrap());
    assert_ne!(
        first[0].channels[0], other_seed[0].channels[0],
        "the late tail must depend on the scenario seed"
    );
}
