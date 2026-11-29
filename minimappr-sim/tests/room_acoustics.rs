//! Shoebox room library acceptance: decay measured from generated IRs
//! (Schroeder T20/T30) against the Sabine prediction, exact direct path,
//! late-tail matching and the scenario → plan → IR path.

use minimappr_sim::physics::fractional_delay::{windowed_sinc, FractionalDelayKernelConfig};
use minimappr_sim::physics::geometry::distance;
use minimappr_sim::render::room_impulse_response::{
    enumerate_image_sources, measure_reverberation_time, synthesize_room_impulse_response,
    LateReverberationTailConfig, LateTailOutcome, ReverberationFormula, RoomImpulseResponseConfig,
    ShoeboxRoom,
};
use minimappr_sim::scenario::room::RoomSpec;
use minimappr_sim::world::room_planning::{
    plan_room, plan_room_impulse_responses, RoomImpulseResponseRequest, RoomPoint,
};

const SAMPLE_RATE_HZ: f64 = 16_000.0;
const SPEED_OF_SOUND_MPS: f64 = 343.0;
const MAX_RT60_RELATIVE_ERROR: f64 = 0.10;
/// IR length for the complete specular set (its decay runs long, so give
/// T30's −35 dB point margin before truncation bends the Schroeder curve).
const SPECULAR_LENGTH_SABINE_MULTIPLE: f64 = 1.2;
/// Loose ceiling: the specular excess observed is ~35–50 % over Sabine.
const SPECULAR_DECAY_MAX_SABINE_MULTIPLE: f64 = 1.6;

struct DecayCase {
    dimensions_m: [f64; 3],
    absorption: f64,
    source_m: [f64; 3],
    mic_m: [f64; 3],
}

const DECAY_CASES: [DecayCase; 3] = [
    DecayCase {
        dimensions_m: [5.0, 4.0, 3.0],
        absorption: 0.2,
        source_m: [1.3, 1.1, 1.7],
        mic_m: [3.6, 2.9, 1.2],
    },
    DecayCase {
        dimensions_m: [10.0, 8.0, 4.0],
        absorption: 0.3,
        source_m: [2.1, 5.3, 1.5],
        mic_m: [7.4, 2.2, 1.1],
    },
    DecayCase {
        dimensions_m: [7.0, 6.0, 3.5],
        absorption: 0.15,
        source_m: [5.2, 1.4, 1.6],
        mic_m: [1.9, 4.1, 1.3],
    },
];

fn config(
    length_s: f64,
    late_tail: Option<LateReverberationTailConfig>,
) -> RoomImpulseResponseConfig {
    RoomImpulseResponseConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        speed_of_sound_mps: SPEED_OF_SOUND_MPS,
        length_s,
        minimum_path_length_m: 0.01,
        fractional_delay: FractionalDelayKernelConfig::default(),
        minimum_reflection_order: 0,
        late_tail,
    }
}

fn assert_within_tolerance(label: &str, measured_s: f64, sabine_s: f64) {
    let relative = (measured_s - sabine_s).abs() / sabine_s;
    assert!(
        relative <= MAX_RT60_RELATIVE_ERROR,
        "{label}: measured {measured_s:.4} s vs Sabine {sabine_s:.4} s ({:.1} %)",
        100.0 * relative
    );
}

/// A purely specular shoebox is not a diffuse field: late energy is carried
/// by axial/tangential image families that hit fewer walls per metre, so by
/// Jensen's inequality (E[(1−α)^k] ≥ (1−α)^E[k]) a complete image set decays
/// slower than Eyring and Sabine. This pins that characterisation (and that
/// the image set is complete); the Sabine gate is on the hybrid below.
#[test]
fn complete_specular_image_set_decays_slower_than_diffuse_prediction() {
    // The 7 × 6 × 3.5 m case needs ~3.4 M images to be complete; two rooms suffice.
    for case in &DECAY_CASES[..2] {
        let room = ShoeboxRoom::new([0.0; 3], case.dimensions_m, [case.absorption; 6]).unwrap();
        let sabine_s = room.predicted_rt60_s(ReverberationFormula::Sabine, SPEED_OF_SOUND_MPS);
        let eyring_s = room.predicted_rt60_s(ReverberationFormula::Eyring, SPEED_OF_SOUND_MPS);
        let length_s = SPECULAR_LENGTH_SABINE_MULTIPLE * sabine_s;
        // Order-N images get as close as ~N / sqrt(Σ 1/L²) (hits spread over
        // all three axes), so completeness to c·T needs N ≈ c·T·sqrt(Σ 1/L²).
        let inverse_dimension_norm = case
            .dimensions_m
            .iter()
            .map(|l| l.powi(-2))
            .sum::<f64>()
            .sqrt();
        let max_order = (length_s * SPEED_OF_SOUND_MPS * inverse_dimension_norm).ceil() as u32 + 2;
        let images = enumerate_image_sources(&room, max_order);
        let response = synthesize_room_impulse_response(
            &room,
            &images,
            max_order,
            case.source_m,
            case.mic_m,
            &config(length_s, None),
        )
        .unwrap();
        assert!(
            response.image_set_complete_until_s >= length_s,
            "order {max_order} incomplete"
        );
        assert_eq!(response.late_tail, LateTailOutcome::NotRequested);
        let estimate = measure_reverberation_time(&response.samples, SAMPLE_RATE_HZ).unwrap();
        println!(
            "{:?} alpha {}: order {max_order} ({} images), T20 {:.4} T30 {:.4}, Sabine {sabine_s:.4}, Eyring {eyring_s:.4}",
            case.dimensions_m, case.absorption, images.len(), estimate.t20_s, estimate.t30_s
        );
        for measured in [estimate.t20_s, estimate.t30_s] {
            assert!(
                measured > eyring_s && measured < SPECULAR_DECAY_MAX_SABINE_MULTIPLE * sabine_s,
                "{measured}"
            );
        }
    }
}

/// Low order + stochastic tail at the Sabine RT60: the hybrid decays at
/// the predicted rate and its level joins the image response.
#[test]
fn low_order_image_set_with_late_tail_matches_sabine() {
    for (index, case) in DECAY_CASES.iter().enumerate() {
        let room = ShoeboxRoom::new([0.0; 3], case.dimensions_m, [case.absorption; 6]).unwrap();
        let sabine_s = room.predicted_rt60_s(ReverberationFormula::Sabine, SPEED_OF_SOUND_MPS);
        let max_order = 10;
        let images = enumerate_image_sources(&room, max_order);
        let tail = LateReverberationTailConfig {
            rt60_s: sabine_s,
            matching_window_s: 0.02,
            crossfade_s: 0.005,
            scenario_seed: 7,
            stream_index: index as u64,
        };
        let response = synthesize_room_impulse_response(
            &room,
            &images,
            max_order,
            case.source_m,
            case.mic_m,
            &config(1.5 * sabine_s, Some(tail)),
        )
        .unwrap();
        let LateTailOutcome::Applied { crossover_s, .. } = response.late_tail else {
            panic!("tail not applied: {:?}", response.late_tail);
        };
        let estimate = measure_reverberation_time(&response.samples, SAMPLE_RATE_HZ).unwrap();
        println!(
            "{:?} hybrid: crossover {crossover_s:.4} s, T20 {:.4} T30 {:.4}, Sabine {sabine_s:.4}",
            case.dimensions_m, estimate.t20_s, estimate.t30_s
        );
        assert_within_tolerance("hybrid T20", estimate.t20_s, sabine_s);
        assert_within_tolerance("hybrid T30", estimate.t30_s, sabine_s);
    }
}

#[test]
fn direct_path_delay_and_gain_are_exact() {
    let room = ShoeboxRoom::new([-1.0, 2.0, 0.0], [6.0, 5.0, 3.0], [0.4; 6]).unwrap();
    let (source, mic) = ([0.3, 3.1, 1.2], [3.77, 5.43, 1.61]);
    let images = enumerate_image_sources(&room, 0);
    let kernel = FractionalDelayKernelConfig::default();
    let response =
        synthesize_room_impulse_response(&room, &images, 0, source, mic, &config(0.05, None))
            .unwrap();
    let direct = response.direct_path.unwrap();
    let path_length = distance(source, mic);
    // Exact up to the rounding of the image map origin + (x − origin).
    let exact = |got: f64, expected: f64| {
        assert!(
            (got - expected).abs() <= 1e-14 * expected,
            "{got} vs {expected}"
        )
    };
    exact(direct.path_length_m, path_length);
    exact(direct.delay_s, path_length / SPEED_OF_SOUND_MPS);
    exact(direct.gain, 1.0 / path_length);
    // Taps are the renderer's Kaiser sinc centred on the exact delay,
    // normalised so they sum to the gain.
    let position = direct.delay_s * SAMPLE_RATE_HZ;
    let half_width = kernel.half_width_taps as f64;
    let first = position.floor() as i64 - kernel.half_width_taps as i64 + 1;
    let tap_indices = first..first + 2 * kernel.half_width_taps as i64;
    let analytic: Vec<f64> = tap_indices
        .clone()
        .map(|n| {
            windowed_sinc(
                n as f64 - position,
                half_width,
                kernel.cutoff_fraction_of_nyquist,
                kernel.kaiser_beta,
            )
        })
        .collect();
    let analytic_sum: f64 = analytic.iter().sum();
    let tap_sum: f64 = response.samples.iter().map(|&v| v as f64).sum();
    assert!(
        (tap_sum - direct.gain).abs() < 1e-6 * direct.gain,
        "{tap_sum} vs {}",
        direct.gain
    );
    for (n, expected) in tap_indices.zip(analytic) {
        let got = response.samples[n as usize] as f64;
        let expected = direct.gain * expected / analytic_sum;
        assert!(
            (got - expected).abs() < 1e-3 * direct.gain,
            "tap {n}: {got} vs {expected}"
        );
    }
    // Hybrid mode: leaving order 0 out drops exactly the direct path.
    let mut reflections_only = config(0.05, None);
    reflections_only.minimum_reflection_order = 1;
    let images = enumerate_image_sources(&room, 2);
    let without =
        synthesize_room_impulse_response(&room, &images, 2, source, mic, &reflections_only)
            .unwrap();
    assert!(without.direct_path.is_none());
    assert_eq!(without.rendered_image_count, images.len() - 1);
}

#[test]
fn scenario_room_plans_deterministic_pairwise_responses() {
    let spec = RoomSpec::from_toml_str(
        "dimensions_m = [5.0, 4.0, 3.0]\norigin_m = [-2.5, -2.0, 0.0]\nmax_reflection_order = 8\n\
         [absorption]\nrt60_target_s = 0.4\n",
    )
    .unwrap();
    let planned = plan_room(&spec, SPEED_OF_SOUND_MPS).unwrap();
    let request = RoomImpulseResponseRequest {
        sample_rate_hz: SAMPLE_RATE_HZ,
        fractional_delay: FractionalDelayKernelConfig::default(),
        minimum_path_length_m: 0.01,
        minimum_reflection_order: 0,
        scenario_seed: 3,
    };
    let sources = [
        RoomPoint {
            id: "talker_a",
            position_m: [-1.0, 0.5, 1.6],
        },
        RoomPoint {
            id: "talker_b",
            position_m: [1.2, -1.0, 1.5],
        },
    ];
    let receivers = [
        RoomPoint {
            id: "tetra:0",
            position_m: [0.0, 0.0, 1.0],
        },
        RoomPoint {
            id: "tetra:1",
            position_m: [0.03, 0.0, 1.0],
        },
    ];
    let first =
        plan_room_impulse_responses(&planned, &sources, &receivers, SPEED_OF_SOUND_MPS, &request)
            .unwrap();
    let again =
        plan_room_impulse_responses(&planned, &sources, &receivers, SPEED_OF_SOUND_MPS, &request)
            .unwrap();
    assert_eq!(first.len(), 4);
    assert_eq!(
        (first[1].source_id.as_str(), first[1].receiver_id.as_str()),
        ("talker_a", "tetra:1")
    );
    for (a, b) in first.iter().zip(&again) {
        assert_eq!(a.response.samples, b.response.samples);
        assert!(matches!(
            a.response.late_tail,
            LateTailOutcome::Applied { .. }
        ));
    }
    let estimate = measure_reverberation_time(&first[0].response.samples, SAMPLE_RATE_HZ).unwrap();
    assert_within_tolerance("planned T30", estimate.t30_s, 0.4);
    let outside = [RoomPoint {
        id: "outside",
        position_m: [9.0, 0.0, 1.0],
    }];
    assert!(plan_room_impulse_responses(
        &planned,
        &outside,
        &receivers,
        SPEED_OF_SOUND_MPS,
        &request
    )
    .is_err());
}
