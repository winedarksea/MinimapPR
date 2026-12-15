//! Per-solve cost of the localization calls the sidecar and phones make on
//! every window. Signals are built in-bench (LCG noise, linear-FM calls), so
//! these benches need no simulator and track only core's own compute.
//!
//! Baselines live in `docs/minimappr_core_benchmarks.md`; every Phase 1
//! performance change records before/after numbers there.

use std::collections::BTreeMap;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use minimappr_core::gcc_phat::gcc_phat;
use minimappr_core::onset_clustering::{
    localize_onset_clusters, localize_onset_clusters_with_cache, OnsetClusteringConfig,
    OnsetClusteringGeometryCache,
};
use minimappr_core::onset_clustering::pipeline::OnsetClusteringInput;
use minimappr_core::srp_phat::{
    estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints, SrpPhatConfig,
};
use minimappr_core::tdoa_solver::cartesian_tdoa_solve::{
    solve_cartesian_tdoa, CartesianTdoaSolveRequest,
};
use minimappr_core::tdoa_solver::measurement_types::PairTdoaMeasurement;
use minimappr_core::tdoa_solver::nalgebra::Vector3;

const SOUND_SPEED_MPS: f32 = 343.2;
/// The sidecar's live tetra window: 16 kHz, 80 ms.
const SIDECAR_SAMPLE_RATE_HZ: u32 = 16_000;
const SIDECAR_WINDOW_SAMPLES: usize = 1_280;
/// Sirith tetra mic offsets (5 cm edge), as in the SRP unit tests.
const TETRA_OFFSETS_M: [[f32; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];
/// Five tetra nodes spread over ~1 km, source inside the hull.
const KM_NODE_ORIGINS_M: [[f32; 3]; 5] = [
    [0.0, 0.0, 1.5],
    [900.0, 50.0, 1.5],
    [850.0, 900.0, 1.5],
    [-50.0, 880.0, 1.5],
    [420.0, -300.0, 1.5],
];
const KM_SOURCE_M: [f32; 3] = [380.0, 460.0, 10.0];
const KM_SAMPLE_RATE_HZ: u32 = 8_000;
/// Plan 2.3's raised grid ceiling (`SrpPhatConfig::search_height_above_mics_m`).
const SEARCH_HEIGHT_ABOVE_MICS_M: f32 = 70.0;

/// Deterministic broadband noise (the README's LCG).
fn lcg_noise(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// One window per mic of a point noise source, fractional delays by linear
/// interpolation, aligned so the earliest arrival starts at sample 0.
fn point_source_windows(
    mics: &[[f32; 3]],
    source: [f32; 3],
    sample_rate_hz: u32,
    window_samples: usize,
) -> Vec<Vec<f32>> {
    let delays: Vec<f32> = mics
        .iter()
        .map(|mic| distance(source, *mic) / SOUND_SPEED_MPS * sample_rate_hz as f32)
        .collect();
    let earliest = delays.iter().copied().fold(f32::INFINITY, f32::min);
    let latest = delays.iter().copied().fold(0.0_f32, f32::max);
    let signal = lcg_noise(window_samples + (latest - earliest).ceil() as usize + 2, 12345);
    delays
        .iter()
        .map(|delay| {
            let shift = delay - earliest;
            (0..window_samples)
                .map(|index| {
                    let position = index as f32 - shift;
                    if position < 0.0 {
                        return 0.0;
                    }
                    let base = position.floor() as usize;
                    let fraction = position - base as f32;
                    signal[base] * (1.0 - fraction) + signal[base + 1] * fraction
                })
                .collect()
        })
        .collect()
}

fn bench_tetra_srp_solve(c: &mut Criterion) {
    let mics: Vec<[f32; 3]> = TETRA_OFFSETS_M.to_vec();
    let windows = point_source_windows(
        &mics,
        [-2.0, 5.0, 2.0],
        SIDECAR_SAMPLE_RATE_HZ,
        SIDECAR_WINDOW_SAMPLES,
    );
    let active: Vec<usize> = (0..mics.len()).collect();
    // `SrpPhatConfig` is `#[non_exhaustive]`: start from the default.
    let mut config = SrpPhatConfig::default();
    config.interp_factor = 4;
    let probe = estimate_tetrahedral_steering_with_solve_constraints(
        &windows, &active, &mics, SIDECAR_SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config,
        SolveChannelConstraints::default(),
    );
    eprintln!(
        "tetra probe: {} dir={:?}",
        probe.localization.resolved_algorithm, probe.localization.steering_direction
    );
    c.bench_function("srp_tetra_solve_16k_80ms_interp4", |b| {
        b.iter(|| {
            estimate_tetrahedral_steering_with_solve_constraints(
                black_box(&windows),
                &active,
                &mics,
                SIDECAR_SAMPLE_RATE_HZ,
                SOUND_SPEED_MPS,
                config,
                SolveChannelConstraints::default(),
            )
        })
    });
    // Plan 2.3: the same solve with the grid raised 70 m above the mics.
    let mut raised_config = config;
    raised_config.search_height_above_mics_m = SEARCH_HEIGHT_ABOVE_MICS_M;
    c.bench_function("srp_tetra_solve_16k_80ms_interp4_search_height_70m", |b| {
        b.iter(|| {
            estimate_tetrahedral_steering_with_solve_constraints(
                black_box(&windows),
                &active,
                &mics,
                SIDECAR_SAMPLE_RATE_HZ,
                SOUND_SPEED_MPS,
                raised_config,
                SolveChannelConstraints::default(),
            )
        })
    });
}

fn bench_km_srp_solve(c: &mut Criterion) {
    let mut mics = Vec::new();
    let mut array_index_by_channel = Vec::new();
    for (node, origin) in KM_NODE_ORIGINS_M.iter().enumerate() {
        for offset in TETRA_OFFSETS_M {
            mics.push([
                origin[0] + offset[0],
                origin[1] + offset[1],
                origin[2] + offset[2],
            ]);
            array_index_by_channel.push(node);
        }
    }
    // Window long enough to hold the widest inter-node lag (~3.7 s at 1.27 km).
    let window_samples = KM_SAMPLE_RATE_HZ as usize * 4;
    let windows = point_source_windows(&mics, KM_SOURCE_M, KM_SAMPLE_RATE_HZ, window_samples);
    let active: Vec<usize> = (0..mics.len()).collect();
    let config = SrpPhatConfig::default();
    let probe = estimate_tetrahedral_steering_with_solve_constraints(
        &windows, &active, &mics, KM_SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config,
        SolveChannelConstraints {
            array_index_by_channel: Some(&array_index_by_channel),
            ..SolveChannelConstraints::default()
        },
    );
    eprintln!(
        "km probe: {} pos={:?} (truth {KM_SOURCE_M:?})",
        probe.localization.resolved_algorithm, probe.localization.position_m
    );
    let mut group = c.benchmark_group("srp_km");
    group.sample_size(10);
    for (name, search_height_above_mics_m) in [
        ("srp_5_tetra_km_solve", 0.0),
        ("srp_5_tetra_km_solve_search_height_70m", SEARCH_HEIGHT_ABOVE_MICS_M),
    ] {
        let mut config = config;
        config.search_height_above_mics_m = search_height_above_mics_m;
        group.bench_function(name, |b| {
            b.iter(|| {
                estimate_tetrahedral_steering_with_solve_constraints(
                    black_box(&windows),
                    &active,
                    &mics,
                    KM_SAMPLE_RATE_HZ,
                    SOUND_SPEED_MPS,
                    config,
                    SolveChannelConstraints {
                        array_index_by_channel: Some(&array_index_by_channel),
                        ..SolveChannelConstraints::default()
                    },
                )
            })
        });
    }
    group.finish();
}

fn bench_gcc_phat_4096(c: &mut Criterion) {
    let signal = lcg_noise(4096 * 4 + 8, 777);
    let ch1 = &signal[..4096 * 4];
    let ch2 = &signal[3..4096 * 4 + 3];
    c.bench_function("gcc_phat_16384_lag8", |b| {
        b.iter(|| gcc_phat(black_box(ch1), black_box(ch2), 16_000, 8))
    });
    let ch1 = &signal[..4096];
    let ch2 = &signal[3..4096 + 3];
    c.bench_function("gcc_phat_4096_lag8", |b| {
        b.iter(|| gcc_phat(black_box(ch1), black_box(ch2), 16_000, 8))
    });
}

/// Linear-FM call matching the onset-clustering scenario tests.
fn call_sample(time_s: f64) -> f64 {
    const DURATION_S: f64 = 0.5;
    if !(0.0..DURATION_S).contains(&time_s) {
        return 0.0;
    }
    let sweep_rate = 600.0 / DURATION_S;
    (std::f64::consts::TAU * (2_000.0 * time_s + 0.5 * sweep_rate * time_s * time_s)).sin()
}

fn onset_window() -> OnsetClusteringInput {
    const SAMPLE_RATE_HZ: u32 = 12_000;
    const WINDOW_SECONDS: f64 = 0.9;
    const BIRD_M: [f64; 3] = [6.0, 12.0, 2.0];
    let nodes: [(&str, [f64; 3]); 3] = [
        ("node-a", [0.0, 0.0, 0.0]),
        ("node-b", [20.0, 0.0, 0.0]),
        ("node-c", [10.0, 18.0, 0.0]),
    ];
    let samples = (WINDOW_SECONDS * SAMPLE_RATE_HZ as f64) as usize;
    let noise = lcg_noise(samples * 12, 99);
    let mut input = OnsetClusteringInput {
        sensor_signals: BTreeMap::new(),
        sensor_positions_m: BTreeMap::new(),
        sensor_node_ids: BTreeMap::new(),
        sample_rate_hz: SAMPLE_RATE_HZ,
        sound_speed_mps: SOUND_SPEED_MPS as f64,
        interpolation_factor: 4,
        far_field_default_range_m: 50.0,
        compact_array_guard: Default::default(),
        consumed_onset_samples_by_node: BTreeMap::new(),
        attribution_audible_snr_db: None,
    };
    let mut noise_offset = 0;
    for (node, origin) in nodes {
        for (channel, offset) in TETRA_OFFSETS_M.iter().enumerate() {
            let position = [
                origin[0] + offset[0] as f64,
                origin[1] + offset[1] as f64,
                origin[2] + offset[2] as f64,
            ];
            let range = ((position[0] - BIRD_M[0]).powi(2)
                + (position[1] - BIRD_M[1]).powi(2)
                + (position[2] - BIRD_M[2]).powi(2))
            .sqrt();
            let gain = 2.0 / range.max(1.0);
            let delay = 0.1 + range / SOUND_SPEED_MPS as f64;
            let signal = (0..samples)
                .map(|index| {
                    gain * call_sample(index as f64 / SAMPLE_RATE_HZ as f64 - delay)
                        + 0.004 * noise[noise_offset + index] as f64
                })
                .collect();
            noise_offset += samples;
            let sensor = format!("{node}:ch{channel}");
            input.sensor_signals.insert(sensor.clone(), signal);
            input.sensor_positions_m.insert(sensor.clone(), position);
            input.sensor_node_ids.insert(sensor, node.to_string());
        }
    }
    input
}

fn bench_onset_clustering(c: &mut Criterion) {
    let input = onset_window();
    let config = OnsetClusteringConfig::default();
    let probe = localize_onset_clusters(&input, &config);
    eprintln!("onset probe: {} clusters", probe.clusters.len());
    let mut group = c.benchmark_group("onset_clustering");
    group.sample_size(10);
    group.bench_function("localize_onset_clusters_3_tetra_0p9s", |b| {
        b.iter(|| localize_onset_clusters(black_box(&input), &config))
    });
    // A host holding the geometry cache across windows (sidecar, phones).
    let mut cache = OnsetClusteringGeometryCache::default();
    group.bench_function("localize_onset_clusters_3_tetra_0p9s_cached", |b| {
        b.iter(|| localize_onset_clusters_with_cache(black_box(&input), &config, &mut cache))
    });
    group.finish();
}

fn bench_cartesian_solve(c: &mut Criterion) {
    let layout: BTreeMap<String, Vector3<f64>> = [
        ("n0", [0.0, 0.0, 1.5]),
        ("n1", [18.0, 1.0, 1.2]),
        ("n2", [17.0, 19.0, 1.8]),
        ("n3", [-1.0, 17.5, 1.0]),
        ("n4", [8.0, -6.0, 2.5]),
    ]
    .into_iter()
    .map(|(id, p)| (id.to_string(), Vector3::new(p[0], p[1], p[2])))
    .collect();
    let source = Vector3::new(7.0, 9.0, 6.0);
    let c_mps = SOUND_SPEED_MPS as f64;
    let entries: Vec<_> = layout.iter().collect();
    let mut measurements = Vec::new();
    for (index, (a, pa)) in entries.iter().enumerate() {
        for (b, pb) in &entries[index + 1..] {
            measurements.push(PairTdoaMeasurement {
                sensor_a: (*a).clone(),
                sensor_b: (*b).clone(),
                tdoa_seconds: ((source - *pa).norm() - (source - *pb).norm()) / c_mps,
                correlation_peak: 0.8,
                weight: 1.0,
            });
        }
    }
    let reference = entries[0].0.clone();
    let reference_tdoa_s: BTreeMap<String, f64> = layout
        .iter()
        .filter(|(id, _)| **id != reference)
        .map(|(id, p)| (id.clone(), ((source - p).norm() - (source - entries[0].1).norm()) / c_mps))
        .collect();
    let request = CartesianTdoaSolveRequest::with_defaults(
        layout,
        measurements,
        c_mps,
        SIDECAR_SAMPLE_RATE_HZ,
        4,
        reference,
        reference_tdoa_s,
    );
    let probe = solve_cartesian_tdoa(&request).map(|solve| solve.position_m);
    eprintln!("cartesian probe: {probe:?} (truth [7, 9, 6])");
    c.bench_function("solve_cartesian_tdoa_5_node", |b| {
        b.iter(|| solve_cartesian_tdoa(black_box(&request)))
    });
}

criterion_group!(
    benches,
    bench_tetra_srp_solve,
    bench_km_srp_solve,
    bench_gcc_phat_4096,
    bench_onset_clustering,
    bench_cartesian_solve
);
criterion_main!(benches);
