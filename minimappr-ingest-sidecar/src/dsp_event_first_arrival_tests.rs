//! An event solve must not depend on which node's upload the worker reads
//! first: four tetras across ~10 m hear one 30 ms call up to ~29 ms apart.

use super::super::dsp_worker_coverage_race_tests::RaceHarness;
use super::super::dsp_worker_localization_trigger_tests::quiet_site_config;
use super::super::dsp_worker_solve_manifest_inspection::*;
use super::super::dsp_worker_test_node_fixtures::*;
use super::super::dsp_worker_tests::drain_published_manifests;
use super::*;

const AMBIENCE_PEAK: f32 = 5.0e-4;
const CALL_PEAK: f32 = 40.0 * AMBIENCE_PEAK;
const CALL_SAMPLES: usize = 480;
/// 100 ms uploads, as the firmware sends.
const UPLOAD_SAMPLES: usize = 1_600;
const UPLOAD_NS: u64 = 100_000_000;
/// Past the relative trigger's 1 s warm-up.
const CALL_UPLOAD: usize = 20;
const UPLOAD_COUNT: usize = CALL_UPLOAD + 5;
/// Multiple of the 5 ms onset scan block.
const FIRST_ARRIVAL_IN_UPLOAD_SAMPLES: usize = 160;
const SOUND_SPEED_MPS: f64 = 343.0;

fn cluster() -> Vec<FixtureNode> {
    vec![
        FixtureNode::tetra("tetra-a", [0.0, 0.0, 1.5]),
        FixtureNode::tetra("tetra-b", [7.0, 1.0, 3.5]),
        FixtureNode::tetra("tetra-c", [1.0, 6.0, 2.5]),
        FixtureNode::tetra("tetra-d", [7.0, 7.0, 5.0]),
    ]
}

fn noise(mut state: u32, peak: f32, sample_count: usize) -> Vec<f32> {
    (0..sample_count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            peak * (state as i32 as f32 / i32::MAX as f32)
        })
        .collect()
}

/// Samples after the first arrival at which a plane wave from a far source
/// beyond tetra-d reaches each sensor of `node`.
fn far_source_delays_samples(node: &FixtureNode) -> Vec<usize> {
    let toward_source = [0.7, 0.68, 0.22];
    let along = |position: [f64; 3]| -> f64 { (0..3).map(|axis| position[axis] * toward_source[axis]).sum() };
    let nearest = cluster()
        .iter()
        .flat_map(FixtureNode::sensor_world_positions_m)
        .map(|(_, position)| along(position))
        .fold(f64::MIN, f64::max);
    node.sensor_world_positions_m()
        .into_iter()
        .map(|(_, position)| {
            ((nearest - along(position)) / SOUND_SPEED_MPS * f64::from(FIXTURE_SAMPLE_RATE_HZ)).round() as usize
        })
        .collect()
}

fn node_audio(node: &FixtureNode, seed: u32, call_first_sample: impl Fn(usize) -> usize) -> Vec<Vec<f32>> {
    let call = noise(0x5eed_1234, CALL_PEAK, CALL_SAMPLES);
    (0..node.channel_count())
        .map(|channel| {
            let channel_seed = (seed * 8 + channel as u32 + 5).wrapping_mul(2_654_435_761);
            let mut samples = noise(channel_seed, AMBIENCE_PEAK, UPLOAD_COUNT * UPLOAD_SAMPLES);
            for (sample, call_sample) in samples[call_first_sample(channel)..].iter_mut().zip(&call) {
                *sample += call_sample;
            }
            samples
        })
        .collect()
}

/// Every event solve; each `(node index, upload index)` delivery is its own
/// poll batch.
async fn event_solves(
    nodes: &[FixtureNode],
    audio: &[Vec<Vec<f32>>],
    deliveries: impl Iterator<Item = (usize, usize)>,
) -> Vec<DspManifest> {
    let mut harness = RaceHarness::new(DspWorkerConfig {
        // Over twice the cluster's 31 ms lag: the span is this window, no lead.
        window_seconds: 0.08,
        ..quiet_site_config(true)
    })
    .await;
    for (node_index, upload) in deliveries {
        let range = upload * UPLOAD_SAMPLES..(upload + 1) * UPLOAD_SAMPLES;
        let manifest = fixture_manifest_of_duration(
            harness.storage_root(),
            &nodes[node_index],
            upload,
            UPLOAD_NS,
            FIXTURE_SAMPLE_RATE_HZ,
            audio[node_index].iter().map(|channel| channel[range.clone()].to_vec()).collect(),
            &FixtureClusterGeometry::AutomaticGps,
        )
        .await;
        harness.deliver_manifest(manifest).await;
    }
    let published = drain_published_manifests(&mut harness.events);
    attempted_localization_results(&published)
        .into_iter()
        .filter(|manifest| solve_provenance(manifest).attempt_kind == SolveAttemptKind::EventTriggerNoiseFloorRelative)
        .cloned()
        .collect()
}

fn window_start_ns(manifest: &DspManifest) -> i128 {
    let provenance = solve_provenance(manifest);
    provenance.window_center_time_ns as i128
        - (0.5 * provenance.window_seconds * NANOSECONDS_PER_SECOND_F64).round() as i128
}

#[tokio::test]
async fn the_event_window_starts_at_the_first_arrival_whichever_node_is_read_first() {
    let nodes = cluster();
    let first_arrival_sample = CALL_UPLOAD * UPLOAD_SAMPLES + FIRST_ARRIVAL_IN_UPLOAD_SAMPLES;
    let audio: Vec<_> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let delays = far_source_delays_samples(node);
            node_audio(node, index as u32, |channel| first_arrival_sample + delays[channel])
        })
        .collect();
    let first_arrival_ns = i128::from(FIXTURE_STREAM_START_NS)
        + first_arrival_sample as i128 * 1_000_000_000 / i128::from(FIXTURE_SAMPLE_RATE_HZ);
    let scan_block_ns = (ONSET_SCAN_BLOCK_SECONDS * NANOSECONDS_PER_SECOND_F64) as i128;

    for order in [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]] {
        let deliveries = (0..UPLOAD_COUNT).flat_map(|upload| order.map(|node| (node, upload)));
        let solves = event_solves(&nodes, &audio, deliveries).await;
        assert_eq!(solves.len(), 1, "read order {order:?}");
        let start_error_ns = window_start_ns(&solves[0]) - first_arrival_ns;
        assert!(start_error_ns.abs() <= scan_block_ns, "read order {order:?}: window starts {start_error_ns} ns off");
        assert_eq!(solve_provenance(&solves[0]).active_sensor_indices.len(), 16);
        assert_eq!(cross_node_pair_count(&solves[0]), 96, "read order {order:?}");
        let delays: HashMap<String, usize> = nodes
            .iter()
            .flat_map(|node| {
                let delays = far_source_delays_samples(node);
                (0..node.channel_count()).map(move |channel| (node.sensor_id(channel), delays[channel]))
            })
            .collect();
        for ((id_a, id_b), lag_seconds) in lags_by_sensor_pair(&solves[0]) {
            let expected = (delays[&id_a] as f64 - delays[&id_b] as f64) / f64::from(FIXTURE_SAMPLE_RATE_HZ);
            assert!(
                (lag_seconds - expected).abs() <= 1.0 / f64::from(FIXTURE_SAMPLE_RATE_HZ),
                "read order {order:?}, {id_a}/{id_b}: lag {lag_seconds} s, geometry says {expected} s"
            );
        }
    }
}

/// A sound 60 ms earlier on a node 10 m (~30 ms) away is another sound.
#[tokio::test]
async fn an_onset_too_early_to_be_the_same_sound_leaves_the_window_alone() {
    let nodes = [cluster().remove(0), cluster().remove(3)];
    let trigger_sample = CALL_UPLOAD * UPLOAD_SAMPLES + 5 * FIRST_ARRIVAL_IN_UPLOAD_SAMPLES;
    let other_sound_sample = trigger_sample - 60 * FIXTURE_SAMPLE_RATE_HZ as usize / 1_000;
    let audio = [
        node_audio(&nodes[0], 0, |_| trigger_sample),
        node_audio(&nodes[1], 1, |_| other_sound_sample),
    ];
    // Node 1 runs an upload late, so its earlier sound is read after the trigger.
    let deliveries = (0..UPLOAD_COUNT)
        .flat_map(|upload| [Some((0, upload)), upload.checked_sub(1).map(|previous| (1, previous))])
        .flatten();
    let solves = event_solves(&nodes, &audio, deliveries).await;
    let trigger_ns = i128::from(FIXTURE_STREAM_START_NS)
        + trigger_sample as i128 * 1_000_000_000 / i128::from(FIXTURE_SAMPLE_RATE_HZ);
    let start_error_ns = window_start_ns(solves.first().expect("an event solve")) - trigger_ns;
    let scan_block_ns = (ONSET_SCAN_BLOCK_SECONDS * NANOSECONDS_PER_SECOND_F64) as i128;
    assert!(start_error_ns.abs() <= scan_block_ns, "window starts {start_error_ns} ns off the trigger onset");
}
