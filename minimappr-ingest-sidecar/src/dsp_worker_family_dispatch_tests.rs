//! Worker-level dispatch of detector-family solves (Wave 2 integration): an
//! impulse trigger's payload reads the family's tight window, and the stale
//! purge drops family-suffixed cooldowns.

use super::dsp_worker_test_node_fixtures::*;
use super::*;
use crate::{
    derived_cache::{DerivedCache, DerivedCacheConfig},
    manifests::ManifestStore,
};

const QUIET_NOISE_RMS: f32 = 1.0e-4;
/// A 5 ms chip at this amplitude clears the short-block bar while the 32 ms
/// frame mean stays under the frame bar.
const CHIP_AMPLITUDE_OVER_FLOOR: f32 = 6.0;
const CHIP_SAMPLES: usize = 80;
/// ~4.8 s of ambience: past the relative trigger's warm-up.
const QUIET_FRAMES: usize = 150;

async fn worker_with(config: DspWorkerConfig) -> (DspWorker, tempfile::TempDir) {
    let storage = tempfile::tempdir().unwrap();
    let manifest_store = ManifestStore::new(storage.path());
    manifest_store.ensure_initialized().await.unwrap();
    let derived_cache = DerivedCache::new(
        storage.path(),
        DerivedCacheConfig {
            budget_bytes: 16_777_216,
            admission_reserve_bytes: 0,
        },
    );
    derived_cache.ensure_initialized().await.unwrap();
    let state: SharedDspState = Arc::new(RwLock::new(Default::default()));
    (
        DspWorker::new(manifest_store, derived_cache, config, state),
        storage,
    )
}

fn impulse_dispatch_config() -> DspWorkerConfig {
    let mut config = DspWorkerConfig {
        classifier_render_min_interval_seconds: 1.0e6,
        // The absolute gate never opens: only the impulse family can.
        localization_rms_gate: 1.0,
        // The 80 ms production window (DspWorkerConfig's default is the impulse's 40 ms).
        window_seconds: 0.08,
        localization_coverage_wait_all_streaming_nodes_enabled: false,
        ..DspWorkerConfig::default()
    };
    config
        .detector_families
        .policies
        .policies
        .get_mut(&DetectorFamily::Impulse)
        .unwrap()
        .enabled = true;
    config
}

fn noise(seed: u32, len: usize, rms: f32) -> Vec<f32> {
    let uniform_to_unit_rms = 3f32.sqrt();
    let mut state = seed.wrapping_mul(2_654_435_761);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as i32 as f32) / (i32::MAX as f32) * uniform_to_unit_rms * rms
        })
        .collect()
}

fn quiet_frame(frame_index: usize, channel_count: usize) -> Vec<Vec<f32>> {
    (0..channel_count)
        .map(|channel| noise((frame_index * 131 + channel * 7919) as u32, FIXTURE_FRAME_SAMPLES, QUIET_NOISE_RMS))
        .collect()
}

fn chip_frame(frame_index: usize, channel_count: usize, onset_sample: usize) -> Vec<Vec<f32>> {
    let mut frame = quiet_frame(frame_index, channel_count);
    let chip = noise(0xC41F, CHIP_SAMPLES, QUIET_NOISE_RMS * CHIP_AMPLITUDE_OVER_FLOOR);
    for channel in &mut frame {
        for (index, sample) in chip.iter().enumerate() {
            channel[onset_sample + index] += sample;
        }
    }
    frame
}

#[tokio::test]
async fn an_impulse_solve_reads_the_family_window_not_the_global_one() {
    let config = impulse_dispatch_config();
    let impulse_window_seconds = config
        .detector_families
        .policies
        .policy(DetectorFamily::Impulse)
        .effective_solve_window_seconds(config.window_seconds);
    assert!(impulse_window_seconds < config.window_seconds);
    let (mut worker, storage) = worker_with(config).await;
    let node = FixtureNode::tetra("tetra-a", [0.0, 0.0, 1.5]);
    let mut dispatched = Vec::new();
    for frame_index in 0..=QUIET_FRAMES + 4 {
        let channels = if frame_index == QUIET_FRAMES {
            chip_frame(frame_index, node.channel_count(), 200)
        } else {
            quiet_frame(frame_index, node.channel_count())
        };
        let manifest = fixture_frame_manifest_from_channels(
            storage.path(),
            &node,
            frame_index,
            &channels,
            &FixtureClusterGeometry::AutomaticGps,
        )
        .await;
        if let Some(payload) = worker.ingest_one(manifest, 1).await {
            dispatched.extend(worker.prepare_dispatch(payload).await);
        }
    }
    let impulse_solves: Vec<&ComputePayload> = dispatched
        .iter()
        .filter(|payload| payload.attempt_kind == SolveAttemptKind::EventTriggerImpulse)
        .collect();
    assert_eq!(impulse_solves.len(), 1, "one chip, one impulse solve");
    let solve = impulse_solves[0];
    assert_eq!(solve.detector_family, DetectorFamily::Impulse);
    assert_eq!(solve.localization_window_seconds, impulse_window_seconds);
    let expected_samples = (impulse_window_seconds * f64::from(FIXTURE_SAMPLE_RATE_HZ)).round() as usize;
    for state in solve.channel_states.iter().filter(|state| state.coverage.is_some()) {
        assert!(
            state.window.len().abs_diff(expected_samples) <= 1,
            "window {} samples, expected {expected_samples}",
            state.window.len()
        );
    }
    // Nothing else opened: the absolute gate stayed shut.
    assert!(dispatched
        .iter()
        .all(|payload| payload.attempt_kind != SolveAttemptKind::EventTriggerAbsoluteRms));
}

#[tokio::test]
async fn the_stale_purge_drops_every_family_cooldown_of_a_gate() {
    let (mut worker, _storage) = worker_with(DspWorkerConfig::default()).await;
    let gate_key = dispatch_gate_key("buffer-a", FIXTURE_SAMPLE_RATE_HZ);
    for family in DetectorFamily::ALL {
        worker
            .last_localization_ns_by_stream
            .insert(detector_family_gate_key(&gate_key, family), 1);
    }
    // A heartbeat at the epoch is far past the inactivity eviction.
    worker.last_heartbeat_ns_by_stream.insert(gate_key.clone(), 1);
    worker.purge_stale_streams().await;
    assert!(
        worker.last_localization_ns_by_stream.is_empty(),
        "{:?}",
        worker.last_localization_ns_by_stream.keys().collect::<Vec<_>>()
    );
}
