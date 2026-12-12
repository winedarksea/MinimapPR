//! The capture path never waits on a host call solve, every accepted job
//! yields one outcome (a panicking solve, a dead thread), and dropping the
//! device stops the thread.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use minimappr_core::mesh::call_pipeline::{CallFix, CallLocalizationRequest};
use minimappr_core::mesh::call_solve::{CallSolveKind, CallSolveResult};
use minimappr_core::mesh::config::MeshConfig;
use minimappr_core::mesh::host_state_machine::HostAction;
use minimappr_core::protocol::NodeId;

use super::*;
use crate::mesh_device::{FieldDeviceSetup, FieldMeshDevice};
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;
use crate::sync_status::FieldDeviceRole;

const HOST_NODE_ID: u32 = 7;
const SECOND_NS: i64 = 1_000_000_000;
const CAPTURE_SAMPLE_RATE_HZ: u64 = 48_000;
/// 100 ms of capture: the shell's block size order of magnitude.
const BLOCK_SAMPLES: usize = 4_800;
/// How long a test waits for the worker thread to reach or finish a step;
/// only a broken worker ever comes near it.
const WORKER_STEP_WAIT: Duration = Duration::from_secs(10);

fn block_period() -> Duration {
    Duration::from_secs_f64(BLOCK_SAMPLES as f64 / CAPTURE_SAMPLE_RATE_HZ as f64)
}

fn host_device() -> FieldMeshDevice {
    let setup = FieldDeviceSetup {
        node_id: HOST_NODE_ID,
        session_id: vec![0x5A; 16],
        role: FieldDeviceRole::Host,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: true,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: None,
        available_classifier_model_ids: vec![3],
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), SECOND_NS, None).expect("host device")
}

fn job(call_id: u64) -> CallSolveJob {
    CallSolveJob {
        request: CallLocalizationRequest {
            call_id,
            island_id: 1,
            classifying_node: NodeId(HOST_NODE_ID),
            centre_reference_s: 1.0,
            half_window_s: 0.5,
            clips: Vec::new(),
            chirality_confidence: None,
            chirality_locked: false,
            region_context: None,
        },
        kind: CallSolveKind::SourceClusters { attribution: MeshConfig::default().attribution },
    }
}

/// Signals when a solve starts, then holds it until released.
struct GatedLocalizer {
    entered: Mutex<Sender<()>>,
    release: Mutex<Receiver<()>>,
}

impl ClipSetLocalizer for GatedLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        self.entered.lock().expect("entered").send(()).expect("test waits for entry");
        self.release.lock().expect("release").recv().map_err(|_| "released by drop".to_string())?;
        Err("gated solve finished".to_string())
    }
}

struct PanickingLocalizer;

impl ClipSetLocalizer for PanickingLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        panic!("singular matrix")
    }
}

/// Fails every solve (so its outcome is recognisable) and panics when dropped.
struct PanicOnDropLocalizer;

impl ClipSetLocalizer for PanicOnDropLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Err("old localizer".to_string())
    }
}

impl Drop for PanicOnDropLocalizer {
    fn drop(&mut self) {
        panic!("localizer drop failed");
    }
}

/// A panic payload whose own drop panics: dropping it after `catch_unwind`
/// kills the worker thread outside any guard.
struct PoisonedPanicPayload;

impl Drop for PoisonedPanicPayload {
    fn drop(&mut self) {
        panic!("panic payload drop failed");
    }
}

struct ThreadKillingLocalizer;

impl ClipSetLocalizer for ThreadKillingLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        std::panic::panic_any(PoisonedPanicPayload)
    }
}

/// Fails every solve with a recognisable reason.
struct RefusingLocalizer;

impl ClipSetLocalizer for RefusingLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Err("new localizer".to_string())
    }
}

fn outcomes_until(worker: &mut CallSolveWorker, count: usize) -> Vec<CallSolveOutcome> {
    let deadline = Instant::now() + WORKER_STEP_WAIT;
    let mut outcomes = Vec::new();
    while outcomes.len() < count {
        outcomes.extend(worker.take_finished());
        assert!(Instant::now() < deadline, "only {} of {count} outcomes came back", outcomes.len());
        std::thread::yield_now();
    }
    outcomes
}

fn failure_reason(outcome: &CallSolveOutcome) -> &str {
    match &outcome.result {
        CallSolveResult::SourceClusters(Err(reason)) => reason,
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn a_localizer_whose_drop_panics_is_replaced_and_solves_go_on() {
    let mut worker = CallSolveWorker::spawn(Box::new(PanicOnDropLocalizer)).expect("worker");
    worker.replace_localizer(Box::new(RefusingLocalizer));
    worker.submit(job(8));
    let outcomes = outcomes_until(&mut worker, 1);
    assert_eq!(outcomes[0].job.call_id(), 8);
    assert_eq!(failure_reason(&outcomes[0]), "new localizer");
}

#[test]
fn a_dead_worker_thread_fails_every_job_it_had_not_returned() {
    let mut worker = CallSolveWorker::spawn(Box::new(ThreadKillingLocalizer)).expect("worker");
    worker.submit(job(11));
    worker.submit(job(12));
    let mut outcomes = outcomes_until(&mut worker, 2);
    outcomes.sort_by_key(|outcome| outcome.job.call_id());
    assert_eq!(outcomes.iter().map(|outcome| outcome.job.call_id()).collect::<Vec<_>>(), vec![11, 12]);
    assert!(outcomes.iter().all(|outcome| failure_reason(outcome) == "call solve worker stopped"));

    worker.submit(job(13));
    let refused = worker.take_finished();
    assert_eq!(refused.len(), 1, "a job after the thread died is failed at once");
    assert_eq!(refused[0].job.call_id(), 13);
}

fn gated() -> (BoxedClipSetLocalizer, Receiver<()>, Sender<()>) {
    let (entered_sender, entered) = channel();
    let (release, release_receiver) = channel();
    let localizer = GatedLocalizer { entered: Mutex::new(entered_sender), release: Mutex::new(release_receiver) };
    (Box::new(localizer), entered, release)
}

fn silent_block() -> Vec<u8> {
    vec![0; BLOCK_SAMPLES * std::mem::size_of::<i16>()]
}

#[test]
fn capture_blocks_are_taken_while_a_solve_is_held() {
    let device = host_device();
    let (localizer, entered, release) = gated();
    device.lock().solve_worker.replace_localizer(localizer);
    let session_ms = (SECOND_NS / 1_000_000) as u64;
    let handed_out = device.lock().apply_actions(session_ms, Vec::new(), vec![HostAction::SolveCall(job(41))]);
    assert!(handed_out.is_empty());
    entered.recv_timeout(WORKER_STEP_WAIT).expect("the worker started the solve");

    for block in 0..3u64 {
        let started = Instant::now();
        device.push_capture_block(block * BLOCK_SAMPLES as u64, silent_block()).expect("capture block");
        let elapsed = started.elapsed();
        assert!(elapsed < block_period(), "block {block} took {elapsed:?} during a held solve");
    }
    let started = Instant::now();
    device.tick(2 * SECOND_NS);
    assert!(started.elapsed() < block_period(), "tick waited on the solve");

    release.send(()).expect("worker holds the gate");
    let deadline = Instant::now() + WORKER_STEP_WAIT;
    let mut step = 3;
    loop {
        device.tick(step * SECOND_NS);
        let unmatched = device.lock().host.as_ref().expect("host").calls.counters.solve_outcomes_without_call;
        if unmatched == 1 {
            break;
        }
        assert!(Instant::now() < deadline, "the released solve never came back to the host");
        step += 1;
        std::thread::yield_now();
    }
}

#[test]
fn a_panicking_solve_completes_as_a_failure() {
    let mut worker = CallSolveWorker::spawn(Box::new(PanickingLocalizer)).expect("worker");
    worker.submit(job(5));
    let deadline = Instant::now() + WORKER_STEP_WAIT;
    let outcome = loop {
        if let Some(outcome) = worker.take_finished().pop() {
            break outcome;
        }
        assert!(Instant::now() < deadline, "no outcome from the panicking solve");
        std::thread::yield_now();
    };
    assert_eq!(outcome.job.call_id(), 5);
    let CallSolveResult::SourceClusters(Err(reason)) = outcome.result else { panic!("expected a failure, got {:?}", outcome.result) };
    assert!(reason.contains("panicked") && reason.contains("singular matrix"), "{reason}");
}

#[test]
fn dropping_the_device_joins_the_worker_after_the_solve_in_flight() {
    let device = host_device();
    let (localizer, entered, release) = gated();
    {
        let mut state = device.lock();
        state.solve_worker.replace_localizer(localizer);
        state.solve_worker.submit(job(1));
        // Queued behind the held solve: skipped once the device is dropped.
        state.solve_worker.submit(job(2));
    }
    entered.recv_timeout(WORKER_STEP_WAIT).expect("the worker started the solve");
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(block_period());
        release.send(()).expect("worker holds the gate");
    });
    drop(device);
    releaser.join().expect("releaser");
    assert!(entered.try_recv().is_err(), "the queued solve ran after the device was dropped");
}
