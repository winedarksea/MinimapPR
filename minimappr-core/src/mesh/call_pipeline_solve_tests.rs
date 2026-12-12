//! A deferred call solve (the phone's worker) applies only against the
//! clocks and layout it was planned with, and otherwise matches the inline
//! solve the simulator runs.

use super::clock_model_tests::{context, engine_after_one_round, node, pipeline_with_clips_in, RecordingLocalizer, ISLAND_ID, RECEIVED_MS};
use super::*;
use crate::mesh::call_solve::run_call_solve;
use crate::mesh::config::MeshConfig;
use crate::mesh::host_membership::SessionMembership;
use crate::mesh::island_sync_engine::IslandSyncEngine;

/// When the fixture's one-round clock hold has run out, so the call solves.
fn settled_ms(config: &MeshConfig) -> MeshMilliseconds {
    RECEIVED_MS + config.clip_fetch.clock_hold_maximum_wait_ms
}

/// Plan the fixture call's solve and hand back its job.
fn planned_job(pipeline: &mut CallPipeline, engine: &IslandSyncEngine, config: &MeshConfig) -> CallSolveJob {
    let membership = SessionMembership::default();
    pipeline.tick_with_solver(&context(engine, &membership, config), CallSolveExecution::Deferred, settled_ms(config));
    let mut jobs = pipeline.take_planned_solves();
    assert_eq!(jobs.len(), 1, "one solve planned");
    assert!(pipeline.completed.is_empty(), "nothing completes before the solve returns");
    assert_eq!(pipeline.pending_call_count(), 1, "the solving call still counts as pending");
    jobs.remove(0)
}

fn apply(pipeline: &mut CallPipeline, job: CallSolveJob, engine: &IslandSyncEngine, config: &MeshConfig) {
    let membership = SessionMembership::default();
    let outcome = run_call_solve(job, &RecordingLocalizer::default());
    pipeline.on_call_solved(outcome, &context(engine, &membership, config), settled_ms(config));
}

#[test]
fn a_deferred_solve_completes_exactly_as_the_inline_one() {
    let config = MeshConfig::default();
    let membership = SessionMembership::default();
    let engine = engine_after_one_round(&config);
    let mut inline = pipeline_with_clips_in();
    inline.tick(&context(&engine, &membership, &config), &RecordingLocalizer::default(), settled_ms(&config));

    let mut deferred = pipeline_with_clips_in();
    let job = planned_job(&mut deferred, &engine, &config);
    apply(&mut deferred, job, &engine, &config);

    assert_eq!(deferred.completed, inline.completed);
    assert_eq!(deferred.counters, inline.counters);
    assert!(deferred.completed[0].fix.is_some());
    assert_eq!(deferred.pending_call_count(), 0);
}

#[test]
fn a_result_whose_clip_clock_epoch_changed_is_discarded() {
    let config = MeshConfig::default();
    let mut engine = engine_after_one_round(&config);
    let mut pipeline = pipeline_with_clips_in();
    let job = planned_job(&mut pipeline, &engine, &config);

    engine.invalidate_node_clock(node(1));
    apply(&mut pipeline, job, &engine, &config);

    let record = &pipeline.completed[0];
    assert!(record.fix.is_none() && record.clusters.is_empty(), "{record:?}");
    assert_eq!(record.failure.as_deref(), Some("a clip's clock epoch changed during the solve"));
    assert_eq!(pipeline.counters.solves_discarded_for_changed_clock, 1);
    assert_eq!(pipeline.counters.calls_localized, 0);
    assert_eq!(pipeline.counters.calls_abandoned, 1);
}

#[test]
fn a_result_whose_island_layout_changed_is_discarded() {
    let config = MeshConfig::default();
    let mut engine = engine_after_one_round(&config);
    let mut pipeline = pipeline_with_clips_in();
    let job = planned_job(&mut pipeline, &engine, &config);

    engine.islands.get_mut(&ISLAND_ID).expect("island").layout_epoch += 1;
    apply(&mut pipeline, job, &engine, &config);

    let record = &pipeline.completed[0];
    assert!(record.fix.is_none(), "{record:?}");
    assert_eq!(record.failure.as_deref(), Some("the island layout changed during the solve"));
    assert_eq!(pipeline.counters.solves_discarded_for_changed_layout, 1);
    assert_eq!(pipeline.counters.calls_localized, 0);
}

#[test]
fn an_outcome_for_no_solving_call_is_counted_and_dropped() {
    let config = MeshConfig::default();
    let engine = engine_after_one_round(&config);
    let mut pipeline = pipeline_with_clips_in();
    let job = planned_job(&mut pipeline, &engine, &config);
    let duplicate = job.clone();
    apply(&mut pipeline, job, &engine, &config);
    apply(&mut pipeline, duplicate, &engine, &config);
    assert_eq!(pipeline.completed.len(), 1);
    assert_eq!(pipeline.counters.solve_outcomes_without_call, 1);
}
