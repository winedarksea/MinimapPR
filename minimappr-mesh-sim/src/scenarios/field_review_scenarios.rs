//! Field-app review round scenes (package 15): a faint call only three
//! phones agree on, one phone walking, a missing rescore answer, and a
//! pocketed phone. Written for rendered audio (`audio_entity_scenarios`);
//! the PR seeds also run them on the arrival-time stand-in.

use crate::declared_weight_fix_scoring::confident_wrong_fixes;
use crate::device_spec::{DeviceSpec, Trajectory};
use crate::entity_metrics::entity_invariants;
use crate::invariants::ensure;
use crate::scenario::{ring_of_phones, ClassifierPlacement, RescoreAnswerFault, DEFAULT_CALL_LEVEL_DB_SPL};
use crate::scenario_outcome::ScenarioOutcome;

use super::call_scenarios::{healthy_path_checks, INSIDE_LAYOUT_GATE_M};
use super::entity_scenarios::{run_scene, EntityScene, CONFIDENT_SCORE, PHONE_HEIGHT_M, ROBIN, TANAGER};
use super::{report, ScenarioReport};

/// A faint robin heard by `hearing_phones` of the near triangle (the rest
/// of the triangle cannot classify, like a phone without the model) and by
/// no far phone: 70 dB at ~9 m gives ~20 dB SNR at the triangle, ~8 dB
/// (below the 10 dB Stage-1 trigger) at the far pair, which still sends
/// clips. Every report scores 0.40: under the 0.5 localize-to-track score,
/// over the 0.35 agreement floor, so only the agreement route can localize.
fn faint_call_scene(name: &'static str, hearing_phones: usize) -> (EntityScene, usize) {
    const FAINT_SCORE: f32 = 0.40;
    const FAINT_LEVEL_DB_SPL: f64 = 70.0;
    const NEAR_TRIANGLE: [usize; 3] = [0, 1, 2];
    let mut devices = vec![
        DeviceSpec::android_at([0.0, 0.0, PHONE_HEIGHT_M]),
        DeviceSpec::android_at([16.0, 2.0, PHONE_HEIGHT_M]),
        DeviceSpec::android_at([7.0, 14.0, PHONE_HEIGHT_M]),
        DeviceSpec::android_at([-22.0, -12.0, PHONE_HEIGHT_M]),
        DeviceSpec::android_at([30.0, -18.0, PHONE_HEIGHT_M]),
    ];
    for device in &NEAR_TRIANGLE[hearing_phones..] {
        devices[*device].can_classify = false;
    }
    let mut scene = EntityScene::new(name, 50.0, devices);
    let robin = scene.bird(ROBIN);
    for time_s in FAINT_BOUT_TIMES_S {
        scene = scene.bout(robin, time_s, [7.0, 5.0, 4.0], FAINT_SCORE, FAINT_LEVEL_DB_SPL);
    }
    (scene, robin)
}

const FAINT_BOUT_TIMES_S: [f64; 3] = [22.0, 30.0, 38.0];

/// Three phones each report the faint robin at 0.40: every bout localizes
/// through the agreement route, inside the gate, as one entity. With only
/// two reporting phones the same bouts never localize.
pub fn faint_call_three_phones(seed: u64) -> Result<ScenarioReport, String> {
    let bouts = FAINT_BOUT_TIMES_S.len();
    report("faint_call_three_phones", seed, (|| {
        let (scene, robin) = faint_call_scene("faint_call_three_phones", 3);
        let (outcome, metrics) = run_scene(scene, seed)?;
        entity_invariants(&metrics)?;
        ensure(metrics.entities_by_bird[robin].len() == 1, || metrics.summary())?;
        let worst = healthy_path_checks(&outcome, bouts, Some(INSIDE_LAYOUT_GATE_M))?;
        let (scene, robin) = faint_call_scene("faint_call_two_phones", 2);
        let (two_phone_outcome, two_phone_metrics) = run_scene(scene, seed)?;
        let two_phone_fixes = two_phone_outcome.scored_fixes().len();
        ensure(two_phone_fixes == 0, || format!("two agreeing phones localized {two_phone_fixes} faint bouts"))?;
        let two_phone_entities = two_phone_metrics.entities_by_bird[robin].len();
        ensure(two_phone_metrics.pinpointed_birds == 0, || format!("two agreeing phones pinpointed the faint robin: {}", two_phone_metrics.summary()))?;
        Ok(format!("three phones: {}, worst {worst:.2} m; two phones: 0 fixes, {two_phone_entities} heard-only entities", metrics.summary()))
    })())
}

/// Five phones, one walks 15 m outward mid-session while a robin and a
/// tanager take turns. The walker is marked walked, no fix is confidently
/// wrong (layout aligned by declared σ), both birds are pinpointed, and
/// nothing duplicates or merges.
pub fn walking_phone_entities(seed: u64) -> Result<ScenarioReport, String> {
    const WALKING_PHONE: usize = 2;
    const RING_RADIUS_M: f64 = 12.0;
    const WALK_START_S: f64 = 30.0;
    const WALK_END_S: f64 = 42.0;
    const WALK_DISTANCE_M: f64 = 15.0;
    let mut devices = ring_of_phones(5, [0.0, 0.0], RING_RADIUS_M, seed);
    let start = devices[WALKING_PHONE].trajectory.position_at(0.0);
    let outward = 1.0 + WALK_DISTANCE_M / RING_RADIUS_M;
    devices[WALKING_PHONE].trajectory = Trajectory::stationary(start).then_move(WALK_START_S, WALK_END_S, [start[0] * outward, start[1] * outward, start[2]]);
    let mut scene = EntityScene::new("walking_phone_entities", 60.0, devices);
    let (robin, tanager) = (scene.bird(ROBIN), scene.bird(TANAGER));
    let (robin_perch, tanager_perch) = ([3.0, 2.0, 6.0], [-4.0, 5.0, 7.0]);
    for (time_s, bird, perch) in [(20.0, robin, robin_perch), (26.0, tanager, tanager_perch), (36.0, robin, robin_perch), (40.0, tanager, tanager_perch), (48.0, robin, robin_perch), (53.0, tanager, tanager_perch)] {
        scene = scene.bout(bird, time_s, perch, CONFIDENT_SCORE, DEFAULT_CALL_LEVEL_DB_SPL);
    }
    report("walking_phone_entities", seed, (|| {
        let (outcome, metrics) = run_scene(scene, seed)?;
        let walker = minimappr_core::protocol::NodeId(WALKING_PHONE as u32);
        let walked_calls = outcome.call_records().iter().filter(|record| record.walked_nodes.contains(&walker)).count();
        ensure(walked_calls > 0, || "no call marked the walking phone as walked".into())?;
        let wrong = confident_wrong_fixes(&outcome);
        ensure(wrong.is_empty(), || format!("confident wrong fixes {wrong:?}"))?;
        entity_invariants(&metrics)?;
        ensure(metrics.pinpointed_birds == 2, || format!("pinpointed birds {}: {}", metrics.pinpointed_birds, metrics.summary()))?;
        Ok(format!("{}, {walked_calls} calls marked walked, {} fixes", metrics.summary(), outcome.traces.iter().filter(|trace| trace.fix.is_some()).count()))
    })())
}

/// Robin and tanager in one window, the tanager 1.2 s after the robin (past
/// the robin's note, so a masked rescore passes the trust guard), the host
/// classifying through phones' rescores. The first rescore of every call is
/// lost or refused Busy. Each call still completes, every call that lost an
/// answer leaves a source unnamed (an entity may still be named by another
/// call's answer), no entity shows the other bird's species, and nothing
/// merges or duplicates.
fn two_species_missing_answer_run(seed: u64, fault: RescoreAnswerFault) -> Result<String, String> {
    two_species_missing_answer_checks(seed, fault).map_err(|message| format!("{fault:?}: {message}"))
}

fn two_species_missing_answer_checks(seed: u64, fault: RescoreAnswerFault) -> Result<String, String> {
    const TANAGER_DELAY_S: f64 = 1.2;
    const ROBIN_LEVEL_DB: f64 = 90.0;
    const TANAGER_LEVEL_DB: f64 = 84.0;
    let mut scene = EntityScene::new("two_species_one_rescore_answer_missing", 60.0, ring_of_phones(6, [0.0, 0.0], 15.0, seed));
    let (robin, tanager) = (scene.bird(ROBIN), scene.bird(TANAGER));
    for start_s in [22.0, 30.0, 38.0, 46.0] {
        scene = scene
            .bout(robin, start_s, [-10.0, 4.0, 6.0], CONFIDENT_SCORE, ROBIN_LEVEL_DB)
            .bout(tanager, start_s + TANAGER_DELAY_S, [12.0, -6.0, 6.0], CONFIDENT_SCORE, TANAGER_LEVEL_DB);
    }
    scene.spec.classifier_placement = ClassifierPlacement::NodeRescore;
    scene.spec.rescore_answer_fault = Some(fault);
    let (outcome, metrics) = run_scene(scene, seed)?;
    let faulted = outcome.metrics.faulted_rescore_requests.len();
    ensure(faulted > 0, || "no rescore was asked, so no answer could go missing".into())?;
    let (expired, still_waiting) = rescore_wait_state(&outcome);
    ensure(still_waiting == 0, || format!("{still_waiting} calls still waiting on rescores at the end"))?;
    if fault == RescoreAnswerFault::NeverAnswered {
        ensure(expired > 0, || "a lost answer never ran a call's wait out".into())?;
    }
    // One faulted request per call (a call's requests leave in one batch).
    let calls_with_unnamed_source = outcome
        .call_records()
        .iter()
        .filter(|record| record.clusters.len() > 1 && record.clusters.iter().any(|cluster| cluster.attributed_species.is_none()))
        .count();
    ensure(calls_with_unnamed_source >= faulted, || format!("{faulted} answers missing but only {calls_with_unnamed_source} calls left a source unnamed"))?;
    entity_invariants(&metrics)?;
    Ok(format!("{fault:?}: {faulted} missing, {expired} waits expired, {calls_with_unnamed_source} calls with an unnamed source, {}", metrics.summary()))
}

/// Rescore waits that ran out, and calls still waiting, over every host.
fn rescore_wait_state(outcome: &ScenarioOutcome) -> (u64, usize) {
    let hosts = outcome.all_hosts();
    let expired = hosts.iter().map(|(_, host)| host.calls.counters.rescore_waits_expired).sum();
    let waiting = outcome.active_host().map_or(0, |(_, host)| host.calls.attributing_call_count());
    (expired, waiting)
}

pub fn two_species_one_rescore_answer_missing(seed: u64) -> Result<ScenarioReport, String> {
    report("two_species_one_rescore_answer_missing", seed, (|| {
        let lost = two_species_missing_answer_run(seed, RescoreAnswerFault::NeverAnswered)?;
        let busy = two_species_missing_answer_run(seed, RescoreAnswerFault::AnsweredBusy)?;
        Ok(format!("{lost}; {busy}"))
    })())
}

/// Six phones, one in a pocket the whole session (Layer 1's pocket: 25 dB
/// high shelf above 1.5 kHz, so the 2–8 kHz call band and the chirps are
/// muffled). A robin and a tanager take turns. The pocketed phone may add
/// a weak clip; fixes stay inside the gate and nothing duplicates.
pub fn pocketed_phone(seed: u64) -> Result<ScenarioReport, String> {
    use minimappr_sim::scenario::chaos::PocketKnob;
    const POCKETED_PHONE: usize = 1;
    let pocket = PocketKnob::default();
    let mut devices = ring_of_phones(6, [0.0, 0.0], 15.0, seed);
    devices[POCKETED_PHONE] = devices[POCKETED_PHONE].clone().in_pocket(pocket.corner_hz, pocket.attenuation_db);
    let mut scene = EntityScene::new("pocketed_phone", 60.0, devices);
    let (robin, tanager) = (scene.bird(ROBIN), scene.bird(TANAGER));
    let (robin_perch, tanager_perch) = ([3.0, 2.0, 6.0], [-6.0, -4.0, 5.0]);
    let bouts = [(22.0, robin, robin_perch), (27.0, tanager, tanager_perch), (32.0, robin, robin_perch), (37.0, tanager, tanager_perch), (42.0, robin, robin_perch), (47.0, tanager, tanager_perch)];
    for (time_s, bird, perch) in bouts {
        scene = scene.bout(bird, time_s, perch, CONFIDENT_SCORE, DEFAULT_CALL_LEVEL_DB_SPL);
    }
    report("pocketed_phone", seed, (|| {
        let (outcome, metrics) = run_scene(scene, seed)?;
        entity_invariants(&metrics)?;
        ensure(metrics.pinpointed_birds == 2, || format!("pinpointed birds {}: {}", metrics.pinpointed_birds, metrics.summary()))?;
        let worst = healthy_path_checks(&outcome, bouts.len(), Some(INSIDE_LAYOUT_GATE_M))?;
        let pocket_node = minimappr_core::protocol::NodeId(POCKETED_PHONE as u32);
        let used = outcome.call_records().iter().filter(|record| record.fix.as_ref().is_some_and(|fix| fix.used_nodes.contains(&pocket_node))).count();
        Ok(format!("{}, worst {worst:.2} m, pocketed phone in {used} fixes", metrics.summary()))
    })())
}
