//! One phone of five walks away from the group while birds call. With
//! motion wired (heartbeat state + clip sensor frames), the host knows that
//! phone moved: it widens its position σ, down-weights it, and no fix is
//! confidently wrong. Replaying the app before the wiring
//! (`DeviceSpec.reports_motion = false`) leaves the walker at a still
//! phone's σ.
//!
//! What runs for real: synthetic acceleration frames and step events
//! (`simulated_motion_sensors`) go through the shipped core classifier and
//! sensor-frame ring (`minimappr_core::mesh::device_motion`), so the
//! verdict and the clip frames come from the phone's code. Limit: the FFI
//! entry (`report_motion`) and the Android listeners are not in the loop;
//! `minimappr-ffi` tests cover the former, the latter is untested off a
//! phone.
//!
//! Scoring differs from `ScenarioOutcome::scored_fixes` on purpose: the
//! host's layout is aligned to truth weighting each phone by the inverse
//! variance the host declared for it. An equal-weight fit drags the frame
//! toward the walker's stale position, which counts the walker's own motion
//! as bird error even when the host had already discounted that phone.

use minimappr_core::layout::gps_anchor_fit::weighted_kabsch_2d;
use minimappr_mesh_sim::device_spec::Trajectory;
use minimappr_mesh_sim::scenario::{ring_of_phones, ScenarioSpec};
use minimappr_mesh_sim::scenarios::call_scenarios::{REPORTED_REGION_FLOOR_M, REPORTED_REGION_SIGMA_MULTIPLIER};
use minimappr_mesh_sim::seeded_random::seeds_for_test;
use minimappr_mesh_sim::{ScenarioOutcome, ScenarioRun};

const PHONE_COUNT: usize = 5;
const RING_RADIUS_M: f64 = 12.0;
const WALKING_PHONE: usize = 2;
const WALK_START_S: f64 = 30.0;
const WALK_END_S: f64 = 42.0;
/// 1.25 m/s for 12 s: far enough that a stale position is metres off.
const WALK_DISTANCE_M: f64 = 15.0;
/// A walked phone's declared σ must exceed the still phones' by this much
/// (1.5 m/s growth over seconds vs a ~0.1 m layout σ).
const WALKED_SIGMA_OVER_STILL_SIGMA: f64 = 10.0;

fn single_walking_phone(seed: u64, reports_motion: bool) -> ScenarioOutcome {
    let mut devices = ring_of_phones(PHONE_COUNT, [0.0, 0.0], RING_RADIUS_M, seed);
    for device in &mut devices {
        device.reports_motion = reports_motion;
    }
    let start = devices[WALKING_PHONE].trajectory.position_at(0.0);
    let outward = 1.0 + WALK_DISTANCE_M / RING_RADIUS_M;
    let away = [start[0] * outward, start[1] * outward, start[2]];
    devices[WALKING_PHONE].trajectory = Trajectory::stationary(start).then_move(WALK_START_S, WALK_END_S, away);
    let spec = ScenarioSpec::new("single_walking_phone", 60.0, devices)
        .call(20.0, [3.0, 2.0, 6.0])
        .call(36.0, [-4.0, 5.0, 7.0])
        .call(40.0, [5.0, -3.0, 6.0]);
    ScenarioRun::new(spec, seed).run()
}

/// The 36 s call: mid-walk, before any later chirp round could re-place
/// the walker, so only motion input can widen its σ.
const MID_WALK_CALL_INDEX: u32 = 1;

/// Ratio of the walking phone's declared σ to the median still phone's in
/// the mid-walk call's solves.
fn walker_sigma_ratio(outcome: &ScenarioOutcome) -> f64 {
    let mut worst: f64 = 0.0;
    for trace in outcome.traces.iter().filter(|trace| trace.true_call_index == MID_WALK_CALL_INDEX) {
        let Some(walker) = trace.node_ids.iter().position(|node| node.0 as usize == WALKING_PHONE) else { continue };
        let mut still: Vec<f64> = trace.estimated_node_std_m.iter().enumerate().filter(|(index, _)| *index != walker).map(|(_, std_m)| *std_m).collect();
        still.sort_by(f64::total_cmp);
        let Some(median_still) = still.get(still.len() / 2) else { continue };
        worst = worst.max(trace.estimated_node_std_m[walker] / median_still);
    }
    worst
}

/// Each fix whose error (layout aligned by declared inverse variance)
/// exceeds its reported region, as "call i: error / allowed".
fn confident_wrong_fixes(outcome: &ScenarioOutcome) -> Vec<String> {
    let mut wrong = Vec::new();
    for trace in &outcome.traces {
        let Some(fix) = &trace.fix else { continue };
        let call = &outcome.world.calls[trace.true_call_index as usize];
        let estimated: Vec<[f64; 2]> = trace.estimated_node_positions_m.iter().map(|p| [p[0], p[1]]).collect();
        let truth: Vec<[f64; 2]> = trace
            .node_ids
            .iter()
            .map(|node| {
                let p = outcome.world.position(node.0 as usize, call.time_s);
                [p[0], p[1]]
            })
            .collect();
        let weights: Vec<f64> = trace.estimated_node_std_m.iter().map(|std_m| 1.0 / (std_m * std_m)).collect();
        let aligned = weighted_kabsch_2d(&estimated, &truth, &weights, false).apply([fix.position_m[0], fix.position_m[1]]);
        let error_m = (aligned[0] - call.position_m[0]).hypot(aligned[1] - call.position_m[1]);
        let allowed_m = REPORTED_REGION_SIGMA_MULTIPLIER * fix.horizontal_major_sigma_m + REPORTED_REGION_FLOOR_M;
        if error_m > allowed_m {
            wrong.push(format!("call {}: {error_m:.2} m > {allowed_m:.2} m", trace.true_call_index));
        }
    }
    wrong
}

#[test]
fn a_walking_phone_never_yields_a_confident_wrong_fix() {
    let mut failures = Vec::new();
    let mut seeds_wrong_without_motion = 0;
    for seed in seeds_for_test() {
        let with_motion = single_walking_phone(seed, true);
        let without_motion = single_walking_phone(seed, false);
        let walked_calls = with_motion.call_records().iter().filter(|record| record.walked_nodes.contains(&minimappr_core::protocol::NodeId(WALKING_PHONE as u32))).count();
        let (wrong_with, wrong_without) = (confident_wrong_fixes(&with_motion), confident_wrong_fixes(&without_motion));
        println!("seed {seed}: {walked_calls} calls marked walked; wrong with motion {wrong_with:?}; without {wrong_without:?}");
        seeds_wrong_without_motion += usize::from(!wrong_without.is_empty());
        if walked_calls == 0 {
            failures.push(format!("seed {seed}: no call marked the walking phone as walked"));
        }
        let (ratio_with, ratio_without) = (walker_sigma_ratio(&with_motion), walker_sigma_ratio(&without_motion));
        println!("seed {seed}: walker σ / still σ with motion {ratio_with:.1}, without {ratio_without:.1}");
        if ratio_with < WALKED_SIGMA_OVER_STILL_SIGMA {
            failures.push(format!("seed {seed}: walker σ only {ratio_with:.1}× the still phones'"));
        }
        if ratio_without >= WALKED_SIGMA_OVER_STILL_SIGMA {
            failures.push(format!("seed {seed}: without motion the walker σ already grew {ratio_without:.1}×; the scene no longer isolates the wiring"));
        }
        if !wrong_with.is_empty() {
            failures.push(format!("seed {seed}: {wrong_with:?}"));
        }
    }
    println!("{seeds_wrong_without_motion} seed(s) with a confident wrong fix without motion");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
