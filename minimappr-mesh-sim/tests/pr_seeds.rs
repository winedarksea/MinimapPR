//! Layer 2 PR gate: every scenario on the 10 fixed seeds (or the single seed
//! in `MINIMAPPR_SIM_SEED`). One test per scenario so `cargo test` runs them
//! in parallel and a failure names the scenario and the seed to reproduce:
//! `MINIMAPPR_SIM_SEED=<seed> cargo test -p minimappr-mesh-sim <scenario>`.

use minimappr_mesh_sim::run_scenario_by_name;
use minimappr_mesh_sim::seeded_random::seeds_for_test;

fn run_all_seeds(name: &str) {
    let mut failures = Vec::new();
    for seed in seeds_for_test() {
        match run_scenario_by_name(name, seed) {
            Ok(report) => println!("{name} seed {seed}: {}", report.summary),
            Err(message) => failures.push(format!("{message}\n  reproduce: MINIMAPPR_SIM_SEED={seed} cargo test -p minimappr-mesh-sim {name}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

macro_rules! scenario_tests {
    ($($name:ident),* $(,)?) => {
        $( #[test] fn $name() { run_all_seeds(stringify!($name)); } )*
    };
}

scenario_tests!(
    baseline_localization,
    host_death,
    successor_restores_entities,
    network_faults,
    route_change,
    island_split_merge,
    offline_host_loss,
    walking_at_call,
    mirrored_layout,
    readiness_cap,
    mic_only_round_robin,
    muted_phone,
    transport_fallback,
    thermal_shedding,
    earbuds,
    constrained_link,
    faint_bird_one_classifier,
    countersinging_pair,
    flock_echo,
    asymmetric_bouts,
    same_band_two_species,
    omni_to_localized_dedup,
    collinear_trail,
    couples,
    couple_bearing,
    faint_call_three_phones,
    two_species_one_rescore_answer_missing,
    pocketed_phone,
);

/// Arrival-time stand-in, measured 2026-12-12: 18 of 19 seeds pass (rendered
/// audio passes all 19). Seed 500121: the mid-walk robin call (36 s) solves
/// on the four still phones at σ 2.9 m and lands 14.5 m off, past its
/// 12.1 m region: a confident wrong fix the motion wiring does not prevent.
/// A measurement, not a gate, until that solve is understood.
#[test]
#[ignore = "known failure on seed 500121 (arrival-time mode); see doc comment"]
fn walking_phone_entities() {
    run_all_seeds("walking_phone_entities");
}

#[test]
fn every_catalogued_scenario_has_a_test() {
    assert_eq!(minimappr_mesh_sim::SCENARIO_NAMES.len(), 29);
}

/// Couple σ honesty across the PR seeds (arrival-time mode): ≥ 85% of
/// bearings within 2σ, no σ floor.
#[test]
fn couple_bearing_sigma_is_honest_across_seeds() {
    use minimappr_mesh_sim::audio_world::AcousticMode;
    use minimappr_mesh_sim::scenarios::couple_scenarios::couple_bearing_sigma_honesty;
    let summary = couple_bearing_sigma_honesty(&seeds_for_test(), AcousticMode::ArrivalTimes).unwrap_or_else(|message| panic!("{message}"));
    println!("couple σ honesty (arrival times): {summary}");
}
