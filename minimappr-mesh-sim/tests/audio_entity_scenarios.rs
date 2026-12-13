//! Closeout D2, nightly-only: the entity scenarios in rendered-audio mode
//! (Layer 1 audio clips, the real `OnsetClipSetLocalizer`). Seconds per
//! run, so ignored in `cargo test`; run with
//! `cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios -- --ignored`
//! (PR seeds, or `MINIMAPPR_SIM_SEED=<seed>`), or sweep seeds with
//! `nightly_mesh_seeds --audio`. Results and known failures:
//! `docs/field_mode_progress/closeout_D.md`.

use minimappr_mesh_sim::audio_world::AcousticMode;
use minimappr_mesh_sim::scenario::ClassifierPlacement;
use minimappr_mesh_sim::{run_scenario_by_name_in_mode, run_scenario_by_name_with_placement};
use minimappr_mesh_sim::seeded_random::seeds_for_test;

fn run_all_seeds_with_audio(name: &str) {
    let mut failures = Vec::new();
    for seed in seeds_for_test() {
        match run_scenario_by_name_in_mode(name, seed, AcousticMode::RenderedAudio) {
            Ok(report) => println!("{name} seed {seed}: {}", report.summary),
            Err(message) => failures.push(format!(
                "{message}\n  reproduce: MINIMAPPR_SIM_SEED={seed} cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios {name} -- --ignored"
            )),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

macro_rules! audio_scenario_tests {
    ($($name:ident),* $(,)?) => {
        $( #[test] #[ignore = "nightly: rendered-audio mode, seconds per run"] fn $name() { run_all_seeds_with_audio(stringify!($name)); } )*
    };
}

audio_scenario_tests!(
    countersinging_pair,
    flock_echo,
    asymmetric_bouts,
    same_band_two_species,
    omni_to_localized_dedup,
    collinear_trail,
    couples,
    couple_bearing,
    faint_call_three_phones,
    walking_phone_entities,
);

/// Package 15. Measured 2026-12-12: 17 of 19 seeds pass. Seed 7 (lost
/// answer): the tanager splits into three entities, the same seed that
/// swaps labels in `same_band_two_species_node_rescore`. Seed 1234: every
/// window resolves one cluster (the tanager is never localized), so no
/// rescore is asked and the scene tests nothing; kept as a failure.
#[test]
#[ignore = "nightly: rendered-audio mode, seconds per run"]
fn two_species_one_rescore_answer_missing() {
    run_all_seeds_with_audio("two_species_one_rescore_answer_missing");
}

/// Package 15. Measured 2026-12-12: 18 of 19 seeds pass. Seed 700043: one
/// fix 3.02 m off against the 3 m gate. No duplicate or merged entity on
/// any seed.
#[test]
#[ignore = "nightly: rendered-audio mode, seconds per run"]
fn pocketed_phone() {
    run_all_seeds_with_audio("pocketed_phone");
}

/// Couple σ honesty through rendered audio and the real onset localizer:
/// ≥ 85% of bearings within 2σ across the seeds, no σ floor.
#[test]
#[ignore = "nightly: rendered-audio mode, seconds per run"]
fn couple_bearing_sigma_is_honest_across_seeds() {
    use minimappr_mesh_sim::scenarios::couple_scenarios::couple_bearing_sigma_honesty;
    let summary = couple_bearing_sigma_honesty(&seeds_for_test(), AcousticMode::RenderedAudio).unwrap_or_else(|message| panic!("{message}"));
    println!("couple σ honesty (rendered audio): {summary}");
}

/// Package 10: the phone mesh's placement. The host has no classifier and
/// asks the phone that hears each source best to rescore its window.
/// Known result (2026-12-12, 16 of 19 seeds pass): the tanager calls 0.6 s
/// into the robin's note, so its LOCO rescore fails the trust guard (the
/// robin's mask covers the tanager's own onset); it surfaces as an
/// unidentified entity ("unidentified 1"). 271828 and 500073 fail as under
/// InlineOracle (geometry, not classification). Seed 7 shows a label swap
/// that survives unnaming every gradient-tier source (a top-vs-runner-up
/// margin was measured: it does not clear seed 7 and fails 10 of 19
/// InlineOracle seeds), so it enters elsewhere. Kept as the measurement for
/// field recordings.
#[test]
#[ignore = "nightly: rendered-audio mode, seconds per run"]
fn same_band_two_species_node_rescore() {
    let name = "same_band_two_species";
    let mut failures = Vec::new();
    for seed in seeds_for_test() {
        match run_scenario_by_name_with_placement(name, seed, AcousticMode::RenderedAudio, ClassifierPlacement::NodeRescore) {
            Ok(report) => println!("{name} (node rescore) seed {seed}: {}", report.summary),
            Err(message) => failures.push(format!("{message}\n  reproduce: MINIMAPPR_SIM_SEED={seed} cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios {name}_node_rescore -- --ignored")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
