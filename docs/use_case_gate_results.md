# Use-case gate results

Scores of the three use-case benchmark gates on both ingest paths:

- **bird chorus** (`minimappr/sim/bird_chorus_gate.py`): individual recall, swaps,
  duplicates, species precision/recall, position error;
- **drone flyby** (`minimappr/sim/drone_flyby_gate.py`): time to first visible
  track on the live feed, update rate, continuity, ID switches, false tracks;
- **long-range ladder** (`minimappr/sim/long_range_ladder_gate.py`): detection
  rate, false alarms per hour, label, bearing/position error.

Each run replays a `minimappr-sim` bundle through the full app with the real
Rust sidecar (`rust_sidecar`) or Python direct ingest (`python_direct`), using
the real classifiers (`real`) or the constant stub (`stub`); see
`minimappr/sim/use_case_replay_bridge.py`. The full record (metrics, every
criterion, git sha, effective Settings) is the JSON under
`bench_results/use_case_gates/<gate>/<scenario>/` (git-ignored); the table below is
maintained by `minimappr/sim/use_case_gate_results.py::record_gate_result_row`,
one row per gate, scenario, backend, classifier and run label (a rerun with the
same key replaces its row). `+dirty` after the sha means tracked files had
uncommitted changes.

## Bird chorus survey-render criterion (redefined in the Wave 1 review)

The plan's bar is "the scheduled long survey render must not lose recall vs
baseline". Wave 0 scored `survey_render_species_recall` over surfaced
detections whose stored label came from a survey clip; once event clips label
first that falls to 0 by design, whatever the survey renders heard. Since the
Wave 1 review it scores every label the survey renders themselves named:

- sidecar: each `classifier_render` manifest with `clip_kind` survey or absent
  (its `birdnet.label` and `birdnet.segment_rows[].label`), plus every stored
  row labelled from such a manifest;
- Python direct: every stored detection with `classifier_clip_kind` survey or
  absent (its label and `timed_labels`). With event clips on, Python direct keeps
  a low-priority survey product per onset analysis window
  (`minimappr/core/onset_survey_classification.py`), as the sidecar keeps its
  scheduled render; that product's labels are also read from
  `FusionMetrics.survey_classification_label_counts` (`/api/v1/fusion/status`),
  since an entity row often absorbs it instead of storing it.

The Wave 0 definition is still recorded as
`survey_labelled_detection_species_recall`. The `wave0-baseline` rows below were
scored with the Wave 0 definition, which is never above the new one for the same
run, so they remain the threshold. Details: `minimappr/sim/bird_chorus_gate_scoring.py`.

## Wave 1 review: bird chorus with all five Wave 1 flags on (2026-11-28)

Release builds, real classifiers, `--run-label wave1-review-flags-on-final`
(JSON only, not in the table below). Flip bar on `four_bird_real_audio`: recall
>= 0.75, 0 swaps, 0 duplicates; survey recall >= `wave0-baseline` on every scene.

| Scene | Backend | Indiv recall | Swaps | Dups | Survey recall (baseline) |
|---|---|---|---|---|---|
| four_bird_real_audio | rust_sidecar | 0.50 | 0 | 0 | 1.00 (0.50) |
| four_bird_real_audio | python_direct | 0.75 | 0 | 1 | 1.00 (0.75) |
| same_band_trill_pair | rust_sidecar | 0.50 | 0 | 1 | 0.50 (0.50) |
| same_band_trill_pair | python_direct | 1.00 | 2 | 1 | 1.00 (0.50) |
| countersinging_pair | rust_sidecar | 1.00 | 0 | 2 | 1.00 (1.00) |
| countersinging_pair | python_direct | 1.00 | 0 | 0 | 1.00 (1.00) |
| three_caller_overlap | rust_sidecar | 0.33 | 3 | 3 | 0.67 (0.33) |
| three_caller_overlap | python_direct | 0.33 | 0 | 0 | 0.67 (0.33) |
| six_caller_chorus | rust_sidecar | 0.33 | 0 | 3 | 0.33 (0.17) |
| six_caller_chorus | python_direct | 0.17 | 1 | 0 | 0.67 (0.50) |

Verdict: **FAIL on both backends** (the flags stay off). The survey criterion holds
on every scene on both backends. Sidecar four-bird recall varies run to run
(0.50 / 0.50 / 0.75 / 0.50 over four runs of the final code, 0–1 duplicates); the
misses are a far bad fix (-1887 m) and BirdNET naming the white-throated
sparrow "harris's sparrow" on the sidecar's render. The Python duplicate is a
YAMNet-only "Whistling" row at a bird's position (BirdNET abstained on that
clip). With a sidecar-style survey schedule (one per node per 28 s) Python
direct scored four-bird 1.00 / 0 / 1 but six-caller survey 0.17 < 0.50; with one
survey per analysis window (kept) it scores as above.

The onset / S-gate scene tests also fail with all five flags forced on, at the
Wave 1 tip as well as after the review (stub classifier):
`onset_overlap_two_species` (attribution and SRP scene gates, server-track gate),
`gate_flock_echo` (median error 4.9 m > 1.0) and `onset_faint_far_bird` (recall
0.5). `classifier_event_clip_enabled` causes all but one; without it only the
server-track `onset_overlap_two_species` median error (0.63 > 0.60 m) still fails.

## Wave 4 integrator (4K) flip decisions (2026-11-28)

Release builds; ladder JSONs under `bench_results/use_case_gates/long_range_ladder/ladder_full/`
labelled `wave4-integrator-flags-{off,on,soundspeed,ratefit}`.

| Flag | Bar | Result | Default |
|---|---|---|---|
| `localization_timeline_rate_fit_enabled` | lag error under 20 ppm drift below the nominal-rate timeline; timeline parity green | Rust (`minimappr-sim-gates` `timeline_rate_fit_drift`): rms 3050 -> 25.1 us, max 5205 -> 54.8 us, 0 slews. Python (`tests/test_timeline_rate_fit_drift_bar.py`, placement error, same jitter): rms 2740 -> 3.6 us. Ladder identical to off on both backends; E4 9/9 with it on | **ON** |
| `shared_sound_speed_enabled` | parity green; ladder / E4 not worse | Sidecar ladder (only flag changing it): impulse 748 -> 532 m, coyote 686 -> 579 m, howl 254 -> 1003 m (one 20 dB fix each; howl bearing 0.35 -> 0.73 deg). E4 mixed-rate `each_localize_alone` fails 2/2, deterministic: planar and tetra fixes now agree within the 15 m cross-reporter duplicate merge, so the planar detection is merged into the tetra one. **B3 (2026-12-12):** the E4 expectation was wrong, not the 15 m radius: at 343.2 the tetra event solve projected 2572 m off (so both nodes stored detections); at 344.04 it lands 0.72 m off, 3.7 m from the planar fix (3.24 m off), and the merge is correct. E4 now accepts a reporter merged into the other within the duplicate radius: 4/4 on and off. km e2e 2 passed / 2 xfailed on and off; 2 km four-node error 1256.7 -> 9.5 m, 1.5 km point-network z error 74 -> 55 m. The four-node change is not a mode switch: both runs are `range_refined`. On the ~10 m cluster at 2 km, range comes only from wavefront curvature (~0.4 cm of path), and the 0.24 % speed mismatch adds ~2.5 cm. A noise-free solve with 343.2 against 344.04 lags gives -1236 m and 0.74 deg, which reproduces the e2e result. So the 9.5 m holds only because the sim air equals the default air, and a ~1 C error does the same damage. Quick ladder (stub, debug sidecar, 2026-12-12), on vs off, sidecar per-call fix error: howl 250 m 50.4 vs 49.5 m, howl 1 km 833.9 vs 833.5 m, coyote 250 m 76.9 vs 76.4 m, coyote 1 km 824.8 vs 824.4 m; bearing within 0.03 deg. The same criteria fail with the flag on or off (impulse chips, single shot, howl cross-node; python_direct also relative-trigger admission); the quick stub ladder has never passed those. The impulse calls localized in one ON run (bearing 0.18 / 1.30 deg) and not in a second ON run, so that is run-to-run variance, not the flag. The Wave 4 full-ladder howl 254 -> 1003 m does not reproduce here; the full ladder was not re-run | **ON** (B3) |
| `classifier_render_f32le_enabled` | predeclared: loud top-1 agreement >= 0.9, mean reference-score delta >= -0.01 at every level | BirdNET passes; YAMNet -70 dB delta -0.0107 (17-clip gate set) | off |
| `localization_clock_measured_residual_uncertainty_enabled` | none in the plan (Python only) | Python ladder unchanged (no Python ladder detections either way) | off |
| `reported_position_fix_enabled` | no measurable gate | owner bench item | off |

## Review 2 harness corrections (2026-11-29)

The second whole-diff review fixed four harness defects; earlier rows were
scored before these fixes:

- **Ladder, sidecar:** solves counted for localized / bearing / cross-node /
  position were every published SRP solve, including ones below
  `min_localization_confidence` that the app demotes (Python direct counted
  only stored localized detections). The sidecar now counts only SRP-resolved
  solves at or above the threshold. Re-run of the best flags-on sidecar run
  (`review2-impulse-sustained-cadence`, impulse + sustained + cadence on,
  real classifiers): **still PASS** with the same criteria values (chips 0.75,
  startup FT 6, single shot 2, howl xnode 1.0, rain 0); impulse detected 0.69 /
  localized 0.63, bearing 2.2 deg, position 330 m; coyote 0.50 deg / 183 m;
  howl 0.72 deg / 202 m. Shipped-default rows are unaffected (their affected
  criteria were already 0).
- **Drone and ladder environments** ran one fusion worker (the replay bridge
  pins 1); they now restore `fusion_worker_count` (2) like the bird gate. The
  drone rows (Python flags-on first track 11-42 s) were not re-run.
- **Bird survey-recall baseline** now defaults to `final-shipped-defaults`
  (current survey definition) instead of `wave0-baseline` (narrower Wave 0
  definition, which set the bar too low).
- **`+dirty`** no longer counts this document, which the runner rewrites after
  every result; earlier `+dirty` stamps after a run's first row carry no
  information.

Still known: the ladder startup-FT and rain-FT criteria on `rust_sidecar`
rows come from the Python offline trigger model, and the startup count is
broadband + impulse (`offline_rain_startup_impulse_false_triggers` is the
impulse-only count); rain FT/h resolves one trigger per 60 s scene (60/h).

## C8: Doppler-tolerant cross-node correlation (research, 2026-12-12) — no-go

Question: does the inter-node Doppler (time-scale) difference decorrelate
cross-node GCC-PHAT for a fast drone, and does a time-scale-tolerant
correlation give the sidecar fixes it can track? Offline only; no production
code changed. Spike: `scripts/spikes/drone_doppler_cross_node_gcc.py` (renders
the gate scenes, compares production `gcc_phat` with the cross-node front end
against a time-scale grid, makes 2-D fixes from the passing pairs). Windows:
0.25 s every 0.5 s (continuous-source family), ch0 of each tetra, 3 node
pairs, scored against the ground-truth lag; "correct" = within 0.5 ms.

**Physics.** On `fast_close` (25 m/s, 20 m closest approach, 40 m triangle)
the cross-node lag drifts at up to 0.087 s/s, but only within about ±3 s of
closest approach (|rate| >= 0.005 in 28 of 153 audible pair-windows). Over a
0.25 s window that drift smears the lag by up to 22 ms. Elsewhere the drift is
below 0.003 s/s.

**Time-scale grid** (stretch node a's window about its centre by 1 + rate, rate
in ±0.08, coarse step 0.004 then fine 0.0005, keep the best peak-to-sidelobe
quality, and refer the lag back to b's arrival time with x(1 + rate)):

| Scene | Pair-windows | Baseline correct / median quality | Grid correct / median quality |
|---|---|---|---|
| fast_close, high Doppler | 28 | 0.07 / 0.51 | **0.86 / 0.65** (median error 0.05 ms) |
| fast_close, low Doppler | 125 | 0.36 / 0.52 | 0.17 / 0.57 |
| medium_mid, high Doppler | 80 | 0.05 / 0.52 | 0.34 / 0.58 |
| medium_mid, low Doppler | 73 | 0.19 / 0.52 | 0.16 / 0.57 |
| ambient_only, share of pair-windows at quality >= 0.60 / 0.62 / 0.64 | 192 | 0.005 / 0 / 0 | 0.031 / 0.005 / 0 |

Fix proxy (2-D TDOA fix per window from pairs above the quality gate, z held
at the true altitude, so optimistic): baseline gives **0 fixes** on every
scene at any gate >= 0.6. With the grid at gate 0.62, `fast_close` gets 12
fixes, all within the 20 m association radius (median error 0.8 m), 11 of them
consecutive at the 0.5 s cadence (16.5–24 s). `medium_mid` gets 5 (longest run
2). The grid raises the chance-level quality from about 0.52 to 0.57–0.61, so a
grid-selected lag needs its own gate (about 0.62); at 0.60, false peaks get in
(medium_mid: 4 of 8 fixes off by more than 20 m).

**Live sidecar cross-check** (`fast_close`, sidecar, Wave 2/3 flags on with
`trigger_noise_floor_relative`, stub classifier): 64 cadence SRP solves and 0
tracks; 52 position observations, all not tracker-eligible. The cadence
solves' cross-node ch0 pairs match the offline baseline: confidence
0.50–0.57 (chance), and wrong by tens of ms on every high-Doppler pair from
18 to 21.5 s. The solves land inside the triangle, often below ground, with
`range_boundary` (displayed as bearing only). Event-triggered
`sustained_narrowband` solves use a 4.15 s window, so the lag drifts by 100 ms
or more within them; the rate is not constant over that span, so one stretch
cannot correct it. They lock onto an ambient bed, for example (84, 77) m
against the bed at (106, 106) m.

**What the Doppler fix cannot reach.** For 8–16 s and 24–33 s (drone 100–300 m
out, near endfire) the baseline lags lock onto the 72 dB ambient beds: the
a–b lag at 10 s is −76.9 ms against bed 1's −78 ms. The grid does not help
there. This is an SNR and interference problem, not a Doppler one, so the
Wave 3 bar (first visible track within 2 s of the audible onset at 8 s) stays
out of reach even with a perfect Doppler fix. The fix only covers 16.5–24 s.

**Also tried:** a tonal-line mask (keep bins at least 6 dB above a 200 Hz
running median on both nodes) was worse than baseline: 0.24 correct against
0.31, and 0.06 with the grid. Hilbert-envelope correlation (200–6000 Hz) was
coarse but often right (0.53 within 0.5 ms, 0.71 within 5 ms), but its
normalised peak (median 0.23) does not separate right lags from wrong ones,
so it cannot gate a solve.

**Verdict: no-go for this unit.** Doppler explains the failure near closest
approach, and a time-scale grid recovers it offline. The Go bar (a track on
`fast_close` on both backends, no new false tracks on bird chorus) cannot be
reached by changing correlation alone. Design for a follow-up, behind a
default-off flag:

1. Cross-node front end, both languages (`srp_phat_pair_spectra.rs`
   `pair_phat_correlation`; `localization.py` cross-node pairs): estimate one
   rate per node pair on a reference channel pair (coarse-to-fine, about 58
   GCCs). Apply that rate to every channel pair of the two nodes, not 58 GCCs
   per channel pair: about 170 extra GCCs per solve for 3 nodes, instead of
   about 2,800.
2. The window builder must supply rate_max x window / 2 (about 10 ms) of
   context outside the window, or the stretched window loses its edges.
3. A per-front-end quality scale: the max over the grid lifts chance from
   about 0.52 to about 0.57–0.61. Without that, the existing 0.62 refine gate
   would admit grid false peaks (0.5 % of ambient pair-windows).
4. Parity fixture: a synthetic moving source with a known lag ramp, giving the
   same rate, lag and quality in both languages.
5. Track start: continuous-source solves have `may_start_track: false`, and
   the event solves that may start a track (4 s `sustained_narrowband`) are
   too long for a linear time-scale model. A track needs a short event window
   (about 0.25–0.5 s) for moving sources, or permission for cadence fixes to
   start a provisional track.
6. The far-range ambient capture (8–16 s) needs its own work, for example
   noise-floor-weighted (ML/SCOT) GCC weights from a running per-node noise
   spectrum, before the 2 s first-track bar is possible.

## Results

### Before / after by wave (final runs 2026-11-29 UTC)

Hand-maintained digest of the JSONs under `bench_results/use_case_gates/`
(the auto table below keeps the Wave 0 and final shipped-default rows). "Best
flags-on" is the best run of the wave's candidate flags; "shipped default" is
the `final-shipped-defaults` run of every gate on the final main defaults
(only `localization_timeline_rate_fit_enabled` flipped), run by package 5D at
`00713de3` (the `+dirty` on its rows is this doc, which the runner edits as it
records). Every final value equals the wave0 baseline except one gain: Python
four-bird duplicates fell from 2 to 1.

| Gate (scenario) | Backend | wave0-baseline | Best flags-on (run label) | Shipped default (`final-shipped-defaults`) |
|---|---|---|---|---|
| Bird chorus (four_bird_real_audio): recall / swaps / dups | rust_sidecar | 0.00 / 0 / 1 | 0.75 / 0 / 2 (`wave1-review-flags-on`); 0.50 / 0 / 0 (`-final`) | 0.00 / 0 / 1 |
| | python_direct | 0.50 / 0 / 2 | 1.00 / 0 / 1 (`wave1-review-flags-on-2`); 0.75 / 0 / 1 (`-final`) | 0.50 / 0 / 1 |
| Bird chorus (other four scenes): survey-render recall | both | 0.17–1.0, all PASS | held on every scene | all PASS (sidecar 0.5 / 1.0 / 0.33 / 0.17; Python 0.5 / 1.0 / 0.67 / 0.5) |
| Drone flyby (fast_close 25 m/s): first visible track / one track | rust_sidecar | none / 0 | none in any run (135–289 cadence solves, 0 tracks) | none / 0 |
| | python_direct | none / 0 | 10.96 s / 1, no median interval (`wave3-integrator-flags-on-relative`) | none / 0 |
| Drone flyby (medium_mid, slow_far) | both | none | none in any run | none |
| Drone flyby (ambient_only): drone tracks | both | 0 | 0 in every run | 0 (PASS) |
| Long-range ladder (ladder_full): chips / single shot / howl xnode / startup FT / rain FT/h | rust_sidecar | 0.125 / 0 / 0 / 6 / 0 | **PASS** 0.75 / 2 / 1.0 / 6 / 0 (`wave2-review-v5-impulse-sustained-cadence`) | 0.125 / 0 / 0 / 6 / 0 |
| | python_direct | 0 / 0 / 0 / 0 / 60 | 0.75 / 0 / 0.75 / 1 / 180 (`wave2-review-v3-relative-impulse-sustained-cadence`) | 0 / 0 / 0 / 0 / 60 |
| Ladder relative trigger: quiet admission / rain FT/h | python_direct | 0 % / 27.7 | 69 % / 73.8 (`wave2-review-flip-candidate-cadence-relative`; bar 69 % / 77) | 0 % / 27.7 |
| Ladder km triangle (1200 m): bearing fusion off vs on | rust_sidecar | — | identical (PASS both, `wave2-review-km-impulse-sustained-bearing-{off,on}`) | — |
| | python_direct | — | identical (`wave2-review-km-relative-impulse-sustained-bearing-{off,on}`) | — |

Sidecar ladder errors, baseline vs best run: impulse bearing 0.76 -> 3.3 deg
(detected 0.25 -> 0.69, position 748 -> 502 m), coyote 0.72 -> 0.50 deg /
686 -> 183 m, howl 0.35 -> 0.72 deg / 254 -> 202 m. Python direct with the
families on detects every coyote and howl but solves them badly: median
bearing error 16–83 deg, position 237–503 m (single-node solves at the node,
z off by 100–5000 m).

Flip decisions (plan rule: on by default only when the gate passes on both
backends):

| Flag | Wave | Gate result | Default |
|---|---|---|---|
| `localization_onset_clustering_enabled`, `onset_attribution_enabled`, `onset_window_label_reconciliation_enabled`, `classifier_event_clip_enabled`, `tracking_species_log_odds_enabled` | 1 | four-bird bar (>= 0.75, 0 swaps, 0 dups) missed: sidecar 0.50–0.75 run to run, Python 1 duplicate; S-gate scenes fail with event clips (section above) | off |
| `classifier_render_high_band_reference_mic_enabled` | 1 | `wave1-integrator-flags-on-refmic`: sidecar four-bird unchanged (0.75), Python 0.50 vs 1.00 without it; 3 stub scene tests regress | off |
| `localization_impulse_family_enabled` | 2 | sidecar passes (chips 0.75, 2 shots localized + clipped, startup FT 6); Python chips 0.75 but single shot 0 in the review runs and rain scene 180/h vs 60 | off |
| `localization_sustained_narrowband_family_enabled` | 2 | sidecar howl xnode 1.0 (0.5 in some reruns), rain 0; Python howl 0.75, rain 60 (= baseline) but bearings 74 deg off | off |
| `localization_continuous_source_cadence_enabled` | 2 | drone gate: no track on either backend; the cadence is not yet gated against bird chorus | off |
| `trigger_noise_floor_relative_enabled` (Python) | 2 | own bar met (69 % / 73.8 per h), but rain scene 180/h and it regresses `test_single_tetra_overlap_labels_both_birds` | off |
| `multi_node_bearing_fusion_enabled` | 2 | km triangle identical with and without (no measurable gain) | off |
| `live_track_publishing_enabled`, `live_track_provisional_tracks_visible_enabled`, `tracking_aerial_category_enabled`, `tracking_two_point_velocity_initialization_enabled`, `tracking_speed_aware_association_gate_enabled`, `classifier_continuous_clip_enabled` | 3 | drone bar (first track <= 2 s, median update <= 0.75 s, one track at 25 m/s) missed on both backends: sidecar 0 tracks, Python first track 11–42 s on fast_close only | off |
| `localization_timeline_rate_fit_enabled` | 4 | drift bar met on both languages (section above) | **on** |
| `shared_sound_speed_enabled`, `classifier_render_f32le_enabled`, `localization_clock_measured_residual_uncertainty_enabled`, `reported_position_fix_enabled`, `raw_audio_frame_pcm24le_enabled` | 4 | see the Wave 4 table above; f32le: BirdNET passes, YAMNet -70 dB reference delta -0.0107 vs -0.01 on 17 clips (passes on a 37-clip set) | off |

<!-- use-case-gate-results:start -->
| Gate | Scenario | Backend | Classifier | Run label | Result | Criteria (observed vs threshold) | Git | Recorded (UTC) | JSON |
|---|---|---|---|---|---|---|---|---|---|
| bird_chorus | four_bird_real_audio | rust_sidecar | real | wave0-baseline | FAIL | individual_recall 0 >= 0.75 FAIL; zero_label_swaps 0 <= 0; zero_duplicate_entities 1 <= 0 FAIL; survey_render_recall_not_below_baseline 0.5 >= 0 | 1198205bda | 2026-11-28 11:29 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/four_bird_real_audio/20261128T112936Z_rust_sidecar.json |
| bird_chorus | same_band_trill_pair | rust_sidecar | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.5 >= 0 | 1198205bda+dirty | 2026-11-28 11:30 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/same_band_trill_pair/20261128T113015Z_rust_sidecar.json |
| bird_chorus | countersinging_pair | rust_sidecar | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 1 >= 0 | 1198205bda+dirty | 2026-11-28 11:30 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/countersinging_pair/20261128T113053Z_rust_sidecar.json |
| bird_chorus | three_caller_overlap | rust_sidecar | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.333 >= 0 | 1198205bda+dirty | 2026-11-28 11:31 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/three_caller_overlap/20261128T113131Z_rust_sidecar.json |
| bird_chorus | six_caller_chorus | rust_sidecar | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.167 >= 0 | 1198205bda+dirty | 2026-11-28 11:32 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/six_caller_chorus/20261128T113210Z_rust_sidecar.json |
| bird_chorus | four_bird_real_audio | python_direct | real | wave0-baseline | FAIL | individual_recall 0.5 >= 0.75 FAIL; zero_label_swaps 0 <= 0; zero_duplicate_entities 2 <= 0 FAIL; survey_render_recall_not_below_baseline 0.75 >= 0 | 1198205bda+dirty | 2026-11-28 11:33 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/four_bird_real_audio/20261128T113306Z_python_direct.json |
| bird_chorus | same_band_trill_pair | python_direct | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.5 >= 0 | 1198205bda+dirty | 2026-11-28 11:33 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/same_band_trill_pair/20261128T113340Z_python_direct.json |
| bird_chorus | countersinging_pair | python_direct | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 1 >= 0 | 1198205bda+dirty | 2026-11-28 11:34 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/countersinging_pair/20261128T113416Z_python_direct.json |
| bird_chorus | three_caller_overlap | python_direct | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.333 >= 0 | 1198205bda+dirty | 2026-11-28 11:34 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/three_caller_overlap/20261128T113451Z_python_direct.json |
| bird_chorus | six_caller_chorus | python_direct | real | wave0-baseline | PASS | survey_render_recall_not_below_baseline 0.5 >= 0 | 1198205bda+dirty | 2026-11-28 11:35 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/bird_chorus/six_caller_chorus/20261128T113539Z_python_direct.json |
| drone_flyby | gate_drone_flyby_fast_close | rust_sidecar | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL; one_track_per_flyby 0 == 1 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_fast_close/20261128T114853Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_medium_mid | rust_sidecar | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_medium_mid/20261128T114853Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_slow_far | rust_sidecar | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 38 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_slow_far/20261128T114853Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_ambient_only | rust_sidecar | real | wave0-baseline | PASS | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; no_drone_track_on_ambient 0 <= 0 | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_ambient_only/20261128T114854Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_fast_close | python_direct | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 36 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL; one_track_per_flyby 0 == 1 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_fast_close/20261128T114854Z_python_direct.json |
| drone_flyby | gate_drone_flyby_medium_mid | python_direct | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 37 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_medium_mid/20261128T114854Z_python_direct.json |
| drone_flyby | gate_drone_flyby_slow_far | python_direct | real | wave0-baseline | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 33 > 0; flyby_audible 38 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_slow_far/20261128T114854Z_python_direct.json |
| drone_flyby | gate_drone_flyby_ambient_only | python_direct | real | wave0-baseline | PASS | live_feed_recorder_without_errors 0 == 0; storage_polled 38 > 0; no_drone_track_on_ambient 0 <= 0 | 1198205bda+dirty | 2026-11-28 11:48 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/drone_flyby/gate_drone_flyby_ambient_only/20261128T114855Z_python_direct.json |
| long_range_ladder | ladder_full | rust_sidecar | real | wave0-baseline | FAIL | impulse_chips_admitted 0.125 >= 0.75 FAIL; impulse_startup_false_triggers_30s 6 <= 6; impulse_single_shot_localized_and_clipped 0 >= 1 FAIL; howl_low_snr_cross_node_solve 0 >= 0.75 FAIL; rain_false_triggers_not_above_baseline 0 <= 0 | 1198205bda+dirty | 2026-11-28 12:00 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/long_range_ladder/ladder_full/20261128T120030Z_rust_sidecar.json |
| long_range_ladder | ladder_full | python_direct | real | wave0-baseline | FAIL | relative_trigger_quiet_admission 0 >= 0.69 FAIL; relative_trigger_rain_false_triggers_per_hour 27.7 <= 77; impulse_chips_admitted 0 >= 0.75 FAIL; impulse_startup_false_triggers_30s 0 <= 6; impulse_single_shot_localized_and_clipped 0 >= 1 FAIL; howl_low_snr_cross_node_solve 0 >= 0.75 FAIL; rain_false_triggers_not_above_baseline 60 <= 60 | 1198205bda+dirty | 2026-11-28 12:10 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/long_range_ladder/ladder_full/20261128T121053Z_python_direct.json |
| bird_chorus | four_bird_real_audio | rust_sidecar | real | final-shipped-defaults | FAIL | individual_recall 0 >= 0.75 FAIL; zero_label_swaps 0 <= 0; zero_duplicate_entities 1 <= 0 FAIL; survey_render_recall_not_below_baseline 0.5 >= 0.5 | 00713de32b | 2026-11-29 07:10 | bench_results/use_case_gates/bird_chorus/four_bird_real_audio/20261129T071009Z_rust_sidecar.json |
| bird_chorus | same_band_trill_pair | rust_sidecar | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.5 >= 0.5 | 00713de32b+dirty | 2026-11-29 07:10 | bench_results/use_case_gates/bird_chorus/same_band_trill_pair/20261129T071048Z_rust_sidecar.json |
| bird_chorus | countersinging_pair | rust_sidecar | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 1 >= 1 | 00713de32b+dirty | 2026-11-29 07:11 | bench_results/use_case_gates/bird_chorus/countersinging_pair/20261129T071128Z_rust_sidecar.json |
| bird_chorus | three_caller_overlap | rust_sidecar | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.333 >= 0.333 | 00713de32b+dirty | 2026-11-29 07:12 | bench_results/use_case_gates/bird_chorus/three_caller_overlap/20261129T071209Z_rust_sidecar.json |
| bird_chorus | six_caller_chorus | rust_sidecar | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.167 >= 0.167 | 00713de32b+dirty | 2026-11-29 07:12 | bench_results/use_case_gates/bird_chorus/six_caller_chorus/20261129T071250Z_rust_sidecar.json |
| bird_chorus | four_bird_real_audio | python_direct | real | final-shipped-defaults | FAIL | individual_recall 0.5 >= 0.75 FAIL; zero_label_swaps 0 <= 0; zero_duplicate_entities 1 <= 0 FAIL; survey_render_recall_not_below_baseline 0.75 >= 0.75 | 00713de32b+dirty | 2026-11-29 07:15 | bench_results/use_case_gates/bird_chorus/four_bird_real_audio/20261129T071505Z_python_direct.json |
| bird_chorus | same_band_trill_pair | python_direct | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.5 >= 0.5 | 00713de32b+dirty | 2026-11-29 07:16 | bench_results/use_case_gates/bird_chorus/same_band_trill_pair/20261129T071620Z_python_direct.json |
| bird_chorus | countersinging_pair | python_direct | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 1 >= 1 | 00713de32b+dirty | 2026-11-29 07:17 | bench_results/use_case_gates/bird_chorus/countersinging_pair/20261129T071719Z_python_direct.json |
| bird_chorus | three_caller_overlap | python_direct | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.667 >= 0.333 | 00713de32b+dirty | 2026-11-29 07:18 | bench_results/use_case_gates/bird_chorus/three_caller_overlap/20261129T071824Z_python_direct.json |
| bird_chorus | six_caller_chorus | python_direct | real | final-shipped-defaults | PASS | survey_render_recall_not_below_baseline 0.5 >= 0.5 | 00713de32b+dirty | 2026-11-29 07:19 | bench_results/use_case_gates/bird_chorus/six_caller_chorus/20261129T071958Z_python_direct.json |
| drone_flyby | gate_drone_flyby_fast_close | rust_sidecar | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL; one_track_per_flyby 0 == 1 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_fast_close/20261129T073136Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_medium_mid | rust_sidecar | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_medium_mid/20261129T073136Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_slow_far | rust_sidecar | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; flyby_audible 38 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_slow_far/20261129T073136Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_ambient_only | rust_sidecar | real | final-shipped-defaults | PASS | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; no_drone_track_on_ambient 0 <= 0 | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_ambient_only/20261129T073136Z_rust_sidecar.json |
| drone_flyby | gate_drone_flyby_fast_close | python_direct | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 35 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL; one_track_per_flyby 0 == 1 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_fast_close/20261129T073136Z_python_direct.json |
| drone_flyby | gate_drone_flyby_medium_mid | python_direct | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 33 > 0; flyby_audible 25 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_medium_mid/20261129T073136Z_python_direct.json |
| drone_flyby | gate_drone_flyby_slow_far | python_direct | real | final-shipped-defaults | FAIL | live_feed_recorder_without_errors 0 == 0; storage_polled 24 > 0; flyby_audible 38 > 0; first_visible_track_latency missing <= 2 FAIL; median_update_interval missing <= 0.75 FAIL | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_slow_far/20261129T073136Z_python_direct.json |
| drone_flyby | gate_drone_flyby_ambient_only | python_direct | real | final-shipped-defaults | PASS | live_feed_recorder_without_errors 0 == 0; storage_polled 18 > 0; no_drone_track_on_ambient 0 <= 0 | 00713de32b+dirty | 2026-11-29 07:31 | bench_results/use_case_gates/drone_flyby/gate_drone_flyby_ambient_only/20261129T073136Z_python_direct.json |
| long_range_ladder | ladder_full | rust_sidecar | real | final-shipped-defaults | FAIL | impulse_chips_admitted 0.125 >= 0.75 FAIL; impulse_startup_false_triggers_30s 6 <= 6; impulse_single_shot_localized_and_clipped 0 >= 1 FAIL; howl_low_snr_cross_node_solve 0 >= 0.75 FAIL; rain_false_triggers_not_above_baseline 0 <= 0 | 00713de32b+dirty | 2026-11-29 07:42 | bench_results/use_case_gates/long_range_ladder/ladder_full/20261129T074248Z_rust_sidecar.json |
| long_range_ladder | ladder_full | python_direct | real | final-shipped-defaults | FAIL | relative_trigger_quiet_admission 0 >= 0.69 FAIL; relative_trigger_rain_false_triggers_per_hour 27.7 <= 77; impulse_chips_admitted 0 >= 0.75 FAIL; impulse_startup_false_triggers_30s 0 <= 6; impulse_single_shot_localized_and_clipped 0 >= 1 FAIL; howl_low_snr_cross_node_solve 0 >= 0.75 FAIL; rain_false_triggers_not_above_baseline 60 <= 60 | 00713de32b+dirty | 2026-11-29 07:53 | bench_results/use_case_gates/long_range_ladder/ladder_full/20261129T075338Z_python_direct.json |
| long_range_ladder | ladder_full | rust_sidecar | real | review2-impulse-sustained-cadence | PASS | impulse_chips_admitted 0.75 >= 0.75; impulse_startup_false_triggers_30s 6 <= 6; impulse_single_shot_localized_and_clipped 2 >= 1; howl_low_snr_cross_node_solve 1 >= 0.75; rain_false_triggers_not_above_baseline 0 <= 0 | 779a6d2fa2 | 2026-11-29 08:27 | /Users/colincatlin/Documents-NoCloud/MinimapPR/bench_results/use_case_gates/long_range_ladder/ladder_full/20261129T082707Z_rust_sidecar.json |
<!-- use-case-gate-results:end -->

## Owner bench checklist

Hardware checks agents cannot run; record date, node, firmware build and outcome here.

- [ ] Wire mode 1 (pcm16 + shift + dither): tone at a known SPL and the quiet-room floor, before and after.
- [ ] Wire mode 2 (pcm24le): 10 min frame loss on Pico and S3 at field RSSI, plus a low-byte histogram.
- [ ] Fitted-rate timeline: two co-located nodes and one impulse over 30 min, with a heat ramp and a PPS unplug.
- [ ] GPS: 9600-baud board locks; a no-fix node is shown unplaced; clap at a known bearing with a heading override, tetra and planar.
- [ ] Decide which wire mode becomes the build default after the two wire-mode checks (today `0`, legacy pcm16).

Firmware build notes for the bench:

- Upgrade and restart the server **before** flashing mode 1 or 2 (an old
  server mis-scales mode 1 and mis-sizes mode 2; it skips `0x0080` harmlessly).
  For the `0x0080` fix to place a node, turn on `reported_position_fix_enabled`;
  for mode 2 audio to reach raw manifests at 24 bits, `raw_audio_frame_pcm24le_enabled`.
- Wire mode is a build macro: `-DMMPR_NODECFG_WIRE_SAMPLE_MODE=1|2`, optional
  `-DMMPR_NODECFG_WIRE_GAIN_SHIFT_BITS=N` (0–8; mode 1 defaults to 4 = +24 dB,
  an unbenched estimate). Tetra (Pico): pass them to the CMake configure
  (`mmpr_nodecfg.cmake` forwards `MMPR_NODECFG_*`). S3: `idf.py -D...` (in the
  CMakeLists whitelist). Planar is pcm16-native: mode 1 / a gain shift fail
  its `static_assert`; mode 2 builds.
- S3 build environment: `activate_idf_v6.0.2.sh` currently fails because the
  IDF Python venv (`~/.espressif/tools/python/v6.0.2/venv`) points at an old
  mambaforge 3.10; recreate it (EIM, or `$IDF_PATH/tools/idf_tools.py
  install-python-env` with a current Python) before building.
  The copied `wifi_credentials.h` must not keep the example's trailing `\` in
  the `cp` comment line: the S3 build is `-Werror` and `-Wcomment` rejects it.
- The S3 has no GPS: it sends no `0x0080` section and stays NTP-class, so the
  GPS and timeline checks run on tetra / planar.
- Horizontal accuracy (`h_acc_m`) needs GST or UBX output enabled on the GNSS
  module; with default NMEA only HDOP is sent and the server uses
  HDOP x `position_fix_gps_uere_m`.
