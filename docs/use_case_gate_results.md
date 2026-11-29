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
| `shared_sound_speed_enabled` | parity green; ladder / E4 not worse | Sidecar ladder (only flag changing it): impulse 748 -> 532 m, coyote 686 -> 579 m, howl 254 -> 1003 m (one 20 dB fix each; howl bearing 0.35 -> 0.73 deg). E4 mixed-rate `each_localize_alone` fails 2/2, deterministic: planar and tetra fixes now agree within the 15 m cross-reporter duplicate merge, so the planar detection is merged into the tetra one | off |
| `classifier_render_f32le_enabled` | predeclared: loud top-1 agreement >= 0.9, mean reference-score delta >= -0.01 at every level | BirdNET passes; YAMNet -70 dB delta -0.0107 (17-clip gate set) | off |
| `localization_clock_measured_residual_uncertainty_enabled` | none in the plan (Python only) | Python ladder unchanged (no Python ladder detections either way) | off |
| `reported_position_fix_enabled` | no measurable gate | owner bench item | off |

## Results

### Before / after by wave (runs through 2026-11-29 UTC)

Hand-maintained digest of the JSONs under `bench_results/use_case_gates/`
(the auto table below keeps only the Wave 0 rows). "Best flags-on" is the best
run of the wave's candidate flags; "shipped default" is the latest run with
the defaults in force at the Wave 5 base (only
`localization_timeline_rate_fit_enabled` flipped; the ladder and E4 do not
move with it). Package 5D reruns every gate on the final defaults.

| Gate (scenario) | Backend | wave0-baseline | Best flags-on (run label) | Shipped default (run label) |
|---|---|---|---|---|
| Bird chorus (four_bird_real_audio): recall / swaps / dups | rust_sidecar | 0.00 / 0 / 1 | 0.75 / 0 / 2 (`wave1-review-flags-on`); 0.50 / 0 / 0 (`-final`) | = baseline (Wave 1 flags off) |
| | python_direct | 0.50 / 0 / 2 | 1.00 / 0 / 1 (`wave1-review-flags-on-2`); 0.75 / 0 / 1 (`-final`) | = baseline |
| Drone flyby (fast_close 25 m/s): first visible track / one track | rust_sidecar | none / 0 | none in any run (135–289 cadence solves, 0 tracks) | none (`wave2-final`) |
| | python_direct | none / 0 | 10.96 s / 1, no median interval (`wave3-integrator-flags-on-relative`) | none (`wave2-final`) |
| Drone flyby (medium_mid, slow_far) | both | none | none in any run | none |
| Drone flyby (ambient_only): drone tracks | both | 0 | 0 in every run | 0 |
| Long-range ladder (ladder_full): chips / single shot / howl xnode / startup FT / rain FT/h | rust_sidecar | 0.125 / 0 / 0 / 6 / 0 | **PASS** 0.75 / 2 / 1.0 / 6 / 0 (`wave2-review-v5-impulse-sustained-cadence`) | 0.125 / 0 / 0 / 6 / 0 (`wave4-integrator-flags-ratefit`) |
| | python_direct | 0 / 0 / 0 / 0 / 60 | 0.75 / 0 / 0.75 / 1 / 180 (`wave2-review-v3-relative-impulse-sustained-cadence`) | 0 / 0 / 0 / 0 / 60 (`wave4-integrator-flags-on`) |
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
