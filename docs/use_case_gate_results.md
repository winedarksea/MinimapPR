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

## Results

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
