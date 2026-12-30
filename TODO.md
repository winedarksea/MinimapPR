# TODO

Open work only: delete an item when it is finished. Items are grouped by what it takes to close them, and each appears once.
History and measurements for finished work are in git; the last long version of this file is `git show bd768ad6:TODO.md`.
Core release requirements live in [AGENTS.md](AGENTS.md).

- [Decisions needed](#decisions-needed)
- [Deploy and release](#deploy-and-release)
- [Bench and field sessions](#bench-and-field-sessions)
- [Code](#code): [triggering](#triggering-and-detection) · [localization](#localization) · [tracking](#tracking-and-reporting) · [classification](#classification-and-alerting) · [speech](#speech) · [recording](#recording) · [field app](#field-app-phone-mesh) · [firmware](#firmware) · [server and storage](#server-and-storage) · [web UI](#web-ui) · [`minimappr-core` and packaging](#minimappr-core-and-packaging)
- [Long-term roadmap](#long-term-roadmap)

## Decisions needed

- [ ] **Point-network clip label replaces the sidecar label** — the Python classifier may use a different model or vocabulary from the sidecar's BirdNET. The replaced label is kept in provenance; decide whether replacing is right.
- [ ] **Drone recordings and the calibration routine** — confirm the intent, probably promoting drone clips from calibration bundles into `data/training` for `scripts/train_drone_head.py`.
- [ ] **Stem file names that collide after sanitizing** — the stems export raises an error. Decide whether to rename instead.
- [ ] **Omni scanner coverage** — it reads 21 s of every 30 s. Reading everything means about 43 % more scans; measure the load first.
- [ ] **TensorFlow oneDNN is off** — its generated code grew without limit with each new clip length. Long clips may use slightly more CPU. To turn it back on, set `TF_ENABLE_ONEDNN_OPTS=1`; feeding YAMNet a few fixed clip lengths would keep growth near 55 MB (`scripts/bench/yamnet_onednn_gate.py`).
- [ ] **Planar board redesign** — nested aperture or 5× PDM planar (`firmware/nodes/sirith_planar/BOARD_REDESIGN_ASSESSMENT.md`).

### Flags that ship off, and what would turn them on

| Flag | Needed before it goes on |
|---|---|
| `localization_height_constrained_enabled` | 3-node radial coverage calibrated (0.43 on E8), and nodes stating `position_std_m` |
| `localization_clock_pair_weighting_enabled` | Ladder/E4 run with a simulated wrong clock step |
| `localization_network_curvature_guard_enabled` | Gate failed 2026-12-30: right (weak) positions at 100 m and 1 km become bearings at a placeholder range. Fixes to make first: V4 in `docs/localization_research_review.md`. Then run `scripts/run_guard_matrix.py` and `compare_guard_matrix.py` again |
| `association_gate_scales_with_covariance_enabled`, `localization_bearing_cone_far_field_envelope_enabled` | Full ladder and E6 long scenes |
| `localization_search_height_above_sensors_m` (0) | Re-run the tetra-only E5 cells; check that a tall grid does not trade far bearings for false near fits. At 70 m it fixes the km network's height (z 64.0 vs 63.6 m true, 6.9 m by default) and doubles tetra solve cost |
| `trigger_short_block_excess_enabled` and the sidecar twin `localization_trigger_short_block_excess_enabled` | Seed `mean_short_block_excess_db` first (rain start-up false triggers go from 6 to 19 without it) |
| `localization_onset_clustering_enabled`, `onset_attribution_enabled`, `onset_window_label_reconciliation_enabled`, `classifier_event_clip_enabled`, `tracking_species_log_odds_enabled`, `classifier_render_high_band_reference_mic_enabled` | Bird chorus gate: sidecar recall is 0.50–0.75 run to run, Python 0.75 with one duplicate |
| `localization_impulse_family_enabled`, `localization_sustained_narrowband_family_enabled` | Wave 2 gates on both ingest paths. Re-check impulse recall first: the median-channel trigger is now on by default and moves the impulse floor |
| `localization_continuous_source_cadence_enabled` | Cadence gated against bird chorus, and the helper backlog confirmed |
| `live_track_publishing_enabled`, `live_track_provisional_tracks_visible_enabled`, `tracking_two_point_velocity_initialization_enabled`, `tracking_aerial_category_enabled`, `tracking_speed_aware_association_gate_enabled`, `classifier_continuous_clip_enabled` | Drone flyby gate (no scene makes a sidecar track today) |
| `multi_node_bearing_fusion_enabled` | A "same call" test that uses solve IDs: with two birds, about one stated range in four is false. Also wider stated ranges: they hold the far bird 76–83 % of the time, against 95 % intended. The re-weighting pass stays (`scripts/measure_bearing_fusion_reweighting.py`) |
| `position_observation_event_solve_hold_enabled` | A faster release: with it on, E6 birds near a drone got 1 of 5 updates |
| `classifier_render_f32le_enabled` | Choose the clip set: the YAMNet −70 dB delta is −0.0107 against a −0.01 bar on 17 clips, and passes on 37 |
| `localization_clock_measured_residual_uncertainty_enabled` | Define a gate; it has none |
| `localization_skip_window_highpass_when_ingest_highpassed` | Decide: it changes TDOA by about 0.006 µs on the golden scenes |
| `raw_audio_frame_pcm24le_enabled`, `reported_position_fix_enabled`, firmware wire modes 1/2 | The hardware bench below |

Gate results: `docs/use_case_gate_results.md`, `docs/point_network_bakeoff.md`. A flag goes on by default only when its gate passes on both ingest paths.

## Deploy and release

- [ ] **Deploy current `main` to the boxes** — follow `docs/deploy_checklist_2026_12_12.md`. Also check each live config for `beamformer_type: mvdr` and `localization_algorithm: srp_phat` (or `MINIMAPPR_LOCALIZATION_ALGORITHM=srp_phat`; use `gcc_phat`): both now fail at startup. The Bluefin deploy needs approval.
- [ ] **Trigger settings on the boxes** — the relative trigger, median-channel level and same-sound check are on by default since 2026-12-24, on both ingest paths. Remove old overrides from live configs, mini250 included.
- [ ] **Check after deploy** — on Bluefin, operator position overrides reach Rust ingest. On the live tetra, the per-sensor own-floor gate admits the weak channel. Re-read the ingest gap counters.
- [ ] **mini250, 24 hours after the 0.3.0 deploy** — generated code under 100 MB, no build-up of dead connections, no event-loop stall over 100 ms, no lost audio during housekeeping. Also coyote alerts and candidates per day.
- [ ] **mini250: temporary coyote rule** — `data/retention_policy.json` keeps every coyote row 180 days (`temporary-coyote-review-180d`). Remove it once the confirmed calls are kept some other way.
- [ ] **Redeploy the field relay worker** so phones get typed 429 refusals.
- [ ] **crates.io Trusted Publishing for `minimappr-core`** — the CI job exists (`.github/workflows/workflow.yml`). After the first manual publish, add the GitHub publisher on crates.io (owner `winedarksea`, repo `MinimapPR`, workflow `workflow.yml`, environment `release`). Once CI has published once, turn on "trusted publishing only" and revoke the local token.
- [ ] **Field app: drone-head training-data licence** — settle it before distributing the app.

### v1 release criteria

- [ ] **Localization tuned and calibrated** against field ground truth (calibration bundles plus the replay gate).
- [ ] **Reliable node setup** — a USB-port direction arrow on the enclosure or board, so orientation is right at install.
- [ ] **Artifact-free IAMF capture** — listen for pops, clicks and other artifacts in current recordings.
- [ ] **YAMNet as quantized ONNX** — it still ships as a TF SavedModel (`minimappr/assets/yamnet/`).

## Bench and field sessions

### Nodes and server

- [ ] **Live tetra re-score** — the intra-array GCC fix is merged. Re-run the live pink-noise bearings, ideally outdoors; the earlier `live_r7` score is unreliable. Notes: `data/live_test/2026-12-07_tetra_phones/findings.md`.
- [ ] **Tetra 6b9b apex mic (ch2) is 11–21 dB low**, worst below 600 Hz, even after cleaning the port. Both tetras report the corrected mic order, and channel 2 is the raised mic. Inspect the board.
- [ ] **Tetra d100 has two dead microphones (channels 0 and 1)** — both record only zeros. Channel 1 is almost absent from triggers since August, channel 0 since about 2026-12-26, so before the 2026-12-29 flash. Inspect the board and the shared data line. Two working microphones cannot give a direction.
- [ ] **Heading of d100** — not checked, and cannot be until the microphones work. Then play sweeps from a measured spot (`docs/phone_tetra_session_recipe.md`).
- [ ] **Deploy the audio-override fix to mini250** — it runs `b89bd212`, where a live audio override answers 404. After the deploy, set and clear one and confirm that the node returns to its defaults.
- [ ] **Tetra Wi-Fi frame loss** — 15–30 % in one live round, none in quiet captures or over USB. Same residual as the Pico CYW43 capacity bench.
- [ ] **Hardware bench** (checklist in `docs/use_case_gate_results.md`) — wire modes 1/2, a 30-minute co-located timeline with a heat ramp and PPS unplug, GPS at 9600 baud, an unplaced node, a heading clap. Then pick the wire-mode build default (0 today).
- [ ] **PPS check** — compare PPS timestamps against a common recorded reference, and confirm uncertainty widens on GPS lock loss.
- [ ] **Field check of the new trigger** — all evidence is synthetic. Count triggers per hour in real rain, wind and traffic, and faint calls caught, on one tetra and one single-mic node. Gusts, traffic and rain on a roof reach every mic and still trigger.
- [ ] **Heading** — a planar node has its compass on while a server override rotates again (possible double rotation). The firmware/server yaw sign convention is unverified.
- [ ] **Planar bench** — SPI mode, timing, wake and POST proxy; PDM PIO timing, mic data-valid window, multicore handoff, and 153.6 MHz overclock/flash behaviour.
- [ ] **Capsule mismatch** — simulated nulls are optimistic (17–21 dB explicit null under ±1 dB / ±5° / ±2 mm mismatch). Needs a two-loudspeaker test and capsule calibration. The speech privacy null depends on this: it is modelled, not measured, and nothing below 300 Hz is nulled.
- [ ] **Bluefin A4 trial-flags window** — needs streaming nodes (`docs/field_mode_progress/bluefin_live_trial.md`).
- [ ] **Replay a surveyed session** — a speaker session with a rotated array, a position override and a node reboot. Compare deployed and replayed geometry, pairs, range status and truth uncertainty.
- [ ] **Data to collect** — distant gunshots (YAMNet labelling is untested on real ones), more coyote, and at least two field recordings per bird species for the "find similar" evaluation. Outdoor bird recordings would also settle intra-array PHAT-β 0.5 vs 0.7. Record them at measured directions: in simulation 0.5 with a 200 Hz floor cuts the median bearing error by 14 % but makes gunshots about 30 % worse, so 0.7 and 50 Hz stay (`docs/point_network_bakeoff.md`, "Band floor and PHAT weighting").
- [ ] **Outage firmware on hardware** — d100 runs it since 2026-12-29 (its previous image already had it). Measure a real Wi-Fi outage, then flash 6b9b.
- [ ] **Cause of the Wi-Fi-like bursts** — compare the server's outage records (`audio_outages`) with the access point's logs.

### Quiet-machine runs

- [ ] **E10 backlog drops and solve latency** — candidate runs dropped up to 6 classifications in 3 of 6 rounds, against 0 in baseline. Re-measure before the Bluefin deploy, and re-record the hot-path baseline at the same time.
- [ ] **30-minute recording render memory** — peaked at 6.6 GB before an unused stem list was removed. Re-measure, then profile any full-length arrays that remain.
- [ ] **Full long-range ladder** — not re-run since the shared sound-speed model went on. It should confirm the earlier howl regression (254 → 1003 m) is gone.
- [ ] **Mesh-sim nightly residue** — 8 failures per 19,200 runs at the last count (`docs/field_mode_progress/closeout_F2.md`).

### Phones

- [ ] **Three-phone bench qualification** — needs the A03s and 3a attached. Steps: `docs/field_mode_progress/app_usable_bench.md`.
- [ ] **Outdoor trial with three or four phones** — also check the live anchor and orientation. So far this is tested only with synthetic calls and a classifier that knows the truth.
- [ ] **Phones and tetras outdoors** — follow `docs/phone_tetra_session_recipe.md`. The multi-phone chain is tested with simulated audio only; one Pixel 7a recorded and aligned on the bench. The bench positions were not measured, so its accuracy is unknown.
- [ ] **Sync-spike matrix** — A2–A5 and A7–A9 not run, A1 partial; needs tape-measured placements (`docs/field_mode_progress/phase1_sync_spike.md`). Then fill the per-model tables in `minimappr-core/src/mesh/config/island_sync.rs` and commit one trimmed fixture under 1 MB.
- [ ] **On-device checks on the 7a** — build the Android-only code from the December review round and time the solve worker, rescores and 1.5 s window hop. Do a 15-minute screen-locked run and the Android 17 hardening check.
- [ ] **A03s chirps are never detected by the other phones** in the three-phone mesh. Suspect its power-saving audio path (best clock-probe RTT 904 ms).
- [ ] **7a↔3a range reads 16 cm long** (2.700 m against 2.54 m). About 7 cm is the 7a earpiece term. Next: a chirp-lab pair, bottoms facing, at 1.00 m and 2.54 m.
- [ ] **Recalibrate on real sessions** — contour scales and SRP temperature. World-frame coverage sits low in its band (mean 0.928).
- [ ] **Fixture speech check** — listen to the 22 `bluefin_bird_snippets_v1` clips, then set `speech_checked = true` in `tests/fixtures/field_bundles.toml`.

## Code

### Triggering and detection

- [ ] **Onset detection depends on where its window starts** — `detect_onsets` sets its threshold from the spread of the onset strength. In a mostly silent window that spread is near zero, so one of two overlapping birds is lost. Moving the window by 15–60 ms also breaks 5 of 9 positions with the old trigger. Needs a new threshold in both languages; `test_single_tetra_overlap_labels_both_birds` is a strict xfail with the relative trigger until then.
- [ ] **Confirm faint calls from single-mic nodes with a second node** — nodes with one or two mics skip the same-sound check, so rain triggers them about 73–99 times an hour and only the classifiers hold that back.
- [ ] **Same-sound check, known misses** — on wide arrays, a call is lost if the stream stops for good right after its loud frame (direct ingest), and a call that starts under 20 ms after a noise frame is timed from the noise. On a 4-mic node, two noisy broken mics can mute faint calls. It costs up to 10–17 ms per 20 ms frame for 8 mics at 6 m in constant loud noise.
- [ ] **Floor-relative omni gate for quiet scenes** — the absolute `omni_scan_min_rms = 0.001` was the binding limit when the clearest-channel gate was measured. Re-check now that the relative omni gate is on.
- [ ] **Same-event window merges a second nearby call** — two calls within 0.5 s become one. Needs a bearing or band distinctness test.
- [ ] **Cold starts and overlapping calls** — a km network's first events after start-up miss the far nodes. Test cold and warm starts and two nearby calls on both engines; count missing channels, duplicates and reversed bearings.
- [ ] **Drone flybys make no track** — the sidecar makes 135–289 cadence solves per flyby. Blocked by ambient capture at 100–300 m, the `may_start_track` rule on cadence solves, and Doppler between nodes. Next steps: a per-pair rate grid behind its own quality gate, a short-window trigger or provisional tracks, noise-weighted cross-node GCC (`docs/use_case_gate_results.md`, "C8").
- [ ] **Faint howls at 6 dB** are detected but never solved.
- [ ] **Two 15 s classification-window floors** — `MIN_BIRDNET_CLASSIFICATION_WINDOW_SECONDS` in the sidecar's `main.rs` and `dsp_manifest_buffering.rs`. Removing them makes the km point-network test publish no event solve. Find out why, then remove both.
- [ ] **Event clips fail the S-gate scenes** — with `classifier_event_clip_enabled`, `onset_overlap_two_species`, `gate_flock_echo` and `onset_faint_far_bird` fail. Find why per-cluster clips merge the overlapping birds.
- [ ] **Spurious omni detections at stream edges.**
- [ ] **Deferred by design** — multi-node coincidence detection for sub-threshold events; tracker-informed continuous solving.
- [ ] **Exploratory** — detect 50/60 Hz hum; detect lighting hum or flicker; extract Doppler curves from moving sources.

### Localization

Contract: `docs/localization_solve_contract.md`.

- [ ] **E5 range-matrix gaps** — five strict xfails (`tests/test_localization_range_matrix_realistic.py`):
  - two four-node NTP hand-measured cells claim a near 3D fix that is 82 m and 981 m off (fixed by the curvature guard flag);
  - two four-node GPS-locked cells give only a bearing where a 3D fix is guaranteed, a range-observability question for a ~10 m cluster;
  - one planar-plus-point cell claims a range the scorer does not allow, which is a scorer rule.
  - Also: `10m-four_node_spread-ntp_timed-gps` is about 1-in-7 flaky.
- [ ] **A real sound can be merged into an earlier report that does not cover it** — `CrossReporterDuplicateMerger` (`localized_handoff_duplicate_merge.py`). Range cell `1m-four_node_spread-ntp_timed-gps` then stores no detection for the event: 8 of 368 runs on 2026-12-30, the same on the older code. The merge should need the clips to overlap.
- [ ] **Direct ingest claims no range on the source-level ladder** — 0 of 78 sounds, even a junco at 30 m between tetras 80 m apart, where the sidecar is right to 0.3 m. The solve says `range_refined`, but its range observability is 0.002 to 0.06, under the weak limit. Same before the shared solve. mini250 runs this path. Reproduce: `python -m minimappr.sim.long_range_ladder_levels_run --backend python_direct --classifier real --kinds junco --layouts triangle_80m`.
- [ ] **Source-level ladder, other findings** — a 1 km gunshot has a bearing about 90° off on both paths; the sidecar labels 1 of 78 sounds right; direct ingest drops candidates as `buffer_lag_timeout` (9 in one run), perhaps only because the replay is slower than real time.
- [ ] **Low sounds widen the node position error on the sidecar route** — `gate_handoff_localization` (`localized_render_localization.py`) widens the whole region, and bearing fusion then subtracts the unwidened position error. Direct ingest is fixed; `HandoffLocalizationEstimate` has to carry the share. The 2D solve has the same order. Fix before `multi_node_bearing_fusion_enabled` goes on.
- [ ] **Node position error of one array** — along the line of sight the term reached about 1 km for a 3 m error, probably because the array's own bearing is taken as free of position error. Python and Rust, with a parity case.
- [ ] **Quick test group takes about 11 minutes, goal 8** — the tests need about 180 minutes of CPU, a third of it in `tests/test_effector_*`. Make those cheaper; more processes will not do it.
- [ ] **Drone fly-by and bird chorus gates are in no test group** (`scripts/test_groups/`); they are run by hand.
- [ ] **Near/far candidate choice is a knife edge** — for a compact array beyond about 20 apertures, a 0.1 % sound-speed error swaps a 0.7 m fix for one kilometres away and 12° off. Add a bearing-agreement check in `srp_phat::select_candidate`, or the covariance term below.
- [ ] **Sound-speed covariance term** — not built. A speed error is one fully correlated error, σ²·g·gᵀ. Needs two Settings keys (reported air, default air), the term in the Python Cartesian and planar solvers and the Rust twins, a parity fixture, and an E8/E5 comparison.
- [ ] **NTP-site covariance shortfall** — stated regions are too small radially and tangentially (scales of 2.1 and 4.6 needed on E8), and 9 of 157 fixes are gross errors.
- [ ] **Clock term still missing** from `localize_2d`, the Python multi-node position fit for overlapping onsets, and all Rust onset clustering, so the two engines state different onset regions when clocks matter.
- [ ] **`pair_timing_uncertainty.py` treats a missing clock as perfect** for a caller that passes none. No live caller does.
- [ ] **Absolute `1e-12` cutoff in `_covariance_from_svd`** — make it relative to the largest singular value.
- [ ] **Node-position term missing from the planar cone covariance.**
- [ ] **Absolute `1e-9` covariance regulariser** in `srp_phat.rs` still dominates near-field normal matrices.
- [ ] **Clock trust gaps** — Python has no boot-session penalty and keeps absolute pair weights in mixed array networks. A free-running node past its trust limit still leaves the Rust SRP solve. The Python/Rust default uncertainty for a missing clock class differs (50 ms vs 5 ms).
- [ ] **3-node height-constrained solves** — coverage-wait parking (`deferred_localization.rs`) and explicit clusters (`EXPLICIT_CLUSTER_MIN_SENSOR_COUNT`) still need 4 sensors. The dispatch gate does too, so 3-mic nodes benefit only through the crate API.
- [ ] **Sidecar SRP speed on km networks** — SRP samples each pair's whole curve, about 1 s per solve for 5 point nodes. Needs a grid-sampling redesign.
- [ ] **Layout SRP outer radius** (simulation and phones only) — sources past 200 m land on the far ring, 188–408 m off for 350–600 m sources. Scale the radius with the layout aperture and add height slabs with it, then re-run the gates; a larger radius alone overclaims range (`minimappr-core/tests/srp_layout_far_ring.rs`).
- [ ] **Reversed or collapsed tetra bearings** — a 4.2 kHz trill above the tetra band ceiling gives a reversed bearing on both engines. A one-note whistle on two tetras collapses about 1.6 m from one of them as `range_refined`.
- [ ] **Direct-ingest bearings on faint calls** — within 10° only 4–12 % of the time under E7 settings. Suspect the 2 m search padding clipping the grid (unverified).
- [ ] **Far calls misplaced on direct ingest** — a howl at 1 km pointed the wrong way in 2 of 4 ladder runs, with near-zero confidence but a stated error of about 13 m. Some loud far calls lose their position altogether.
- [ ] **Planar boards near the horizon** — the placement setting picks the side with a fixed 2° margin; not checked in the field.
- [ ] **GCC-PHAT confidence ignores clock and position errors** — a 1 ms clock offset gives a 3.6 m error at full confidence.
- [ ] **Stated regions are too small in hard scenes** — in echoes and noise the 95 % region holds the truth 62 % (direct) and 69 % (sidecar) of the time, against 91 % on E8. Regions now count independent microphones instead of pairs, which gained 4–9 points. The fitted weight curve was retried with that and rejected, but only with wrong pairs left out, which is now off by default. Score curve and region together with it off (`docs/point_network_bakeoff.md`, "Retry with a region that ignores the curve").
- [ ] **Decide whether to leave wrong pair delays out** — `localization_tdoa_outlier_scale_seconds` = 1e-4 turns it on. Large average gain, but a few p90 slices miss the acceptance rule, so it is off (`docs/point_network_bakeoff.md`, "Outlier scale").
- [ ] **Plain least squares can hand on a runaway position** — thousands of kilometres out, labelled as a measured range; fusion drops it and the bearing with it. In hard scenes that is up to a quarter of the calls. The outlier refit reports a bearing instead (`measures_no_range` in `tdoa_outlier_refit.py`); the same check on every fix would cut lost calls from 122 to 12 of 432. Tried on every fix (2026-12-27) and not merged: it adds poor bearings and false tracks (`docs/localization_research_review.md`, section 9).
- [ ] **Height no pair can see blows up the region** — some fixes from four nodes sit where the delays do not change with height, and the covariance reaches 1e20 m² while east and north are well measured.
- [ ] **Fixes with pairs left out report near-zero confidence** — the solver's fit quality still counts the residuals of the wrong pairs it left out. Decide whether it should use only the kept ones (`minimappr/core/tdoa_outlier_refit.py`).
- [ ] **Onset-cluster path is behind the main solve path** — sidecar onset windows skip the joint-coverage pair rule; neither engine probes mic polarity there; the Python stage ignores per-node `temperature_c`, reads positions and their std separately, and counts residual-gated pairs as untrusted-clock.
- [ ] **Rust has no 2D tier** after a tetra channel drops out.
- [ ] **Static position as a GPS prior** — an operator position replaces GPS outright. Make it a prior with configurable strength.
- [ ] **Event span for free-running clocks** — the margin is sized for NTP-class pairs; revisit.
- [ ] **Bundle format gaps** (`docs/field_capture_protocol.md` §12) — species lists are not stored by the API; raw recordings lack boot, holdover and loss counts; the validator reports a reboot as a clock step; a full-app replay cannot send `cluster_id`.
- [ ] **Node clusters do nothing in a split deployment** — `POST /api/v1/clusters` reaches only the API process (`main.py`), so neither the live localizer nor a calibration bundle sees them.
- [ ] **Uncertainty coverage gate for replays** — `coverage_samples_from_replay` exists, but no gate calls it.
- [ ] **Phone alignment, faint sweeps** — at −10 dB SNR arrivals are about 0.3 ms late against 0.03 ms stated. Try the phone's own recording of its sweep as the template.
- [ ] **Phone alignment, review leftovers** — a faint sweep within one sweep length of a louder one is dropped as its side lobe; a mistimed first own sweep is not flagged; two different losses with overlapping windows are treated as one (`capture_breaks.py`); the solver's `converged` flag is not used.
- [ ] **Bundle scoring takes the best of several detections** for an event (`replay_scoring.py`), which flatters the position error.
- [ ] **Phone alignment, phones placed by GNSS** — 2 of 48 good simulated sessions are refused.
- [ ] **Rounding decides the shape of some bearing regions** — with rank-deficient pairs, the "bearing condition < 1e8" check flips between a cone and a capped axis, so two builds of the same code can publish very different regions.

### Tracking and reporting

- [ ] **Report-window lookup ignores the cluster** — `find_detection_for_reporting_window` (`storage/db.py`) matches node, label and window only, so a second same-label cluster from one render is dropped as a duplicate on the non-entity path.
- [ ] **Per-clip windows never meet omni rows** — with event clips on, localized rows use the clip as their window and omni rows use the floor-aligned bucket, so the same bird is reported twice (non-entity labels).
- [ ] **`TrackState` lacks `range_projection_mode`**, so live-track attribution cannot check whether range is observable.
- [ ] **Solve provenance on merge** — `feature_summary["localization_solve"]` is carried over even though the bearing is dropped.
- [ ] **Tracker settings over FFI** — the field-mode host always runs the shipped tracker defaults. Only if wanted.

### Classification and alerting

- [ ] **Coyotes the drone head misses** — a clip with a strong BirdNET coyote score but no `coyote` label from the drone head is stored as a candidate, but neither labelled nor alerted. Decide from the stored candidates whether the score alone should label.
- [ ] **Alarm sounds that are not detected** — 520 Hz sounders, and carbon monoxide alarms after four minutes, when the pause may grow to 60 s. The detector was tuned on simulated alarms: test it on recordings of real, distant ones.
- [ ] **A second animal first heard during a rule's cooldown never alerts** — the cooldown uses up that rule for it.
- [ ] **Alerts at shutdown with the MQTT broker disconnected** are lost (logged).
- [ ] **Beamformed classification fails when nodes' windows differ in length** — `_ending_at_offsets` in `audio_buffer.py` raises and the call falls back to omni. 52 times in mini250's log on 2026-12-29.
- [ ] **Pink noise labelled as owls and herons** — steady pink noise gave 2 false birds in 4 h on a single-mic node and 2 on a 2-mic node. The texture gate marks them but does not hide them. Check it on real clips (`scripts/validate_texture_gate.py --dir data/snippets`) before letting it hide results. It also misses bursts inside a longer window, which needs a loud-frame flatness measure (`tests/test_texture_gate_pink_noise_bird.py`).
- [ ] **High-band reference-mic flag is not reported as restart-required** — the omni scanner reads `classifier_render_high_band_reference_mic_enabled` once at start, and the scan in `config_patch_restart_keys.py` misses it.
- [ ] **Reference-mic crossover is hard-coded** (400 Hz / 0.15 width) on both sides, not the existing crossover Settings.
- [ ] **"Position only" alerts miss a pair of calls** — a loud direction-only call followed by a quieter position fix gives no alert (`EntityReportingCoordinator._evaluate_call`). An extra pass for position-only rules would fix it.
- [ ] **Coyote score bars rest on three bouts** — `coyote_label_min_score` 0.2 and `coyote_candidate_min_score` 0.05. Label the stored candidates, then set both again, and train a ranker once there are at least five separate bouts.
- [ ] **Browse coyote candidates** — they are stored, but there is no page to play them.

### Speech

Contracts: `docs/recording_objects_contracts.md`.

- [ ] **Beamformed capture by default** — utterances carry `track_id` and `zone_ids`, but the default extraction is `clearest_channel`. Qualify the beam extractors as the default, including with several nodes.
- [ ] **No-recording zones: remaining leaks and losses** — in noise, 5 of 200 simulated utterances from inside a zone were stored, because the direction was wrong by 28–104°. Allowed speech near a zone is often dropped in noise too (120 of 200 kept); a shorter `speech_capture_bearing_range_m` recovers some. A zone whose outline cannot be read from the database blocks nothing; it should block or report an error.
- [ ] **Privacy and governance** (needed before the assistant items below) — unzoned speech is captured by default; make zones opt-in. Shorten transcript retention (7 days now) unless an incident is flagged. Redact names and numbers before storage or an LLM.
- [ ] **Wake word on cleaned speech** — run openWakeWord only on beamformed, localized speech. On a hit, send the audio or transcript to an LLM, or open a Wyoming stream to Home Assistant with the speaker's room as context.
- [ ] **Incident detection via speed-core** — send transcripts as a `NormalizedRequest`; a sensing agent flags distress and raises a high-priority alert.
- [ ] **Zone "vibe" summaries** — a scheduled speed-core agent summarizes recent transcripts per zone for the map or Home Assistant.
- [ ] **Trim clips to each speaker's activity** — rows carry the whole utterance, so a quieter talker's transcript is dominated by the louder one.
- [ ] **Fan-out** — one utterance on several tracks stores identical audio per row. Cap it or share the audio.
- [ ] **Conversation length cap** — grouping has a gap rule but no maximum.
- [ ] **Silero VAD gain** is fixed at +30 dB. Make it configurable or calibrated.
- [ ] **Diarization and sentiment** — deferred by plan.

### Recording

Acceptance numbers: `docs/recording_objects_acceptance_report.md`.

- [ ] **Reverberant rooms** — offline trajectories put a robin 15° off and add a spurious object. Needs first-arrival (precedence) weighting.
- [ ] **Late onset for overlapping same-band songs** — a song that starts under another is picked up late (1.79 s vs 1.23 s), so its stem misses the start.
- [ ] **Offline localizer over-segments long sessions** — three perched birds over 30 minutes became seven objects; the 30-minute qualification xfails on this.
- [ ] **End-to-end MVDR null is about 20 dB** against 30 dB in its unit gate. Needs a target-silent covariance.
- [ ] **Export size** — 30 minutes gives 9.65 GB of exports from 0.71 GB raw. Crop stems to activity, or compress.
- [ ] **Raw-root ownership** — make the claim race-safe, and sweep leftovers from sessions recorded with write-through off.
- [ ] **Full-app replay of receipt-timed audio** — it is timed by the replay's own receipt, so a node that had no usable clock detects at the wrong scene time. The in-process replay is right. Needs the recorded receipt in the upload path.
- [ ] **Python direct ingest, node without a usable clock** — each frame of an upload is timed as if it ended at the receipt, so the node's audio is stamped late by up to one upload. The sidecar spaces them correctly. No effect on cross-node timing, which leaves such a node out.
- [ ] **Server restart during a calibration capture** — the audio is held in memory only, so the capture and its bundle are lost.
- [ ] **Capture folders without a database row** (a crash during the start) — only `cleanup full` removes them, not the automatic one. Decide whether an unexplained folder may be deleted unattended: it could be an outdoor run.
- [ ] **Calibration captures over 5 minutes** — they are held in memory and excluded from write-through. The limit is `calibration_max_duration_s` (120 s; 300 s is fine).
- [ ] **Calibration capture, rare losses** — if a later boot's packets are placed first, a late upload from the earlier boot is dropped (counted). A receipt-timed upload that lags more than the capture limit resets the timeline.
- [ ] **Python ingest tells duplicates apart by `boot_count`**, which restarts after a power cut. Use `boot_id`.
- [ ] **One definition of activity gain** — the trajectory `activity_gain` and the extractor's gate are computed separately.
- [ ] **`MultiSensorBuffer.pin` uses wall-clock time**, so it protects only audio whose packet time is near now.
- [ ] **Gap crossfade in `MultiSensorBuffer.extract_range`** — it still hard-cuts; the capture path is fixed.
- [ ] **Remove or revive the Rust IAMF writer** — `iamf_writer.rs` and `/api/v1/capture/encode/iamf` have no caller.
- [ ] **24-bit capture** — the raw store and simulator are 16-bit.
- [ ] **Live multi-source localization for recordings** — trajectories come from the offline localizer after a recording stops.
- [ ] **Dolby-profile ADM** — deferred by plan.

### Field app (phone mesh)

What the app does now: [field-app/README.md](field-app/README.md). Build-out history: [docs/field_mode_progress/summary.md](docs/field_mode_progress/summary.md).

**Session and relay**
- [ ] Seal the LAN transport with the join-code SPAKE2 exchange (the relay path is already sealed).
- [ ] Relay rate limiting, and persistence of the replay window.
- [ ] A relay host restart mints a new session key and locks joiners out silently.
- [ ] Peers that have left stay in the host's table.
- [ ] Split-brain `SessionSettings` epochs.
- [ ] Bump the wire-protocol minor: messages were rewritten in place, so every phone in a session must run the same build.

**Localization**
- [ ] **Late phones** — untested, and `graceful_degradation` is still ignored in the sim gates. A pocketed phone is fine in simulation.
- [ ] **Anchor rotation under GPS-scale layouts** — a near-unobservable rotation is fitted every round. Needs rotation-information weighting or a prior; averaging fixes over time was tried and is bistable (`closeout_F2.md`).
- [ ] **Bearing source for close phones** — a few metres apart under ~5 m GPS, no pair reaches the 20° bearing accuracy that speaker/mic offset correction needs, so ranges are only widened.
- [ ] **Uncalibrated handsets** get a zero speaker offset, the same as phones known to have mic and speaker together (`mesh/speaker_geometry.rs`). Tell the two apart.
- [ ] **Wideband cross-phone correlation** — narrowband matching sometimes starts 12–60 m from the bird. Test wideband correlation on short onset windows against it (`closeout_D.md`).
- [ ] **When `srp_layout` gets a production caller** — refit the pooling multiplier and temperature on at least 2,000 trials, and make declared node σ mandatory.
- [ ] **Sim seeds that still fail** (`field_app_review_round_closeout.md`) — `same_band_two_species` 7, 271828 and 500073; `two_species_one_rescore_answer_missing` 7 and 1234; `walking_phone_entities` 500121 in arrival-time mode (14.5 m off).

**App**
- [ ] **Dual microphones** on verified handsets, the clearest gain for solo use. Start with one Pixel: check channel mapping, spacing and order, then clicks from known angles (`docs/field_mode_phone_sensors.md`).
- [ ] `GnssMeasurementRequest.setFullTracking(true)` on Android 12+.
- [ ] `FieldModelStore.refresh()` on the interface.
- [ ] Generate the library-notice list instead of maintaining it by hand.
- [ ] Drop the jansi Windows DLLs (~250 KB) from the release APK.
- [ ] `KtorLoopbackSessionTest` flakes under load because it uses wall-clock deadlines.

### Firmware

- [ ] **ESP32-C5 bridge for the planar node** — no C5 firmware exists, so planar uplink does not work end to end. Includes the flasher and image streaming, NTP over C5, and handlers for `TIME_QUERY`, `BT_SCAN_REPORT`, `WIFI_CONFIG` and `LINK_STATUS`.
- [ ] **Configurable tetrahedral geometry** — `kPhysicalSensorOffsetsM` is hard-coded in `sirith_tetrahedral/include/node_config.h`. Support other sizes and a raised apex mic at build time.
- [ ] **GNSS horizontal accuracy** — `h_acc_m` needs GST or UBX output enabled on the module; default NMEA gives only HDOP.
- [ ] **Planar tilt** — half-space handling assumes a level array. Once the IMU is in, warn when it is pitched or rolled.
- [ ] **Planar piezo chirp** is a stub, and **PSRAM** is only reserved.
- [ ] **ESP-IDF Python environment** — the v6.0.2 venv points at an old mambaforge 3.10. Recreate it before S3 builds.

### Server and storage

- [ ] **Live audio override in the sidecar** ignores `lp_hz` and applies `hp_hz` as a second-order filter, unlike the Python path.
- [ ] **The API process has no audio buffer**, so speech and recording need the combined role. Document it or relay.
- [ ] **Large files** — `fusion_node.py` is about 4,200 lines and `dsp_worker.rs` about 860, against the 500-line guideline.
- [ ] **Write batches that read first** — `begin_batch` should use `BEGIN IMMEDIATE` everywhere; a stale snapshot can lose a detection (rare).
- [ ] **Stopping the parent process alone** — SIGTERM to a split `serve` parent can leave its ingest process on the port, and the next start accepts it as its own. A normal stop is fine since 0.3.0; check the port until the start refuses a stranger.
- [ ] **Combined mode: slow browser** — an overflow broadcast can hold an audio reply up to 2 s.
- [ ] **Rust sidecar parity** — no dedup of re-sent batches and no TCP keepalive on its listener.
- [ ] **Database file never shrinks much** — `PRAGMA incremental_vacuum` frees one page per call.
- [ ] **Tests that depend on machine load** — `test_soak_harness_short_run_passes` fails about half the time (its limit sits on the usual count), and the four-node 1 km cells sometimes. Fix the limits or make them deterministic.

### Web UI

- [ ] **Layers panel** — node markers draw only in geodetic mode, which may be why the node checkbox seems to do nothing. The heatmap window should default to `7d` (`minimappr-frontend/src/state.rs` has `"1h"`).
- [ ] **Array diagram on the Nodes page** — reuse `ArrayTypeIcon` from the pipeline cards.
- [ ] **Missing editors** — per-node `sensor_polarity` and `temperature_c`, and `retention_effector_snapshot_seconds`.

### `minimappr-core` and packaging

- [ ] **Infinite mic position hangs SRP** — `axis_points` in `srp_phat.rs` never ends and allocates without limit when a position is ±inf. Reject non-finite positions up front.
- [ ] **`AlignedWindowKey` misses inputs** (`mesh/onset_clip_set_localizer.rs`) — clip samples, clock mapping and minimum coverage are not in the key. Safe only while a call is never re-localized with new clips.
- [ ] **FFT plan caching** — `WolaProcessor::with_plan_cache` has no production user, and clones sharing a cache serialize on a cold length.
- [ ] **Insider comments** (plan codes, waves) remain on private items and tests.
- [ ] **Planar DSP leftovers** — the min-pair alias cutoff is implemented but unused in production, and full 3D FOA rejects coplanar arrays (deferred).
- [ ] **Rust ingest sidecar in PyPI wheels** — per-platform wheels from GitHub Actions with maturin or setuptools-rust. Today the binary comes from `scripts/build_rust.sh`.

## Long-term roadmap

Ideas, not commitments. "Built" notes say what already exists, checked against the code on 2026-12-22. Each feature ships with its own tests. Full design paragraphs for these items: `git show bd768ad6:TODO.md`.

### Home Assistant

HA is the device I/O bus; MinimapPR does perception and reasoning. Contract: [docs/home_assistant_integration.md](docs/home_assistant_integration.md).

- [ ] **Smoke test on a real HA instance** — discovery, entity lifecycle, events, device tracker slots, availability.
- [ ] **Broker-ack for alerts** — `delivered=True` means queued. Patch the alert row when the publish lands.
- [ ] **REST webhook fallback** for HA installs without a broker.
- [ ] **Read from HA** — temperature and humidity for sound speed, and who is home as rule context. `hass_base_url` and `hass_token` exist but nothing uses them.
- [ ] **Deeper integration** — custom events, zones mapped to HA areas, service calls (arm zone, suppress label, cue sensor), a map card, audio clips in the media browser.
- [ ] **Packaging** — an HA add-on first, then a HACS integration, both with a config flow.
- [ ] **Local effector handler** — direct commands to node hardware (such as GPIO) for low-latency responses.

### Map and visualization

- [ ] **Loudness heatmap** — SPL-weighted, time-windowed layers. Built: detection density (`GET /api/v1/analytics/heatmap`).
- [ ] **Acoustic map layer** — one payload format for any spatial sound map. Built: a frontend layer fed by mock data; there is no server producer or endpoint.
- [ ] **Altitude on tracks and detections** in the 2D map.
- [ ] **Advanced map tools** — track trails with time scrubbing, offline tile packages, GeoTIFF/WMS layers, measuring tools, multi-panel views.
- [ ] **Coverage probability overlay** from node geometry and environment.
- [ ] **IFC building models** — import rooms as zones, an equipment registry with positions, and per-storey floor plans with a storey selector. OSM stays the default.
- [ ] **3D view** — optional, alongside the 2D map (`@thatopen/components`).
- [ ] **GeoJSON import** of outdoor zones and equipment.
- [ ] **Shared view** — several clients with synchronized pan, zoom and filters.
- [ ] **Audio player** — keyboard shortcuts. Built: waveform and spectrogram panels.
- [ ] **MGRS coordinates** for display and input.

### Platform and operations

- [ ] **Authentication for the main API and ingest** — only federation has tokens today. Needed before any internet-exposed deployment.
- [ ] **Alarm management** — acknowledge, shelve, deduplicate, escalate and clear, with an audit timeline.
- [ ] **Latency budgets** — per-stage targets, deadline-aware queues, defined degraded behaviour, and load tests.
- [ ] **Track history export and replay** — a query API over the stored chain, with JSON, CSV and GeoJSON export.
- [ ] **Deployment profiles** (home, farm, retail, event, conservation and so on) that preset rules, privacy and display.
- [ ] **Zone privacy modes** enforced before anything is stored or exported.
- [ ] **Equipment health** — per-item baseline, human labelling, then a fitted classifier and graduated alerts, with a health API.
- [ ] **Shared wire schema** (Protobuf or FlatBuffers) for firmware and server.
- [ ] **MQTT and UDP ingest transports** behind the `IngestTransport` protocol.
- [ ] **Containers** — images per pipeline stage. The single process stays the default.
- [ ] **PostgreSQL/PostGIS** behind the `StorageBackend` protocol.
- [ ] **TAK / Cursor on Target** export and import, with correct stale times.
- [ ] **CAD/AVL adapter** — external vehicle positions in as tracks, priority alerts out.
- [ ] **Tamper-evident provenance** — a hash chain from observation to detection to snippet. Built: SHA-256 on journal payloads and recording exports.
- [ ] **Radio-silent node mode** — keep recording and send nothing until a trigger or timer.
- [ ] **Opt-in telemetry**, and **project watermarking** for GPL-3 disputes.
- [ ] **Snapcast/PipeWire** playback to rooms and speaker arrays.

### Federation

- [ ] **Automatic peer discovery** (mDNS/DNS-SD). Peers are configured by hand today.
- [ ] **Rate limits and other transports** for track exchange.
- [ ] **Split and rejoin** — exchange full state and reconcile after a partition. Built: peer track store, ownership, stale drops.
- [ ] **Link health** — latency, jitter, bandwidth and alerts, drawn as a topology overlay. Built: heartbeat and failure counters.
- [ ] **Acting on peer tracks** — a confidence discount, and human approval by default. Built: `source_types` rule conditions.
- [ ] **Multi-process tests** — partitions, chains and clock drift. Built: unit tests.

### Localization, beamforming and tracking

- [ ] **SRP-PHAT** — a spatial response map output, and a GPU path.
- [ ] **MUSIC/ESPRIT** — robustness with overlapping sources, and defaults chosen from benchmarks.
- [ ] **Algorithm benchmark** — accuracy, resolution, cost and noise robustness for every localizer, with regression tests.
- [ ] **Hybrid fusion** — one array contributes both its own bearing and a channel to network TDOA.
- [ ] **Beamformed classification** — calibrate confidence against omni; per-label and per-zone thresholds. Show the active beamformer mode in fusion status.
- [ ] **Confidence calibration tooling** against ground truth for YAMNet, the drone head and the heuristic classifier. Built: BirdNET score mapping.
- [ ] **Moving nodes** — position streaming, changing uncertainty, Doppler correction, IMU gap-fill.
- [ ] **Wind** — estimate it from low-frequency noise or pressure sensors and correct TDOA paths.
- [ ] **Passive acoustic mapping** — reflectors and terrain from echoes of localized impulses.
- [ ] **Track label hysteresis** — one mislabelled detection can flip an established track. Built for wildlife only, behind `tracking_species_log_odds_enabled`.
- [ ] **Persistent dormant tracks** — the registry is in memory, so reacquisition does not survive a restart.
- [ ] **Track split and merge** with parent and child provenance.
- [ ] **Advanced trackers** — MHT, JPDA, IMM and particle filters behind the existing protocols, compared against the baseline.

### Self-localizing fixed nodes

Built for phones in `minimappr-core` (`sync`, `layout`, `mesh`): chirps, two-way ranging, geometry solving and GPS anchoring. None of it reaches the server or fixed nodes.

- [ ] **Chirps on fixed nodes** — firmware with a speaker, triggered by the server. This probably means a new node type.
- [ ] **Ranging and geometry on the server** — feed solved positions into the node registry.
- [ ] **GPS checks** — flag a node whose GPS disagrees with its acoustic distances, or that has moved.
- [ ] **GPS-denied mode** — one surveyed node, the rest solved, with periodic recalibration.

### Soundscapes

- [ ] **Triggers** — start a recording on a schedule or a rule.
- [ ] **Raw passthrough mode** — A-to-B conversion of the whole capture, keeping the background. Built: object render with an ambisonic bed.
- [ ] **Scene export for games and VR** — a JSON and WAV bundle with 6DoF replay. Built: ADM, stems and trajectories.
- [ ] **Interoperability check** with SPARTA and ambix. Built: ACN/SN3D conventions and manifest.
- [ ] **Live listening** — stream the scene to the browser from a chosen spot, with solo and mute per track. Built: one-shot `GET /api/v1/soundscape/render`.
- [ ] **Neural restoration** — separation, dereverberation, bandwidth extension. The November separation spike was a no-go (`tests/data/neural_separation_spike_results.json`).

### Text and agents

Near-term speech work is under [Speech](#speech).

- [ ] **Speech-to-text** — streaming partial results, and a second engine. Built: the engine protocol and registry.
- [ ] **Language identification** — emit `speech:<language>` detections. Built: a `language` field on transcripts.
- [ ] **Text privacy** — per-zone retention, speaker anonymization, stricter access, an audit log.
- [ ] **Sentiment and entity extraction** on transcripts.
- [ ] **Conversational memory** — question answering over opted-in transcripts, flushable per zone.
- [ ] **MCP server** — let outside assistants ask about tracks and detections.
- [ ] **Built-in agent** — proposes, validates against rules, and waits for authorization. Simple alarms always bypass it.
- [ ] **Triggered and patrol workflows** — triage of odd events, and periodic log review.
- [ ] **Unknown-sound loop** — look up recurring unlabelled sounds and archive them for training.

### Identity and annotation

- [ ] **Known entities** — a registry of familiar people, devices and sound sources, with friend/unknown levels that gate alerts. Built: an IFF category on labels and tracks.
- [ ] **BLE and Wi-Fi presence** — add Wi-Fi probes, entity links and a real UI panel. Built: BLE scan, ingest and tracking.
- [ ] **Acoustic fingerprints** — recognize recurring sources such as an HVAC unit, learned from annotations.
- [ ] **Annotations** — a general model for tracks and detections, editable from the map. Built: detection review.
- [ ] **Direct eBird upload** of confirmed birds. Built: `GET /api/v1/exports/ebird`.

### More sensors

- [ ] **Cross-sensor track association** with a separate uncertainty model per sensor. Everything else here depends on it.
- [ ] **Camera** — classify snapshots and write the result back to the track; later, continuous object tracking.
- [ ] **Cross-cueing** — any sensor can direct another. Built: `cue_and_capture`, which aims a camera and saves a still. Next: sample-rate and beam cueing, and a default rule that uses it.
- [ ] **Vibration and infrasound** — footsteps, vehicles and distant events from accelerometers and barometers, plus IMU noise subtraction.
- [ ] **Microclimate maps** interpolated from node sensors.
- [ ] **Ultrasonic mode (96 kHz)** for bats and leaks. Firmware accepts the rate; the server side and classifiers are missing.
- [ ] **ADS-B aircraft matching**, **RTL-SDR signal detection** and **mmWave radar**.

### PTZ camera and effectors

Built: ONVIF driver, Reolink driver (view, manual control and click-to-center), slew to detection, still capture, rule actions with a background worker per camera. See `docs/effectors.md`.

- [ ] **Reolink aiming** — calibrated and measured indoors. Next: outdoors, with a north reference better than a compass (3 degrees) and targets farther away than 3 m. Turning both axes at once (diagonal moves) could save about a second per aim.
- [ ] **Camera motor count after a power cut** — it shifted once by 108 degrees. Reproduce it: cut the power during a turn, then compare the count with a tag before and after a full turn. Leaving one tag up would let the server check by itself.
- [ ] **Camera watchdog** — if the server dies during a move, the camera keeps turning until the server is back. A small separate process should send the Stop.
- [ ] **Automatic aim on the real camera** — works with made-up detections. Next: a real sound.
- [ ] **Skipped birds** — a rule fires once per bird, so one first heard during a manual hold is never looked at. Let the entity's rule stay open when the camera was not aimed.
- [ ] **Login check on the camera routes**, before a camera runs on a server that others can reach.
- [ ] **Camera discovery and named presets.**
- [ ] **Camera speaker and microphone** — deterrent playback, and NTP-quality audio ingest (classification only).
- [ ] **Follow a moving track** with the camera, with preemption and automatic release.
- [ ] **Safety interlocks**, before any physical effector — a system-wide master arm, lockout near friendly tracks, fire-weather checks, zone and system rate limits, human confirmation, and a stored audit record. Built: opt-in per-node arming, per-effector rate limit, no-go zones.
- [ ] **Emergency stop and watchdog** — one command returns everything to safe, and devices disengage when the control stream drops.
- [ ] **Audit panel** — each activation with its detection, rule, interlock results and outcome.
- [ ] **More effector types** — GPIO relays and MAVLink vehicles (telemetry in, waypoints out), with separation checks between vehicles.
- [ ] **Deterrence templates and sequences** — for example a hawk near the coop turns on a sprinkler and sound. Every step re-checks the interlocks.
- [ ] **Engagement policy ideas to evaluate** — system-wide authority levels, required visual confirmation, a never-target list, operator roles, after-action assessment, a status board.

### Hardware

- [ ] **Store-and-forward on nodes** — buffer through a disconnect. Built: the server endpoint and a small RAM queue.
- [ ] **PTP time sync** for GPS-denied sites.
- [ ] **Teensy support** — check Sirith pinout compatibility.
- [ ] **FLAC uplink** — only if uplink loss returns; lower the sample rate first ([docs/audio_uplink_bandwidth_review.md](docs/audio_uplink_bandwidth_review.md)).
- [ ] **No-solder node options** — M5Stack, Axiometa, LilyGO, or MikroE Click (GNSS MAX 2 Click MIKROE-6353, MIC 2 Click MIKROE-3445, Click Shield for Pi Pico MIKROE-4985).
