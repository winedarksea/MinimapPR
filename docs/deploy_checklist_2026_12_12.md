# Deploy checklist: 2026-12-12 round (review Medium batch, live-test parity, sim-only localization)

This covers everything merged to local `main` in the round from 00373025 to the end of Wave 3. **Nothing is pushed or deployed yet.**

Each unit's details are in `TODO.md`, with commit SHAs. Numbers are in `docs/point_network_bakeoff.md`, `docs/use_case_gate_results.md` and `docs/faint_call_admission_results.md`.

## Before restarting

- [ ] **Stop both processes in split mode.** Before 0.3.0, stopping the parent can leave the ingest process on its port, and the new server would then use the old one. Check that both ports are free before starting.

- [ ] **Remove dead keys from live `config.yml` / `data/` overrides.** Unknown keys are dropped with a warning, but clean them up:
  - `cross_node_beam_*`
  - `localization_cross_node_max_baseline_m`
  - `stt_pre_roll*` / `stt_hangover*` / `stt_max_utterance*`
  - `classify_across_nodes`
  - `localization_cross_node_max_tau_seconds`: C1. It never had an effect. It is replaced by the clock search margin below.
- [ ] **Retention.**
  - `retention_long_seconds` now defaults to 2 years. It must be ≥ the metadata age, or startup fails, so check the live value.
  - Ephemeral-tier rows now expire after 15 min.
  - New `calibration_bundle_retention_days` defaults to 0, which means keep. `cleanup full` now covers calibration bundles.
- [ ] **Routing json.** A `data/classifier_routing.json` whose run list ends up empty now fails boot. An omni entry with an empty run disables the omni scanner. Check the box's routing file. The local gitignored copy is also why `test_default_routing_matches_shipped_json` / `test_the_runtime_classifier_routes_by_clip_kind` fail here.
- [ ] **DB migration.** New column `nodes.position_estimator_reset_epoch` is added automatically at startup. Back up the DB first.
- [ ] **Sidecar rebuild.** Rebuild `minimappr-ingest-sidecar` in release. Note: `dist/minimappr-ingest-sidecar` is stale (Aug 2) — point `MINIMAPPR_INGEST_SIDECAR_BINARY_PATH` at the fresh `target/release` build or refresh `dist/`.
  - Many new keys are forwarded through the spawn env and are restart-required: pair coverage, clock margin, clock pair weighting, polarity, offsets, temperature, height-constrained.
  - The node push now carries `sensor_polarity`, `sensor_offsets_m` and `temperature_c`.

## Defaults that changed (behaviour moves on restart)

| Key / behaviour | New default | Why / evidence |
|---|---|---|
| `shared_sound_speed_enabled` | **on** | Sidecar uses the shared sound-speed model at Settings defaults. Quick ladder flag-neutral (B3). Range from a small cluster at km is only right when air temperature is known. |
| `position_observation_event_solve_hold_enabled` | **off** | With it on, E6 birds near a drone got 1/5 updates (B3). |
| `localization_late_frame_reanchor_stale_seconds` | 0.5 s | ≈25 frames at 20 ms (A5). |
| `ingest_retransmit_in_flight_wait_seconds` | 2.0 | A5. |
| `localization_cross_node_clock_margin_sigma` / `_max_seconds` | 3.0 / 0.1 s | The cross-node lag search widens by min(3σ_clock, 0.1 s), in both languages. Sigma 0 disables it (C1). |
| Python clock trust | step penalty + residual gate always on | By default, Python now drops a residual-gated node's cross-node pairs, and widens σ for the holdoff after a step. Matches the sidecar (C3). |
| Deferred solves | clock evidence re-read at release | Previously the trigger-time snapshot (C3). |
| Single-array 3-D far-field solve | `bearing_only` (`range_asymptotic`, confidence ≤ 0.20) | Owner decision. Only multi-node solves promote to `range_bearing_projected` (C7). Expect fewer "localized" single-tetra far fixes on the map. |
| Fused bearing confidence | `min(0.95, fused)` | A lowered fused confidence is no longer hidden (C7). |
| Covariances | wider where honest | Shared-clock correlation and plane-mirror terms. E8 95 % coverage 0.777 → 0.847; positions, modes and confidences unchanged (C5). Tracks may associate differently on NTP sites. |
| `solve_3x3` | rejects cond > ~5e5 | Ill-conditioned solves now fail instead of returning garbage. |
| Recording DELETE | 500 and the row is kept if files can't be removed | A6. |
| Recording visual MP4 | rendered lazily on first download | ~1.4 s per recorded second (A6). |
| Python SRP/MUSIC/ESPRIT cross-node lags | use the cross-node window | They were capped at 20 ms, which gave 16–171° bearing errors on the ladder (C6). |
| Python 2-D planar solve | real optimisation + extra starts | The old one returned its start point. Mixed-clock p90 91 → 26 m. About 1.2–1.4x CPU per 2-D solve (C6). |
| Triggers (2026-12-24) | relative trigger, median-channel level and same-sound check **on**, both ingest paths | Noise no longer triggers nodes with 3+ mics; quiet-site calls are admitted. Single-mic nodes trigger more often in rain (about 73/h), which costs classifier time. [Numbers](faint_call_admission_results.md). |
| Alerts (2026-12-24) | one alert per rule and animal | An animal heard first without a position now alerts once it is localized. Each rule has a localization choice; `coyote_alert` and `drone_alert` stay localized-only. |
| Planar placement (2026-12-24) | per-node **Placement**: near the ground or elevated | Set it for every elevated planar board. Without it the site default applies (`upper`, sound from above), now on Python direct ingest too. |
| No-recording zones (2026-12-24) | speech is blocked along its bearing (10 m, ±20°), and when its direction is unknown near a deny zone | Expect less stored speech near such zones, mostly in noise. [Contract](recording_objects_contracts.md). |
| Skipped talker (2026-12-24) | must be nulled in every output frame, and be at least 20° from the target | Otherwise the clip is dropped. |
| Sound categories (2026-12-24) | whole-word matching of label names | "Carnatic music" and "Shuffling cards" are no longer vehicles; "Machine gun" is security. Old rows are corrected at startup, except operator edits. |
| Coyotes (2026-12-25) | label and `coyote_alert` need BirdNET's coyote score, 0.2 or more | A saved `coyote_alert` gets the minimum when it is read. Possible coyotes are kept 180 days (at most about 23 GB), so remove the retention rule `temporary-coyote-review-180d` once this runs. [Details](classifier_routing.md#coyote-score). |
| Non-events (2026-12-25) | silence, white and pink noise, static, wind and plain indoor or outdoor scenes save no audio | The entry stays. A clip keeps its audio when another classifier found something in it, when an animal class scores `non_event_animal_min_score` (0.2) or more, or when it is a coyote candidate. The reviewed list is in `core/non_event_audio.py`. |
| Speech in alert clips (2026-12-25) | a YAMNet speech label no longer withholds or deletes an alert's audio | Only exclusion zones, speech the speech pipeline bars, retention rules and the audio opt-out do. The speech pipeline bars speech from denied zones and, with `speech_audio_retention_enabled` off (text only, the default), all speech its own detector hears; alert, candidate and random clips of that moment go. Without the speech pipeline no clip is lost to speech, and denied zones protect nothing: draw an exclusion zone where nothing may be recorded. |
| Omni scanner (0.3.0) | scans only a node's new audio, and starts straight after an outage | Trigger and omni delays are reported separately. |
| TensorFlow oneDNN (0.3.0) | **off** | Its generated code grew without limit. `TF_ENABLE_ONEDNN_OPTS=1` turns it back on. Memory per process is in `/api/v1/system/diagnostics`. |
| Outage records (0.3.0) | each audio gap over 2 s is stored with its length and cause | Kept 90 days. |
| Localization with wrong pairs (0.3.0) | `localization_tdoa_outlier_scale_seconds` = 0, off | No change. See `point_network_bakeoff.md`, "Outlier scale". |
| Retention (0.3.0) | works through the table in pages | `retention_policy_rows_per_cycle` 500, `snippet_orphan_sweep_interval_seconds` 3600. |

## New flags shipped off (decide later)

- `localization_height_constrained_enabled` (+ `_source_z_min_m`, `_z_max_m`, `_max_radial_std_fraction`, `_max_bearing_std_deg`): the three-point-node height-constrained solve (C2). Keep it off until 3-node radial coverage is calibrated (0.43 on E8). It needs nodes to state `position_std_m`.
- `localization_clock_pair_weighting_enabled`: SRP cross-node pairs weighted by clock variance (C3). It still needs a gate run with a simulated wrong step.
- `association_gate_scales_with_covariance_enabled`, `localization_bearing_cone_far_field_envelope_enabled` (C7): evaluate against the full ladder and the E6 long scenes.
- The direct-ingest trigger keys that were listed here are on by default since 2026-12-24; see the table above. mini250 no longer needs an override. The median-channel level also moves the impulse family's floor.

## After restarting

- [ ] `GET /api/v1/fusion/status` (ingest process) shows detections arriving and no localization fallback storm.
- [ ] `/settings/pipeline` shows none of the removed keys and shows the new clock-margin, clock-weighting and height-constrained keys.
- [ ] PATCH with a NaN or out-of-range value is rejected with 422 (A1). Restart-required keys say so in the PATCH response.
- [ ] A recording start → stop → visual download works. The first download takes a while.
- [ ] Watch `localization_cross_node_pairs_residual_gated_excluded_count` and `cross_node_pairs_untrusted_clock_excluded` on NTP nodes. Both are new or changed in meaning (C3).
- [ ] On the map, single-tetra far fixes now show as bearings, not points.

## Known open items found this round (not blockers)

See TODO.md. Highlights:
- Python direct detects nothing on the quick long-range ladder at default flags.
- The 0.5 s same-event window merges a second nearby call.
- A trill above the tetra band ceiling gives a reversed bearing.
- E8 radial/tangential shortfall on NTP sites.
- Drone flybys still make no track. C8 Doppler research says the cause is ambient capture plus the track-start rule.
- The range-matrix cell `10m-four_node_spread-ntp_timed-gps` is ~1-in-7 flaky (non-strict xfail).

## End-of-round verification (local main, 2026-12-12)

- Full pytest: 5267 passed. The only 2 failures are the known local `data/classifier_routing.json` ones. Cargo workspace is green.
- Range matrix: 11 strict pipeline gaps resolved (3 of 3 runs) and removed from `KNOWN_PIPELINE_GAPS`.
- Use-case gates (both backends): bird_chorus, drone_flyby and the long-range ladder all pass. E8 settings parity OK. Hot-path release gate: 20 passed.
- `python -m minimappr serve` smoke on both backends:
  - Health OK.
  - Removed keys are absent from config and `/settings/pipeline`; new keys are present.
  - NaN, `"nan"` and -1 PATCHes are rejected with 422.
  - Pipeline graph and recordings list return 200.
  - Rust sidecar reached ready.
  - No log errors.
