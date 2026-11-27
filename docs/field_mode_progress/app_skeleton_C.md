# App skeleton, Phase C: Mac playback test harness (2026-11-27)

Branch `field-app-skeleton`. Python standard library only; macOS (`afplay`, `osascript`) for real playback. Nothing here has run against phones yet. The scorer follows the Phase D SESSION_PICTURE line (`app_skeleton_D.md`) and is tested on synthetic data in that exact format.

## Files

| File | Role |
| --- | --- |
| `scripts/field_app/play_test_calls.py` | CLI: play the playlist, set/restore the Mac volume, write the JSONL playback log |
| `scripts/field_app/field_test_playlist.py` | Clip catalogue: fixtures `manifest.toml`, Bluefin `snippets.csv`, `tests/house_finch.wav`; filters, repeat, shuffle |
| `scripts/field_app/birdnet_v3_label_lookup.py` | V3 labels CSV (`ix` = `label_id`), name normalisation |
| `scripts/field_app/score_session.py` | CLI: pull/read pictures, map clocks, score, print the table or `--json` |
| `scripts/field_app/session_picture_parsing.py` | **The only module that knows the SESSION_PICTURE shape** |
| `scripts/field_app/session_picture_pulls.py` | adb dumpsys pulls with Mac time brackets, background poller |
| `scripts/field_app/session_clock_mapping.py` | Session time → Mac wall time |
| `scripts/field_app/session_scoring.py` | Detection/bearing ↔ clip matching and scores |
| `scripts/field_app/couple_bearing_geometry.py` | True cone angle, mirror rays, TDOA from taped positions |
| `scripts/field_app/field_app_flow.py` | Install, model push, screen wake, background playback (for the e2e script) |
| `scripts/chirp_lab/two_phone_session_e2e.py` | Gains opt-in app-flow flags; default behaviour is unchanged |
| `tests/test_field_app_{playlist,session_scoring,bearing_geometry,session_picture_contract}.py` | 28 unit tests |

## Usage

```bash
cd scripts/field_app
# See what would play: the catalogue with V3 label ids
python3 play_test_calls.py --list
# Schedule-only run on a virtual clock (no audio, volume untouched); writes the log
python3 play_test_calls.py --dry-run --sources fixtures
# Real bench run: fixtures + house finch, 40% volume, 5 s gaps, 3 repeats shuffled
python3 play_test_calls.py --sources fixtures,house_finch --volume 40 --gap-s 5 --repeat 3 --shuffle-seed 1 \
    --log ../../data/field_app/bench_playback.jsonl
# Bluefin snippets run up to 30 s; truncate them
python3 play_test_calls.py --sources bluefin --max-clip-s 8 --no-ambience

# While that plays (separate terminal): poll both phones into a pulls file
python3 score_session.py --playlist-log ../../data/field_app/bench_playback.jsonl \
    --pulls ../../data/field_app/bench_pulls.jsonl --watch-s 300 --joiner-device sm_a037f
# Re-score later, with taped geometry (metres, any local frame; phone A = host by default)
python3 score_session.py --playlist-log ../../data/field_app/bench_playback.jsonl --pulls ../../data/field_app/bench_pulls.jsonl \
    --phone-a-xy 0,0 --phone-b-xy 1.5,0 --speaker-xy 0.75,2.5 --offset-search-s 5 [--json | --json-out r.json]
# Saved dumpsys text (no Mac bracket): give the offset by hand
python3 score_session.py --playlist-log L.jsonl --raw-dump host=host.txt --raw-dump join=join.txt --clock-offset-s 1795790000.0

# Full flow: install, push model, wake, host on the 7a, join the A03s, play, score
cd ../chirp_lab
python3 two_phone_session_e2e.py --tape-distance-m 1.5 --joiner-device sm_a037f \
    --install-apk --push-model --wake-screens --play-calls --sources fixtures,house_finch --volume 40 \
    --phone-a-xy 0,0 --phone-b-xy 1.5,0 --speaker-xy 0.75,2.5
```

Playlist filters: `--sources`, `--only` (substring of file name or species; repeatable), `--no-ambience`, `--max-clips`, `--repeat`, `--shuffle-seed`, `--gap-s` (default 4 s), `--lead-in-s`, `--max-clip-s`, `--volume` (default 50), `--labels-csv`, `--bluefin-dir`.

The e2e flags:
- `--host-device` / `--joiner-device` override `devices.json` `session_roles`, which currently joins the Pixel 10 Pro XL.
- `--install-apk [PATH]` runs `adb install -r -g` with the debug APK by default.
- `--push-model` runs `field-app/scripts/push_birdnet_model.sh <serial>` with `ADB` exported. Phase B writes that script.
- `--wake-screens`.
- `--play-calls` starts playback once the joiner has joined and `--play-after-rounds` rounds (default 3) have completed. A poller pulls `SESSION_PICTURE` every 2 s into `<run_id>_pulls.jsonl`. After the last clip it keeps polling for `--settle-s` (default 10 s), then scores. The report goes to `<run_id>_score.json` and into `summary.json` under `scoring`. A scoring error, such as no picture, counts as a FAIL.

### Playback log (JSONL)
- The first line is `{"type": "playback_session", "mac_host", "started_mac_time_s", "volume_percent", "gap_s", "clip_count", "dry_run"}`.
- Then one line per clip: `{"type": "clip", "index", "file", "path", "source", "role" (bird|ambience), "duration_s", "played_duration_s", "mac_start_s", "mac_end_s", "expected_common_name", "expected_scientific_name", "expected_label_id", "label_source", "label_confidence", "volume_percent", "dry_run"}`.
- Mac times are `time.time()` taken just before and just after the blocking `afplay` call. afplay startup adds about 10–50 ms of lag, well inside the match tolerance.
- `label_source`:
  - `fixture_manifest`: human-checked ground truth.
  - `bluefin_server_birdnet_v24`: the server's own v2.4 BirdNET label, with `label_confidence` between 0.8 and 0.99. **This is not ground truth.**
  - `filename`: used for the house finch clip.
- All 29 bird clips (8 fixtures, house finch, 20 Bluefin) resolve to a V3 `label_id` through the labels CSV. The CSV is looked up in this order: `--labels-csv`, then `$MINIMAPPR_BIRDNET_V3_LABELS`, then `data/models/birdnet_v3/BirdNET+_V3.0_Global_12K_Labels.csv` in this checkout, then the same path in the main checkout behind the worktree. Without the CSV, `label_id` is null and names are matched instead.

## SESSION_PICTURE contract (as Phase D emits it)

`app_skeleton_D.md` and `FieldSessionPictureJson.kt` are authoritative; the parser follows them (review fixes 2026-11-27). One dumpsys line per phone: `SESSION_PICTURE <compact json>`, printed after `SYNC_STATUS`. Keys are snake_case (camelCase also accepted); null and missing fields read as `None`. Fields the scorer reads:

- top-level `self_node_id` (else `SYNC_STATUS.node_id`), `session_time_ns` (picture build time; required for the clock mapping), `host_node_id`.
- `recent_detections[]`: `node_id`, `local_sequence`, `label_id` (V3 row `ix`), `score`, `common_name` / `scientific_name` (used when `label_id` is null), `session_time_ns` = **first sample of the classified window**, so the window covers `[t, t + 3 s]`.
- `couple_bearings[]`: `call_id`, `node_a`, `node_b`, `tdoa_s`, `tdoa_sigma_s`, `baseline_m`, `cone_angle_rad`, `cone_sigma_rad`, `nearer_node`, `label_id`, `session_time_ns` = **call centre** (`centre_session_time_ns`), a point, not a window start.
- `classifier` (null on a phone without a model): `state`, `model_loaded`, `windows_accepted/classified/dropped/skipped_unavailable/failed`, `latency_ms_last/mean/max`. Also accepted as `SYNC_STATUS.shell.classifier`.
- `seam`: `stage1_triggers_opened`, `stage1_onsets`, `windows_announced`, `windows_on_duty`, `detections_reported`, `reports_rejected_not_in_session`. Reported per phone so "nothing triggered" (triggers 0) is distinguishable from "classified, nothing found" (windows on duty > 0, reports 0).

There is no per-detection latency or emit time on the wire, so the report has no detection-delay or per-detection latency columns; latency comes from the `classifier` block only.

**Deduplication.** Session times are recomputed on every pull from refitted clock models, and host and joiner can disagree by up to ~5 ms, so no time is part of an identity key. Detections dedupe on `(node_id, local_sequence)`; bearings on `(host_node_id, call_id)` (call ids are per host session). Pulls are merged in time order and a later copy replaces an earlier one, so the latest session time and score win. Both phones' mirrored pictures merge the same way.

## Clock-offset method

Detections carry **session time**, which is the host's CLOCK_MONOTONIC (`System.nanoTime`, joiners slewed onto it by `SessionClockAlignment`). It has no epoch and pauses in deep sleep. So `adb shell date` (phone wall time) cannot place session times on the Mac clock.

Instead, each pull records the Mac `time.time()` immediately before and after the `adb shell dumpsys` call. The phone built the picture, stamped with `session_time_ns`, somewhere inside that bracket:

```
offset    = (mac_before + mac_after)/2 − session_time_at_snapshot     (mac = session + offset)
|error|  ≤ (mac_after − mac_before)/2
```

The narrowest bracket across all pulls wins; this is the lowest-RTT rule, because adb queueing only ever widens a bracket. The report shows the half-width and the spread across pulls; a large spread means the session clock stepped. Crystal drift (tens of ppm, roughly 10 ms over a 10-minute run) is negligible.

Matching assigns each detection window to the clip it overlaps most, after widening each clip by `--match-tolerance-s` (default 1 s) plus the clock half-width. With 4 s gaps and 3 s windows, a window can never overlap two clips. A bearing's call-centre time is a point: it goes to the widened clip that contains it (nearest clip centre if two widened spans overlap), or to none.

`--offset-search-s` is an independent cross-check. It finds the offsets within ±N s that put the most detections on a clip of their own species, and reports the centre of that plateau. It is coarse, only good to about one window length, because every offset inside the tolerance plateau ties. `--use-refined-offset` applies it, for saved dumps with a bad manual offset.

## Angle conventions

The frame is local 2D in metres: x = east, y = north, any origin.

- **`tdoa_s` = arrival at A − arrival at B.** A source toward B's end reaches B first, so τ > 0.
- **`cone_angle_rad` θ ∈ [0, π]** is measured from the **A→B axis**:
  - 0 is end-fire beyond B;
  - π/2 is broadside;
  - π is end-fire beyond A.
  - The phone reports θ = acos(c·τ/d), the range-difference (hyperbola-asymptote) angle. Confirmed against `minimappr-core/src/mesh/couple_bearing.rs` (toward B → π/4 at 45°).
- **Headline truth = range-difference angle** acos((|S−A| − |S−B|)/d), the same quantity the phone estimates: `true_cone_deg`, `cone_error_deg`, `within_sigma`, `median_abs_cone_error_deg`. A perfect phone scores 0 here.
- **Secondary truth = midpoint direction** (what a user reading the ray on the plot experiences): `true_midpoint_cone_deg`, `midpoint_cone_error_deg`, `median_abs_midpoint_cone_error_deg`, the `mid°` column. At bench range (1.5 m baseline, speaker 1.5–2.5 m) the two differ by 1–5°; far field they converge. `implied_far_field_cone_deg` = acos(c·τ/d) from the reported τ and d; a large gap to the reported θ signals a sign or convention mismatch.
- **Mirror ambiguity.** θ defines two rays from the midpoint:
  - **left** is the axis rotated +θ (counter-clockwise, left of an observer standing at A facing B);
  - **right** is the axis rotated −θ.

  Both rays' angular errors are reported against the midpoint direction (the rays are drawn from the midpoint). `true_side` (left, right or on_axis within 0.5°) says which ray was correct, and `matched_ray` is the ray nearer the truth. `nearer_node_correct` checks `nearer_node` against the taped distances.
- **Phone mapping.** `--phone-a-xy` is the phone with role `--phone-a-role` (default host). Each bearing is scored about its own `node_a → node_b`, so a reversed pair order on the phone side is handled.
- **Speed of sound** is c = 331.3 + 0.606·T m/s, with `--temperature-c` defaulting to 20.

## Tests

`python -m pytest tests/test_field_app_*.py`: 28 passed (2026-11-27, after the review fixes).

What they cover:
- **Geometry:** broadside π/2 with τ = 0; end-fire toward B gives 0 with τ = +d/c and B nearer; end-fire toward A gives π; 45° far field, where the midpoint angle equals the hyperbola angle; 45° near field, where they differ by more than 5°; a perfect phone at bench range scores 0 against the range-difference truth (and passes a tight σ) while the midpoint error is 1–5°; mirror-ray side selection on both sides; the TDOA, σ, nearer_node and implied-angle checks.
- **Clock and matching:** the narrowest bracket wins; per-phone top-1, any-rank, false, unmatched and ambience counts on a synthetic two-phone session; a deliberately wrong manual offset is recovered by the alignment search; a missing clock gives an error; a role swap.
- **Parser:** camelCase keys and ms times; dumpsys line extraction; dedupe on `(node_id, local_sequence)` / `(host_node_id, call_id)` across pulls jittered by up to 5 ms, keeping the latest copy; bearing centre time assigned as a point (a centre 0.9 s past a clip end stays on that clip).
- **Contract:** `test_field_app_session_picture_contract.py` builds SESSION_PICTURE lines exactly as `FieldSessionPictureJson.kt` + `JsonObjectBuilder` write them (key order, compact separators, JVM `Double.toString` such as `2.5E-5`, explicit nulls, u32 node ids, null `classifier` on the joiner) and runs them through dumpsys extraction, parsing and `summarise_session` end to end, including the seam and classifier report lines.
- **Playback:** the dry-run schedule, checked on a virtual clock with play and sleep stubbed to fail if called; filters, repeat and seeded shuffle; Bluefin CSV parsing; afplay truncation.

No audio was played during development. The only live macOS call was a read of the output volume with `osascript`.

## Open items

- ~~Not yet run against a real phone dump.~~ Done: the scorer has run on a real two-phone dump, `data/field_phase1/20261127_skeleton_smoke_session/` (in this worktree, gitignored under `data/*`; 82 pulls, 20 detections, 17 couple bearings; its `*_score.json` is the output). Re-scored unchanged after the round-2 parser changes (`app_round2_D.md`).
- The `push_birdnet_model.sh` interface is assumed to be `<serial>` with `$ADB` honoured.
- `devices.json` `session_roles.join` is still `pixel10proxl`. Use `--joiner-device sm_a037f` for the A03s, or change the default once the A03s is the standard joiner.
- Bluefin "expected" species are the server's v2.4 labels, so a miss on those clips may be the server's error, not the phone's.
- Mac speakers may roll off the high species (wtsp, chsp). Check per clip in the per-clip table.
- Long Bluefin clips (30 s) contain several calls and can produce several detections each; wrong-species detections inside a clip count as false detections even if another bird is audible in the clip.
