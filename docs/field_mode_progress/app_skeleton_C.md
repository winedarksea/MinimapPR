# App skeleton, Phase C: Mac playback test harness (2026-11-27)

Branch `field-app-skeleton`. Python standard library only; macOS (`afplay`, `osascript`) for real playback. Nothing here has run against phones yet: `SESSION_PICTURE` does not exist until Phase D. The scorer is written against the contract below and tested on synthetic data.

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
| `tests/test_field_app_{playlist,session_scoring,bearing_geometry}.py` | 22 unit tests |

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

## SESSION_PICTURE contract (what the parser expects; Phase D please conform)

One dumpsys line per phone: `SESSION_PICTURE <compact json>`, printed next to `SYNC_STATUS`. Keys are snake_case; camelCase is also accepted. Optional fields may be missing or null.

```json
{
  "self_node_id": 11,
  "session_time_ns": 123456789000,
  "nodes": [{"node_id": 11, "east_m": 0.0, "north_m": 0.0}, {"node_id": 22, "east_m": 1.52, "north_m": 0.0}],
  "entities": [{"...": "counted only"}],
  "couple_bearings": [{
    "node_a": 11, "node_b": 22,
    "tdoa_s": 0.00312, "tdoa_sigma_s": 0.00008, "baseline_m": 1.52,
    "cone_angle_rad": 0.71, "cone_sigma_rad": 0.06,
    "nearer_node": 22, "label_id": 11173,
    "session_time_ns": 123450000000
  }],
  "recent_detections": [{
    "node_id": 22, "label_id": 11173, "score": 0.83,
    "common_name": "American Robin", "scientific_name": "Turdus migratorius",
    "session_time_ns": 123449000000,
    "reported_session_time_ns": 123452100000,
    "classifier_latency_ms": 140.0
  }],
  "classifier": {"model_loaded": true, "windows_classified": 412, "windows_dropped": 3,
                 "latency_ms_last": 131.0, "latency_ms_mean": 142.5, "latency_ms_max": 388.0}
}
```

Required for scoring:
- top-level `session_time_ns`: session time when the picture was built. Without it the clock cannot be mapped (see below).
- `recent_detections[].node_id`, `label_id` (V3 row `ix`) and `session_time_ns`. This is the session time of the **first sample of the classified window**, so the window covers `[t, t + 3 s]`.
- `couple_bearings[].node_a`, `node_b` and `cone_angle_rad`.
- `self_node_id`, which maps each phone role to its node id. If it is missing, `SYNC_STATUS.node_id` from the same dump is used.

Optional:
- `reported_session_time_ns`: when the detection was emitted. It gives the detection delay after clip start.
- `classifier_latency_ms`, plus the `classifier` block. The block is also accepted as `SYNC_STATUS.shell.classifier`.
- `common_name` / `scientific_name`, used when `label_id` is missing.
- `couple_bearings[].session_time_ns`, which ties a bearing to a clip for the species check.
- `tdoa_*`, `baseline_m`, `cone_sigma_rad` and `nearer_node`, which add the TDOA / σ / nearer checks.

Session times are also accepted as `*_ms` or `*_s`. `recent_detections` may be a rolling list: the poller merges pulls and dedupes on `(node_id, label_id, common_name, session_time)`. Both phones' mirrored pictures merge the same way.

## Clock-offset method

Detections carry **session time**, which is the host's CLOCK_MONOTONIC (`System.nanoTime`, joiners slewed onto it by `SessionClockAlignment`). It has no epoch and pauses in deep sleep. So `adb shell date` (phone wall time) cannot place session times on the Mac clock.

Instead, each pull records the Mac `time.time()` immediately before and after the `adb shell dumpsys` call. The phone built the picture, stamped with `session_time_ns`, somewhere inside that bracket:

```
offset    = (mac_before + mac_after)/2 − session_time_at_snapshot     (mac = session + offset)
|error|  ≤ (mac_after − mac_before)/2
```

The narrowest bracket across all pulls wins; this is the lowest-RTT rule, because adb queueing only ever widens a bracket. The report shows the half-width and the spread across pulls; a large spread means the session clock stepped. Crystal drift (tens of ppm, roughly 10 ms over a 10-minute run) is negligible.

Matching assigns each detection window to the clip it overlaps most, after widening each clip by `--match-tolerance-s` (default 1 s) plus the clock half-width. With 4 s gaps and 3 s windows, a window can never overlap two clips.

`--offset-search-s` is an independent cross-check. It finds the offsets within ±N s that put the most detections on a clip of their own species, and reports the centre of that plateau. It is coarse, only good to about one window length, because every offset inside the tolerance plateau ties. `--use-refined-offset` applies it, for saved dumps with a bad manual offset.

## Angle conventions

The frame is local 2D in metres: x = east, y = north, any origin.

- **`tdoa_s` = arrival at A − arrival at B.** A source toward B's end reaches B first, so τ > 0.
- **`cone_angle_rad` θ ∈ [0, π]** is measured from the **A→B axis** to the direction from the baseline midpoint to the source:
  - 0 is end-fire beyond B;
  - π/2 is broadside;
  - π is end-fire beyond A.
  - Far-field, cos θ = c·τ/d.
- **Near field.** The scorer's primary truth is the midpoint direction. The report also gives the range-difference angle acos(Δr/d), the hyperbola-branch angle, and `implied_far_field_cone_deg` = acos(c·τ/d) computed from the reported τ and d. A large gap between that implied angle and the reported θ signals a sign or convention mismatch.
- **Mirror ambiguity.** θ defines two rays from the midpoint:
  - **left** is the axis rotated +θ (counter-clockwise, left of an observer standing at A facing B);
  - **right** is the axis rotated −θ.

  Both rays' angular errors are reported. `true_side` (left, right or on_axis within 0.5°) says which ray was correct, and `matched_ray` is the ray nearer the truth. `nearer_node_correct` checks `nearer_node` against the taped distances.
- **Phone mapping.** `--phone-a-xy` is the phone with role `--phone-a-role` (default host). Each bearing is scored about its own `node_a → node_b`, so a reversed pair order on the phone side is handled.
- **Speed of sound** is c = 331.3 + 0.606·T m/s, with `--temperature-c` defaulting to 20.

## Tests

`python -m pytest tests/test_field_app_playlist.py tests/test_field_app_session_scoring.py tests/test_field_app_bearing_geometry.py`: 22 passed.

What they cover:
- **Geometry:** broadside π/2 with τ = 0; end-fire toward B gives 0 with τ = +d/c and B nearer; end-fire toward A gives π; 45° far field, where the midpoint angle equals the hyperbola angle; 45° near field, where they differ by more than 5°; mirror-ray side selection; the TDOA, σ, nearer_node and implied-angle checks.
- **Clock and matching:** the narrowest bracket wins; per-phone top-1, any-rank, false, unmatched and ambience counts on a synthetic two-phone session; a deliberately wrong manual offset is recovered by the alignment search; a missing clock gives an error; a role swap.
- **Parser:** camelCase keys and ms times; dumpsys line extraction.
- **Playback:** the dry-run schedule, checked on a virtual clock with play and sleep stubbed to fail if called; filters, repeat and seeded shuffle; Bluefin CSV parsing; afplay truncation.

No audio was played during development. The only live macOS call was a read of the output volume with `osascript`.

## Open items

- **Phase D:** print `SESSION_PICTURE` per the contract above. The most important fields are top-level `session_time_ns` and the window-start `session_time_ns` on each detection.
- **Phase B:** where classifier latency and drop counts surface. The parser accepts a `classifier` block in the picture, or `SYNC_STATUS.shell.classifier`.
- **Phase A:** confirm the `tdoa_s` sign (A − B) and that `cone_angle_rad` is measured from the A→B axis. If the core uses the other convention, flip it in `session_picture_parsing.parse_couple_bearing`, which is the one place to change.
- The `push_birdnet_model.sh` interface is assumed to be `<serial>` with `$ADB` honoured.
- `devices.json` `session_roles.join` is still `pixel10proxl`. Use `--joiner-device sm_a037f` for the A03s, or change the default once the A03s is the standard joiner.
- Bluefin "expected" species are the server's v2.4 labels, so a miss on those clips may be the server's error, not the phone's.
- Mac speakers may roll off the high species (wtsp, chsp). Check per clip in the per-clip table.
- Long Bluefin clips (30 s) contain several calls and can produce several detections each; wrong-species detections inside a clip count as false detections even if another bird is audible in the clip.
