# Field app round 2, Phase D: the Python test harness

Phase D of the round-2 plan (call identity from onsets). It covers only the Python scripts in `scripts/field_app/`. No Rust or Kotlin was touched.

## What changed

| File | Change |
|---|---|
| `scripts/field_app/build_call_spacing_fixtures.py` (new) | Cuts one isolated call from each source by energy-envelope segmentation, builds the spacing sequences, and writes the WAVs plus `truth.json`. |
| `scripts/field_app/field_test_playlist.py` | New `call_spacing` source, read from `truth.json`. `PlayableCall` gains `expected_call_count`, `expected_call_onsets_s`, `expected_call_species` and `expected_call_label_ids`, so the playback log records them. |
| `scripts/field_app/play_test_calls.py` | Accepts `--sources call_spacing` (opt-in, not in the default set) and `--call-spacing-dir`. `--list` shows the call count. |
| `scripts/field_app/session_picture_parsing.py` | Parses the round-2 keys. All are optional. |
| `scripts/field_app/call_scoring.py` (new) | Per-clip call counts, bearings per call, and the onset-offset distribution. |
| `scripts/field_app/session_scoring.py` | `PlayedClip` gains the call-truth fields. Alternation clips accept either species. Bearings are assigned to clips by call onset when there is one. Adds the end-fire side check (`coarse_side`). |
| `scripts/field_app/couple_bearing_geometry.py` | New `classify_speaker_placement`: end-fire beyond A or B, broadside, or oblique. |
| `scripts/field_app/score_session.py` | Wires in the `calls` and `onset_offsets` report sections and the text output. Adds `--placement-tolerance-deg`. |
| `tests/test_field_app_call_scoring.py` (new), `tests/test_field_app_playlist.py` | Tests for the above. |
| `docs/field_mode_progress/app_skeleton_C.md` | The stale "not yet run on a real dump" item is struck through and updated. |

## How to run

```sh
PY=/Users/colincatlin/mambaforge/envs/minimappr/bin/python
$PY scripts/field_app/build_call_spacing_fixtures.py         # -> ~/.cache/minimappr/field_fixtures/call_spacing_v1/
$PY scripts/field_app/play_test_calls.py --sources call_spacing --list
$PY scripts/field_app/play_test_calls.py --sources call_spacing --gap-s 5 --volume 55
# or through the e2e flow, which shares the playlist flags:
#   two_phone_session_e2e.py --play-calls --sources call_spacing
$PY scripts/field_app/score_session.py --playlist-log L.jsonl --pulls P.jsonl \
    --phone-a-xy=0,0 --phone-b-xy=0.6,0 --speaker-xy=1.6,0     # '=' needed for negative values
```

## Fixtures (`call_spacing_v1`, not committed)

**Sources.** Both calls come from `tests/fixtures/field_audio/`:
- crow: `amcr_caw_xc682428.wav` 1.525–1.900 s, a single caw of 0.375 s;
- jay: `blja_call_xc935610.wav` 3.240–3.490 s, one note of 0.250 s.

**Segmentation.** All the thresholds are in `SegmentationConfig`:
- frame RMS is measured over 5 ms frames;
- the threshold is the 20th-percentile noise floor + 18 dB, but never lower than peak − 30 dB;
- runs separated by 50 ms or less are merged;
- a call must be 0.08–0.45 s long, with at least 0.1 s of quiet on each side;
- the cut keeps 20 ms before the onset and 50 ms after the call, with 5 ms / 30 ms fades.

**Why one jay note, not the whole jay call.** The jay's "jeer" is two notes 0.12 s apart, about 0.59 s in total. At a 0.7 s onset interval the gap *between* calls would be 0.115 s, the same as the gap *inside* a call, so the clip would read as 8 evenly spaced notes, not 4 calls. A single note keeps every interval unambiguous. It may classify less confidently than the full call; check the per-clip table on the bench.

**Clips.** There are 9 clips, each with 4 calls by default (`--calls-per-clip`):
- `amcr_x4_{0700,1200,1800,3000}ms.wav`;
- `blja_x4_…`, the same four intervals;
- `alt_amcr_blja_x4_1800ms.wav`, alternating crow and jay.

Each clip has 0.5 s of lead-in and 1.0 s of tail silence, so the onsets fall at 0.5 s + k·interval.

**`truth.json`.** For each clip it holds:
- `call_count`;
- `onset_offsets_s`, measured from the WAV start to the energy-threshold crossing;
- `onset_interval_s`;
- `call_species`;
- `silence_between_calls_s`.

It also holds the segmentation settings and each source call's position in its source file.

**Check.** An independent threshold scan of every built WAV finds the expected count with onset error ≤ 5 ms. In the alternation clip the 5 ms error comes from using the jay threshold on the crow frames. The pytest builds into `tmp_path` and repeats this check.

## Scoring added

**Calls.** This section appears only when a pull carries a `calls[]` key; otherwise the report says `calls: absent`.
- **Per phone:** calls are deduplicated by `(host_node_id, call_id)`, and the latest pull wins.
- **Assigning calls to clips:** each call goes to a clip by `onset_session_time` (point assignment, the same slack as for bearings).
- **Per clip:**
  - calls per phone, against `expected_call_count`;
  - `heard_by_role`: the calls whose `node_ids` include that phone;
  - bearings in the clip, and bearings per call.
- **Clips with truth onsets:** every call and bearing is assigned to its nearest expected onset, within half the shortest onset interval and never more than 0.75 s. Before that, the expected onsets are shifted by an estimated per-clip playback lag: the median residual to the nearest expected onset. afplay's start-up delay is not measured anywhere, and `mac_start_s` is logged before afplay starts. The report gives `per_expected_call`, `max_bearings_per_call` and the ≤ 1 target. A duplicate bearing on one physical call is caught even when the clip-level count looks fine.
- **`bearings_without_linked_call`:** bearings whose `call_id` no call lists as its `bearing_call_id`.

**Onset offsets.** The `onset_offsets` section is the distribution of the bearings' `first_detected_onset_offset_s`: count, min, max, mean, and p10/25/50/75/90. Phase A defines this value as the first detected onset minus (call onset − clip pre-onset), so it should cluster near 0.25 s.

**Coarse side** (`bearings.coarse_side`; needs the `--phone-*-xy` and `--speaker-xy` flags).
- **Placement.** Each bearing's speaker placement is classified from the taped geometry:
  - end-fire when the speaker is within 15° of the phone line, seen from the midpoint, and beyond that phone's end;
  - broadside when within 15° of the perpendicular;
  - otherwise oblique.
- **End-fire bearings:** the check counts `nearer_node` right, the sign of τ right, and both right. It reports `end_fire_side_ok`, or `[WRONG SIDE]` in the text.
- **Broadside bearings:** only the median reported cone is given. Accuracy is not scored.

## Verification

**Fixture builder.** Run for real; the output is as listed above.

**Real dump.** `data/field_phase1/20261127_skeleton_smoke_session/` is in this worktree (gitignored under `data/*`), not in the main repo.
- Re-scored with the new code, its `phones` and `clock` blocks are identical to the saved `*_score.json`.
- The output now ends with `calls: no pull carried a calls[] key (pre-round-2 picture)` and `first_detected_onset_offset_s: none reported (17 bearings without it)`.
- With a broadside geometry, all 17 bearings classify as broadside, with a median cone of 87.3°.

**Synthetic round-2 picture.** These are the pulls from `tests/test_field_app_call_scoring.py`, written to JSONL and run through the CLI.
- The crow clip counts 4 calls on the host and 3 on the joiner, with a lag of 0.16 s.
- The duplicate bearing on crow call 4 gives a maximum of 2 bearings per call, so the target is missed.
- The jay clip at 0.7 s shows 3 of 4 calls, as if the third call shared a window.
- The onset offset has a median of 0.255 s.
- The wrong-side end-fire bearing is flagged.

**pytest.** `pytest tests/test_field_app_*.py` gives 35 passed. The 6 new tests are in `test_field_app_call_scoring.py` and 1 in `test_field_app_playlist.py`.

## Contract notes and ambiguities

- **`bearings[]` and `detections[]`.** The plan's contract says `bearings[]` and `detections[]`, but the Kotlin writer emits `couple_bearings` and `recent_detections`. The parser accepts both spellings for each. Phase E should keep the existing Kotlin names.
- **Linking bearings to calls.** The parser joins on `calls[].bearing_call_id` == `couple_bearings[].call_id`. It does not assume that `call_id` == bearing `call_id`. If Phase A makes these the same id space, the join still works.
- **Timestamps.** `onset_session_time_ns`, `anchor_onset_session_time_ns` and `call_onset_session_time_ns` are also accepted as `_ms` or `_s`, and in camelCase, as all other times are.
- **"Gap" means onset-to-onset interval.** This is the quantity the window scheduler and the onset matcher see. The silence between calls is in the truth file.
- **Alternation clips** keep `expected_common_name` set to the first species. Species scoring accepts any species in `expected_call_species`, by label id when every species resolved to one, otherwise by name.
