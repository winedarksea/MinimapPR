# Classifier routing

Classification is driven by `data/classifier_routing.json` (schema `version: 1`),
loaded by `minimappr/classifiers/routing.py`. It replaces the old
`classifier_backend` setting and `data/model_chain.json` file (removed — startup
raises with a migration message if either is still present/set).

## Shape

```json
{
  "version": 1,
  "classifiers": { "<member_id>": { "backend": "...", ...backend kwargs } },
  "contexts": { "<context_name>": { "run": ["<member_id>", ...] } },
  "chains": [ { "id": "<member_id>", "after": "<member_id>", "input": "audio|embedding" } ],
  "triggers": [ { "id": "...", "on": "<member_id>", "action": "speech_capture", "labels": [...], "min_confidence": 0.5 } ]
}
```

- **`classifiers`**: named backend instances (`yamnet`, `birdnet`, `drone_head`, `stt`).
- **`contexts`**: which classifiers run, always, for a given audio context
  (`detection_trigger`, `localized_render`, `omni_continuous`,
  `continuous_clip`; Field Mode phones add `field_phone`, see [classifier_routing_field_phone.md](classifier_routing_field_phone.md)). Every member in
  `run` executes on that context's audio — this is how BirdNET runs "always on",
  not chained behind YAMNet.

The shipped default leaves `detection_trigger` empty: it is the inexpensive
RMS/cooldown admission gate, not a model-inference context. YAMNet and BirdNET
run on `localized_render` (the beamformed track render); BirdNET and
`t3t4_alarm` run on `omni_continuous`. Operators can add YAMNet to `omni_continuous` in their
routing JSON when that trade-off is desired.

`continuous_clip` classifies continuous-source clips (see
[Continuous-source clips](#continuous-source-clips-fast-drone-label)); the shipped
default runs YAMNet only, so the drone head rides it.

`omni_continuous` uses a normalized sum of each node's synchronized microphone
windows and RMS-gates that mix before inference. The default minimum RMS is
`0.001` (`MINIMAPPR_OMNI_SCAN_MIN_RMS`). A normalized sum preserves the gate's
amplitude scale while retaining the SNR benefit for coherent sources.
Audio is scanned once: a node that has sent nothing new is skipped, and around an
outage only the new part is scanned, in a clip of at least
`MINIMAPPR_OMNI_SCAN_SHORTEST_CLIP_SECONDS` (default `3.0`, capped at half the scan
interval and half the window). `t3t4_alarm` needs 12-15 s, so it still gets the whole
window, and reports an alarm only if new audio is part of it.

`t3t4_alarm` listens for tones between 2.7 and 4 kHz
(`MINIMAPPR_T3T4_TONE_BAND_LOW_HZ` / `_HIGH_HZ`) in three patterns, each of which must
repeat three times in the window (`MINIMAPPR_T3T4_MIN_REPEATS`). The server refuses to start
if the band's high edge is three times its low edge or more, which older versions accepted:
the detector needs a reference frequency below the band.

| Label | Signal | Pattern |
|---|---|---|
| `alarm_t3` | smoke and fire (NFPA 72, ISO 8201) | three 0.5 s pulses, 0.5 s apart, then 1.5 s off |
| `alarm_t4` | carbon monoxide (NFPA 72, UL 2034) | four 0.1 s pulses, 0.1 s apart, then 5 s off |
| `alarm_t4` | slow T4, known only from a patent | four 0.5 s pulses, 0.5 s apart, then 1.5 s off |

For the 0.5 s patterns the on/off threshold is a share of the pulse energy, never below the
noise floor bound (`MINIMAPPR_T3T4_PULSE_LEVEL_RATIO`, default `0.4`; a half and a quarter
of it are tried too), so an echo or a background that gets louder does not hide the pauses.
Three carbon monoxide groups span 12.3 s, so they always fit the 21 s window.
The four clearest pulsing tones in the band are checked, so an alarm is still heard beside up
to three other intermittent sounds, such as birds. In simulations a sound as loud as a 0.5 s
pattern hid it when less than 75 Hz away in pitch, and a 14-28 dB louder one when less than
150 Hz away.

Not detected: 520 Hz sounders; a carbon monoxide alarm after its first four minutes, when
the pause may grow to 60 s; an alarm of fewer than three full cycles within one window.

- **`chains`**: a stage attached after a parent member. `input: "embedding"`
  feeds the parent's per-frame YAMNet embeddings directly (no re-inference) —
  this is how the drone head rides YAMNet for free in every context where
  YAMNet is a `run` member. A chain stage only replaces the parent's label when
  it reports a real label (not `unknown`) at higher confidence; when it wins,
  `winner_member` carries the stage id so retention/provenance attribute to it.

The `drone_head` classifier entry additionally accepts `min_frame_fraction`
(default `0.2`): a positive class labels the clip only when at least that
fraction of embedding frames scores over `min_confidence`, and the reported
confidence is the clip-mean probability rather than the single-frame max. This
stops one noisy frame in a long render window from relabeling the whole clip.
The shipped `min_confidence` is `0.7`. Both knobs are overridden at runtime by `MINIMAPPR_DRONE_HEAD_MIN_CONFIDENCE` /
`MINIMAPPR_DRONE_HEAD_MIN_FRAME_FRACTION` (the Settings values always win over
the JSON).

`min_winning_frame_count` (shipped `2`, backend default `1`) is the short-clip
rule. The class must also win that many frames, capped at the clip's frame
count. YAMNet gives a 2 s clip only 4 frames (0.96 s patches every 0.48 s).
There, the 0.2 fraction lets a single frame label the clip. Long clips are
unchanged: a 30 s survey has 62 frames, and the fraction already asks for 13 of
them. A phone's 3 s window has 6 frames, where the fraction already asks for 2,
so phones are unchanged too. Override it with `drone_head_min_winning_frame_count`.
The table below shows the rule measured on `drone_dataset/wav`.
`python -m minimappr.sim.drone_head_short_clip_benchmark` prints it. The table
uses 400 short clips and 30 survey clips per set. The head was trained on this
data, so treat the numbers as optimistic. Drone sets show recall. Ambient sets
show the false-positive rate. `other` is coyote or any other positive class.

| Clip set (frames) | fraction only (k=1) | short-clip rule (k=2) |
|---|---|---|
| drone, 2 s (4) | 0.993 | 0.917 |
| ambient, 2 s (4) | drone 0.005, other 0.040 | drone 0.000, other 0.018 |
| drone in ambient 0 dB, 2 s | 0.395 | 0.165 |
| drone in ambient -6 dB, 2 s | 0.170 | 0.028 |
| drone in ambient -12 dB, 2 s | 0.065 | 0.003 |
| drone, 30 s survey (62) | 1.000 | 1.000 |
| ambient, 30 s survey | 0.000 | 0.000 |
| 6 s drone pass at 0 dB inside a 30 s survey | 0.000 | 0.000 |

A larger sample (3300 ambient clips) gave a drone false-positive rate of 0.8 %
with k=1 and 0.1 % with k=2. A continuous clip runs every 2 s while the cadence
is open, so k=1 would label about 14 false drones per open hour of ambient
noise. The rule costs recall on faint clips. Repeated clips over a pass win
some of it back. The survey cannot label a short pass at all, as the last row
shows.
- **`triggers`**: side-effect hooks evaluated by `FusionNode`/the omni scanner,
  not inside classifiers. Currently only `speech_capture`, fired when a member's
  score map contains the given label above `min_confidence` (checked against
  the full scores map, not just the winning label, so a quieter "Speech" score
  under a louder top-1 still triggers capture).

Missing an **optional** backend (birdnet, moonshine) drops that member with one
INFO log. Missing a **required** backend (yamnet, or a drone-head model file on
a non-trimmed install) raises at startup with a remediation message.

## Coyote score

BirdNET's location filter removes "Coyote", so its coyote peak is read before that filter
and stored with every clip it hears (`coyote_score` in the detection's features). BirdNET
already runs on localized renders and the omni path, so this costs no extra inference.

- **Label.** The drone head's `coyote` wins only from `coyote_label_min_score` (0.2) on.
  Below it the next label wins, and `coyote_label_rejected_confidence` records the head's
  confidence. Drone thresholds are not involved. When BirdNET is off or did not load, the
  head's label stands and the log warns once. Continuous clips run no BirdNET, so they
  give no coyote label while another path scores the same sound.
- **Alert.** `min_candidate_score` of a rule replaces its `min_confidence` for coyote calls
  that have a score. Only rules that name the label `coyote` accept it. A saved `coyote_alert` without this field is read with 0.2; the file is
  not rewritten. An explicit `null` turns it off.
- **Clips for review.** From `coyote_candidate_min_score` (0.05) on, the audio goes to the
  evidence store as `coyote_candidate`, whatever the label: the best 40 per night, noon to
  noon, for 180 days. Of clips less than `coyote_candidate_spacing_seconds` (60) apart
  only the best stays, so a call or a bout does not fill the night. Five random others are
  kept as `coyote_random_sample`, wind and silence included, to find what the score
  misses. At 2.9 MB per 30 s clip, 45 a night for 180 days are about 23 GB at most.
  Exclusion
  zones, speech barred by the speech pipeline, retention rules for coyotes and the global
  audio opt-out bar a candidate. A classifier's speech label bars no evidence clip, for
  alerts or for review.

The bars come from 70 labelled clips with only three real bouts. BirdNET 3 uses another
scale: check the bars again before switching.

## Clip kinds, score pooling and timed labels (use-case plan)

Every classification has a clip kind (`classifier_render.clip_kind` on the
sidecar manifest, `feature_summary["classifier_clip_kind"]` on a Python-direct
detection; contract: [localization_solve_contract.md](localization_solve_contract.md) section 13):

| Kind | Audio | Context | When |
|---|---|---|---|
| `survey` (or absent) | the scheduled long render (`classification_window_seconds`, 30 s every ~28 s per node) | `localized_render` | always; with event clips on it is a low-priority survey (Python direct keeps one per onset analysis window, `core/onset_survey_classification.py`) |
| `event` | the family's `classifier_clip_seconds`, starting `classifier_clip_pre_onset_seconds` before the event's onset (family policy wins; `null` = `classifier_event_clip_seconds` 3 s / `_pre_onset_seconds` 0.5 s) | `localized_render` | `classifier_event_clip_enabled` (default off), at most one per `classifier_event_clip_min_interval_seconds` per gate; an impulse solve always gets one (1 s, `max_over_frames`) while `localization_impulse_family_enabled` is on |
| `continuous` | 2 s trailing clip of a cadence solve | `continuous_clip` | `classifier_continuous_clip_enabled` (next section) |

An event clip repeats its event solve's `solve_id`, so its label binds to that
solve (sidecar `dsp_event_classifier_clip.rs` + the recent event-solve ledger;
Python `core/onset_cluster_classifier_clip.py`).

**Score pooling** (`classifier_score_pooling`, default `mean`; a family policy
may override it): `mean` averages scores over the clip (the old behaviour),
`max_over_frames` keeps each class's best frame (a 30 ms shot is not averaged
away), `per_segment` returns one timed row per classifier segment. The choice
reaches the models through a context scope (`classifiers/score_pooling.py`);
outside a scope a request is `mean` with no rows, byte-identical to before.
BirdNET emits per-3 s-segment rows (`classifiers/birdnet_segment_rows.py`),
YAMNet per-frame maxima. The composite merges member rows into time-ordered
`segment_rows` and `timed_labels` (one entry per contiguous run of a member's
label, `classifiers/composite_timed_labels.py`), so one render can carry
several birds, each with its own span. With `onset_attribution_enabled` the
rows are always requested and `core/time_bound_label_fanout.py` binds each
label to the onset-cluster solves inside its span (sidecar renders) or keeps
only the labels covering a cluster's onsets (Python direct).

**Species precedence**: when BirdNET names a species above its threshold, a
generic YAMNet bird/animal label ("Bird", "Chirp, tweet", "Animal", ...) does
not win over it, however confident
(`classifiers/composite_species_precedence.py`). Non-bird audio is unaffected:
BirdNET abstains there. Both ingest paths classify through this composite, so
there is no Rust mirror.

**Helper protocol v2** (sidecar to `sidecar_classifier_helper.py`;
`minimappr/sidecar_classifier_helper_protocol.py` +
`minimappr-ingest-sidecar/src/classifier_helper_protocol.rs`, fixture
`tests/fixtures/classifier_helper_protocol_cases.json`). Optional request
fields `protocol_version`, `score_pooling`, `include_segment_rows`,
`clip_kind`, `detector_family`, `clip_start_ns`; optional response fields
`protocol_version`, `score_pooling_applied`, `segment_rows` (times in seconds
from the clip's first sample). Negotiated per request: the helper answers v2
only to a v2 request, at `min(requested, supported)`, and the sidecar sends v2
fields only when it needs them, so a default request is byte-identical to v1.

**Sample encoding** (plan 4E, `classifier_render_f32le_enabled`, default off):
before its first non-pcm16le render on a helper process the sidecar sends
`{request_id, capabilities_query: true}`; the helper lists the encodings it
reads (`pcm16le`, `f32le`). A helper that answers with an error (pre-4E) is
treated as pcm16le-only. A request with `sample_encoding` other than pcm16le
carries its audio in `samples_b64` (twins
`sidecar_classifier_helper_sample_encoding.py` /
`classifier_helper_sample_encoding.rs`, fixture
`tests/fixtures/classifier_helper_sample_encoding_cases.json`). f32le doubles
the render's base64 size (7.7 MB per 30 s render vs 3.8 MB). Gate result:
`docs/use_case_gate_results.md`.

## Continuous-source clips (fast drone label)

A continuous-source cadence solve (plan 2D) updates a track every 0.5 s while a
sustained trigger is open. Without a clip, nothing classifies it, so a drone
track stays provisional until the 28 s survey render. Two flags turn the clips
on: `classifier_continuous_clip_enabled` (default off) and
`localization_continuous_source_cadence_enabled`. With both on, a rate-limited
cadence solve also sends a short clip with `clip_kind = continuous`:

- The clip is the continuous policy's `classifier_clip_seconds` (2 s). It ends
  at the end of the frame the cadence fired on, so its audio is already
  buffered and the label is not held back. Both ingest paths centre the
  cadence solve half the policy's `solve_window_seconds` (0.25 s) before that
  frame end, so the clip ends where the solve window ends.
- `classifier_continuous_clip_min_interval_seconds` (default 2 s) limits the
  rate to one clip per gate per interval. The helper sees one short clip per
  interval, not one per cadence solve.
- The clip repeats the cadence solve (same `solve_id`). Its label attaches to
  the track the cadence fix updated, which turns the track from provisional to
  labelled. A cadence fix never starts a track, and neither does its clip's
  label: if the fix reached no track, the label starts nothing (the
  continuous family's `may_start_track` is false). Exception: with
  `live_track_provisional_tracks_visible_enabled` a cadence fix may start a
  provisional (hidden, unlabelled) track, which its clip's label then reveals
  (`core/solve_track_start_policy.py`).
- The classifier helper (Rust sidecar) and Python direct ingest both run these
  clips through the `continuous_clip` context
  (`minimappr/classifiers/clip_kind_routing.py`). Survey renders and event
  clips keep `localized_render`. Contexts share member instances, so YAMNet
  loads once. A routing file without `continuous_clip` sends these clips to
  `localized_render`.

The clip rule is shared by `minimappr/core/continuous_classifier_clip.py` and
the sidecar's `dsp_continuous_classifier_clip.rs`. Both are checked against
`tests/fixtures/continuous_classifier_clip_cases.json`. `continuous_clip`
rejects `interval_seconds`, `window_seconds` and `min_rms`, because the cadence
schedules and sizes the clips.

## Kill switches

`Settings` fields strip members/chains/triggers from the loaded routing without
editing the JSON: `birdnet_enabled`, `drone_head_enabled`, `stt_enabled`,
`omni_scan_enabled`.

## Noise-floor texture gate

The bounded-RMS AGC lifts a window that holds only the node's noise floor by about 30 dB.
YAMNet then labels that hiss with high confidence ("Zipper (clothing)", "Fireworks"). The
gate flags a classified window when both of these hold:

- per-frame energy contrast < `classification_texture_gate_contrast_db` (default `8.0` dB)
- median spectral flatness > `classification_texture_gate_flatness_min` (default `0.2`)

Both metrics are level-invariant, so faint long-range events are not penalized for being
quiet. Steady tonal sources, such as a hovering drone, pass on flatness.

The gate ships **annotate-only** (`classification_texture_gate_confidence_factor = 1.0`). A
flagged result keeps its label and confidence. It gains `features["texture_gate"]`
(contrast, flatness, `gated`) and increments
`classification_drops_by_reason["texture_gate_flagged"]`, which counts what demotion would
suppress. The gate never drops a detection or rewrites a label.

To turn on demotion, first run `scripts/validate_texture_gate.py --dir data/snippets` over
recent detection snippets and confirm that no genuine detection is flagged. Then lower the
factor:

```bash
curl -X PATCH http://<server>:8080/api/v1/config \
  -H 'Content-Type: application/json' \
  -d '{"classification_texture_gate_confidence_factor": 0.25}'
```

The PATCH persists to `data/config.yml`, but the classification orchestrator reads the gate
values once, when the fusion node is built. Restart to apply them, even though the PATCH
response does not list these keys under `restart_required`. A demoted detection is still
persisted, below the alerting and default-UI confidence floors.
`classification_texture_gate_enabled` turns the gate off entirely.

## Classification queue admission

The classification lane is the pipeline bottleneck. When `classification_priority_enabled`
is on (the default), its queue orders work by significance bucket and runs the newest item
first inside a bucket. Significance combines track affinity, localization confidence,
capability tier, signal excess and corroboration. A full queue sheds its *least* significant
item, not the oldest. This changes which work survives an oversubscribed queue; it does not
make the stage faster. See `minimappr/core/classification_priority.py` for the scoring. All
`classification_priority_*` keys are PATCHable but take effect only after a restart.

## Power-user API

`GET /api/v1/classifier-routing` returns the canonical routing document along
with its configured path and source (`file` or `default`).

`PUT /api/v1/classifier-routing` accepts `{"routing": { ... }}` containing the
complete document. The server validates it with the same schema used at startup
and atomically replaces the configured file. Its successful response sets
`restart_required: true`: restart Fusion and the Rust classifier helper before
expecting the changed graph to run. Routing is deliberately not hot-reloaded so
model lifecycle work cannot interrupt the audio pipeline.

This API changes the routing document only. The PATCHable kill switches above
remain a separate operational override and may remove configured members,
chains, or triggers from the effective runtime graph.

## Migration from `classifier_backend` / `model_chain.json`

- `classifier_backend`, `model_chain_config_path`, and
  `resolved_classifier_backend()` are gone. Setting `MINIMAPPR_CLASSIFIER` in
  the environment now raises at `Settings.from_env()` with a migration message
  pointing here.
- If `data/model_chain.json` still exists on disk, one ERROR is logged at
  startup pointing at `classifier_routing.json` — it is otherwise ignored.
- Detection provenance (`classifier_backend_name` on `DetectionEvent` /
  `upsert_label`) is now the winning composite member id (`yamnet`, `birdnet`,
  `drone_head`) rather than a single global backend name.

## Training the drone head

`scripts/train_drone_head.py --wav-dir drone_dataset/wav --out-dir data/models`
embeds WAV examples with YAMNet, optionally adds promoted `data/training` WAV or
embedding examples, and writes an int8 QDQ ONNX model (`drone_head.onnx`) plus
`drone_head.metadata.json` (labels, thresholds, metrics, and retained per-label
training-frame counts). Augmentation, auto-balancing, and synthetic ambient
windows are the only class-balancing mechanisms; no inverse-frequency loss
weights are applied. Synthetic ambient intentionally increases ambient's
training influence to harden the detector against background false positives.
Reviewed site clips are few next to the downloaded data, so they get extra
augmented copies (`--promoted-aug-copies`) and serve as backgrounds for mixed
drone and coyote examples (`--site-mixes`, `minimappr/training/site_mixes.py`).
Only the int8 artifacts are committed; float32/tflite/eval-report intermediates
are gitignored.

## Speech capture / STT retention

Speech is off by default (`stt_enabled=false`). When enabled, a continuous
per-node VAD scanner cuts utterances in audio time and hands them to the
utterance pipeline (`core/speech_utterance_pipeline.py`): attribution (explicit
tier) -> zone capture policy (`core/speech_capture_policy.py`; a deny zone means
no STT call, no row, no file) -> extraction (`core/speech_extraction.py`) -> STT
-> `transcripts` row. Utterance audio is written to `data/speech/{id}.wav` only
when `speech_audio_retention_enabled` is on (default: text only). Rows older than
`transcript_retention_seconds` (default 1 week) are deleted by the cleanup
service's housekeeping cycle — this is a flat retention policy, not tiered like
detection/track data, since transcripts are privacy-sensitive by nature.

`GET /api/v1/transcripts?since_ns&limit`, `GET /api/v1/transcripts/{id}/audio`,
and a `{"type":"transcript",...}` WS push cover read access. A `help_me_alert`
rule (`scope: "transcript"`, `transcript_contains: ["help me"]`) fires a
critical alert; the wake-word→LLM path is a future consumer of the same
`SpeechUtterancePipeline.add_consumer()` seam.
