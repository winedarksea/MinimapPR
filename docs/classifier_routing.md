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
  (`detection_trigger`, `localized_render`, `omni_continuous`; plus the
  phone-only `field_phone`, see below). Every member in
  `run` executes on that context's audio — this is how BirdNET runs "always on",
  not chained behind YAMNet.

The shipped default leaves `detection_trigger` empty: it is the inexpensive
RMS/cooldown admission gate, not a model-inference context. YAMNet and BirdNET
run on `localized_render` (the beamformed track render); BirdNET also runs on
`omni_continuous`. Operators can add YAMNet to `omni_continuous` in their
routing JSON when that trade-off is desired.

`omni_continuous` uses a normalized sum of each node's synchronized microphone
windows and RMS-gates that mix before inference. The default minimum RMS is
`0.001` (`MINIMAPPR_OMNI_SCAN_MIN_RMS`). A normalized sum preserves the gate's
amplitude scale while retaining the SNR benefit for coherent sources.
- **`chains`**: a stage attached after a parent member. `input: "embedding"`
  feeds the parent's per-frame YAMNet embeddings directly (no re-inference) —
  this is how the drone head rides YAMNet for free in every context where
  YAMNet is a `run` member.
- **`triggers`**: side-effect hooks evaluated by `FusionNode`/the omni scanner,
  not inside classifiers. Currently only `speech_capture`, fired when a member's
  score map contains the given label above `min_confidence` (checked against
  the full scores map, not just the winning label, so a quieter "Speech" score
  under a louder top-1 still triggers capture).

## `field_phone` context (Field Mode phones)

`field_phone` is the classifier chain Field Mode phones run on-device. The
server validates and serves it with the rest of the document but never
executes it, and it adds no cards to `/settings/pipeline`. That is what lets the
phone's BirdNET threshold (0.25, `FIELD_PHONE_BIRDNET_MIN_CONFIDENCE`) differ
from the server's (0.40). Phones score short 3 s windows and the host's
cross-phone call matcher checks them again.

```json
"field_phone": {
  "run": ["birdnet", "yamnet"],
  "member_min_confidence": { "birdnet": 0.25 },
  "disabled_members": ["yamnet", "drone_head"]
}
```

- Two context fields are allowed **only** in `field_phone`. A server context
  that uses them is rejected, because the server factory would silently ignore them:
  - `member_min_confidence` replaces the member's own `min_confidence` in this
    context.
  - `disabled_members` lists run members or chain ids that stay configured
    but are switched off until the user turns them on in the phone's Settings.
    A chain stage runs only when it and its parent are both switched on, so
    turning YAMNet off also stops the drone head.
- `field_phone` may reach (through `run` plus chains directly after a run
  member) only phone-runnable backends: `birdnet`, `yamnet` and `drone_head`
  (`FIELD_PHONE_BACKENDS`). `interval_seconds`, `window_seconds` and `min_rms`
  are rejected there, because the phone's Stage-1 trigger schedules its windows.
  Triggers are never evaluated on a phone.
- The phone's default chain is in
  `tests/fixtures/classifier_chain/field_phone_chain_v1.json`. It holds the
  server's member specs for the three backends (model paths left out, because
  the phone's model store resolves files) and the context above.
- `minimappr-core/src/classifier_chain/` mirrors this schema and its
  validation in Rust. It also holds the wire model ids (3 BirdNET+ V3,
  4 YAMNet, 5 drone head) and session label ids `(label_space << 24) | row`.
  BirdNET is space 0, so BirdNET label ids are unchanged; YAMNet is space 1
  and the drone head space 2.
- It also ports the drone head's clip frame vote and YAMNet's bounded RMS
  input gain (the server's `yamnet` audio-processing profile: -20 dBFS
  target, 32x cap, 0.98 peak). The rules above, the frame vote and the gain
  are pinned from both languages by the shared vectors in
  `tests/fixtures/classifier_chain/classifier_chain_decision_vectors_v1.json`
  (`tests/test_field_phone_classifier_chain_fixture.py` and the Rust
  `classifier_chain_fixture_tests`).

Missing an **optional** backend (birdnet, moonshine) drops that member with one
INFO log. Missing a **required** backend (yamnet, or a drone-head model file on
a non-trimmed install) raises at startup with a remediation message.

## Kill switches

`Settings` fields strip members/chains/triggers from the loaded routing without
editing the JSON: `birdnet_enabled`, `drone_head_enabled`, `stt_enabled`,
`omni_scan_enabled`.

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

`scripts/train_drone_head.py --dataset-dir drone_dataset --out-dir data/models`
trains on `drone_dataset/{drone,no_drone}/*.tfdata` (YAMNet embedding frames)
plus any promoted `data/training/{id}.npy` examples, and writes an int8 QDQ
ONNX model (`drone_head.onnx`) + `drone_head.metadata.json` (labels, alert/detect
thresholds, metrics). Only the int8 artifacts are committed; float32/tflite/
eval-report intermediates are gitignored.

## Speech capture / STT retention

Moonshine (ONNX) transcribes utterances captured by `SpeechCaptureManager`
whenever a routing `speech_capture` trigger fires. Each utterance is written to
`data/speech/{id}.wav` plus a `transcripts` DB row (pre-roll + continuation,
capped by `stt_max_utterance_seconds`). Rows and audio older than
`transcript_retention_seconds` (default 1 week) are deleted by the cleanup
service's housekeeping cycle — this is a flat retention policy, not tiered like
detection/track data, since transcripts are privacy-sensitive by nature.

`GET /api/v1/transcripts?since_ns&limit`, `GET /api/v1/transcripts/{id}/audio`,
and a `{"type":"transcript",...}` WS push cover read access. A `help_me_alert`
rule (`scope: "transcript"`, `transcript_contains: ["help me"]`) fires a
critical alert; the wake-word→LLM path is a future consumer of the same
`SpeechCaptureManager.add_consumer()` seam.
