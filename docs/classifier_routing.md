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
  (`detection_trigger`, `localized_render`, `omni_continuous`; Field Mode
  phones add `field_phone`, see [classifier_routing_field_phone.md](classifier_routing_field_phone.md)). Every member in
  `run` executes on that context's audio — this is how BirdNET runs "always on",
  not chained behind YAMNet.

The shipped default leaves `detection_trigger` empty: it is the inexpensive
RMS/cooldown admission gate, not a model-inference context. YAMNet and BirdNET
run on `localized_render` (the beamformed track render); BirdNET and
`t3t4_alarm` run on `omni_continuous`. Operators can add YAMNet to `omni_continuous` in their
routing JSON when that trade-off is desired.

`omni_continuous` uses a normalized sum of each node's synchronized microphone
windows and RMS-gates that mix before inference. The default minimum RMS is
`0.001` (`MINIMAPPR_OMNI_SCAN_MIN_RMS`). A normalized sum preserves the gate's
amplitude scale while retaining the SNR benefit for coherent sources.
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
Both knobs are overridden at runtime by `MINIMAPPR_DRONE_HEAD_MIN_CONFIDENCE` /
`MINIMAPPR_DRONE_HEAD_MIN_FRAME_FRACTION` (the Settings values always win over
the JSON).
- **`triggers`**: side-effect hooks evaluated by `FusionNode`/the omni scanner,
  not inside classifiers. Currently only `speech_capture`, fired when a member's
  score map contains the given label above `min_confidence` (checked against
  the full scores map, not just the winning label, so a quieter "Speech" score
  under a louder top-1 still triggers capture).

Missing an **optional** backend (birdnet, moonshine) drops that member with one
INFO log. Missing a **required** backend (yamnet, or a drone-head model file on
a non-trimmed install) raises at startup with a remediation message.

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
Only the int8 artifacts are committed; float32/tflite/eval-report intermediates
are gitignored.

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
