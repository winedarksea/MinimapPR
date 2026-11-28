# Field app usable — M1: classifier chain schema (Rust + Python)

Branch `field-app-usable-m1`. Plan row: Wave 1 "M1 Chain schema".

## What landed

### Python (server)
- `minimappr/classifiers/routing.py`: new context `field_phone` in
  `KNOWN_CONTEXTS` and `default_routing()`; `SERVER_CONTEXTS` names the three
  server-executed contexts. `ContextSpec` gains `member_min_confidence`
  (dict) and `disabled_members` (tuple). `routing_to_dict` writes them only
  when they are non-empty, so the existing document shape is unchanged.
- `minimappr/classifiers/routing_field_phone_context.py` (new; split out to
  keep routing.py from growing further): `CONTEXT_FIELD_PHONE`,
  `FIELD_PHONE_BACKENDS = {birdnet, yamnet, drone_head}`,
  `FIELD_PHONE_BIRDNET_MIN_CONFIDENCE = 0.25`, and
  `validate_context_member_switches`. Its rules:
  - Server contexts reject `member_min_confidence` and `disabled_members`,
    because the server would otherwise silently ignore them.
  - `field_phone` rejects `interval_seconds`, `window_seconds` and `min_rms`.
  - Every member `field_phone` reaches (its run list plus chains directly
    after a run member, which is the factory's one-level semantics) must be
    phone-runnable.
  - Both switch fields may name only reachable members.
- Default `field_phone`: run `[birdnet, yamnet]`,
  `member_min_confidence {birdnet: 0.25}`,
  `disabled_members [yamnet, drone_head]`. The server's BirdNET member stays
  at 0.40.
- `minimappr/core/pipeline_graph.py`: classifier member cards now come only
  from the three server contexts. The server never executes `field_phone`.
  This was the only change needed here. No Settings keys were added, so
  `config_groups.py` is unchanged.
- `apply_settings` needs no change. The kill switches strip `field_phone` run
  members and chains like any other context, and the stale switch entries
  that remain are harmless.

### Rust (`minimappr-core/src/classifier_chain/`, `pub mod classifier_chain;` in lib.rs)
| File | Role |
|---|---|
| `routing_document.rs` + `routing_document_serde.rs` | serde mirror of the schema v1, with routing.py's lenient reads: `x or default`, labels given as a string or a list, `score_weight` 0 read as 1.0 (Python quirk) |
| `routing_document_validation.rs` | `_parse_routing` and the field_phone rules ported one for one; normalizes ids, backends and labels the way Python does |
| `field_phone_chain.rs` + `field_phone_chain_defaults.rs` | `FieldPhoneClassifierChain`: defaults, toggles, members, enabled members |
| `classifier_model_registry.rs` | `FieldPhoneClassifierBackend`, model ids 3/4/5 (3 is reused from `field_classification::BIRDNET_V3_CLASSIFIER_MODEL_ID`), label spaces 0/1/2 |
| `session_label_id.rs` | `(space << 24) \| row` |
| `embedding_head_clip_decision.rs` | port of `DroneHeadClassifier` clip decision (frame vote + gates + negative-class resolution) |
| `bounded_rms_gain.rs` | port of `apply_bounded_rms_gain`; config default = the server's `yamnet` profile |
| `classifier_chain_error.rs` | one error enum (`ClassifierChainError`) |

## API for R2 (FFI) and I2 (runtime)
- `default_field_phone_classifier_chain_json() -> String`
- `FieldPhoneClassifierChain::from_json(&str) -> Result<_, ClassifierChainError>`.
  Accepts a phone chain or a full server routing document; either must
  contain `field_phone`. Errors: `MalformedJson`, `InvalidRoutingDocument { detail }`,
  `MissingFieldPhoneContext`.
- `set_chain_member_enabled_json(json, member_id, enabled) -> Result<String, _>`
  (and `chain.set_member_enabled`). An unknown id returns `UnknownChainMember`.
  Toggling flips only that member's own switch.
- `chain.members()` / `chain.enabled_members()` return `Vec<FieldPhoneChainMember>`:
  `member_id`, `backend`, `classifier_model_id`, `parent_member_id`,
  `input` (Audio/Embedding), `switched_on`, `enabled` (= switched on and, for
  a chain stage, its parent switched on), `min_confidence` (the field_phone
  override if set, else the member's own), `min_frame_fraction`,
  `ambient_margin`, `min_mean_confidence`, `keep_embeddings`,
  `preprocess_profile`. Order: each run member, followed by its chain stages.
- `chain.enabled_classifier_model_ids() -> Vec<u16>` (deduplicated, in chain
  order). Use it for `available`/enabled model lists on the wire.
- `member.embedding_head_clip_decision_config()` fills unset gates with
  DroneHeadClassifier's defaults (0.2 / 0 / 0).
- `session_label_id(model_id, row) -> Result<u32, _>` and
  `decode_session_label_id(id) -> Result<DecodedSessionLabelId { classifier_model_id, row }, _>`.
- `EmbeddingHeadLabelSet::resolve(labels, negative_label_from_metadata)` and
  `embedding_head_clip_decision(row_major_probs, &labels, &config) -> EmbeddingHeadClipDecision`.
  The decision carries `label` (`"unknown"` when nothing qualifies),
  `winner_label_index`, `confidence` (clip mean), `clip_max`, `clip_mean`,
  `frame_fractions` (None for the negative class) and `frame_count`.
- `apply_bounded_rms_gain(&mut [f32], &BoundedRmsGainConfig) -> BoundedRmsGainReport`.
  Use `BoundedRmsGainConfig::yamnet_server_profile()` (= `Default`):
  -20 dBFS target, 32x cap, 0.98 peak ceiling, mean-centre, boost-only. The
  drone head was trained at 32x (`preprocessing.max_input_gain` in its
  metadata). `YAMNET_MAX_INPUT_GAIN = 64` in yamnet.py applies only when no
  profile is bound. The server's default routing binds the `yamnet` profile,
  so 32x is what actually runs live.

## Shared fixture (`tests/fixtures/classifier_chain/`)
- `field_phone_chain_v1.json` is the phone default chain.
  - Rust checks that `default_field_phone_classifier_chain_json()` equals it
    as JSON values.
  - Python checks that it parses and that its `field_phone` context and member
    specs equal `default_routing()` (apart from `model_path`).
- `classifier_chain_decision_vectors_v1.json`:
  - Model ids and label-id cases.
  - 27 routing accept/reject cases. Both parsers must agree on each.
  - 13 frame-vote cases. They include the 2026-08-01 ambient-dominant clip, a
    minority burst with and without the ambient margin, the mean floor, ties, a
    legacy binary model, explicit negative-label metadata and a clamped
    fraction. Python produces them by running the real `DroneHeadClassifier`
    constructor and `classify_embedding` over a stub `onnxruntime`. Rust
    matches label, confidence and fractions bit for bit.
  - The `yamnet` gain profile and 7 gain cases. Python also asserts that the
    profile equals `data/audio_processing.json`.
- The fixture generator is not committed: it is a scratch script in the M1
  session scratchpad. The pytest re-derives every expected value from the
  live Python code, so a hand edit or a code drift fails the test.

## Tests
- `cargo test -p minimappr-core --lib classifier_chain`: 17 passed.
  Clippy is clean for the module.
- `tests/test_field_phone_classifier_chain_fixture.py`: 19 passed. Together with
  `test_classifier_routing.py`, `test_config_structured.py` and
  `test_birdnet_v3_label_migration.py`, 62 passed.
- Full-suite results: see the commit report.

## Deviations
- The plan said "routing.py (context only)". The field_phone validation lives
  in the new sibling module `routing_field_phone_context.py`, because
  routing.py was already 582 lines. `pipeline_graph.py` got a three-line
  change so that phone-only members don't render as server cards.
- The phone default chain JSON omits `model_path`, because the phone's model
  store (K1) resolves files per member.

## Needed from other phases / integration
- R2: wrap the API above in `classifier_chain_ffi.rs`, mapping
  `ClassifierChainError` to `FieldFfiError` with its `Display` text.
  `SessionClassifierMember` fields map directly from `FieldPhoneChainMember`:
  `classifier_model_id`, `min_confidence`, `min_frame_fraction`,
  `ambient_margin`, `min_mean_confidence`.
- I2: run YAMNet input through `apply_bounded_rms_gain` with the default config
  before inference. Run drone-head rows through `embedding_head_clip_decision`,
  using the labels from `drone_head.metadata.json` (`labels`,
  `negative_label`). Report labels with `session_label_id(model_id, row)`.
- M2: the ONNX YAMNet export must keep its log-mel input contract compatible
  with this conditioning: a 16 kHz mono f32 window, conditioned before the
  model.
