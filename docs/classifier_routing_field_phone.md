# Classifier routing: the `field_phone` context

Companion to [classifier_routing.md](classifier_routing.md) (routing schema v1). `field_phone` is a fourth
context next to `detection_trigger`, `localized_render` and `omni_continuous`, used only by Field Mode phones.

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
    but are switched off until the user chooses a sound that needs them
    ("Sounds to report" on Start and in Settings).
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
