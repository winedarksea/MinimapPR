# Field app usable — closeout and bench (2026-11-28)

Plan: "Field app: from test rig to a usable app" (Join / Host / Solo start flow, Wi-Fi + cloud-relay sessions,
Settings with the shared classifier chain, Live screen, packaging). Waves 1–4 landed on branch `field-app-usable`
(per-phase notes: `app_usable_{r1,m1,m2,k1,k2,u1,t1,r2,k3,k4,u2,u3,i1,i2,u4,w4}.md`).

## Contracts that changed (once)
- Protocol minor 3 → 4 (kind 36 `SessionSettings`, `available_classifier_model_ids` appended on JoinRequest and
  SessionMemberRecord). Phones on minor 3 cannot join minor 4 sessions (the join gate requires equal minors).
- `FIELD_FFI_SURFACE_VERSION` 5 → 6 (FieldRelayLink + relay HTTP bodies, session settings, chain FFI, tuning limits,
  entity horizontal position uncertainty, `set_chain_member_min_confidence`).
- Script contract: additive only — extras `transport`, `relay_url`, `join_code`, `models` (+ settings-carrying keys),
  dumpsys line `SESSION_ENTRY {json}`. FIELD_SERVICE / SYNC_STATUS / SESSION_PICTURE keep their meaning
  (SESSION_PICTURE `classifier.members` and entity `horizontal_position_uncertainty_m` are new keys).

## Gates
- **M2 YAMNet ONNX: GO.** The SavedModel exports with its log-mel front end in-graph (tf2onnx, opset 17, standard
  ops only); parity vs TF within 1e-4 scores / 2e-4 embeddings; drone-head decisions identical on 42 clips.
  yamnet.onnx (16.05 MB) and drone_head.onnx are bundled as APK assets with pinned SHA-256.
- YAMNet input conditioning follows the server's routed profile (32x cap, data/audio_processing.json), not the
  64x constant in yamnet.py; the drone head was trained at 32x.

## Device results (Pixel 7a only — the A03s and 3a were not attached)
- `am instrument` on the 7a, debug build: **13/13 instrumented tests pass** (smoke, chirp loopback, BirdNET x2,
  YAMNet + drone head x2, Start-flow Compose UI x5, accessibility x2). Needed Espresso 3.7 (Compose UI test 1.9.0
  brings 3.5, which fails every test on Android 16+).
- Per-model inference on the 7a (3 s window): YAMNet mean 74.9 ms (max 86), drone head 2.9 ms, YAMNet load 83 ms;
  crow fixture → YAMNet "Crow" 0.82, drone head "ambient". BirdNET mean 120 ms in a live solo run.
- **Release (R8) build on the 7a** (signed with the debug key for the test): launches, service runs, FFI/JNA/ORT
  load, solo listening classified laptop-played robin + crow fixtures (BirdNET). ORT logs a harmless
  `ORTTelemetry UnsatisfiedLinkError` warning (telemetry JNI symbol, no functional effect).
- **Cloud relay against local `wrangler dev`** (scripts/field_app/run_local_relay.sh, 7a as host over cellular
  path with relay_url extra): session created, join code issued (`hosting_cellular`, `relay_connected: true`,
  `transport_unsealed: false`), Invite card shows code + countdown; "New code" issues a new code then revokes the
  old one; Stop revokes the code. Joiners / wrong-code / 3-node checks need the other phones.
- Screenshots (dark + light) of Start, Join, Host, Settings, Live (solo, relay host) reviewed on the 7a.

## APK size
| build | size |
|---|---:|
| baseline debug (before, arm64) | 74.8 MB |
| release R8, arm64, incl. bundled YAMNet 16.05 MB + drone head | 60.6 MB |
ONNX Runtime is 34.2 MB of that; a slimmed ORT build is the next saving (out of scope). Jansi Windows DLLs
(~250 KB, from a transitive dependency) still ride along in the release APK.

## Remaining for the owner (needs phones / a person)
1. Attach the A03s and 3a (3a on Wi-Fi adb: `scripts/chirp_lab/adb_wifi.sh`), install the debug APK on all three,
   push BirdNET where missing (`field-app/scripts/push_birdnet_model.sh <serial>`).
2. Bench 4.1/4.2 by hand: host over Wi-Fi on the 7a, join from the other two in one tap, triangle sides
   0.50 ± 0.05 m; stop/rejoin a joiner (directions ↔ positions); scripted check:
   `scripts/chirp_lab/two_phone_session_e2e.py --all-joiners --tape-distance-m 0.50 --tolerance-m 0.05 --label triangle --duration-s 120`.
3. Bench 4.3 cellular: `scripts/field_app/run_local_relay.sh` then
   `scripts/field_app/relay_session_e2e.py --relay-url http://<lan-ip>:8787 --all-joiners --duration-s 120 --relay-restart-check`;
   confirm no cloud session appears in any Join list (by hand).
4. Bench 4.4: change chirp interval/schedule on the host, confirm joiners adopt (SYNC_STATUS notices
   `SESSION_SETTINGS_APPLIED`); choose Drones under "Sounds to report" and record per-model timing + thermal on the A03s.
5. Bench 4.5: clear models on one phone, in-app BirdNET download (DownloadManager on the Samsung A03s is the risk),
   hash check, classifier ready; confirm a pushed file is still accepted.
6. Bench 4.6/4.7: release build on the A03s and 3a (needs a real keystore in `field-app/keystore.properties`, or
   sign with the debug key as above); screenshots of every screen on the 720p A03s, light and dark
   (`scripts/field_app/phone_screenshots.py --all-joiners --screen <name>`).
7. `connectedDebugAndroidTest` (or `am instrument`) on the A03s and 3a.
8. Before distributing: drone-head training-data licence (HF `geronimobasso/drone-audio-detection-samples`);
   replace the hand-maintained library notice list in Settings > About with a generated one.

## Known open items (recorded, not fixed)
- A restarted relay host mints a new session key; joiners holding the old key fail authentication silently
  (only `authentication_failures` rises). Needs key persistence or re-negotiation.
- Split-brain SessionSettings epochs after host takeover can leave phones on different chirps (takeover is
  simulator-only today).
- One chirp round can use the old waveform between a host settings change and joiner adoption.
- Joiner code exchange has no Rust-side timeout (Kotlin bounds it at 30 s).
- Relay message cap (~3,600 clock-probe messages per joiner-hour vs 100,000) — revisit before deploy.
- Hot relay host cannot hand over (joiners cannot host), so no thermal relief.
- `FieldModelStore` has no `refresh()` on the interface; Settings does not re-scan after an adb push until the next run.
- `AndroidFieldSessionRunner.stop()` vs `startSession` race (pre-existing); model-store coroutines have no exception handler.
- iOS `MainViewController` shows a placeholder (no FieldAppServices on iOS); not compiled here (no full Xcode).
