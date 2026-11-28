# Field app usable — R1 relay contract (Rust)

Branch `field-app-usable-r1`. FFI surface **5 → 6**; protocol minor unchanged (R2 bumps it).

## What landed

- **Tunnel lane** (`minimappr-transport/src/tunnelled_envelope_lane.rs`): the sealed relay plaintext is
  the phone's ordinary LAN envelope, so `FieldMeshDevice::receive_envelope` is untouched. Plaintext =
  `[1][envelope]` (whole, control priority) or `[2][transfer_id u32][index u16][count u16][bytes]`
  (chunk). Chunks reuse `clip_chunking` (split + `ClipReassembler`) and the outbound scheduler (below
  control, abandoned when late, rewound after a reconnect, duplicates ignored). The chunk header has no
  node id (the authenticated relay sender is the only possible one) and no protocol-minor dependency.
- `RelayClientSession` gained `SealedPlaintextLane { FieldMessageFrames, TunnelledEnvelopes }`
  (`with_sealed_plaintext_lane`; `new` keeps the PWA's lane), `send_tunnelled_envelope`,
  `RelayClientEvent::TunnelledEnvelopeReceived`, `RelayClientError::WrongSealedPlaintextLane`. Its
  inbound half moved to `relay_client_session/relay_client_inbound.rs` (file was going past 500 lines).
- **`FieldRelayLink`** (`minimappr-ffi/src/relay_link.rs`, `relay_link_join_code.rs`, `relay_link_types.rs`):
  sans-IO, host mints the session key (OS CSPRNG), SPAKE2 join-code exchange via
  `join_code_exchange_over_relay`, relay peer id = node id (no provisional id: the app already has a
  random node id, so a joiner never reconnects after the exchange).
- **Relay HTTP bodies** (`relay_http_bodies.rs`): built/parsed from `minimappr_relay_wire::relay_http_api`,
  the same types `field-relay-worker/src/http_routes.rs` deserializes.
- `FieldDeviceSetup` / `FieldDeviceNotice` moved to `mesh_device_setup.rs` (re-exported from
  `mesh_device`, Kotlin package unchanged). New `FieldSessionTransport { LocalNetwork, CloudRelay }`.
  Relay → host policy `(OnlineOnly, Unconstrained)`, LAN → `(LocalOnly, NoSignal)`;
  `FieldSyncStatus.transport_unsealed` is true only on LAN.
- `FieldFfiError::RelayLink { detail }`.

## Public API (FFI v6)

Setup: `FieldDeviceSetup.transport: Option<FieldSessionTransport>` (default `None` = `LocalNetwork`).
**Deviation:** the plan says a plain enum field defaulting to `LocalNetwork`; UniFFI 0.29 record defaults
cannot name an enum variant (only literals / `None` / `[]`), so the field is an `Option` to keep every
existing Kotlin construction site compiling. Integrators pass `transport = FieldSessionTransport.CLOUD_RELAY`.

Free functions (all return `FieldRelayHttpRequest { method, path, bearer_token, json_body }` or parse
`(status_code: u16, body: String)`; non-2xx → `RelayLink { detail: "relay HTTP <status>: <worker error>" }`):

| Function | Worker route |
|---|---|
| `relay_health_request()` | `GET /v1/health` (200 "ok") |
| `relay_create_session_request(session_id, issue_join_code)` / `relay_parse_create_session_response` → `FieldRelaySessionRegistration { relay_session_name, host_token, node_token, viewer_token, session_expires_at_unix_ms, join_code: Option<FieldIssuedJoinCodeLookup> }` | `POST /v1/sessions` |
| `relay_issue_join_code_request(relay_session_name, host_token)` / `relay_parse_issued_join_code_response` → `FieldIssuedJoinCodeLookup { lookup_code, expires_at_unix_ms }` | `POST /v1/sessions/{name}/join-codes` (Bearer) |
| `relay_revoke_join_code_request(lookup_code, host_token)` (extra; expect 204) | `DELETE /v1/join-codes/{lookup}` |
| `relay_resolve_join_code_request(typed_join_code)` (lookup half only, role `node`) / `relay_parse_resolve_join_code_response` → `FieldResolvedJoinCode { relay_session_name, field_session_id (16 bytes), role_token }` | `POST /v1/join` (404 unknown, 410 expired, 429 budget spent) |
| `relay_connect_path_and_query(relay_session_name, role_token, FieldRelayConnectParameters)` | `GET /v1/relay/{name}/connect?peer=&token=[&resume=]` (swap `http(s)` → `ws(s)` on the base URL) |
| `normalize_typed_join_code(typed)` → `"K7QX-731904"` | — |
| `default_field_relay_link_tuning()` → `FieldRelayLinkTuning` | — |

`FieldRelayLink`:
- `new_host(local_node_id, session_id, tuning, initial_sender_sequence)`;
  `new_joiner(local_node_id, session_id, typed_join_code, tuning, initial_sender_sequence)`.
  `initial_sender_sequence` must exceed anything this node id sent earlier in the session: pass wall-clock ms.
- `host_install_join_code(lookup_code, expires_at_unix_ms) -> FieldHostJoinCode { display_text, lookup_code, expires_at_unix_ms, maximum_failed_attempts }`
  (replaces any earlier code and resets its attempt count).
- `joiner_retry_join_code(typed_join_code) -> Vec<Event>` (extra: a corrected code on the same socket).
- `connect_parameters() -> FieldRelayConnectParameters { peer_id, resume_token }`, `reconnect_due(now_ms)`,
  `on_socket_opened()`, `on_socket_closed(now_ms) -> Vec<Event>`, `on_text_frame(text) -> Vec<Event>`,
  `on_binary_frame(frame, now_ms) -> Vec<Event>`, `queue_envelope(recipient_node_id: Option<u32>, envelope, is_bulk_traffic, now_ms) -> Result<()>`,
  `poll_transmit(now_ms) -> Result<Option<Vec<u8>>>`, `status() -> FieldRelayLinkStatus`.
- `FieldRelayLinkEvent`: `Connected { resumed, host_present }`, `Disconnected { reconnect_at_ms }`,
  `LinkReadyChanged { ready }`, `EnvelopeReceived { envelope }`, `PeerJoined { peer_id }`, `PeerLeft { peer_id }`,
  `JoinCodeExchangeStarted`, `JoinCodeAccepted`, `JoinCodeRejected { remaining_attempts }` (always `None`: the
  remaining-attempts byte was on the plan's cut list), `HostJoinAttemptFailed { failed_attempts, maximum_failed_attempts }`,
  `HostJoinCodeExhausted`, `HostAdmittedJoinerByCode { peer_id }`, `FrameRejectedByRelay { reason }` (snake_case name).
  `PeerJoined`/`PeerLeft` carry `peer_id` (additive to the appendix).

## How the shell drives it (for K3 / I1)

All link calls are cheap and thread-safe (one mutex); never call them while holding the device lock.

**Host**
1. Generate the session id as today. `FieldMeshDevice::new(setup with transport = CLOUD_RELAY, ..)`.
2. `link = FieldRelayLink.newHost(nodeId, sessionId, defaultFieldRelayLinkTuning(), wallClockMs)`.
3. HTTP `relayCreateSessionRequest(sessionId, issueJoinCode = true)` → `relayParseCreateSessionResponse`.
   Keep `relaySessionName` + `hostToken`. `link.hostInstallJoinCode(joinCode.lookupCode, joinCode.expiresAtUnixMs)`
   → show `displayText`.
4. Connect: `ws(s)://base + relayConnectPathAndQuery(relaySessionName, hostToken, link.connectParameters())`.
5. On `HostJoinCodeExhausted` (or code expiry): `relayRevokeJoinCodeRequest`, `relayIssueJoinCodeRequest`,
   `hostInstallJoinCode(newLookup, ..)`, show the new code.

**Joiner**
1. `normalizeTypedJoinCode(typed)` (rejects malformed codes offline).
2. HTTP `relayResolveJoinCodeRequest(typed)` → `relayParseResolveJoinCodeResponse` → `relaySessionName`,
   `fieldSessionId`, `roleToken`. Create the device with `sessionId = fieldSessionId`, `transport = CLOUD_RELAY`.
3. `link = FieldRelayLink.newJoiner(nodeId, fieldSessionId, typed, tuning, wallClockMs)`; connect with `roleToken`.
4. Wait for `JoinCodeAccepted` + `LinkReadyChanged(true)` before starting audio. `JoinCodeRejected` = wrong
   code: stop or call `joinerRetryJoinCode(corrected)`; never loop automatically.

**Socket loop (both roles)**
- Upgrade OK → `onSocketOpened()`. Every text frame → `onTextFrame`, binary → `onBinaryFrame(bytes, nowMs)`.
  Close / error / refused upgrade → `onSocketClosed(nowMs)`; then poll `reconnectDue(nowMs)` (or schedule at
  `Disconnected.reconnectAtMs`) and reconnect with a fresh `relayConnectPathAndQuery(.., link.connectParameters())`
  (it carries the rotated resume token; without it the relay answers 409 for a bound peer id).
- After every input and every device action batch, write `pollTransmit(nowMs)` frames one at a time until `null`
  (ask for the next only after the previous write completes, so control frames overtake chunks).
- Event order from one welcome: `Connected` → (joiner, no key yet) `JoinCodeExchangeStarted` → later
  `JoinCodeAccepted` → `LinkReadyChanged(true)`. A resume with the key: `Connected(resumed = true)` →
  `LinkReadyChanged(true)`. A drop: `Disconnected` → `LinkReadyChanged(false)`. `LinkReadyChanged` is always last
  in a batch.

**Device glue**
- `FieldDeviceAction.SendEnvelope(recipient, envelope, bulk)` → `link.queueEnvelope(recipient, envelope, bulk, nowMs)`
  (an error = queue backpressure or a foreign envelope: count and drop, like the LAN's queue-full path).
  Envelopes while the link is not ready are dropped and counted (`envelopesDroppedLinkNotReady`).
- `EnvelopeReceived(envelope)` → `device.receiveEnvelope(localNs, envelope)`.
- `LinkReadyChanged(ready)` → `device.setTransportLinkUp(localNs, ready)` (joiner; harmless on host).
- Topology is the LAN star: a joiner's `recipient = null` goes to the host only; the host's goes to everyone.
- The link checks the envelope's inner sender against the sealed relay sender (drops mismatches), and that
  queued envelopes carry this link's node id.

## Tests

- `cargo test --workspace`: 923 passed, 0 failed (56 test binaries).
- `cargo test -p minimappr-mesh-sim --test pr_seeds`: 27 passed.
- `cargo check -p minimappr-ffi --target aarch64-linux-android`: clean.
- `cargo check -p minimappr-transport --no-default-features --features web-websocket --target wasm32-unknown-unknown`
  and `minimappr-frontend` `cargo check --target wasm32-unknown-unknown`: clean (new match arm).
- `:shared:jvmTest`: regenerated bindings compile against every Kotlin caller (the `FieldDeviceSetup`
  construction in `FieldSessionIdentity.kt` is untouched thanks to the defaulted field); 66 tests, 1 failed:
  `MinimapprFfiBindingsTest.surfaceVersionMatchesTheShellExpectation` (expects 5, see below).
- New `minimappr-ffi/tests/relay_link_session.rs` (4) with `tests/relay_link_support/mod.rs` (in-memory Durable
  Object: welcome/peer notices, `decide_relay_delivery`, session caps incl. the 64 KiB frame cap, resume tokens):
  three real `FieldMeshDevice`s (host + 2 code joiners) join one sealed session, clock-align over the relay and
  show all three nodes in every picture, `transport_unsealed == false`, no relay frame body looks unsealed;
  100 KB bulk envelopes both ways chunk past the frame cap and reassemble (control overtakes); five wrong codes
  → `HostJoinAttemptFailed` 1..5 + `HostJoinCodeExhausted`, right secret refused after, re-issued code admits;
  joiner drop resumes with its key (no new exchange), host drop/rejoin toggles joiner readiness.
- New `minimappr-transport/tests/tunnelled_envelope_lane_loopback.rs` (3) + unit tests in the lane,
  `relay_http_bodies` (4) and `relay_link` (2).

## Needed from other phases / integration

- **Kotlin (K3/I1):** `field-app/shared/src/commonTest/.../MinimapprFfiBindingsTest.kt:20`
  `expectedSurfaceVersion = 5u` must become `6u` (the only jvmTest failure this phase causes).
- `minimappr-ffi/src/sync_status.rs:102` doc comment "Always true in this pass" on `transport_unsealed` is now
  stale (true only on LAN); not an owned file.
- Files touched outside the owned list, because the change could not compile otherwise:
  `minimappr-ffi/Cargo.toml` (deps: `minimappr-transport` without default features, `minimappr-relay-wire`,
  `rand_core` + getrandom, `serde`, `serde_json`), `minimappr-ffi/src/error.rs` (the appendix's `RelayLink`
  variant), `minimappr-ffi/tests/support/two_phone_session.rs` (`transport: None` in the struct literal),
  new `minimappr-transport/tests/tunnelled_envelope_lane_loopback.rs`.
- R2: `mesh_device.rs` is now 430 lines; the setup types live in `mesh_device_setup.rs` (add
  `available_classifier_model_ids` there).
- Open: a joiner's in-flight SPAKE2 attempt has no timeout of its own; if the host's reply is lost while the
  socket stays up it stalls until the next reconnect. Relay message cap (plan risk) unchanged.
