# Field app usable — K3 relay transport (Kotlin)

Branch `field-app-usable-k3`. Kotlin-only; no FFI, catalog or non-owned file changes.

## What landed

All in `field-app/shared/src/jvmCommonMain/kotlin/com/minimappr/field/transport/`:

| File | Responsibility |
|---|---|
| `RelayHttpApiClient.kt` | Executes Rust-built `FieldRelayHttpRequest`s over Ktor (bearer, JSON body, timeout) and hands `(status, body)` to the `relayParse*` functions. `isHealthy()`, `createSession`, `issueJoinCode`, `revokeJoinCode` (404 = already gone), `resolveJoinCode` (offline `normalizeTypedJoinCode` check first). |
| `KtorRelaySessionTransport.kt` | One WebSocket to the Worker driving `FieldRelayLink`: connect URL from `relayConnectPathAndQuery(.., link.connectParameters())` on every (re)connect, `onSocketOpened` / `onTextFrame` / `onBinaryFrame` / `onSocketClosed`, a writer coroutine draining `pollTransmit` one frame at a time (woken by every input / `send`, plus an idle wake for time-driven link work), reconnect when `reconnectDue`. Implements `FieldLanTransport`. |
| `RelayHostJoinCodeController.kt` | `install(issued)` → `hostInstallJoinCode`; `display: StateFlow<RelayHostJoinCodeDisplay?>` (text, lookup, expiry, failed attempts, max, exhausted) updated from `HostJoinAttemptFailed` / `HostJoinCodeExhausted`; `reissue()` = revoke old lookup → issue → install; `retire()`. |
| `RelaySessionOpener.kt` | The two entry flows (`openHost`, `resolveJoinCode` + `openJoiner`) and `RelayHostSession` (transport + join codes + its API HTTP client). |
| `RelaySessionEntryFailure.kt` | Typed pre-audio failures + `RelaySessionEntryException`. |
| `RelayTransportState.kt` | `RelayTransportState`, `RelayJoinerAdmission`, `RelayHostJoinCodeDisplay`. |
| `RelayTransportConfiguration.kt` | Shell pacing knobs (link knobs stay in Rust `FieldRelayLinkTuning`). |
| `RelayBaseUrl.kt` | Origin parsing; `http(s)` → `ws(s)` for the upgrade. |

HTTP engines: reuses `createAndroidWebSocketHttpClient` (OkHttp) / `createJvmWebSocketHttpClient` (CIO) as the
`httpClientFactory`; the same client type serves the API calls (no new dependency).

## Public API for I1 / K4

```kotlin
val opener = RelaySessionOpener(RelayBaseUrl.parse(relayUrl), { createAndroidWebSocketHttpClient(cfg) }, scope)

// Host
val hosted: RelayHostSession = opener.openHost(identity.nodeId, identity.sessionId) // device setup: transport = CLOUD_RELAY
hosted.joinCodes.display          // StateFlow<RelayHostJoinCodeDisplay?> -> HostJoinCodeDisplay / SESSION_ENTRY
hosted.joinCodes.reissue()        // "new code" (SessionEntryActions.reissueJoinCode)
FieldSessionController(..., transport = hosted.transport, ...)   // start() attaches the listener and connects
hosted.retireJoinCodeAndClose()   // session end (or close())

// Joiner
val resolved = opener.resolveJoinCode(typed)                 // throws RelaySessionEntryException
val identity = FieldSessionIdentity.newJoiner(resolved.fieldSessionId)
val transport = opener.openJoiner(identity.nodeId, resolved, typed)
transport.connect()
transport.awaitJoinerAdmission()   // JoinCodeRejectedByHost / JoinCodeExchangeTimedOut, BEFORE audio
// then build the controller with `transport`; start(listener) replays link-up if already up
```

`KtorRelaySessionTransport` also exposes `state: StateFlow<RelayTransportState>` (socketWelcomed, linkReady,
hostPresent, connectedPeerIds, joinerAdmission, reconnectAttempts, lastError), `linkEvents: SharedFlow<FieldRelayLinkEvent>`
(every event except `EnvelopeReceived`), `retryJoinCode(typed)`, `linkStatus()`, and
`send(recipient, envelope, isBulkTraffic)`.

`SESSION_ENTRY` mapping: `join_code` = display.displayText, `join_code_expires_at_unix_ms` = display.expiresAtUnixMilliseconds,
`failed_attempts` / `maximum_failed_attempts` from display, `relay_connected` = state.socketWelcomed,
`member_count` = state.connectedPeerIds.size + 1 (host), `failure_reason` = `RelaySessionEntryFailure.description`.

`RelaySessionEntryFailure`: `JoinCodeMalformed`, `JoinCodeUnknown` (404), `JoinCodeExpired` (410),
`JoinCodeResolveBudgetSpent` (429), `JoinCodeRejectedByHost`, `JoinCodeExchangeTimedOut`, `RelayUnreachable`,
`RelayRefused(status, detail)`.

## Transport abstraction (for I1's rename)

`KtorRelaySessionTransport : FieldLanTransport` today, so the controller takes it unchanged. When I1 renames
`FieldLanTransport` → `FieldSessionTransport` and adds the bulk flag, the change here is mechanical: the existing
`send(recipient, envelope, isBulkTraffic)` becomes the `override`, the two-argument `send` goes away, and an
"advertises locally" flag would be `false`. Until then, the controller's `SendEnvelope` → `transport.send(recipient, envelope)`
sends clips as non-bulk; the link still chunks anything over 16 KiB (oversized-control path), so they arrive, just
at control priority with the longer abandon time.

## Deviations

- Received envelopes go to `FieldLanTransportListener` (same as LAN), not a Flow: the controller consumes them
  synchronously and a Flow would need a drop policy for protocol traffic. Link events/state are flows.
- No automatic join-code reissue on exhaustion/expiry: an automatic new code would give a guesser a fresh attempt
  budget indefinitely. `display.exhausted` tells the UI to offer "new code".
- `connectedPeerCount` (host) counts `PeerJoined`/`PeerLeft` since the current welcome; the relay's welcome does
  not list already-connected peers, so after a host socket resume peers reappear only as they rejoin.
- The link object is not explicitly destroyed in `close()` (left to UniFFI's cleaner), so a device tick racing
  shutdown cannot hit a destroyed object.

## Tests

- `jvmTest/.../transport/InProcessFakeRelayWorker.kt`: Ktor CIO fake of the Worker's HTTP routes and the
  session object's WebSocket relay (welcome/peer notices, `decide_relay_delivery` rules, resume tokens, frame cap),
  modelled on `minimappr-ffi/tests/relay_link_support/mod.rs`.
- `KtorRelaySessionTransportTest` (5, real links over real sockets): host + 2 code joiners exchange sealed
  envelopes incl. a 100 KB bulk clip (chunked past the 64 KiB frame cap, reassembled byte-exact), SPAKE2 flights
  crossed the relay, no sealed body looks unsealed; wrong code → `JoinCodeRejectedByHost` before any link-up,
  host `failedAttempts == 1`, right code still admits; malformed / revoked-after-reissue codes are typed failures,
  reissued code admits; server-side socket drop → link down → resume (no new code exchange) → envelopes flow;
  health check true/false.
- `RealWranglerRelayTest` (1): same flow (wrong code, join, envelope, retire) against `MINIMAPPR_RELAY_URL`;
  skipped when unset. **Run against real `wrangler dev --local` (port 8797, scratch persist dir): passed**
  (create 200, join 200, connect 101 ×3, revoke 204). Worker build artifacts were removed afterwards.
- Full `:shared:jvmTest` + `:androidApp:assembleDebug`: see final report.

## Needed from other phases / integration

- I1: wire as above; pass `FieldSessionTransport.CLOUD_RELAY` in the device setup; map `SendEnvelope.isBulkTraffic`
  through once the interface carries it; never call link/transport methods while holding the device lock.
- K4: `HostingReadiness` cellular pre-flight can use `RelayHttpApiClient(...).isHealthy()`.
- Open (from R1): a joiner's in-flight SPAKE2 attempt has no own timeout; `awaitJoinerAdmission`'s timeout
  (30 s default) bounds it from the shell side.
