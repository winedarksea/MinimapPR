# Field app usable — I1 session integration (Kotlin/Android)

Branch `field-app-usable-i1`. Wires the relay (K3), session entry (K4), settings (K2), models (K1) and R2's
session settings into the session runner, the foreground service and the activity. No ui/*, classify/*,
bridge/sink, catalog or gradle edits.

## What landed

### Transport
- `transport/FieldLanTransport.kt` → `transport/FieldSessionTransport.kt` (git mv): `FieldSessionTransport`
  with `send(recipientNodeId, envelope, isBulkTraffic)` and `advertisesLocally`; listener renamed
  `FieldSessionTransportListener`. `FieldLanTransportCounters` keeps its name (U2's ui/live tests build it).
- LAN server (`advertisesLocally = true`), LAN client (`false`) and `KtorRelaySessionTransport` (`false`) implement
  it; the relay's bulk `send` is now the override (two-argument overload removed). The LAN ignores the flag.
- `FieldSessionController` sends `SendEnvelope.isBulkTraffic` through, takes `sessionClassifierMembers`
  (host/solo) for `FieldMeshDevice(..., sessionClassifierMembers)`, and exposes
  `FieldSessionStatus.sessionSettings` (`device.sessionSettings()`, refreshed with the status).
  `SESSION_SETTINGS_APPLIED` / `SESSION_MODEL_MISSING` notices stay as enum names in the notice history
  (SYNC_STATUS `notices`), so the bench can grep them.

### Launch parameters and extras (shared, JVM-tested)
- `session/SessionLaunchParameters.kt`: new fields `transport`, `relayUrl`, `typedJoinCode`,
  `chirpOverrides: SessionChirpOverrides` (schedule, slot, waveform kind/band/duration, peak, channel incl.
  `ModelDefault`), `displayName`, `captureSourceWireName`, `classifierChainJson`, `enabledClassifierMembers`;
  `effectiveTransport` (solo = null). Nothing validates on construction (an intent must always parse); the
  runner reports missing relay URL / code as typed failures.
- `session/SessionLaunchExtras.kt`: `SessionLaunchExtraKeys`, `LaunchExtraValues` (Bundle adapter in
  androidApp), `parseSessionLaunchParameters(...)`, `toLaunchExtraMap()` (exact inverse, round-trip tested).
- `session/SessionLaunchParametersFromSettings.kt`: `sessionLaunchParametersFromSettings(settings, role, runId,
  transport, hostAddress, expectedSessionIdHex, typedJoinCode)`; its `meshTuning()` equals
  `settings.toFieldMeshTuning()` (solo still forced silent).
- `session/SessionClassifierChainSelection.kt` — **the I2 contract**:
  - `SessionLaunchParameters.effectiveClassifierChainJson()`: `classifierChainJson ?: defaultFieldPhoneClassifierChainJson()`,
    then the `models` selection applied with `setChainMemberEnabled`.
  - `enabledClassifierMemberIds(chainJson)`: members with `enabled` (switched on and parent on).
  - `hostSessionClassifierMembers(chainJson)` (= `fieldPhoneChainSessionMembers`).
  - `availableClassifierModelIds(memberStates, chainJson)`: Ready K1 members → model ids via the chain registry.
  - At run time a joiner must run what the host published: `session_settings().classifier_members` minus
    `locally_missing_classifier_model_ids` (R2). The launch chain decides only what a host/solo publishes.

### Script contract (additive; absent = today's behaviour)
Session mode (`--es mode session`), and capture mode (always solo, same keys otherwise):

| Extra | Values | Effect |
|---|---|---|
| `transport` | `lan` (default) \| `relay` | relay = cloud session via the Worker |
| `relay_url` | `http(s)://host[:port]` | required for relay; missing → `SESSION_ENTRY` failed `relay_not_configured` |
| `join_code` | `K7QX-731904` | relay joiner; missing → `join_code_malformed` |
| `models` | comma list of member ids (`birdnet`, `yamnet`, `drone_head`) or model ids (`3`,`4`,`5`), case-insensitive | exactly these members on, others off; drone detection = `yamnet,drone_head` (a stage without its parent does not run); blank = all off; unknown token fails the launch (`unexpected`, message lists the known ids). Host/solo only: a joiner follows the host. |
| `classifier_chain_json` | chain JSON | the UI passes the saved chain; `models` applies on top |
| `display_name` | text | partner-visible name; absent = legacy saved name (as before) |
| `schedule` | `periodic` \| `silent_until_needed` | |
| `slot_ms`, `waveform` (`updown_hfm`/`hfm`/`lfm`), `band_low_hz`, `band_high_hz`, `duration_s`, `level_dbfs` | as chirp lab | |
| `channel` | `left`/`right`/`both`/`model_default` | |
| `source` | `ChirpLabCaptureSource` wire name | forced capture source |

Dumpsys: `SESSION_ENTRY {json}` (K4 `toSessionEntryDumpsysLine()`) is printed on **every** dump, right after
`FIELD_SERVICE`, from the process-wide `FieldSessionEntryBoard` — before the controller exists (relay host:
`preparing` → `hosting_cellular` with `join_code`) and after a failure (`failed` + `failure_reason`, e.g.
`wrong_join_code`, until the next start). `FIELD_SERVICE`, `SYNC_STATUS`, `SESSION_PICTURE` unchanged.
`member_count` = host picture `nodes` (host included). Solo reads `idle` (no session entry).

### Runner and service
- `jvmCommonMain/session/FieldSessionTransportOpener.kt`: picks LAN or relay; a relay joiner runs
  resolve → `openJoiner` → `connect` → `awaitJoinerAdmission` here, before the runner touches audio. Host over
  relay: `RelaySessionOpener.openHost` (session + first join code). Reports `SessionEntryPreparationStep`s.
- `jvmCommonMain/session/SessionEntryFailureMapping.kt`: `Throwable.toSessionEntryFailure()`,
  `RelaySessionEntryFailure → SessionEntryFailure` (unknown lookup and host rejection → `WrongJoinCode(null)`,
  expired → `JoinCodeExpired`, budget spent → `JoinCodeExhausted`, exchange timeout → `HostUnreachable`,
  unreachable/refused → `RelayUnreachable`), `RelayHostJoinCodeDisplay.toHostJoinCodeDisplay()`.
- `commonMain/session/RunningSessionEntryState.kt`: `runningSessionEntryState(role, transport, status,
  lanJoinAddresses, relayHostFacts)`, `SessionEntryFailedException`.
- `AndroidFieldSessionRunner`: takes the K1 store; `entryState: StateFlow<SessionEntryState>`;
  `reissueJoinCode()` (→ `RelayHostJoinCodeController.reissue()`); device setup gets `transport = CLOUD_RELAY`
  on relay and `availableClassifierModelIds` (store refreshed first, so an adb push counts); host/solo pass
  `sessionClassifierMembers`. NSD register now carries display name, app version and member count, and
  `updateMemberCount` follows the host picture; relay sessions are never advertised
  (`transport.advertisesLocally`). Stop revokes the relay host's join code off the main thread.
  Capture source extra/setting now reaches `AndroidDuplexAudioRig` (was always the preference chain).
  `session.json` gained `transport`. Session JSON writing moved to `SessionRunRecordingSurvey.kt`.
- `FieldLaunchRequest.Capture` is now `Capture(parameters)` (solo with settings); `defaultSoloLaunchParameters`.
- `FieldServiceRuns.SessionServiceRun` builds the runner after `FieldProcessStoreHolder` opens the stores and
  mirrors `entryState` to `FieldSessionEntryBoard`. The service publishes `PermissionDenied(MICROPHONE)` when
  started without RECORD_AUDIO.

### Activity / services
- `FieldProcessStores.kt`: `FieldProcessStoreHolder.stores(context, configuration)` — K2 store
  (`AndroidFieldUserSettingsStoreFactory.open` + `RustFieldClassifierChainDefaults` + `RustBackedFieldSettingsValidator`)
  and K1 store (`AndroidFieldModelStoreFactory.createAndStart`, metered flag read from settings), once per process.
- `AndroidSessionEntryCoordinator.kt`: `SessionEntryCoordinator` over the board, the activity's NSD browser
  `discoveredSessions`, `FieldNetworkPreflightProbe` (relay URL = settings `device.relayUrl`; **no build default
  relay exists**, so null → cellular `RELAY_NOT_CONFIGURED`, code join → `RelayNotConfigured` without starting),
  health via `RelayHttpApiClient.isHealthy()` (`checkRelayHealthOnAndroid`, shared androidMain, because the app
  module has no Ktor on its classpath). `settingsAuthority` = `Host(sessionSettings?.toFieldHostSessionValues())`
  while `Joined`, else `ThisPhone`. Requests become `sessionLaunchParametersFromSettings(...)` launches through
  the activity's permission-checked start.
- `FieldMainActivity`: `SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT)` for both bars; sets content
  once the stores are open (script launches don't wait); builds `FieldAppServices` (property `appServices`);
  Home/Session-tab launches are built from settings; Home's name field writes the settings store and the legacy
  preference (scripted runs without `display_name` still read the legacy name).
- `FieldCaptureNotification`: small icon `R.drawable.ic_stat_field_listening`; `res/raw/field_resource_keep.xml` deleted.
- `FieldReadinessProbe` uses the shared `lanJoinAddresses()`.

## FieldApp call site (for the orchestrator, after merging U4)
In `FieldMainActivity.onCreate`, inside `setContent { ... }`, replace the `FieldApp(...)` line with:
```kotlin
FieldApp(serviceStatus, ffiSurfaceVersion, hosts, readinessState, uiActions(), appConfiguration.liveView, phoneNameState, services = checkNotNull(appServices))
```
(`appServices` is assigned just before `setContent`, so `checkNotNull` never fires; it compiles whether
U4's parameter is `FieldAppServices?` or non-null.)

## Tests
- New commonTest (run in both `:shared:jvmTest` and `:shared:testDebugUnitTest`):
  `SessionLaunchExtrasTest` (5: no extras = historic defaults, historic keys any adb kind, relay + models,
  unknown names, full round trip), `SessionLaunchParametersFromSettingsTest` (4: tuning equality through the
  extras hop, defaults incl. model-default channel, device values + chain, solo silent),
  `SessionClassifierChainSelectionTest` (5), `RunningSessionEntryStateTest` (3: incl. exact SESSION_ENTRY prefix
  for a relay host).
- New jvmTest `RelaySessionEntryTest` (3, in-process fake relay): wrong code fails with `WrongJoinCode` after
  RESOLVING/EXCHANGING steps and before the audio step, host counts the attempt; missing URL/code/bad URL fail
  without network; **two real FieldSessionControllers join over the relay** (CLOUD_RELAY setup), joiner adopts
  the host's session settings, both `transport_unsealed == false`, host SESSION_ENTRY shows the code,
  `member_count` 2, `relay_connected` true, joiner `joined`.
- `KtorLoopbackSessionTest`, `SoloListeningSessionTest`, K3 relay tests green (K3 tests: mechanical `isBulkTraffic`
  argument).
- Gate (2026-11-28): `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug :androidApp:assembleRelease`
  BUILD SUCCESSFUL; jvmTest 195/195, testDebugUnitTest 130/130, 0 skipped. Release APK (unsigned) 60.3 MB, debug 93.5 MB.
  No device run (no adb in this phase).

## Deviations
- `FieldLanTransportCounters` not renamed (U2 test files build it).
- Solo is `FieldServiceMode.CAPTURE` with parameters (UI semantics unchanged) and reads `idle` in SESSION_ENTRY.
- Scripted runs without `display_name` keep the legacy SharedPreferences name (today's behaviour) rather than
  the settings store, per "the service never reads the store".
- `canClassify` and the BirdNET classifier still come from `BirdnetV3OnnxClassifier.forApplicationModelDirectory`
  (I2 owns the chain runtime); `availableClassifierModelIds` comes from the K1 store.

## Needed from other phases / integration
- **Orchestrator**: apply the FieldApp call-site line above after merging U4.
- **I2**: read the run's chain via `runner.parameters.effectiveClassifierChainJson()` (host/solo) and
  `FieldSessionStatus.sessionSettings` / `device.sessionSettings()` (joiner: host members minus locally missing);
  the runner's classifier block (`BirdnetV3OnnxClassifier` → `FieldSessionClassifierBridge`) is where the chain
  runtime plugs in; `canClassify` should become "any enabled member runnable here".
- **U4**: `services.sessionEntry.reissueJoinCode()` failures are logged only (old code stays valid); the Invite
  card reads `SessionEntryState.HostingCellular.joinCode`.
- K1 follow-up (not done): `FieldReadinessProbe` / `BirdnetV3OnnxClassifier` still read the pushed directory directly.
