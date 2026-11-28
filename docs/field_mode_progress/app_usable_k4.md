# Phase K4: session entry model (Kotlin)

Branch `field-app-usable-k4`. Adds the session entry types, a bigger NSD TXT record that maps to Join list rows, the `SESSION_ENTRY` JSON encoder, and a callback-driven network pre-flight. Existing callers compile unchanged.

## What landed

### `shared/src/commonMain/.../session/entry/` (the Appendix contract)
| File | Contents |
|---|---|
| `SessionTransportKind.kt` | `LOCAL_WIFI("lan")`, `CLOUD_RELAY("relay")`, plus `fromWireName` |
| `HostingChoice.kt` | `Wifi`, `Cellular`, each with `.transport`; `HostingChoice.all` |
| `JoinTarget.kt` | `Discovered(hostAddress, port, sessionIdHex)` (`hostAndPort`), `Address(hostAndPort)`, `Code(typedJoinCode)`, each with `.transport` |
| `DiscoveredSession.kt` | `SessionCompatibility {COMPATIBLE, HOST_RUNS_OTHER_APP_BUILD, UNKNOWN}`, `DiscoveredSession(stableId, hostDisplayName, memberCount?, compatibility, joinTarget: JoinTarget.Discovered)`, `.canJoin` (false only for HOST_RUNS_OTHER_APP_BUILD) |
| `SessionEntryRequest.kt` | `Host(choice)`, `Join(target)`, `Solo` |
| `HostJoinCodeDisplay.kt` | `(displayText, expiresAtUnixMs, failedAttempts, maximumFailedAttempts)`, plus `isExhausted`, `isExpired(now)`, `remainingMilliseconds(now)` |
| `SessionEntryState.kt` | `Idle`, `Preparing(step, transport?)`, `HostingWifi(joinAddresses, memberCount)`, `HostingCellular(joinCode: HostJoinCodeDisplay, memberCount, relayConnected)`, `Joined(transport, hostDisplayName?)`, `Failed(reason, transport?)`. Every state has `wireName` (snake_case) and `transport`. `SessionEntryPreparationStep` enum (permissions, network check, local server, relay registration, issue code, NSD search, resolve code, key exchange, connect, audio). |
| `SessionEntryFailure.kt` | Sealed, with `wireName` and `userFacingExplanation`: `WrongJoinCode(remainingAttempts?)`, `JoinCodeMalformed`, `JoinCodeExpired`, `JoinCodeExhausted`, `RelayNotConfigured`, `RelayUnreachable(detail?)`, `NoInternetConnection`, `NoWifiNetwork`, `NoHostFound`, `HostUnreachable(detail?)`, `NeedsAppUpdate`, `HostEndedSession`, `PermissionDenied(SessionEntryPermission)`, `AudioStartFailed(detail?)`, `Unexpected(detail)`. `SessionEntryPermission {MICROPHONE, NOTIFICATIONS, LOCAL_NETWORK, NEARBY_WIFI_DEVICES}`. |
| `HostingReadiness.kt` | `Ready`, `Blocked(blockers)` (never empty; `primaryExplanation`). `HostingBlocker` enum with `wireName` and `userFacingExplanation`: `NO_WIFI_NETWORK`, `NO_INTERNET_CONNECTION`, `RELAY_NOT_CONFIGURED`, `RELAY_CHECK_IN_PROGRESS`, `RELAY_UNREACHABLE`. `HostingReadinessByChoice(wifi, cellular).forChoice(choice)`. |
| `HostingReadinessReduction.kt` | Pure rules: `FieldNetworkSnapshot` (`hasWifiNetwork`, `hasLocalTetheringInterface`, `hasValidatedInternet`, `localNetworkIpv4Addresses`), `RelayHealthCheckOutcome {Healthy, Unreachable(detail)}`, `RelayHealthState {NotConfigured, Checking, Checked(outcome)}`, `reduceWifiHostingReadiness`, `reduceCellularHostingReadiness`, `reduceHostingReadiness` |
| `SessionEntryActions.kt` | `start(request)`, `cancel()`, `reissueJoinCode()` |
| `SessionEntryStatusJson.kt` | `SessionEntryState.toSessionEntryJson()`, `toSessionEntryDumpsysLine()`, `SESSION_ENTRY_DUMPSYS_PREFIX` |
| `FieldNetworkPreflightConfiguration.kt` | Pre-flight timings: interface rescan 3 s, relay re-check 30 s when healthy and 5 s after a failure, health-check timeout 5 s |

### `SESSION_ENTRY` line (for I1)
`state.toSessionEntryDumpsysLine()` gives `SESSION_ENTRY {json}`. The JSON always carries every T1 contract key, in this order: `transport`, `state`, `join_code`, `join_code_expires_at_unix_ms`, `member_count`, `failed_attempts`, `maximum_failed_attempts`, `relay_connected`, `failure_reason`. Additive extras follow: `failure_detail`, `preparing_step`, `host_display_name`, `join_addresses`.
- `member_count` is the host's view, host included. It is null for joiners.
- `relay_connected` is set only for `HostingCellular`. A relay joiner's link shows in `SYNC_STATUS`.
- `transport` is null for `Idle`, for Solo, and for a `Preparing` or `Failed` built without a transport. I1 should pass the transport whenever it knows it.

### Discovery
- `commonMain/.../discovery/FieldNsdTxtRecord.kt` holds `FieldNsdTxtKeys`, moved here from the androidMain advertiser. Existing keys are unchanged: `v` (TXT schema), `hid`, `sid`. New keys:
  - `name`: host display name, cut to 63 UTF-8 bytes without splitting a code point.
  - `wp`: wire protocol `major.minor`.
  - `av`: app version.
  - `mc`: member count, host included.

  `FieldNsdTxtRecord.toAttributes()` / `fromAttributes()`; a value that doesn't parse reads as absent. `FieldWireProtocolVersion(major, minor)`.
- `LocalFieldWireProtocolVersion.kt`: `localFieldWireProtocolVersion()` reads FFI `field_protocol_version()`.
- `DiscoveredSessionMapping.kt`:
  - `sessionCompatibility(host, local)`: no `wp` gives UNKNOWN. Any major or minor mismatch gives HOST_RUNS_OTHER_APP_BUILD, because the host's join gate refuses another minor.
  - `DiscoveredFieldHost.toDiscoveredSession(local)`: `stableId` is the `sid`, or the service name if there is none. The display name is TXT `name`, or the registered service name if there is none.
  - `discoveredSessionsFrom(hosts, local)`: one row per `stableId` (NSD renames collapse to one), joinable rows first, then by name.
- `session/DiscoveredFieldHost.kt` gains `hostDisplayName`, `wireProtocolVersion`, `appVersion`, `memberCount` (all defaulted) and `fromTxtRecord(...)`.
- `AndroidNsdHostAdvertiser.register(serviceName, port, hostNodeId, sessionIdHex, hostDisplayName = null, appVersion = null, memberCount = 1, wireProtocolVersion = local)`. The old 4-argument call still compiles.
  - New `updateMemberCount(n)` re-registers. The new registration is sent from `onServiceUnregistered`, so the old and new never collide into a renamed service. Updates that arrive while one is pending fold into that one.
- `AndroidNsdHostBrowser(context, configuration, localWireProtocolVersion = local, onHostsChanged = {})` adds `discoveredSessions: StateFlow<List<DiscoveredSession>>`. The existing trailing-lambda callers are unchanged. On API 34+, TXT updates such as member count come in live through `onServiceUpdated`. Before API 34, a re-registration shows up as the host being lost and then found again.
- **Cloud sessions are never advertised.** The advertiser needs the LAN WebSocket server's bound port, and the TXT record has no transport field. Both are documented in KDoc.

### `androidApp/.../FieldNetworkPreflightProbe.kt`
`FieldNetworkPreflightProbe(context, FieldNetworkPreflightConfiguration, relayHealthCheck: suspend (relayUrl) -> RelayHealthCheckOutcome)`
- `hostingReadiness(relayUrls: Flow<String?>): Flow<HostingReadinessByChoice>`
- `networkSnapshots(): Flow<FieldNetworkSnapshot>`

How it works:
- **Network tracking.** One `registerNetworkCallback`, with INTERNET and NOT_VPN removed from the request so it also sees local-only Wi-Fi and VPNs. It tracks capabilities and link properties for each network.
- **Wi-Fi hosting.** Ready with any non-VPN Wi-Fi network, internet or not. It is also ready when this phone runs a hotspot or tether: a site-local IPv4 interface that no tracked network owns. Cellular `rmnet` and VPN `tun` interfaces are owned, so their 10.x addresses never count. Hotspot toggles fire no callback, so the interface list is rescanned every 3 s while the flow is collected.
- **Cellular hosting.** Needs a network with INTERNET and VALIDATED, plus a relay health check.
  - The check runs only while a relay URL is set and internet is present. It emits `Checking` once, then each outcome. It re-checks every 30 s when healthy and every 5 s after a failure, with a 5 s timeout. An exception counts as `Unreachable(message)`; cancellation propagates.
  - `relayUrls` must be the *effective* URL (settings or build default). Null means `RELAY_NOT_CONFIGURED`.

## Tests
New commonTest classes, run under both `:shared:jvmTest` and `:shared:testDebugUnitTest`:
- `discovery/FieldNsdTxtRecordTest` (9): round trip, legacy record, malformed values, UTF-8 cut, compatibility mapping, row mapping, fallback to the service name, list order and dedupe, `wp` parsing.
- `session/entry/SessionEntryStatusJsonTest` (8): the exact T1 contract line, all contract keys in order for every state, Wi-Fi host, failure, idle and joined, unique snake_case failure names, transport wire names, join code expiry.
- `session/entry/HostingReadinessReductionTest` (5): Wi-Fi with a hotspot or local-only network, cellular plus relay states, no-internet precedence, independent cards, non-empty `Blocked`.

Gate: `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug` BUILD SUCCESSFUL. jvmTest 136 tests and testDebugUnitTest 82 tests (whole module), 0 failures, 0 skipped.

## Deviations
- `Preparing` and `Failed` take an optional `transport` (default null), so the SESSION_ENTRY `transport` key can be filled while setting up or after a failure. The Appendix signatures, `Preparing(step)` and `Failed(reason)`, still construct.
- `HostingReadiness` stays two-valued (Ready | Blocked). A relay check in flight is the blocker `RELAY_CHECK_IN_PROGRESS` ("Checking the session relay…"), so the Cellular card never says Ready on an unchecked relay.
- Compatibility compares `major.minor` (TXT `wp`), not the minor alone. A different major is also a refused join.
- `HostingCellular.joinCode` is non-null: until a code exists the state is `Preparing(ISSUING_JOIN_CODE)`. An exhausted code shows as `joinCode.isExhausted` until it is reissued.

## Needed from other phases / integration
- **I1 / U4**:
  - Feed `localNetworkIpv4Addresses` (plus `:hostListenPort`) into `HostingWifi.joinAddresses`.
  - Pass the host's display name (`AndroidPhoneNamePreferences` or K2 `phoneName`), `BuildConfig.VERSION_NAME` and the member count into `AndroidNsdHostAdvertiser.register(...)`, and call `updateMemberCount` when membership changes. `AndroidFieldSessionRunner.kt:151` (not owned by K4) still uses the 4-argument call, so TXT `name`, `av` and `mc` are not advertised until that change: `name` and `av` are absent, and `mc` defaults to 1.
  - Switch the Join list from `List<DiscoveredFieldHost>` to `browser.discoveredSessions`. `FieldMainActivity`, `HomeScreen`, `SessionScreen`, `FieldApp` and `FieldAppActions` still use the raw hosts and keep compiling.
  - Print `state.toSessionEntryDumpsysLine()` from the service dump, including before the controller exists.
- **K3**: supply `relayHealthCheck` (`relay_health_request()`, i.e. `GET /v1/health`, 200 "ok", giving `Healthy`, otherwise `Unreachable(detail)`) and the effective relay URL (settings `relayUrl` or the build default) as the probe's `relayUrls` flow.
- `FieldSessionConfiguration.nsdTxtProtocolVersion` stays "1". The new keys are additive, so old browsers ignore them.
