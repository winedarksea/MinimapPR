# Field app usable — U4 Start flow + app routing (Compose)

Branch `field-app-usable-u4`. Plan row: U4 (Wave 3). Codes against the I1/U4 contract (`SessionEntryCoordinator`, `FieldAppServices`; neither edited).

## What landed

`FieldApp` gains `services: FieldAppServices? = null` and `platformBackHandler`. With services it runs the new Start flow. With `null` it renders the legacy home flow unchanged (Home or Live, developer tabs behind the toggle), so the current `FieldMainActivity` / iOS `MainViewController` calls compile untouched. Both paths are wrapped in `FieldTheme` and use `fieldScreenInsetsPadding()`.

### `shared/src/commonMain/.../ui/start/`
| File | Role |
|---|---|
| `FieldAppRouteStack.kt` | `FieldAppRoute { START, JOIN, HOST, SETTINGS, DEVELOPER_CHIRP_LAB, DEVELOPER_SYNC_STATUS }`. `FieldAppRouteStack` is immutable and never empty, with START at the root. It has push (a no-op for the top route or START), pop (null at root), `afterRunStarted()` (drops Join/Host, keeps Settings), and `toSavedState()` / `fromSavedState()` (a comma-joined String for `rememberSaveable`; a stack saved by another build restores as Start). |
| `FieldAppScreenResolution.kt` | `resolveFieldAppScreen(stack, entryState, serviceStatus) -> FieldAppScreen { Route, Preparing, Failed, Live, ChirpLabRun }`. Settings and developer routes stay on top of everything. Otherwise `Preparing` / `Failed` / hosting / joined decide. An Idle entry state with a running SESSION/CAPTURE service shows Live (Solo and script `am start` launches). A running CHIRP_LAB shows the chirp-lab developer screen. `fieldAppBackAction(screen, stack) -> PopRoute / CancelSessionEntry / NotHandled`. |
| `FieldServicesApp.kt` | The services-driven root: route state, permission-gated `start`, back handling, the screen switch, and Live with the Invite card. |
| `FieldAppSecondaryDestinations.kt` | Settings: a `FieldSettingsController` built from `services` (authority = `sessionEntry.settingsAuthority`), scoped to the route's composition. Developer tools: the legacy tabs on an inset, scrolling surface with Back. |
| `StartScreen.kt` | Three `FieldChoiceCard`s with one explanation line each, Settings in the top bar, and one `FieldBanner` at most. |
| `StartBannerSelection.kt` | `selectStartBanner(chainParse, modelMembers)`: the first **effectively enabled** chain member whose model is not Ready, in chain order. The cases: Not downloaded ("Bird model not downloaded, 80.3 MB" + Download → `modelStore.startDownload`); Downloading n% / waiting / verifying (no action); Failed (+ Retry when downloadable); not available on this phone. An unreadable chain gives a banner with a Settings action. A model that is switched off gives no banner. |
| `JoinScreen.kt` / `JoinScreenPresentation.kt` | Live rows from `discoveredSessions`: host name, "N phones", and greyed "Needs app update" for HOST_RUNS_OTHER_APP_BUILD (not tappable). One tap joins `row.session.joinTarget`. Then the empty state (what the host must do), "Enter a code" (as-you-type `JoinCodeInputFormatter`: upper case, separator after 4, capped at 10 symbols, so "k7qx 731904" shows as "K7QX-731904"; the Join button enables at full length; the FFI parser still judges validity → `JoinTarget.Code(displayed)`), and "Enter address" under Advanced → `JoinTarget.Address(trimmed)`. |
| `HostScreen.kt` / `HostScreenPresentation.kt` | Over Wi-Fi / Over cellular cards with the plan's exact reasons, including "Phones still need to be within earshot of each other to locate sounds." Each card has a readiness chip (Ready / Not ready / Checking while the relay check runs) and the blocker's `userFacingExplanation`. A blocked card is disabled. |
| `SessionEntryProgressScreens.kt` / `SessionEntryProgressText.kt` | Preparing: title by transport, step wording, Cancel. Failed: `reason.userFacingExplanation`, Try again (only when the last request is known **and** `retryingSameRequestCanHelp`; not for a wrong/expired/exhausted code, needs update, permission denied, relay not configured, or host ended), and Back (= `cancel()`). |
| `LiveInviteCardMapping.kt` | `SessionEntryState.liveInviteCard(phoneName)`: HostingWifi → `WifiSession(settings.device.phoneName)`, HostingCellular → `CellularJoinCode(displayText, expiresAtUnixMs, failedAttempts, maximumFailedAttempts)`, everything else → null. `onRequestNewJoinCode` → `sessionEntry.reissueJoinCode()`. |
| `StartFlowScaffold.kt`, `StartFlowConfiguration.kt`, `StartFlowTestTags.kt` | The shared frame (inset, scrolling, top bar with Back / title / action), constants (join-code shape mirrored from `join_code.rs`, banner model nouns), and test tags. |

### Other owned files
- `ui/FieldApp.kt`: root plus the legacy path. Adds `typealias FieldPlatformBackHandler = @Composable (enabled, onBack) -> Unit`.
- `ui/FieldAppActions.kt`: adds `onEnsurePermissionsForSessionEntry(request, proceed)` and `withStopService(onStop)`.
- `ui/FieldDeveloperToolsScreen.kt` (new): `FieldDeveloperTools(...)`, moved out of FieldApp.kt with the old CaptureScreen. Takes an `initialScreen` so Settings > About > Developer tools opens on Chirp lab or Session (sync panel).

### Behaviour notes
- **Start → run:** a tap calls `actions.onEnsurePermissionsForSessionEntry(request) { sessionEntry.start(request) }`, so permissions are only asked when a choice needs them. When Live appears, Join/Host are popped, so Stop returns to Start.
- **Live Stop** = `sessionEntry.cancel()` and then `actions.onStopService()`. Both are idempotent, and the service stop also covers script-launched runs that the coordinator never started.
- **Back:** a route pops. On Preparing and Failed, back calls `cancel()`. On Live, a chirp-lab run and the Start root, back is NotHandled, so the platform leaves the app and the run keeps going in its service. Every screen also has an on-screen Back.

## Contract for integrators (I1 / orchestrator)
The call-site change after merging I1 (in `FieldMainActivity.setContent`):
```kotlin
FieldApp(serviceStatus, ffiSurfaceVersion, hosts, readinessState, uiActions(), appConfiguration.liveView, phoneNameState,
    services = fieldAppServices,
    platformBackHandler = { enabled, onBack -> androidx.activity.compose.BackHandler(enabled, onBack) })
```
and in `uiActions()`:
```kotlin
onEnsurePermissionsForSessionEntry = { request, proceed -> /* request RECORD_AUDIO + POST_NOTIFICATIONS (+ ACCESS_LOCAL_NETWORK on 37+ for Wi-Fi host/join), call proceed() when audio is granted */ },
```
If I1's coordinator already requests permissions inside `start()`, the default (`proceed()` immediately) is correct, so leave the action unset.

Expected coordinator semantics (please confirm in I1):
- `cancel()` from `Failed` returns the state to `Idle`. That is how Failed → Back lands on the Join/Host screen that failed.
- `cancel()` while hosting, joined or solo stops the run.
- Solo may leave the state `Idle` while the service runs CAPTURE. Live is then shown from `FieldServiceStatus`.

## Test tags (Wave 4)
`StartFlowTestTags`:
- Start: `field-start`, `field-start-settings`, `field-start-join`, `field-start-host`, `field-start-solo`, `field-start-banner` (U1 tone marker inside), `field-start-banner-action`.
- Join: `field-join`, `field-join-back`, `field-join-empty`, `field-join-row-<stableId>`, `field-join-code-input`, `field-join-code-submit`, `field-join-advanced`, `field-join-address-input`, `field-join-address-submit`.
- Host: `field-host`, `field-host-back`, `field-host-wifi`, `field-host-cellular`, `field-host-{wifi,cellular}-readiness` (FieldStatusChip) and `…-readiness-why`.
- Entry: `field-entry-preparing`, `-preparing-step`, `-preparing-cancel`, `field-entry-failed`, `-failed-reason`, `-failed-retry`, `-failed-back`.
- Other: `field-app-live` wraps Live (Live's own `field-live-*` tags are inside). `field-developer-back`.

Settings uses U3's `settings-*` tags. Developer tools are reached via `settings-developer-chirp-lab` / `settings-developer-sync-status`.

Existing `FieldAppTestTags` (`field-service-state`, `field-ffi-version`, `field-start-capture`, `field-stop-capture`) are unchanged and appear inside Developer tools in both flows. `field-developer-toggle` exists only in the legacy flow. `FieldAppSmokeTest` uses no tags and is unaffected.

The fake coordinator for UI tests is `commonTest/.../ui/start/FakeSessionEntryCoordinator.kt`. It records `start` requests, `cancel` / `reissue` counts, and its flows are scriptable. androidTest can't see commonTest, so Wave 4 copies it. Use U3's `FakeFieldUserSettingsStore` / `FakeFieldModelStore` / `FakeClassifierChainEditor` for the rest of `FieldAppServices`.

## Tests
New commonTest `ui/start/` files (run under both jvmTest and testDebugUnitTest):
- `FieldAppRouteStackTest` (6)
- `FieldAppScreenResolutionTest` (7): routes, entry-state precedence, running service → Live, chirp lab, Settings over Live, back actions, Failed → cancel → back on Host.
- `LiveInviteCardMappingTest` (3)
- `JoinScreenPresentationTest` (3): rows, counts, needs update, unknown is joinable, code formatting.
- `HostScreenPresentationTest` (3): exact copy incl. earshot, blocked, checking.
- `StartBannerSelectionTest` (8)
- `SessionEntryProgressTextTest` (2)

32 new tests in total.

Gate (2026-11-28): `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug` BUILD SUCCESSFUL. jvmTest 207/207 and testDebugUnitTest 145/145, 0 failures, 0 skipped. No Compose UI tests: commonTest has no compose-ui-test dependency, and androidTest is Wave 4's.

## Deviations
- **Back handling is a shell-supplied lambda, not expect/actual.** CMP 1.9's common `androidx.compose.ui.backhandler.BackHandler` (artifact `org.jetbrains.compose.ui:ui-backhandler`) is not on `shared`'s compile classpath: material3 1.8.2 pulls it only at runtime. `androidx.activity:activity-compose` isn't on `shared/androidMain` either. Both were verified by compile probes. Rather than add a dependency, `FieldApp(platformBackHandler = ...)` takes the activity's `BackHandler`. If a dependency is preferred later, `implementation("org.jetbrains.compose.ui:ui-backhandler:1.9.0")` in commonMain would allow a direct call.
- **Code / address entry live inline on Join** (code section, address behind Advanced) rather than as separate routes. That means fewer routes and one screen to test.
- **Model store refresh on Settings open is not called.** `FieldModelStore` (the contract interface) exposes no `refresh()`. If K1's Android store needs a nudge, add it to the interface or have the store refresh on collection.
- **Start banner covers every effectively enabled chain member**, not only BirdNET. Enabling drone detection on a build without the YAMNet asset is also a blocker. BirdNET still comes first in chain order.

## Legacy files
- **Keep** (used by Developer tools in both flows): `SessionScreen.kt`, `SyncStatusPanel.kt`, `ChirpLabScreen.kt` (also hosts `formatDecimals`, used by live/notification code), `FieldScreenNavigation.kt`, `NotificationAgeText.kt`, `NotificationSpeciesSummary.kt`, `PhoneDisplayNames.kt`.
- **Delete once the activity passes `services`** (only the legacy path uses them):
  - `HomeScreen.kt` (+ `HomeScreenTestTags`).
  - `LegacyFieldHome` in `FieldApp.kt`, and FieldApp's `readiness` / `phoneName` parameters.
  - `FieldReadiness.kt` + androidApp `FieldReadinessProbe.kt` and the activity's readiness polling.
  - `FieldAppActions.onRequestPermissions` / `onPhoneNameChanged`, and `FieldAppTestTags.DEVELOPER_TOGGLE`.
  - The iOS `MainViewController` call needs the same parameter cleanup.
  - `onHostSession` / `onJoinDiscoveredHost` / `onJoinTypedAddress` stay while the Session developer tab uses them.

## Needed from other phases / integration
1. **I1 / orchestrator:** apply the call-site change above (`services`, `platformBackHandler`, optionally `onEnsurePermissionsForSessionEntry`). Then remove `services`' nullable default and the legacy files listed above.
2. **I1:** confirm the `cancel()` semantics listed above.
3. **U2 / Wave 4 (`ui/live`):**
   - The Wi-Fi invite card shows only the name. A joiner on a network that blocks NSD needs the host's `HostingWifi.joinAddresses` ("Enter address" on Join). Suggest an optional `joinAddresses` on `LiveInviteCardState.WifiSession`, shown small or under a disclosure. U4 would then pass `state.joinAddresses`.
   - Live has no route to Settings. The plan does not ask for one, but a joiner may want "set by host" values mid-session. An optional `onOpenSettings` on `LiveScreen` would be enough; U4 would push `SETTINGS`, which already overlays Live.
4. **K1:** `refresh()` on `FieldModelStore`, if the Android store needs one when Settings opens.
5. **Wave 4:**
   - Compose UI tests with the tags above, plus a copy of `FakeSessionEntryCoordinator` in androidTest.
   - Move the copy (`StartScreenCopy`, `JoinScreenCopy`, `HostChoiceCopy`, `JoinEmptyStateText`, progress text) to string resources.
