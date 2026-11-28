# Field app usable — Wave 4 wiring and UI tests (Kotlin/Android)

Branch `field-app-usable-w4`. Closes the "needed from integration" lists of I1, I2, U2, U3, U4 and K1, adds the
Compose UI tests, centralises user-facing copy and does an accessibility pass. No Rust, gradle or catalog edits.

## Wired

### Classifier chain (I2 items 1–5, K1 follow-up)
- `FieldSessionController.offerClassificationWindow` fetches `classificationWindowPcmLeF32ForModel(first, count, id)`
  per model (3 → 32 kHz raw, 4 → 16 kHz conditioned). `reportClassification` passes
  `reportedSpecies.first().classifierModelId` (the bridge guarantees one label space per call).
- New `commonMain/session/SessionClassifierChainRuntime.kt` (JVM-tested):
  - `classifierCanRunHere(role, chainJson, availableModelIds)`: host/solo = one of *their enabled* members is Ready;
    joiner = any Ready model (it runs the host's members minus its missing ones, unknown before adoption).
  - `sessionClassifierChainPlanSource(role, launchChainJson, readSessionSettings)`: solo →
    `fixed(fromChainJson(parameters.effectiveClassifierChainJson()))` (the saved/launch chain, no heuristic); host and
    joiner → `FieldClassifierChainPlan.fromSessionSettings(device.sessionSettings())`, EMPTY before adoption, parsed
    plan cached per settings value (read once per accepted window).
  - `modelMissingClassifierStatus(role, chainJson, memberStates)`: the no-bridge status now carries one ModelMissing
    member per wanted member (`<member>/<file>`), so chips and SESSION_PICTURE name the exact model.
- `AndroidFieldSessionRunner`: store refreshed first, then `can_classify`, then
  `FieldSessionClassifierBridge(planSource, AndroidFieldClassifierChainStageFactory(modelStore, …), …)`; species names
  from `loadFieldSessionLabelNameLookup(modelStore)`. The bridge still starts after the controller exists.
- `BirdnetV3OnnxClassifier`: `forApplicationModelDirectory` / `modelDirectory` / the fixed-file constructor removed;
  every BirdNET load goes through the K1 store (a pushed copy is its EXTERNALLY_PUSHED source).
  `BirdnetOnDeviceClassificationTest` now opens the store too (same pushed file, same assertion).
- `FieldSessionPictureJson.classifierBlock` adds `putClassifierChainMembers(status)` → additive `classifier.members`
  array (member_id, classifier_model_id, state, windows_*, latency_ms_*). Existing keys unchanged.

### Legacy home path removed (U4 list)
- Deleted `ui/HomeScreen.kt` (+ `HomeScreenTestTags`), `ui/FieldReadiness.kt`, androidApp `FieldReadinessProbe.kt`,
  `LegacyFieldHome`, `FieldAppTestTags.DEVELOPER_TOGGLE`, `FieldAppActions.onRequestPermissions` /
  `onPhoneNameChanged`, the activity's readiness polling, phone-name flow and legacy name save, and
  `FieldLiveViewConfiguration.readinessRefreshIntervalMilliseconds`.
- `FieldApp(serviceStatus, ffiSurfaceVersion, discoveredHosts, actions, services: FieldAppServices, liveViewConfiguration, platformBackHandler)`:
  `services` is non-null; `readiness` / `phoneName` gone. `onHostSession` / `onJoinDiscoveredHost` /
  `onJoinTypedAddress` stay (Session developer tab).
- iOS `MainViewController`: `FieldApp` now needs `FieldAppServices`, which nothing on iOS can build yet (no
  coordinator, the model store is jvmCommon), so it shows a themed "not available on iOS yet" placeholder. Not
  compiled here (no full Xcode); it only uses commonMain APIs that the Android build compiles.
- Permissions: `onEnsurePermissionsForSessionEntry` keeps its default. The coordinator publishes
  `Preparing(REQUESTING_PERMISSIONS)` and launches through the activity's `startWhenPermitted`, which requests what is
  missing and publishes `Failed(PermissionDenied(MICROPHONE))` on refusal (comment at the call site).

### Live (U2 / U4 / I2 ui items)
- `LiveScreen(onOpenSettings = …)`: a Settings button in the header; the services app pushes `SETTINGS`, which
  overlays Live (a joiner sees "Set by host"; Back returns to Live).
- `LiveInviteCardState.WifiSession(advertisedSessionName, joinAddresses = emptyList())`, filled from
  `HostingWifi.joinAddresses`; shown small and monospaced under the name ("Join → Advanced → Enter address").
- Problem chips per chain member from `status.members` (`LiveProblemChip.chainMemberId`, tag
  `field-live-problem-model_missing-<member>`); nouns from the new `ui/FieldChainMemberNouns` (shared with the Start
  banner).
- `FieldSoundCategory.DRONE` (drone head's `drone` label; `coyote` stays under Other sounds) → `droneCards`, listed
  above Birds under "Drones" (`field-live-drones`). The notification still only names birds.

## Compose UI tests (androidTest, compile-verified; the orchestrator runs them)
`androidApp/src/androidTest/kotlin/com/minimappr/field/android/ui/`:
- `FakeSessionEntryCoordinator` (copy of the commonTest fake + an `onStart` hook to move state like the service).
- `FieldAppUiTestServices.kt`: in-memory settings store on the real defaults, `NoModelsFieldModelStore`, the real
  `RustBackedFieldSettingsValidator` and `RustClassifierChainEditor` (so the toggle writes a real chain document).
- `StartFlowUiTest` (5): Start → Host → Over Wi-Fi → Live with the invite card (name + join address); Live Stop
  cancels and lands on Start; Start → Join row tap calls `start(Join(target))`; Settings drone switch turns YAMNet +
  drone head on and back off in the stored chain; Settings from Live and Back to Live.
- `AccessibilityUiTest` (2): Start choices + Settings ≥ 48 dp; Live header title, Stop and Settings displayed and
  ≥ 48 dp at 2× font scale.

## Copy (string resources)
The `compose.multiplatform` plugin is applied but `compose.components.resources` is not a dependency, and adding it
is a new dependency, so copy is centralised in one object per screen package instead:
- `ui/start/StartFlowUserFacingText.kt`: `StartScreenCopy`, `JoinScreenCopy`, `JoinEmptyStateText`, `HostChoiceCopy`
  (moved, names unchanged), new `StartFlowCommonText` (Back / Cancel / Try again / Download / Retry / Settings),
  `HOST_SCREEN_TITLE`, `NEEDS_APP_UPDATE_TEXT`, `phoneCountText`. Step/failure wording stays in
  `SessionEntryProgressText.kt`.
- `ui/live/LiveUserFacingText.kt`: header, status line, chips, scene hints, species list and invite card copy.
- `ui/settings/FieldSettingsUserFacingText.kt`: section, control, About and joined-session copy. Model state and byte
  size wording stays in `FieldModelStateLabels.kt`; licence texts / library notices are data.
- Geometry wording (bearings, distances, ages in `LiveSpeciesCards` / `LiveCoupleBearingWording`) and the legacy
  developer tabs are not moved.

## Accessibility pass
- No fixed widths anywhere in `ui/`; the only fixed height is the scene canvas (sp-sized labels). Text containers use
  `heightIn(min)`.
- Touch targets: all clickables are M3 buttons/cards (minimum interactive size) or rows with
  `heightIn(min = FieldSpacing.minimumTouchTarget)`; verified by `AccessibilityUiTest`.
- Sync dots already require a contentDescription; the scene canvas has a spoken summary. No icon-only controls exist.
- Changes: Live header title wraps to 2 lines and gets heading semantics; from font scale 1.3
  (`LiveScreenConfiguration.headerStackedLayoutMinimumFontScale`) Settings/Stop move under the title; status chips
  wrap to 2 lines instead of ellipsizing at 1; species names wrap to 2 lines; Settings title has heading semantics.
- 720×1600 (360 dp): every screen is a single scrolling column with a 16 dp inset; headers with two buttons are the
  tight spot and are covered by the stacking rule above. Not yet seen on the A03s (screenshots are bench step 7).

## Tests run (2026-11-28)
`:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug :androidApp:assembleDebugAndroidTest
:androidApp:assembleRelease` BUILD SUCCESSFUL. jvmTest 251/251, testDebugUnitTest 176/176, 0 failures, 0 skipped.
New JVM tests: `SessionClassifierChainRuntimeTest` (3), `LiveSoundCategoryTest` (1); updated
`LivePictureModelTest` (per-member chips), `LiveInviteCardMappingTest` (join addresses). Rust untouched (no cargo run).

## Not done / open
- Compose UI tests compile but were not run here (no adb by rule).
- `FieldModelStore` (interface) still has no `refresh()`; Settings does not nudge the Android store on open (the
  runner refreshes at run start, which is what `available_classifier_model_ids` needs).
- YAMNet speech classes are not flagged as human voice (I2 note); they can never reach the notification.
- iOS placeholder instead of the app (see above).
