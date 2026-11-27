# Field app round 2, Phase E: Kotlin call wiring

Branch `field-app-skeleton` (worktree `MinimapPR-field-app-skeleton`), on top
of the Phase C merge (23ef9c1). Not committed. Plan:
`~/.claude/plans/let-s-make-a-plan-dapper-sphinx-…md`, Phase E.

## What changed

### Window onset echo
- `session/FieldSessionController.kt` `offerClassificationWindow`: the
  `FieldClassificationWindow` is now built with named arguments and carries
  `anchorOnsetDeviceSampleIndex` and `onsetDeviceSampleIndices` from the
  announced `ClassificationWindowReady`. The classifier bridge already hands
  the same object back to `reportClassification`, so nothing else was needed
  on the path.
- `KtorLoopbackSessionTest` now proves the fields get through: at least one
  of the joiner's detections must carry `anchorOnsetSessionTimeNs`, and that
  only exists when the host received the anchor.

### `SESSION_PICTURE` JSON (`session/FieldSessionPictureJson.kt`)
- New top-level `calls[]`: `call_id`, `label_id`, `common_name` (plus
  `scientific_name`, from the shared `speciesNames` helper), `best_score`,
  `node_ids` (← `heardByNodeIds`), `detection_count`, `onset_session_time_ns`,
  `localizable`, `bearing_call_id` (← `coupleBearingCallId`).
- `recent_detections[]` gains `call_id` and `anchor_onset_session_time_ns`.
- `couple_bearings[]` gains `call_onset_session_time_ns` and
  `first_detected_onset_offset_s`.
- The top-level names `couple_bearings` / `recent_detections` are kept
  (Phase D's parser accepts both spellings).

### Species rows from calls (`ui/SpeciesSummary.kt`)
- `speciesRows` groups `picture.calls` by `labelId`, not
  `recentDetections`. One row per label, with:
  - `callCount`: new field, the number of host calls;
  - `heardBy`: the union of the calls' `heardByNodeIds`, sorted by node id
    and named through C's `phoneName` (which prefers `displayName`);
  - `latestScore`: the newest call's `bestScore`; `bestScore`: the max;
  - the bearing: the newest call in the group whose `coupleBearingCallId`
    resolves to a bearing in `coupleBearings`, joined on that id. The
    existing `bearingToDetectionMatchWindowSeconds` (30 s) still drops a
    bearing whose call is that much older than the row's newest call.
- "Newest" is position in `calls` (the host's log order, the same on every
  phone, no clock needed) for both the row's newest call and row order.
- A call's time is its `onsetSessionTimeNs`, else the earliest window start
  of its listed detections. Without that, an anchorless call (a hop window
  with no Stage-1 onset) would have no age.
- `SpeciesRow.newestDetectionSessionTimeNs` and
  `NotificationSpeciesSummary.newestDetectionSessionTimeNs` are renamed
  `newestCallSessionTimeNs` (also in `NotificationAgeText.kt` and its test).
- `ui/LiveScreen.kt`: bird rows and other-sound rows show "N calls"
  (`SpeciesRow.callCountText()`) before the phone names.

### Host is the authority on one bearing per call
- Deleted `CoupleBearingSelection.withoutDuplicateCalls` and
  `FieldLiveViewConfiguration.duplicateBearingGroupingWindowSeconds`. The
  file kept only `hasLargeSigma`, so it is renamed `ui/CoupleBearingSigma.kt`.
- `ui/RelativePlotGeometry.kt`: the plot draws the host's bearings as they
  come (newest `plotMaximumCoupleBearingCount`).
- Audit of other per-window users:
  - the notification species summary goes through `speciesRows`, so it is on
    calls now;
  - `LiveScreen`'s mirror-ambiguity hint checks only whether any bearing
    exists;
  - nothing else in the UI reads `recentDetections` (only tests, the JSON
    dump and the solo test's wait loop).

### Rust doc comments (no code change)
- `minimappr-core/src/protocol/field_message.rs`: the minor-3 line now also
  lists `JoinRequest.display_name`, `SessionMemberRecord.display_name` and
  `NodeStatusChangeCode::ThermalRecovered` (8).
- `minimappr-ffi/src/lib.rs`: the v5 line now also lists
  `FieldDeviceSetup.display_name`, `FieldPictureNode.display_name` and
  `FieldDeviceNotice::ThermalRecovered`.

## Tests
- `LivePictureModelTest` (commonTest):
  - helpers for `FieldPictureCall`, call ids on bearings and detections,
    `displayName` on nodes;
  - `speciesRowsMergePhonesAndAttachTheMatchingBearing` now built from
    calls (2 calls → `callCount` 2, stale-bearing case kept);
  - new `speciesRowsCountCallsNotWindowsAndJoinTheBearingByCallId`: four
    detections with one `callId` → count 1. A newer, tighter same-label
    bearing that no call names is *not* picked; the call's own bearing is;
  - new `anchorlessCallIsAgedFromItsFirstWindow`;
  - new `phoneNamePrefersTheUserSetDisplayName` (the test C could not add):
    display name wins, blank falls back to the model, self is always
    "this phone", an unknown id is "partner";
  - `plotDrawsEveryHostBearingWithoutClientSideMerging` replaces the dedupe
    test;
  - the JSON test checks every new key, plus `display_name` and the kept
    top-level names.
- `KtorLoopbackSessionTest`: every joiner detection has a call id; some
  detection has an anchor; a call links to the bearing by
  `coupleBearingCallId`; the robin row's `callCount` equals the robin calls
  and is ≤ the 3 calls played; the row has a bearing; the JSON has `calls`
  and `bearing_call_id`.
- `SoloListeningSessionTest`: the solo detection is in a listed call heard
  only by this phone (the species list depends on it now).

## Results
- `field-app/scripts/gradlew_local.sh :shared:jvmTest :androidApp:assembleDebug`:
  BUILD SUCCESSFUL, 65 JVM tests, 0 failures (`LivePictureModelTest` 14,
  `KtorLoopbackSessionTest` 1, `SoloListeningSessionTest` 1). Gobley
  regenerated the bindings itself; the bindings in `shared/build` had been
  stale (pre-C) before this run.
- The first run failed only `MinimapprFfiBindingsTest.surfaceVersionMatchesTheShellExpectation`:
  it still expected surface 4. It now expects 5, and so does
  `androidApp/src/androidTest/.../FieldAppSmokeTest.kt` (the connected
  smoke test, not run here). `:androidApp:assembleDebugAndroidTest` compiles.
- `cargo test -p minimappr-ffi`: green (Rust changes are doc comments only).

## Not done / notes
- No connected Android tests and no bench run (the main session does device
  work).
- The older progress notes (`app_skeleton_A.md:156`, `app_skeleton_D.md:165-172`)
  still describe the removed UI dedupe; they are historical and were left
  as written.
