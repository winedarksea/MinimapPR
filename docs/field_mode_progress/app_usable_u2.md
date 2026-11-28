# Field app usable — U2 Live screen

Branch `field-app-usable-u2`. Plan row: U2 (Wave 2).

## What landed

New package `shared/src/commonMain/kotlin/com/minimappr/field/ui/live/` (`com.minimappr.field.ui.live`). It replaces
`ui/LiveScreen.kt`, `ui/RelativePlot.kt`, `ui/RelativePlotGeometry.kt`, `ui/LiveStatusSummary.kt`, `ui/SpeciesSummary.kt`,
`ui/CoupleBearingSigma.kt`, `ui/PhoneLabelPlacement.kt` and `ui/SoundCategory.kt`. All of those files are deleted or moved.
The renderer no longer has a "couple" code path anywhere.

| File | Responsibility |
|---|---|
| `LiveSceneModel.kt` | `LiveSceneModel` (metres only): `phones`, `positions` (gated, with 1σ radius), `directions` (apex + rays + σ + near-field curves), `heardNearby` rings, view centre / half-extent / scale bar. `LiveSceneFrameKind { SINGLE_PHONE, SYNTHESIZED_PAIR, SOLVED_LAYOUT }`, `LiveSoundKey(labelId)` |
| `LiveSceneFrameResolution.kt` | Picks the frame. Uses the solved layout when this phone and at least one other share an island with positions; it moves this phone to the origin and turns this phone → its lowest-id partner onto +x. Otherwise a **synthesized pair** (this phone at the origin, partner at (d, 0); d = the newest couple bearing's baseline, else the host's live peer range). Otherwise this phone alone |
| `LiveSceneBuilder.kt` | `FieldSessionPicture.liveSceneModel(LiveSceneInputs)`. Each sound is drawn as the best thing the picture supports: a **gated position**, else its entity bearing fan (one ray from the measuring phone), else the pair directions (two rays mirrored about the pair line), else a "heard nearby" ring around each phone that heard its newest call. A pair bearing is just a direction with two rays, so the renderer has no pair path |
| `LiveEntityPositionUncertainty.kt` | `LiveEntityPositionUncertaintyReader` (the seam that reads R2's entity field). Unknown means not drawn as a position. JSON key constant `ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY = "horizontal_position_uncertainty_m"` |
| `LiveSceneExtent.kt` | `niceScaleBarLength`, view fit (array spans × `plotMinimumHalfWidthBaselines`, minimum metres, widened so every position's uncertainty circle fits, capped) |
| `LiveSceneRenderer.kt` | `interface LiveSceneRenderer { @Composable fun Scene(scene, highlightedSoundKey, modifier) }`: the seam for a later map renderer |
| `CanvasLiveSceneRenderer.kt` | Canvas renderer with no map tiles: faint dashed range rings at scale-bar steps, array edges, layout-uncertainty discs, ±σ wedges, rays (dashed when σ is unclear), near-field curves, position discs, heard-nearby rings, labels on pills, scale bar with end ticks. Shapes fade with age. The tapped species stays at full strength and everything else dims. Colours come from `MaterialTheme.colorScheme`, so light and dark both work. The rounded surface has a hairline border and a spoken content description |
| `LiveSceneProjection.kt` | metres → px (fit, centre, y flip); pure, tested |
| `LiveSceneLabelPlacement.kt` | `placeLiveSceneLabels`: N phone labels never overlap each other or another dot. Each label tries below, then above, right, left, clamped inside the canvas |
| `LiveStatusModel.kt` | Header title ("Hosting · Wi-Fi", "Joined Pixel 7a · Cellular", "Listening solo"). The transport comes from `sync.transportUnsealed`. Also header phones with sync state, the status line, and problem chips |
| `LiveSpeciesRows.kt` | `speciesRows` (moved from `SpeciesSummary.kt`, plus `heardByNodeIds` and `newestCallHeardByNodeIds`) |
| `LiveCoupleBearingWording.kt` | `coupleBearingText`, `shortCoupleBearingText`, `hasLargeSigma` (moved) |
| `LiveSoundCategory.kt` | `FieldSoundCategory`, `soundCategory`, `isHumanVoice` (moved) |
| `LiveSpeciesCards.kt` | `LiveSpeciesCard` (name, confidence, call count, last heard, `where: LiveSoundWhere = Position / Direction / HeardNearby`) and its wording |
| `LiveScreenModel.kt` | `liveScreenModel(serviceStatus, liveViewConfiguration, screenConfiguration, uncertaintyReader)`: the whole screen as a pure model, plus scene hints |
| `LiveScreen.kt` / `LiveHeader.kt` / `LiveSpeciesList.kt` / `LiveInviteCard.kt` | Composables built on U1's `FieldCard`, `FieldStatusChip`, `FieldSyncDot` and `FieldSectionHeader` |
| `LiveScreenConfiguration.kt` | New knobs: **`positionMaximumHorizontalUncertaintyMeters = 3.0`**, entity / heard-nearby caps, extent margin, canvas margin, invite countdown refresh |
| `LiveScreenTestTags.kt` | Stable tags (below) |

Two files were split out of the deleted `SpeciesSummary.kt` and kept in package `com.minimappr.field.ui`, so the androidApp
notification and `AndroidPhoneNamePreferences` imports stay unchanged:
- `ui/NotificationSpeciesSummary.kt`: `NotificationSpeciesSummary`, `rendersSameAs`, `notificationSpecies`, `SCORE_DISPLAY_DECIMALS`
- `ui/PhoneDisplayNames.kt`: `phoneName`, `displayPhoneModel`

### Screen behaviour
- **Header:** the title, then Stop. Below it, each phone with a `FieldSyncDot`: OK when the phone is placed in the scene frame, WARNING otherwise. This phone is OK when solo or when at least 2 phones are synced.
- **Status line** follows the synced phone count, which is `scene.phones.size`:
  - 1 phone: "Listening". In a session it adds one of "Listening. Syncing with N other phone(s)…", "Listening. Waiting for phones to join." or "Listening. Connecting to the host…".
  - 2 phones: "2 phones synced — showing directions. Add a third to pinpoint."
  - N ≥ 3: "N phones synced — pinpointing."
  - Before the first picture: "Starting session…".
- **Problem chips:** "Phone warm: not naming sounds" (thermal latch) · "Bird model missing" / "Bird model failed to load" (classifier availability) · "Speaker muted or too quiet" (own `last_local_round.own_chirp_inaudible` or own id in `muted_node_ids`) · "<phone>: speaker muted or too quiet" (host sees other muted emitters) · "Connection lost" (had a partner, 0 connected) · "Stopped: <failure>".
- **Scene hints** under the canvas, in plain words:
  - Solved layout: "not aligned to north". An MDS layout frame is arbitrary, so the scene never claims north and draws no north arrow.
  - Mirrored rays: "each direction is drawn twice…".
  - Single phone: "rings around the phone that heard them".
- **Invite card:** shown when `inviteCard != null`.
  - Wi-Fi: "Others on this Wi-Fi will see '<name>' under Join."
  - Cellular: the code in a large monospace font, a live "Expires in m:ss" / "Code expired", "N of M wrong attempts" (warning colour, hidden at 0) and a **New code** button that calls `onRequestNewJoinCode`.
- **Species:** bird cards (unnamed labels included, as before), newest first. Each card shows name, confidence, "N calls · 12 s ago" and where the sound was:
  - a position: "about 6.2 m from Pixel 3a (±1.5 m)"
  - a pair direction, worded as before
  - an entity fan: "direction from X (±N°)"
  - otherwise: "heard near …"

  Tapping a card highlights its shapes in the scene (`FieldCardEmphasis.HIGHLIGHTED`). Tapping again clears it. "Other sounds (N)" sits below, collapsed behind Show / Hide.

## Public API for integrators

```kotlin
// Entry point: same first three parameters as before, so FieldApp keeps compiling.
@Composable fun LiveScreen(
    serviceStatus: FieldServiceStatus, configuration: FieldLiveViewConfiguration, actions: FieldAppActions,
    inviteCard: LiveInviteCardState? = null, onRequestNewJoinCode: () -> Unit = {},
    screenConfiguration: LiveScreenConfiguration = LiveScreenConfiguration(),
    sceneRenderer: LiveSceneRenderer = CanvasLiveSceneRenderer(screenConfiguration),
    entityPositionUncertainty: LiveEntityPositionUncertaintyReader = LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    modifier: Modifier = Modifier)

sealed interface LiveInviteCardState {
    data class WifiSession(val advertisedSessionName: String)
    data class CellularJoinCode(val displayCode: String, val expiresAtUnixMs: Long, val failedAttempts: Int, val maximumFailedAttempts: Int) }
// U4 maps K4's HostJoinCodeDisplay field for field onto CellularJoinCode; onRequestNewJoinCode -> SessionEntryActions.reissueJoinCode().
```

Test tags (`LiveScreenTestTags`):
- `field-live`, `-header-title`, `-stop`, `-phones`, `-status-line`, `-problems`
- `-scene`, `-scene-hints`, `-species`, `-species-empty`
- `-other-sounds`, `-other-sounds-toggle`, `-other-sounds-list`
- `-invite`, `-invite-wifi`, `-invite-code`, `-invite-countdown`, `-invite-failed-attempts`, `-invite-new-code`
- Per-instance:
  - `phoneSyncDot(nodeId)` → `field-live-phone-<id>`, with U1's tone marker inside
  - `problemChip(kind)` → `field-live-problem-<kind>`
  - `speciesCard(key)` → `field-live-species-<labelId|unnamed>`

## Tests run
- `:shared:jvmTest`: **123 tests, 0 failures**. This includes the migrated `ui/live/LivePictureModelTest` (14) and the new `ui/live/LiveSceneModelTest` (9). Shared fixtures are in `ui/live/LiveTestPictures.kt`. `KtorLoopbackSessionTest` still passes; only its import changed.
- `:androidApp:assembleDebug`: OK.
- What the tests cover:
  - Scene for 1 phone: heard-nearby ring.
  - Scene for 2 phones: synthesized pair seen from node B (axis π), mirrored rays and mirrored near-field curves; pair from the host's peer range; no pair when unranged.
  - Scene for 3 phones: layout turned onto this phone, the 4th member unsynced in the header, status lines.
  - Uncertainty gate: under the limit gives a position; over it falls back to the entity fan with the correct scene angle; unknown gives a heard-nearby ring.
  - A positioned sound drops its pair rays and widens the view.
  - Species card "where" for each case; invite countdown and wrong-attempt wording.
  - Projection; N-label placement never overlaps.
  - Status line and chips; header title Wi-Fi / Cellular / solo.
  - Every old bearing-wording, species-row, notification and JSON-key assertion.
- Not run: no device or screenshot check (no adb in this phase). The Canvas visuals still need an on-phone look in Wave 4, in light and dark on the 720p A03s.

## Deviations
- **Where the uncertainty is read.** The UI consumes the FFI `FieldSessionPicture`, not JSON, and R2's appended `FieldPictureEntity` field does not exist yet. So the gate reads it through `LiveEntityPositionUncertaintyReader.FROM_PICTURE`, which returns null (unknown) today. Unknown is never drawn as a position. That is the correct gate, not a fallback. The JSON key is documented as a constant for the `SESSION_PICTURE` writer.
- **The scene does not follow north.** The scene follows this phone: it is at the origin and its lowest-id partner is on +x, for both a solved layout and a synthesized pair. The layout solve's frame has arbitrary rotation and may be reflected, so a north arrow would be a lie. The "frame hint" is therefore the plain-words note under the scene, not a compass glyph.
- **The status line adds a short tail when alone in a session.** It says what the phone is waiting for, instead of a bare "Listening" while partners sync.
- **BirdNET counters dropped from Live.** The old status strip showed "BirdNET ✓ · 120 ms · 42 windows · N dropped". The Live screen now shows only problems. The counters are still in dumpsys and the developer session panel.
- **Pair rays shown with 3+ phones.** With 3+ phones, couple bearings are still drawn as mirrored rays for sounds that have no gated position. This is the "fall back to direction" rule. They disappear for a sound once it is positioned.
- `FieldLiveViewConfiguration` (in `FieldAppConfiguration.kt`, not owned) is unchanged. The new knobs live in `LiveScreenConfiguration`.

## Edits outside owned files (minimal, compile-only)
- `ui/FieldApp.kt`: one added import, `com.minimappr.field.ui.live.LiveScreen`. The call site is unchanged.
- `jvmTest/.../session/KtorLoopbackSessionTest.kt`: one import changed, `ui.speciesRows` → `ui.live.speciesRows`.

## Needed from other phases / integration
1. **After R2 merges** (`FieldPictureEntity` gains the horizontal position uncertainty):
   - In `ui/live/LiveEntityPositionUncertainty.kt`, set `FROM_PICTURE = LiveEntityPositionUncertaintyReader { it.<fieldName> }`, using R2's Kotlin property name, for example `horizontalPositionUncertaintyM`. Until then no position is ever drawn, by design.
   - Add `put("horizontal_position_uncertainty_m", entity.<fieldName>)` to `pictureEntity()` in `session/FieldSessionPictureJson.kt`, so the bench scorer sees what the gate saw.
2. **U4 (`ui/FieldApp.kt`):**
   - Pass `inviteCard` and `onRequestNewJoinCode` to `LiveScreen` from `SessionEntryState`. `HostingWifi` → `WifiSession(<this phone's name>)`. `HostingCellular(joinCode, …)` → `CellularJoinCode(joinCode.displayText, joinCode.expiresAtUnixMs, joinCode.failedAttempts, joinCode.maximumFailedAttempts)`.
   - Wrap in `FieldTheme` so the dark palette applies. The components already fall back to the light status palette.
3. **Wave 4 UI tests:** use the tags above. Phone dots carry U1's tone-marker tags (`field-live-phone-<id>-tone-ok`).
4. **Optional:** fold `LiveScreenConfiguration` into `FieldAppConfiguration` if one config root is wanted (`FieldAppConfiguration.kt` is not U2's file).
