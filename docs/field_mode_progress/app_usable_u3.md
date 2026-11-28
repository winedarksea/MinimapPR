# Field app usable — U3 Settings screen (Compose)

Branch `field-app-usable-u3`. Plan row: U3 (Wave 2). Owns `field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/*` and `commonTest/.../ui/settings/*`. Not wired into `FieldApp.kt` (U4).

## What landed (all commonMain, no Android types)

| File | Role |
|---|---|
| `ClassifierChainEditor.kt` | `interface ClassifierChainEditor { parseMembers(json); setMemberEnabled(json, id, enabled); setMemberMinimumConfidence(json, id, value) }`, `ClassifierChainMemberSummary(memberId, parentMemberId, switchedOn, enabled, minimumConfidence)` (M1 `FieldPhoneChainMember` fields), `ClassifierChainParseResult.Parsed/Invalid`, `ClassifierChainEditResult.Edited/Rejected`. |
| `FieldSettingsController.kt` | State holder: `state: StateFlow<FieldSettingsScreenState>`, `onIntent(FieldSettingsIntent)`. Every edit goes through `FieldUserSettingsStore.update`, so the injected validator decides. A rejection shows the violation inline until the next accepted edit of that control. Chain edits read the chain inside the store transform, so two quick edits can't overwrite each other. Session-wide intents are dropped while the authority is `Host`. |
| `FieldSettingsScreenStateBuilder.kt` | Pure: `(settings, model members, authority, local UI state) -> FieldSettingsScreenState`. Also `FieldSettingsModelGroups` (a run member plus its chain stages = one group/switch). |
| `FieldSettingsScreenState.kt` | Screen state records, `FieldSettingsSessionAuthority { ThisPhone, Host(hostValues: FieldHostSessionValues?) }`, `FieldHostSessionValues`, `FieldSettingsSliderRange`, model row/label types. |
| `FieldSettingsIntent.kt` | All user actions + `FieldSettingsInlineProblemKey { Setting(field), ChainMember(memberId) }`. |
| `FieldModelStateLabels.kt` | K1 state → label/tone/kind (Ready, Not downloaded (size), Downloading n%, Waiting for Wi-Fi (K1 `waitingFor`), Checking download…, Not available on this phone, Failed: reason), source text, size, available actions. `FieldByteSizeText` (SI units). |
| `FieldSettingsScreenConfiguration.kt` | Slider ends that the validator leaves open (interval max 60 s, peak min −30 dBFS), steps, threshold range 0.05–0.95, group titles (`birdnet` → "Bird species", `yamnet` → "Drone detection"). |
| `FieldSettingsScreen.kt` | `FieldSettingsScreen(state, onIntent, navigation, modifier)` (stateless) + `FieldSettingsRoute(controller, navigation)`; `FieldSettingsNavigation(onBack, onOpenChirpLab, onOpenSyncStatus)`. |
| `FieldSettingsPhoneAndConnectionSections.kt`, `FieldSettingsModelsSection.kt`, `FieldSettingsChirpsSection.kt`, `FieldSettingsAboutSection.kt`, `FieldSettingsControls.kt` | Section composables and shared rows (slider that commits on drag end, whole-row switch / radio with 48 dp targets, inline problem, "Set by host" chip, Advanced toggle). Built on U1 `FieldCard`, `FieldSectionHeader`, `FieldStatusChip`, `FieldSpacing`, `fieldScreenInsetsPadding`. |
| `FieldBundledLibraryNotices.kt`, `FieldOpenSourceLicenceTexts.kt` | About's third-party list (Kotlin stdlib, coroutines, Compose MP, AndroidX, Ktor, OkHttp, Okio, JNA (Apache-2.0 option), ONNX Runtime (MIT), UniFFI (MPL-2.0), Rust crates) plus the full Apache-2.0 terms (verbatim, taken from a cargo-registry LICENSE-APACHE), the ONNX Runtime MIT text and the MPL-2.0 Exhibit A notice. This covers U1's stripped META-INF licence files. |
| `FieldSettingsTestTags.kt` | Stable tags for Wave 4 (see below). |

### Screen behaviour
- **This phone:** name field capped at `limits.phoneNameMaximumCharacters` while typing (with a counter). It saves trimmed on IME Done or when focus leaves the field.
- **Models:** rendered from `parseMembers(session.classifierChainJson)`, grouped as run member + chain stages. YAMNet and the drone head therefore share one "Drone detection" switch, which enables the run member first and then the stage, and disables in the reverse order. It is off by default because the default chain has it off. Each member shows its K1 state chip, size, source, licence + attribution (+ distribution caveat), a confidence-threshold slider, and Download / Cancel / Delete download as K1 allows. Section footer shows the total on-device bytes. A chain that can't be parsed is reported, not hidden.
- **Chirps:** schedule radio (silent until needed / periodic). Round interval (periodic only), air temperature and volume sliders draw their ranges from `validator.limits`. Band (RangeSlider, strictly below `chirpBandUpperExclusiveHz`) and waveform kind sit under Advanced. Violations show under their control; slot / lead-time violations (no control yet) still surface.
- **Connection:** "Download models on mobile data" switch. Relay address under Advanced (blank = built-in relay → stored as null).
- **About:** version text (passed in), model licences, library notices, expandable full licence texts, and Developer tools (Chirp lab, Sync status panel) through callbacks.
- **Joined session** (`authority = Host`): Models and Chirps show the host's values with a "Set by host" chip. Switches, thresholds, schedule, interval, temperature, band and waveform are disabled, and their intents are dropped. Volume, phone name, connection and model download/delete stay editable because they are per phone. `Host(null)` shows "Waiting for the host's … settings" instead of this phone's values.

## Integration (U4 / Wave 3) — what to inject

```kotlin
val controller = FieldSettingsController(
    settingsStore = /* AndroidFieldUserSettingsStoreFactory.open(...) — process-wide K2 store */,
    modelStore = /* AndroidFieldModelStoreFactory.createAndStart(...) — K1; call refresh() when Settings opens */,
    chainEditor = /* R2-backed ClassifierChainEditor (below) */,
    validator = /* the same FieldSettingsValidator the store uses (R2-backed) */,
    sessionAuthority = /* StateFlow: ThisPhone unless this phone joined a session; Host(hostValues) from session_settings() */,
    appVersionText = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})",
    scope = /* screen/ViewModel scope */,
)
FieldSettingsRoute(controller, FieldSettingsNavigation(onBack = ..., onOpenChirpLab = ..., onOpenSyncStatus = ...))
```

- Wrap the screen in `FieldTheme` (U1). The screen applies `fieldScreenInsetsPadding()` itself and supplies its own `Surface`.
- The validator passed to the controller must be the one the store validates with, because slider ranges come from its `limits`.
- `FieldHostSessionValues` maps from R2 `FieldSessionSettings`. Its `classifierMembers` comes from `default chain parse` with `switchedOn`/`enabled`/`minimumConfidence` overridden by the host's `classifier_members` (model id → member id via the M1 registry: 3 birdnet, 4 yamnet, 5 drone_head). A default member that is absent from the host list is off.

## Test tags (Wave 4)
`settings-screen`, `settings-back`, `settings-section-{phone,models,chirps,connection,about}`, `settings-phone-name`, `settings-model-group-<id>`, `settings-model-group-switch-<id>` (`birdnet`, `yamnet` = drone detection), `settings-model-member-<id>`, `settings-model-state-<id>` (FieldStatusChip; tone via `FieldComponentTestTags.toneMarkerTag(tag, tone)`), `settings-model-threshold-<id>`, `settings-model-action-<id>-{download,cancel_download,delete}`, `settings-problem-member-<id>`, `settings-problem-<field_lowercase>`, `settings-{models,chirps}-set-by-host`, `settings-{models,chirps}-waiting-for-host`, `settings-models-chain-problem`, `settings-schedule-{silent_until_needed,periodic}`, `settings-round-interval`, `settings-chirp-peak`, `settings-air-temperature`, `settings-chirp-advanced`, `settings-chirp-band`, `settings-waveform-<kind_lowercase>`, `settings-allow-mobile-data`, `settings-connection-advanced`, `settings-relay-address`, `settings-app-version`, `settings-developer-chirp-lab`, `settings-developer-sync-status`, `settings-licence-text-<kind_lowercase>`. All are constants or functions on `FieldSettingsTestTags`.

## Tests
commonTest `ui/settings/` (they also run under testDebugUnitTest):
- `FieldSettingsControllerTest` (13): drone detection is one switch over YAMNet + head and off by default; the toggle switches both on and off and leaves BirdNET alone; an accepted threshold is saved in the chain; a threshold rejected by the validator shows inline on that member, keeps the saved value, and the next accepted edit clears it; a chain-editor rejection shows on the member; a rejected interval shows under its control and clears; slider ranges come from limits; joined-session read-only mode (host values shown, session edits dropped with 0 store writes, volume and model download still work); waiting for host values; leaving the session restores editing; phone-name cap + trimmed commit; blank relay → null; unreadable chain reported.
- `FieldModelStateLabelsTest` (9): ready + three sources, downloadable missing (size + Download), not available on this phone (incl. unknown member), downloading 50% + Cancel, waiting for Wi-Fi, failed (reason, Download + Delete), only downloaded copies deletable, byte formatting, slider snapping / step count. This last test caught a real float truncation bug in `interiorStepCount`.
- `FieldSettingsTestFakes.kt`: `FakeClassifierChainEditor` (compact text form standing in for R2's JSON FFI), `FakeFieldSettingsValidator`, `FakeFieldUserSettingsStore` (same validate-then-save contract), `FakeFieldModelStore`, fixtures.

Gate (2026-11-28): `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug` BUILD SUCCESSFUL. jvmTest 136/136 and testDebugUnitTest 82/82, 0 failures. The 22 new settings tests run in both.

## Deviations
- **Threshold edits need an editor function that R2's planned FFI does not list.** The plan's FFI has `parse_field_phone_classifier_chain` + `set_chain_member_enabled` only. `ClassifierChainEditor.setMemberMinimumConfidence` writes the field_phone `member_min_confidence` override (M1's schema field), and its value must sit in 0..1 (M1 validation).
- `FieldSettingsLimits` has no maximum round interval and no minimum chirp peak, so those slider ends live in `FieldSettingsScreenConfiguration`. Only the validator's bounds are validity bounds.
- Host values arrive as `FieldHostSessionValues` (a typed record, not chain JSON), because the wire carries model ids + thresholds and not the chain document.
- Chirp duration, slot and lead time have no controls (the plan didn't ask for them). Their violations still surface inline.
- Licence-text expansion is Compose-local state (`rememberSaveable`), not controller state. It is purely presentational.

## Needed from other phases / integration
1. **R2 / integration:** a real `ClassifierChainEditor`:
   - `parseMembers` → `parse_field_phone_classifier_chain(json)` mapped to `ClassifierChainMemberSummary`.
   - `setMemberEnabled` → `set_chain_member_enabled`.
   - `setMemberMinimumConfidence` → a new FFI `set_chain_member_min_confidence(json, member_id, value)`. It would be a thin wrapper over a `FieldPhoneClassifierChain` setter that writes `contexts.field_phone.member_min_confidence[member_id]` and re-validates. Map `FieldFfiError` → `Rejected(detail)`.
2. **U4:** route Start's top-bar Settings to `FieldSettingsRoute`, and move the existing Chirp lab / sync panel under the two developer callbacks. Home's phone-name field can go once Settings owns the name.
3. **I1:** expose the session authority (`Host(...)` while joined, from `session_settings()` + `SessionSettingsApplied` notices).
4. **Licences:** the library list is hand-maintained (`FieldBundledLibraryNotices`). A generated list (Gradle licence plugin + `cargo about`) would be the robust follow-up before distribution beyond the bench. Model licence caveats (BirdNET acceptable use, drone-head training data) come from K1's catalog and are shown as-is.
