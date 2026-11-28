# Field app usable — K2 Settings store (Kotlin)

Branch `field-app-usable-k2`. Not wired into the service or activity (I1/U3 do that).

## What landed

All in `field-app/shared/src/commonMain/kotlin/com/minimappr/field/settings/` unless noted.

| File | Role |
|---|---|
| `FieldUserSettings.kt` | `FieldUserSettings(session, device)`, `FieldSessionPreferences`, `FieldDevicePreferences`, exactly the Appendix fields (FFI types `FieldChirpScheduleMode`, `FieldChirpWaveformSpec`, `FieldStereoChannel`). |
| `FieldUserSettingsStore.kt` | `interface FieldUserSettingsStore { val settings: StateFlow<FieldUserSettings>; suspend fun update(transform): FieldSettingsUpdateResult }`; `FieldSettingsUpdateResult.Applied(newSettings) / Rejected(violations)`; `FieldSettingViolation(field: FieldSettingField, detail)`; extension helpers `updateSessionPreferences {}` / `updateDevicePreferences {}`. |
| `FieldClassifierChainDefaults.kt` | `fun interface FieldClassifierChainDefaults { fun defaultClassifierChainJson(): String }`. Wave 2 backs it with FFI `default_field_phone_classifier_chain_json()`. No empty-string "use Rust default" sentinel. |
| `FieldUserSettingsDefaults.kt` | `FieldUserSettingsDefaults.create(chainDefaults, defaultPhoneName, meshTuningDefaults = defaultFieldMeshTuning())`; `FieldUserSettings.toFieldMeshTuning(baseTuning = defaultFieldMeshTuning())` (for I1 and the Rust validator). |
| `FieldSettingsValidator.kt` | `interface FieldSettingsValidator { val limits: FieldSettingsLimits; fun validate(settings): List<FieldSettingViolation> }` + `FieldSettingsLimits` (slider bounds for U3). |
| `FieldKotlinOwnedSettingsChecks.kt` | Checks Rust never sees (negative ms before the u64 conversion, blank chain JSON, phone-name cap, unknown capture-source wire name, blank relay URL). Any validator, including the Wave 2 one, should run these. |
| `MirroredRustLimitsFieldSettingsValidator.kt` | **TEMPORARY**: hand mirror of `FieldMeshTuning::validate` + `validate_waveform_spec` (2026-11-28 constants), reports every violation. Replace with the Rust-backed validator. |
| `FieldUserSettingsPreferencesCodec.kt` | Preference keys (`session_*` / `device_*`), schedule-mode wire names; waveform kind / channel reuse `ChirpLabWireNames`. Only values that differ from defaults are stored. |
| `FieldLegacyPhoneNameMigration.kt` | `fun interface FieldLegacyPhoneNameSource` + a DataStore `DataMigration` that imports the saved name once and sets a `migration_legacy_phone_name_done` marker. |
| `DataStoreFieldUserSettingsStore.kt` | Implementation. `suspend open(dataStore, defaults, validator, scope)` waits for the first read so `settings` never shows defaults in place of saved values. `update` validates the whole transformed value inside `DataStore.edit` (serialised, atomic); a rejection writes nothing. |
| `FieldUserSettingsDataStoreFactory.kt` | `create(absoluteFilePath, legacyPhoneNameSource?, scope)`: KMP `PreferenceDataStoreFactory.createWithPath` (okio), so tests run on the JVM over a temp file. A corrupt file resets to defaults. |
| `androidMain/.../settings/AndroidFieldUserSettingsStoreFactory.kt` | Process-wide DataStore at `filesDir/datastore/field_user_settings.preferences_pb`, legacy migration from `AndroidPhoneNamePreferences`, default name = tidied model name. `open(context, identity, chainDefaults, validator)`; open once per process and share it. |
| `androidMain/.../session/AndroidPhoneNamePreferences.kt` | Now implements `FieldLegacyPhoneNameSource` (`savedPhoneNameOrNull()`); `load()`/`save()` are unchanged for the current callers; adds top-level `defaultAndroidPhoneName()`. |

## Defaults

Session and chirp values come straight from FFI `default_field_mesh_tuning()`, which is what a launch with no overrides uses today: periodic, 10 000 ms interval, 1 000 ms lead, slot from core `MeshConfig`, up-down hyperbolic 12–18 kHz waveform with the core duration, 20 °C, peak −3 dBFS, channel null (per-model table). Capture source null (normal preference chain), metered download false, relay null (build default), phone name = model name. Chain JSON comes from the injected provider. A test checks the literal values and that `toFieldMeshTuning()` of the defaults equals `defaultFieldMeshTuning()`.

## Persistence semantics (integrators should know)

- Untouched settings are not written, so new build defaults reach users who never changed them. Setting a value back to its default removes the key. This also applies to `classifierChainJson`: an edited chain (e.g. drone enabled) is stored as a whole JSON and stops following later default-chain changes. U3/R2 may want per-member overrides later.
- Nullable device settings must default to null (the codec `require`s it), because an absent key is how null is stored.
- An enum name this build doesn't recognise (written by a newer build) reads as unset.
- Stored values are not re-validated on load. Validation runs only in `update`.
- The legacy SharedPreferences name is copied in, not deleted, because Home and the session runner still read it until I1/U3 move them. A phone with no legacy name is not marked migrated, so a name the old Home saves later is imported on the next start.

## Tests

`:shared:jvmTest`. New in `shared/src/jvmTest/kotlin/com/minimappr/field/settings/`, 16 tests, all pass:
- `DataStoreFieldUserSettingsStoreTest` (6): defaults, round trip across reopen, session vs device scopes kept apart (on-disk keys too), back-to-default removes the key, rejection keeps old values in memory and on disk, concurrent updates both land.
- `FieldLegacyPhoneNameMigrationTest` (5): import, blank stays blank, no legacy → model name, no re-import after the marker, legacy saved after an unmigrated start is imported later.
- `MirroredRustLimitsFieldSettingsValidatorTest` (5).
- Shared fixtures: `FieldUserSettingsTestFixtures.kt` (fake chain defaults, fake legacy source, temp-file open/close helper).

Full gate (`:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug`): BUILD SUCCESSFUL; jvmTest 82/82, testDebugUnitTest 50/50.

## Deviations

- The validator interface also carries `limits: FieldSettingsLimits`, because the plan says slider limits come from Rust validation and U3 needs them. Wave 2 may reshape it to match `field_mesh_tuning_limits()`.
- `FieldSettingField` enum (field-level violations) is new. Wave 2 maps Rust errors onto it.

## Needed from other phases / integration

- **Wave 2 (R2):** a `FieldClassifierChainDefaults` backed by `default_field_phone_classifier_chain_json()`. A `FieldSettingsValidator` backed by `validate_field_mesh_tuning(settings.toFieldMeshTuning())` + `field_mesh_tuning_limits()` + `parse_field_phone_classifier_chain(json)` (→ `CLASSIFIER_CHAIN_JSON`), still running `FieldKotlinOwnedSettingsChecks.violations(...)`. Then delete `MirroredRustLimitsFieldSettingsValidator`.
- **I1/U3:** open the store once per process via `AndroidFieldUserSettingsStoreFactory.open(...)`. Move Home's phone-name field and the session runner's `displayName` from `AndroidPhoneNamePreferences.load()/save()` to `settings.value.device.phoneName` / `updateDevicePreferences`, with a cap via `limits.phoneNameMaximumCharacters` (the store rejects over-long names rather than truncating). After that, `AndroidPhoneNamePreferences` can shrink to the migration source.
