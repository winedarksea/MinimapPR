# Field app round 2, Phase C: mic-only recovery, phone name, notification age

Branch `field-app-round2-C` (from `field-app-skeleton` @ 6b00b65), worktree
`../MinimapPR-round2-C`. Not committed. Plan:
`~/.claude/plans/let-s-make-a-plan-dapper-sphinx-…md`, Phase C.

## Versions: no bump here
Phase C bumps neither `FIELD_PROTOCOL_MINOR_VERSION` nor
`FIELD_FFI_SURFACE_VERSION`. Its wire and FFI additions ship under Phase A's
bumps (protocol minor 2 → 3, FFI 4 → 5):
- wire: `JoinRequest.display_name`, `SessionMemberRecord.display_name`
  (both `#[serde(default)] Option<String>`, last field), and
  `NodeStatusChangeCode::ThermalRecovered = 8`;
- FFI: `FieldDeviceSetup.display_name`, `FieldPictureNode.display_name`
  (both `Option<String>`, `#[uniffi(default = None)]`, last field), and
  `FieldDeviceNotice::ThermalRecovered`.

The comments at the new fields say "minor 3". When merging after A, add a
line for these to A's `FIELD_PROTOCOL_MINOR_VERSION` doc comment
(`field_message.rs:32-34`) and to the FFI version comment (`lib.rs:43`).

Compatibility notes:
- `wire_code_enum!` decodes an unknown code as raw/unknown, so an older peer
  ignores `ThermalRecovered`.
- Postcard and appended fields: a newer peer's trailing bytes are ignored by
  an older decoder (`take_from_bytes`), so new → old works. Old → new does
  **not**, even with `#[serde(default)]`: postcard's `SeqAccess` reads every
  declared field and fails at end of input (postcard 1.2.0
  `de/deserializer.rs:151`). This was already true of the minor-1
  `reporter_attitude` precedent. It holds only because both phones run the
  same build. Recorded here so nobody relies on old → new.

## `display_name` placement decision
`NodeDescriptor` is embedded in `JoinRequest` (last field) and in
`SessionMemberRecord` (followed by `self_path_length_m`). It is **not last
everywhere**, so appending to `NodeDescriptor` would break the
`SessionMemberRecord` layout. As the plan says, `display_name` goes on
`JoinRequest` and on the host's join record, `SessionMemberRecord`. Both are
outer message bodies: event-log entries carry encoded frames, so the record
is the outer body of its own frame. The session picture builds nodes from
the mirrored `SessionMemberRecord`s, so joiners and successor hosts all get
the name. `platform_name` stays the config key on the wire.

## What changed

### Rust: mic-only latch recovery
- `minimappr-core/src/mesh/node_thermal_latch.rs` (new): `ThermalMicOnlyLatch`.
  - It latches below `node_mic_only_below_headroom`, and only when the node
    is not already Mic-only.
  - It recovers once headroom ≥ `node_mic_only_recover_above_headroom` has
    held unbroken for `node_mic_only_recover_hold_ms`. Any warm sample
    restarts the hold.
  - `release_to_sticky_cause()` is called on `ShedClassification`.
  - The hold is measured on the headroom samples, which the shell polls
    every 10 s (`thermalPollIntervalMilliseconds`). Recovery can therefore
    land up to one poll after the 60 s hold.
- `minimappr-core/src/mesh/config.rs:315-318, 329-330`:
  `ThermalConfig.node_mic_only_recover_above_headroom = 0.55` and
  `node_mic_only_recover_hold_ms = 60_000`.
- `minimappr-core/src/mesh/node_state_machine.rs`:
  - `:22` imports the latch.
  - `:104` adds `NodeUserNotice::ThermalRecovered`.
  - `:165-170, :191, :208` add the `display_name` and `thermal_latch` fields.
  - `:293-306`: the `ThermalHeadroom` arm uses the latch and sends
    `ThermalMicOnly` or `ThermalRecovered` plus a notice. `ShedClassification`
    releases the latch, so it stays sticky.
  - `:402`: `JoinRequest.display_name`.
- `minimappr-core/src/protocol/wire_codes.rs:153`: `ThermalRecovered = 8`.
- `minimappr-core/src/mesh/host_message_handling.rs:103-115`: on
  `ThermalMicOnly` or `ThermalRecovered`, the host sets `member.mic_only`.
  Recovery clears it unless the phone has no classifier. If the rota is
  enabled, the host also calls `refresh_rotas()` at once. Before this, duty
  was re-dealt only on a layout change, so a recovered phone (or the partner
  covering for a hot one) could wait a whole layout cycle.
  `host_state_machine.rs:263` makes `refresh_rotas` `pub(super)`.
  `pr_seeds` stays green with this.
- `minimappr-core/src/mesh/mod.rs:55-57` registers the module and its tests.
- `minimappr-ffi/src/mesh_device.rs:78, 97`:
  `FieldDeviceNotice::ThermalRecovered` and its mapping.

### Rust: display name
- `protocol/session_messages.rs:38`: `JoinRequest.display_name`.
  `protocol/mesh_messages.rs:75`: `SessionMemberRecord.display_name`.
- `mesh/host_membership.rs:53`: `admit(…, display_name, …)` copies it into
  the record. `host_message_handling.rs:45` passes the joiner's.
  `host_state_machine.rs:125, 134`: `new_session` takes `host_display_name`.
  The mesh sim passes `None` (`minimappr-mesh-sim/src/scenario_runner.rs:145`).
- `minimappr-ffi/src/mesh_device.rs`:
  - `:64` `FieldDeviceSetup.display_name`; `:130` in `DeviceState`;
  - `:281` trims it, and blank becomes `None`;
  - `:183, :317, :324, :335` set it on the host and joiner nodes and on the
    host's own member record.
- `minimappr-ffi/src/session_picture.rs:65, 356`: `FieldPictureNode.display_name`.
  It is last, with a uniffi default, so existing Kotlin positional
  constructors (`LivePictureModelTest`) still compile.

### Kotlin
- `FieldAppConfiguration.kt:200-213`: `FieldLiveViewConfiguration.notificationAgeRefreshSeconds = 30`
  and a new `FieldIdentityConfiguration(phoneNameMaximumCharacters = 24)`.
  `:222` registers it in `FieldAppConfiguration.identity`.
- Name lookup is changed in one place only,
  `ui/SpeciesSummary.kt:37-51` `FieldSessionPicture.phoneName`. It returns
  "this phone" for self, then the non-blank `displayName`, then the tidied
  `platformName`, then "partner". Species rows, plot labels and bearing
  wording all already go through it, so it survives Phase E's
  `speciesRows` rewrite.
- `ui/SpeciesSummary.kt:54, 154`: `NotificationSpeciesSummary` gains
  `newestDetectionSessionTimeNs`, defaulted and set in `notificationSpecies`.
- `ui/NotificationAgeText.kt` (new) has two functions:
  - `notificationAgeText(ageSeconds)` gives "just now" (< 60 s), "N min ago"
    (< 1 h) or "N h ago";
  - `NotificationSpeciesSummary.withAgeText(pictureSessionTimeNs)` appends
    " · <age>" to the text.
- `androidApp/.../FieldCaptureForegroundService.kt:151-175`:
  - `combine` the distinct newest-bird flow with an age ticker every
    `notificationAgeRefreshSeconds`;
  - word the age from the latest picture time, and post only when the
    worded summary changes;
  - `setOnlyAlertOnce(true)` was already set in `FieldCaptureNotification`.
- Phone name:
  - `shared/src/androidMain/.../session/AndroidPhoneNamePreferences.kt`
    (new): SharedPreferences `field_identity/phone_name`. When unset it
    returns the tidied model name. `save` caps the name to
    `phoneNameMaximumCharacters`.
  - `FieldMainActivity.kt:23, 55-56, 93, 99, 161` loads it, shows it on Home
    and saves each edit.
  - `ui/HomeScreen.kt:28, 37-50` adds a "This phone's name" field (test tag
    `field-home-phone-name`). `ui/FieldAppActions.kt:16` adds
    `onPhoneNameChanged`, and `ui/FieldApp.kt:59, 80` passes the name to Home.
  - `AndroidFieldSessionRunner.kt:138` reads the saved name into the device
    setup. `session/FieldSessionIdentity.kt:50, 62` adds `displayName` to
    `deviceSetup`; blank becomes null.
  - `session/FieldSessionPictureJson.kt:72` adds `nodes[].display_name` to
    `SESSION_PICTURE`, per the Phase D JSON contract.
- Mic-only display:
  - `session/FieldSessionController.kt:11, 50, 231, 255-262`:
    `FieldSessionStatus.micOnlyForThermal` is set by `MIC_ONLY_FOR_THERMAL`
    and cleared by `THERMAL_RECOVERED`. It is a flag rather than the notice
    history, because the history is capped and can roll past the notice.
  - `ui/LiveStatusSummary.kt:24`: while it is set, the status strip adds the
    line "Phone too warm: not naming sounds until it cools". The line goes
    away on recovery, and `THERMAL_RECOVERED` appears in the notice history.

## Tests
- `minimappr-core/src/mesh/node_thermal_latch_tests.rs` (new, 6 tests):
  - the hysteresis band holds the latch;
  - the hold must be unbroken, a dip restarts it, and 1 ms short is not
    enough;
  - duty returns, `ThermalRecovered` is sent, and the node can latch again;
  - `ShedClassification` stays sticky;
  - a phone with no classifier never latches;
  - host side: both `SessionMemberRecord`s log the display names, and
    `ThermalRecovered` clears `member.mic_only`.
- `minimappr-ffi/tests/two_device_session.rs:45`
  `both_pictures_carry_each_phones_display_name`. The test phones join with
  "Phone <id>" (`tests/support/two_phone_session.rs:36-44`).
- `minimappr-core/tests/protocol_messages.rs:67, 313`: the round-trip
  fixtures carry `display_name`.
- `field-app/shared/src/jvmTest/.../ui/NotificationAgeTextTest.kt` (new):
  - the bucket edges (59.9 s, 60 s, 119 s, 3599 s, 3600 s, negative);
  - `withAgeText` with and without times;
  - ten minutes of 30 s ticks give only 11 distinct wordings.

Results:
- `cargo test --workspace`: green, every suite ok (core lib 388 passed,
  1 ignored).
- `cargo test -p minimappr-ffi`: green.
- `cargo test -p minimappr-mesh-sim --test pr_seeds`: 27 passed.
- `JAVA_HOME=<main checkout>/field-app/.local-jdk/home field-app/scripts/gradlew_local.sh :shared:jvmTest :androidApp:assembleDebug`:
  BUILD SUCCESSFUL, 62 JVM tests, 0 failures (`NotificationAgeTextTest` 3/3).
  - Gobley rebuilt the Rust library and the bindings; no manual step.
  - The worktree has no `.local-jdk`, so the main checkout's JDK was used
    through the script's `JAVA_HOME` override.
  - One expectation changed: `LivePictureModelTest.kt:90`, where
    `NotificationSpeciesSummary` now carries the newest detection time.

## Not done / follow-ups
- No adb or debug extra to force a headroom value, so the latch was not
  checked on a phone (plan bench step 7 is optional; unit tests only).
- There is no Kotlin unit test of `phoneName` preferring `displayName`.
  Building a `FieldSessionPicture` in a test would break when Phase A adds
  `calls`. The Rust FFI test covers the data path, and the helper is a
  three-line `when`.
- adb-launched sessions use the saved name too. There is no `--es
  display_name` launch extra.
