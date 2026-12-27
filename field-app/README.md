# MinimapPR Field

Android app that names the sounds around a phone and, with several phones, shows where they are. Birds are its
main use; it also reports drones and, as an experiment, gunshots and explosions. Everything is computed on the
phones.

This page describes what the app does now. The design, including parts that are not built, is in
[docs/field_mode_phone_mesh_plan.md](../docs/field_mode_phone_mesh_plan.md); open work is in [TODO.md](../TODO.md).

## Using it

**First use.** Bird names need the BirdNET model, about 80 MB, downloaded once from the message on Start. It waits
for Wi-Fi unless Settings allows mobile data. Until it is there the button reads "Listen without names". A run looks
for its models only when it starts, so start again after a download. The models for the other sounds, and the one
that knows which birds are likely where, come with the app.

**Start.** "Start listening" listens on this phone only. The line "Sounds to report" under it names the chosen
sounds and opens the choice; a new install reports birds only. "Join a session" and "Host a session" are below.

**Live.**

- The headline is the newest named call of a chosen sound, with its age, the phones that heard it and its direction
  if it has one. The lock-screen notification shows the same call. Voices and sounds without a name are never there.
- "Recent calls" lists the birds by species; drones and gunshots have their own lists above it and raise an alert.
- "Other sounds" is a closed list of sounds that were named but belong to no kind you can choose, such as a dog or a frog.
- One phone names sounds but cannot tell where they are. Two tell which of them the sound is nearer,
  such as "nearer Sam's phone than this one, either side of the line": that is all two phones can know. Three can locate.
  The degrees and their uncertainty are in a species' details.
- Phones are called by the name set in Settings, else by their model.

**Unusual and uncertain.** Both marks are for birds that the range model says are rare at this place and time of year.
"Unusual" means the classifier is sure all the same; "uncertain" means its score is low too (below
`unusualSpeciesReportScore`, 0.7). An uncertain call is the headline only when there is no other. How loud the sound
was never counts. Without a location nothing is marked, unless another phone of the session marks it.

**Stop.** Stop on Live ends the run at once. Only a host with other phones connected is asked first, because they lose
their connection to it. "Heard this session" then lists every named call with its time, place and mark.

- The list is text only: no audio is kept. It holds up to 2,000 calls and says when some were left out.
- It is saved in the app's private storage, so it is still there if Android ends the app before it is read. It is
  deleted when you leave the list or start another run.
- A start that is cancelled before it was listening shows no list, unless something was heard.

## Sessions with other phones

All phones of a session need the same version of the app. The host decides the sounds and the chirps for everyone.
The phones chirp to measure their distances and keep their clocks in step, so they must be within earshot of each other.

| | Over Wi-Fi | Over cellular |
| --- | --- | --- |
| Needs | The same Wi-Fi or hotspot; no internet | Internet, and the same relay address on every phone |
| Join | Tap the session in the list, or type its address under Advanced | Type the code on the host's screen |
| Messages | Not encrypted by the app | Encrypted between the phones; the relay cannot read them |

- **No answer.** A Wi-Fi join fails when no host answers within 25 seconds
  (`FieldSessionConfiguration.lanHostFirstAnswerTimeoutMilliseconds`) and offers "Try again". A connection lost later is
  retried until you stop. Cancel returns to Join with what you typed.
- **Relay.** The app has no relay built in. "Set up relay" on Host and Join, or Settings, takes the address of a
  [field-relay-worker](../field-relay-worker/). Going back saves what you typed, or says why it cannot.
  For tests, `scripts/field_app/run_local_relay.sh` runs one on a computer.

## Permissions

| Permission | Used for | Asked |
| --- | --- | --- |
| Microphone | Listening; required | Explained, then asked at the first start |
| Notifications | Latest sound, alerts and Stop while the screen is off | Offered once while listening |
| Location | Marking unusual birds; in a session, telling the host where the group is | Offered once while listening, when one of these is in use |
| Physical activity | Telling walking from handling the phone | Offered once in a session |
| Local network | Wi-Fi sessions; required for them | Only on Android 17 or later, once the app targets it (not yet) |

"Not now" is remembered. Settings → Permissions shows every permission and the way back from a refusal.

## Building

Needs JDK 21, the Android SDK and NDK, and Rust. Run from `field-app/`; `scripts/gradlew_local.sh` is the same as
`./gradlew` with a pinned JDK.

```sh
./gradlew :shared:jvmTest :shared:testDebugUnitTest   # tests, no phone needed
./gradlew :androidApp:testDebugUnitTest :androidApp:testReleaseUnitTest   # what other apps can reach, per build type
./gradlew :androidApp:assembleDebug                   # APK for arm64 phones, Android 12 or later
scripts/push_birdnet_model.sh <serial>                # optional: copy BirdNET over USB instead of downloading it
```

- `shared/`: screens, session, settings and models (Kotlin Multiplatform, Compose). The iOS target is a placeholder.
- `androidApp/`: activity, foreground service, notifications and permissions.
- Detection, clock sync and localization are Rust, in `minimappr-core` through `minimappr-ffi`.
- Release signing reads `keystore.properties` (not in git).
- Test scripts start runs with launch extras: `adb shell am start -n com.minimappr.field/.android.debug.ScriptLaunchActivity
  --es mode capture`. That screen is in debug builds only and opens for adb alone. The launcher screen ignores extras.
- Every text a user reads is in a `*UserFacingText.kt` file or beside the state it describes. `ScreenGalleryScreenshotTest`
  draws every screen in both themes and three text sizes to `shared/build/ui-gallery/`.
