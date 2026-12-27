# App skeleton, Phase D: UI skeleton and session wiring (Compose), 2026-11-27

Branch `field-app-skeleton`, on top of A + B + C (232d1bb). Kotlin only: no Rust or FFI changes.

## Status: done; JVM and device tests green; live two-phone bearing not run (main session)

| Piece | File |
| --- | --- |
| Window sink seam (commonMain, no threads) | `shared/.../session/FieldClassificationWindowSink.kt` |
| Controller: `ClassificationWindowReady` → sink when `on_duty`; `reportClassification` (NotInSession counted, not thrown); `session_picture()` polled at 1 Hz; seam counters | `shared/.../session/FieldSessionController.kt` |
| Worker ↔ controller bridge (one in-flight window slot; only non-empty `reportedSpecies` reach the FFI) | `shared/src/jvmCommonMain/.../session/FieldSessionClassifierBridge.kt` |
| Label names without the model | `classify/FieldSpeciesNameLookup.kt`, `jvmCommonMain/.../classify/BirdnetV3NameLoading.kt` |
| `SESSION_PICTURE` JSON | `shared/.../session/FieldSessionPictureJson.kt` |
| Android wiring: `can_classify` = model files present; bridge per run; labels parsed on IO; thermal-headroom fix | `shared/src/androidMain/.../session/AndroidFieldSessionRunner.kt` |
| Home / Live / Developer | `ui/FieldApp.kt`, `ui/HomeScreen.kt`, `ui/LiveScreen.kt`, `ui/RelativePlot.kt` (+ pure `RelativePlotGeometry.kt`, `SpeciesSummary.kt`), `ui/FieldReadiness.kt` |
| Readiness probe | `androidApp/.../FieldReadinessProbe.kt` |
| Notification: newest species and bearing | `FieldCaptureNotification.kt`, `FieldCaptureForegroundService.postNewestSpeciesToNotification` |
| dumpsys line | `FieldServiceRuns.kt` (`FieldDumpPrefixes.SESSION_PICTURE`) |
| Config | `FieldLiveViewConfiguration` (`FieldAppConfiguration.liveView`), `FieldSessionConfiguration.sessionPictureRefreshIntervalMilliseconds` |

## Screen flow

- **Home**, when no SESSION or CAPTURE run is up:
  - Readiness card: microphone, notifications and (Android 17+) local-network permissions, with a "Grant permissions" button; BirdNET model present or missing; Wi-Fi; "Type on the other phone: ip:47480" (site-local IPv4 on every up interface, so a hotspot address shows too).
  - Buttons: **Host a session**, the NSD host list (join on tap), **Host IP:port** with **Join by address**, and **Listen solo**.
- **Live** appears automatically while a SESSION (host or join) or CAPTURE (solo) run is STARTING or RUNNING:
  - Title (Hosting, Joined or Listening solo) and a Stop button.
  - Status strip: partner connected, clock aligned, baseline d (the newest bearing's, else the host's peer `range_m`). The classifier line gives state, busy or idle, classified, dropped and mean latency; the seam line gives Stage-1 windows, on-duty windows and detections sent.
  - `RelativePlot`, drawn in the couple frame:
    - phones at ±d/2, labelled "this phone" or the partner's platform name;
    - up to 6 newest bearings, each a ray at θ plus its mirror at −θ (mirror drawn fainter), each with a σ wedge;
    - the hyperbola branch and its mirror;
    - entities with an ENU position, rotated into the couple frame;
    - an auto-fit half-width of max(3·d, 2 m, entities), capped at 500 m, with a 1/2/5 scale bar.
    - Solo, or a pair not yet ranged: only "this phone".
  - Species list, newest first: common name and score, "Heard by …", age in seconds of session time, and bearing text, e.g. "40° off the line, toward SM-A037F's end (±3°), mirror ambiguous", or "broadside to the line" when `nearer_node` is None. A bearing is shown on a row only if its call is within 30 s of that row's newest detection.
- **Developer ⋮** (top-right toggle): FFI version, service state, and the old Capture / Chirp lab / Session (SyncStatusPanel) tabs, unchanged. A chirp-lab launch opens here.
- **Notification**: after the first detection the text becomes `<common name> <score> · <bearing text>`, re-posted when it changes.

Launch extras, `SYNC_STATUS` and `CHIRP_LAB_STATUS` are unchanged.

## SESSION_PICTURE line

`dumpsys activity service com.minimappr.field/com.minimappr.field.android.FieldCaptureForegroundService` prints it after `SYNC_STATUS`, in SESSION and in solo CAPTURE runs. It is built from a fresh `session_picture()` at dump time. It is one line:

```
SESSION_PICTURE {"self_node_id":N,"session_time_ns":T|null,"host_node_id":N,"event_log_head_sequence":S,
 "nodes":[{"node_id","is_self","platform_name","can_classify","island_id","east_m","north_m","up_m","horizontal_sigma_m"}],
 "entities":[{"bird_entity_id","state","island_id","east_m","north_m","up_m","bearing_from_node_id","bearing_azimuth_rad","bearing_sigma_rad","label_id","common_name","scientific_name","species":[{"label_id","score"}],"last_heard_session_time_ns"}],
 "couple_bearings":[{"call_id","island_id","node_a","node_b","tdoa_s","tdoa_sigma_s","baseline_m","baseline_sigma_m","cone_angle_rad","cone_sigma_rad","nearer_node","label_id","score","common_name","scientific_name","bird_entity_id","contributing_onset_frames","session_time_ns","hyperbola_point_count"}],
 "recent_detections":[{"node_id","local_sequence","label_id","score","common_name","scientific_name","species":[...],"session_time_ns","window_first_device_sample_index","window_sample_count","stage1_contrast_db"}],
 "classifier":{"state","model_loaded","windows_accepted","windows_classified","windows_dropped","windows_skipped_unavailable","windows_failed","window_in_flight","latency_ms_last","latency_ms_mean","latency_ms_max"}|null,
 "seam":{"stage1_triggers_opened","stage1_onsets","windows_announced","windows_on_duty","detections_reported","reports_rejected_not_in_session"}}
```

- A bearing's `session_time_ns` is the FFI's `centre_session_time_ns`.
- A detection's `session_time_ns` is the session time of the classified window's first sample.
- Names come from this phone's labels CSV, so a phone without the pushed CSV prints null names.
- `classifier` is null when this phone has no model.
- The hyperbola points themselves are left out of the line; only their count is printed.

## Deviations and findings

1. **Thermal headroom was inverted (pre-existing bug, fixed).**
   - Android `getThermalHeadroom` runs from 0 (cool) to 1 (severe). The core's `ThermalConfig` runs from 1 (cool) to 0 (throttling).
   - The shell forwarded the raw value, so any cool phone (Android headroom around 0.2–0.5) dropped under `node_mic_only_below_headroom` 0.35. That latched the node mic-only, which shows as the `MIC_ONLY_FOR_THERMAL` notice.
   - A mic-only node never has classification duty. It also feeds the host-relief and successor logic.
   - Found on device: solo showed `windows_announced 2, windows_on_duty 0`.
   - Fixed in the runner with `coreHeadroomFromAndroidThermalHeadroom = clamp(1 − h, 0, 1)`. The raw value is still logged in events.jsonl `thermal`.
   - Earlier chirp sessions were mic-only too. That did not matter for ranging, but it does for classification.
2. **Solo is the existing CAPTURE run**, a one-phone host with no transport. It needed no new mode: the host node exists at once, it is always on duty (no rota), and its own `DetectionEvent`s reach its log and picture. The JVM `SoloListeningSessionTest` covers this.
3. **The worker's `offerWindow` provider runs on the capture thread.** `classification_window_pcm` copies 3 s and resamples it to 32 kHz there, but only for accepted windows (B's design, kept). An unbuffered window is caught and turned into a notice, so it cannot kill capture.
4. **The picture is polled at 1 Hz by the controller.** dumpsys builds its own fresh picture, so a scorer pull is never up to 1 s stale.
5. **Names come from a separately parsed labels CSV** (8 MB, parsed on Dispatchers.IO at run start). This is independent of the lazily loaded model.

## Tests

- `field-app/scripts/gradlew_local.sh :shared:jvmTest`: 47 tests, all green, three back-to-back runs.
  - `KtorLoopbackSessionTest` (about 9 s):
    - real Ktor WebSocket; join, clock lock, ≥ 2 rounds, range within 5 cm of 3 m;
    - three synthetic calls (the Rust test's 4-note 2.5–4.5 kHz sweep), 8 m from the midpoint at 45° to the phone0→phone1 axis;
    - both phones have `can_classify` and a truth-graded fake classifier (`truthGradedFakeClassifier`: Goertzel energy in the call band, so chirp-only windows score nothing);
    - asserts that the **joiner's** `session_picture` holds a couple bearing with node A = the lower id, the correct nearer node, the τ sign, baseline within 5 cm, the robin label, and hyperbola points;
    - θ must be within max(3σ, 0.05 rad) of the far-field-equivalent truth acos((r_A − r_B)/d);
    - also checks the detection session time and the JSON keys;
    - observed: θ 0.792 / 0.795 rad (truth 0.795) and 2.3495 rad (truth π − 0.795 = 2.3462) when the joiner had the lower id; σ 0.017 rad.
  - `SoloListeningSessionTest` (about 6 s): a host with no transport or playback classifies a call into its own picture, with no bearing.
  - `LivePictureModelTest`: bearing text, species-row merge and match window, plot fit and scale bar, SESSION_PICTURE keys.
  - `MinimapprFfiBindingsTest` now expects surface v4.
- `:androidApp:assembleDebug :androidApp:assembleDebugAndroidTest`: green.
- Devices: Pixel 7a `34081JEHN18099` and A03s `R9ZRC0JQ8ZR`. `FieldAppSmokeTest` (now FFI v4, and asserts the solo picture has a session time) and `BirdnetOnDeviceClassificationTest` both pass: **OK (3 tests)** on each phone.
- Solo on device (`am start ... --es mode capture`):
  - the SESSION_PICTURE line appears on both phones;
  - after the thermal fix, windows are on duty and get classified: 7a mean 104 ms, A03s mean 655 ms, 0 dropped;
  - the A03s logged a real detection ("Human" 0.38, a voice in the room), and it shows on the Live screen;
  - one playback of `amro_song_xc132864.wav` from the MacBook speakers at 50% volume did not reach the 0.25 threshold on either phone. The phone distance was unknown; this is a level question for the live bench run.

## How to drive the live test

1. Install with `adb install -r -g` (this keeps the pushed model; run `field-app/scripts/push_birdnet_model.sh <serial>` after any uninstall), then wake both screens.
2. Host phone: open the app. On Home, check that the readiness card is all OK and note "Type on the other phone: ip:47480". Tap **Host a session**.
3. Other phone: tap its NSD entry under "Hosts on this network", or type the ip:port and tap **Join by address**. Scripted (debug build): `adb shell am start -n com.minimappr.field/.android.debug.ScriptLaunchActivity --es mode session --es session_role host|join [--es host_address ip:port]`.
4. Both phones switch to Live. Wait for "Clock: aligned" and a baseline. Play calls (`scripts/field_app/play_test_calls.py`) and pull with `score_session.py`, which reads the SESSION_PICTURE line.
5. While it runs, watch the dumpsys `seam` block: if `windows_on_duty` stays 0, the rota or mic-only latch is wrong; if `detections_reported` > 0 but there are no bearings, the clips or the couple step are the problem.
6. Solo: **Listen solo** on Home, or the same `am start` with `--es mode capture`.

## Open items

- **Not yet done:** the live two-phone bearing run on hardware, the role swap (A03s as host), and the no-adb manual Home → Live → notification check. These belong to the main session.
- **Speaker level:** the robin did not score from the MacBook speakers in one quick solo try. Measure at the bench geometry.
- **Notifications:** the notification line updates only when the newest species or its bearing text changes. It does not refresh the age.
- **Partner names:** a partner's display name is its `platform_name` (e.g. `sm-a037f`). There is no user-set name yet.
- **Entities on the plot** need ENU positions for both phones. A 2-node layout may lack them, so entities often will not draw for a couple. The cones and hyperbola are drawn in the couple frame regardless.
- **The mic-only latch never clears** in the core. With the fix, only a really hot phone (Android headroom > 0.65) latches. Whether it should recover is a core question.
- The dumpsys `seam` block is an addition beyond C's contract; the scorer ignores unknown keys.

## Review fixes (2026-11-27)

### 5. One exception killed the classifier worker — fixed

`FieldClassificationWorker`:
- A throw from `onWindowClassified` (`reportClassification` → FFI `InvalidArgument`, or a uniffi destroyed-object error racing close) is caught. It is counted in `FieldClassifierStatus.reportFailedWindowCount` and logged as `classification_window` with outcome `report_failed`.
- Any other exception from a window is counted as failed, and the loop keeps running.
- The gate is always released in `finally`.
- `classifier.release()` now runs in a `finally` around the whole loop, so the ORT session is freed even if the loop dies.

JVM tests:
- a throwing callback: counted, the gate is released, the next window is classified, and stop still releases the model;
- a throwing classifier still releases the model on stop.

### 6. Capture thread stalled by window PCM — fixed

- The PCM provider now runs on the classifier thread, as B's lazy `pcmProvider` intended. It runs only for an accepted window, and only once the model is ready.
- The capture thread now does nothing but offer the window.
- The controller's provider calls the new FFI `classificationWindowPcmLeF32` (one `ByteArray` of little-endian f32 instead of 96 000 boxed `Float`s) and decodes it with `ByteArray.float32LittleEndianToFloatArray()` (commonMain, tested).
- **Buffer lifetime:**
  - A window is announced when its last sample arrives, so it stays buffered for `rollingBufferSeconds` − 3 s (27 s with the default 30 s).
  - The gate only admits a window when the worker is idle, so the fetch follows within at most one lazy model load.
  - A fetch that still misses (evicted, or the session closed: the provider checks `closed` first) is counted in `pcmUnavailableWindowCount` (outcome `pcm_unavailable`). It never reaches the capture thread.
- JVM test: the provider runs off the offering thread, and a failed fetch is counted while the worker carries on.
- `FIELD_FFI_SURFACE_VERSION` stays 4: the FFI change only adds a method.
- New `SESSION_PICTURE` classifier keys: `windows_pcm_unavailable` and `windows_report_failed`. The scorer ignores unknown keys.

### 7. The plot implied a mirror side — fixed

- `RelativePlot` draws both mirror rays, wedges and hyperbola branches at the same opacity; `MIRROR_ALPHA_FRACTION` is removed.
- Phone labels are now paired by position (A = index 0, B = index 1).
- **The name shift the review described cannot happen today:** `phoneName` never returns null (it falls back to "partner"), so `listOfNotNull` could not drop A's name while a model exists. The positional pairing removes the hazard anyway.

### Verification

- `field-app/scripts/gradlew_local.sh :shared:jvmTest`: green, 52 tests, including 9 in `FieldClassificationWorkerTest` and the 2 new decode tests.
- `:androidApp:assembleDebug :androidApp:assembleDebugAndroidTest`: green. The arm64 `.so` exports `classification_window_pcm_le_f32`.
- Pixel 7a `34081JEHN18099` and A03s `R9ZRC0JQ8ZR`: `FieldAppSmokeTest` + `BirdnetOnDeviceClassificationTest` give **OK (3 tests)** on each.

## UI polish (2026-11-27)

Done after the first live two-phone session (7a hosting, A03s joined, 0.52 m apart). Kotlin/Compose only; `SYNC_STATUS`, `SESSION_PICTURE`, `CHIRP_LAB_STATUS`, launch extras and what reaches the FFI are unchanged.

| Change | Where |
| --- | --- |
| Phone labels go outward from their own end of the baseline; if a canvas edge would push one back over the dots, A goes above and B below. Both stay inside the canvas. | `ui/PhoneLabelPlacement.kt` (pure), `RelativePlot.kt` |
| Plot is square but at most `plotMaximumHeightFractionOfWindow` (0.38) of the window height (`LocalWindowInfo`), so the status, plot and first species rows fit on 1080x2400 and 720x1600. The whole screen already scrolled (FieldApp's column). | `RelativePlot.kt` |
| Only the newest `plotMaximumCoupleBearingCount` (now 3) bearings, alpha fading by age. The newest one gets a thicker ray and a short species label beside **both** mirror rays. Mirror rays are drawn identically. Style sizes are now dp. | `RelativePlot.kt`, `RelativePlotGeometry.kt` |
| σ > `largeBearingSigmaDegrees` (35°): thin dashed ray, no wedge, no hyperbola; worded "direction unclear (±N°)". | `CoupleBearingSelection.kt`, `SpeciesSummary.kt` |
| One call, two bearings (overlapping windows): same label, same pair, centres within `duplicateBearingGroupingWindowSeconds` (2 s) → keep the smallest σ. Applied to the plot and the species list. Bearings with no centre time or no label are never merged. | `CoupleBearingSelection.withoutDuplicateCalls` |
| Birds vs other sounds: the V3 labels CSV `taxon_group` column (`Aves` 9788 rows; also Insecta, Amphibia, Mammalia incl. "Human" = *Homo sapiens*, Anthropogenic = Gun/Engine/Siren/…, Geophony, Music). Non-Aves rows go to a muted "Other sounds" group below "Birds". No CSV → `UNKNOWN`, listed with the birds. | `ui/SoundCategory.kt`, `LiveScreen.kt` |
| Status strip: 2–3 lines, e.g. "Partner ✓ · Clock ✓ · 0.53 m apart" and "BirdNET ✓ · 134 ms · 16 windows" ("N dropped" only when > 0). Problems in plain words, coloured as errors: "Partner lost", "Clock not aligned yet", "BirdNET model missing: …", "BirdNET failed to load: …", "Stopped: …". The joiner's distance now falls back to the island layout (only the host has live peer ranges). The Stage-1 seam counters left the strip; they are still in the dumpsys `seam` block. | `ui/LiveStatusSummary.kt` |
| Dark status/navigation bar icons: `enableEdgeToEdge(SystemBarStyle.light(...))`. The window theme is dark but the Compose scheme is light, so forced edge-to-edge (7a) drew white icons. The A03s is now edge-to-edge too; `safeDrawingPadding` handles the insets. | `FieldMainActivity.kt` |
| Notification: title = newest **confirmed bird** and score, text = short bearing ("60° toward pixel_7a (±30°)", "broadside (±16°)", "direction unclear (±40°)"), else "heard by …". Other sounds, a human voice and unnamed labels never reach it; before the first bird the idle title/text stay. | `SpeciesSummary.notificationSpecies`, `FieldCaptureNotification.kt`, one line in `FieldCaptureForegroundService.kt` |

New `FieldLiveViewConfiguration` keys: `largeBearingSigmaDegrees`, `duplicateBearingGroupingWindowSeconds`, `plotNewestBearingLabelMaximumCharacters`, `plotMaximumHeightFractionOfWindow`, `otherSoundsMaximumRowCount`; `plotMaximumCoupleBearingCount` 6 → 3. `speciesRows` no longer truncates (the screen takes per group).

### Verification

- `:shared:jvmTest` green. `LivePictureModelTest` gained: call dedup (and that it reaches plot and list), newest-few + label on the newest, large σ, non-bird split and notification exclusion (human, unnamed), label placement (outward and stacked, inside the canvas), status strip states.
- `:androidApp:assembleDebug` green; installed on both phones. Live session (7a host, A03s joined via NSD, 0.53 m), `play_test_calls.py --sources fixtures`: both phones show the compact strip, a clean plot with 3 bearings and the labelled newest, birds above the fold, and "Other sounds" (Human, Harbor Seal) muted. Notification on both: "Rose-breasted Grosbeak 0.95" / "60° toward this phone (±30°)" (7a), "… toward pixel_7a …" (A03s). Home and solo work; the dumpsys lines are present.

### Noticed, not fixed

- Most calls at this geometry come out "broadside" (`nearer_node` null) with σ 9–30°; whether that is the speaker being near the perpendicular bisector or the core's broadside threshold being wide is a core/bench question.
- An angle near the axis reads "0° off the line" (endfire); fine but could say "along the line".
- Species-list bearing text still wraps to two lines on both phones; a shorter wording ("40° toward X's end, ±3°, either side") would save a line per row.

## Refinement pass (after the informal live check)
- **This phone is always the left dot.** `RelativePlotModel.mirrorHorizontally` is true when this phone is node B (the core's node A is the lower id, which changes between sessions); the renderer negates x. Couple bearings are mirror-ambiguous anyway, so the flip loses nothing. The two phones' plots are now mirror images, each with itself on the left.
- **Bearing wording, one line per row:** "52° off the line, SM-A037F's end (±26°)", "along the line, past this phone (±6°)" at or below `alongTheLineMaximumOffLineDegrees` (10°; replaces "0° off the line"), "broadside to the line (±11°)". "Mirror ambiguous" moved from every row to one caption under the plot. Rows are `maxLines = 1` with ellipsis.
- **Plot species label** sits on a translucent surface-coloured pill so it reads over rays and wedges.
- **Phone names for display:** `platform_name` stays the lowercased Build.MODEL key on the wire; the UI shows "Pixel 7a" / "SM-A037F".
- **No dark launch flash:** window theme `Theme.Material.Light.NoActionBar` to match the always-light Compose scheme.
- **Startup state:** before the service has built the session, the Live screen says "Starting…" / "Starting session…" / "BirdNET starting…" instead of the joiner's "Connecting to host" and a red "model missing". The runner now publishes an explicit `ModelMissing` classifier status when there is no model, so null only means "not probed yet".
- Verified live on both phones (7a host, A03s joined, 0.53 m apart, fixture clips at volume 55).
