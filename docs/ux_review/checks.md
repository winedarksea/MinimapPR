# MinimapPR UX checks

[Design recommendations](review.md) · [Review](#review) · [Live map](#live-map) · [Analysis](#analysis) · [Field](#field)

The browser checks use the existing MinimapPR build in Chromium with local, simulated responses. The storage checks use the repository's Python code with a temporary SQLite database. Source findings are marked separately. No live review, recording or training data was edited.

## Review

### R1 · The visible correction can be discarded

**Reproduced twice in Chromium.** Start from Analysis → Labels → Detail. For a saved detection choose Analyze → Expand. Leave the drawer open, change its label to Song Sparrow, add the note “irregular chirr” and choose Confirm. Intercept the review request before it reaches a server.

| Field | Visible in the drawer | Sent by Confirm |
| --- | --- | --- |
| Label | Song Sparrow | American Robin |
| Notes | irregular chirr | null |
| Decision | Confirm | confirmed |

The new page and the drawer each contain a review form for the same detection. After Expand, the document contains two inputs named by the same ID, `review-label-call-0`. The page's input comes first. The form reads the first matching element in the document. Changing a visible field can therefore appear to succeed while confirming the old label. The intercepted request establishes what the client sends. Persistence was deliberately bypassed.

**Pass condition.** Type a correction before Expand and continue editing after Expand. One editor owns the draft. Confirm sends exactly the visible decision, label, category and notes for the selected detection. Reopening shows the saved values. Failed requests keep the draft, focus and queue position. Repeat with keyboard input and with a second record.

[Global drawer](../../minimappr-frontend/src/main.rs#L88) · [Expand](../../minimappr-frontend/src/audio/detection_analysis.rs#L190) · [Field IDs](../../minimappr-frontend/src/audio/detection_analysis.rs#L504) · [Document lookup](../../minimappr-frontend/src/audio/detection_analysis.rs#L115) · [Submit](../../minimappr-frontend/src/audio/detection_analysis.rs#L571)

### R2 · A copied link can lose the tools needed to review it

**Reproduced in Chromium.** Open a fresh tab directly at `/audio/d/call-0`. With missing static resources returning 404, the browser requests `/audio/d/audio-interop.js`, `/audio/d/maplibre-interop.js` and MapLibre files under `/audio/d/maplibre/`. The metadata renders, but the audio and map integration objects are undefined. An in-app visit from the map can hide this because the scripts have already loaded.

**Pass condition.** Use application-root asset URLs. Compare in-app navigation, paste into a new tab and reload on detection, transcript and heatmap routes. Verify an actual waveform or map renders. A page title and metadata alone do not establish success.

[Asset references](../../minimappr-frontend/index.html#L12) · [Integration scripts](../../minimappr-frontend/index.html#L73) · [Server fallback](../../minimappr/main.py#L1789)

### R3 · Evidence can disappear between the list and detail

**Reproduced with a simulated API response.** A detection carrying `source_node_id` and `classifier_scores` shows Creek in the list, then a dash for Node and “No additional hits” in the drawer. The detail model reads different field names. The storage method returns the serialized detection model. Present available scores with their meaning and origin, and reserve “No additional hits” for a known empty result.

**Source check.** In both Live and Labels the Analyze action is conditional on audio. A direct detail page still requests audio even when none was saved. Let people inspect a retained event without a clip. Distinguish no clip, an expired file and a fetch error. Keep model assessment and human decision visible separately. Do not extend audio retention for this purpose.

[Server model](../../minimappr/models.py#L674) · [Record lookup](../../minimappr/storage/db.py#L3871) · [Live decoder](../../minimappr-frontend/src/state/detection_wire.rs#L32) · [Metadata view](../../minimappr-frontend/src/audio/detection_analysis.rs#L424) · [Live actions](../../minimappr-frontend/src/panels/detections.rs#L199) · [Labels actions](../../minimappr-frontend/src/pages/analysis/labels.rs#L300)

## Live map

### M1 · Connection and sensing can disagree

**Reproduced in Chromium.** Keep the socket connected, return two online nodes and one offline node, return HTTP 503 for the status summary, and send a fusion status with an active detection drought and 0.2 s lag. The ribbon shows 3 online, 0 offline and green lag. The left panel shows Ridge offline. The map omits the drought warning available on Analysis.

![Ridge is offline while the summary shows all three online. The nearby tray and the detection list also contain separate robin records.](evidence/status.png)

On the initial failure the ribbon counts every loaded node as online. Following an earlier success, failed polls leave the last values in place. Show the age of the last successful update and indicate incomplete coverage. If current node reports are available, count by health. Keep socket connection, coverage and processing health distinct. A quiet session with healthy sensors should be distinguishable from a detection outage.

**Source check.** The Alerts ribbon counts every alert from the last five minutes. The drawer badge counts loaded rows. The Open filter selects sent and escalated rows. A dismissed alert can keep the ribbon red, while an older actionable alert can fall outside its window. Label each count by scope and link the primary count to the exact matching list.

[Status ribbon](../../minimappr-frontend/src/workspace/status_ribbon.rs#L45) · [Polling](../../minimappr-frontend/src/api.rs#L259) · [Other pages](../../minimappr-frontend/src/shell/status_strip.rs#L81) · [Five-minute count](../../minimappr/main.py#L4321) · [Alert query](../../minimappr/storage/db.py#L3785) · [Open filter](../../minimappr-frontend/src/panels/alerts.rs#L41)

### M2 · A second robin can hide the first

**Reproduced at the browser's map data boundary.** Start with an untracked, localized American Robin at Creek. Then enable bird reporting with a different heard-only American Robin at Orchard. Its associated detection ID differs from the Creek call. The raw map feature IDs changed from `call-0, call-2, call-3` to `call-2, call-3`. The Creek detection remained in the list. The Orchard bird had no position to replace it.

The raw layer suppresses matches by lowercased species name. It does not test identity, location or whether the replacement layer is visible. The earlier review omitted this path. Bird reporting is enabled by default for the configured wildlife category.

**Pass condition.** A bird can move from Heard nearby to Direction only to Estimated position without losing selection. An unrelated bird of the same species survives every transition. Hide the entity layer and verify the raw layer still obeys its own visibility setting. When no event is linked, offer the bird's actual history or explain that no reviewable call is available. Never choose a recording by matching the bird name.

[Defaults](../../minimappr/config.py#L1795) · [Suppression rule](../../minimappr-frontend/src/layers/detections.rs#L119) · [Server identity and spatial timestamp](../../minimappr/models.py#L933) · [Browser entity fields](../../minimappr-frontend/src/state/entities.rs#L30) · [Heard nearby tray](../../minimappr-frontend/src/panels/heard_nearby_tray.rs#L26)

### M3 · Age, score and position answer different questions

**Reproduced in Chromium.** Set sound time to three minutes ago and report time to two seconds ago. The row read 3 s when inspected. With species score 0.95 and localization confidence 0.12, the row showed 95% and the map received 0.12. Both values can be useful. The UI needs to identify what each measures.

**Reproduced in Chromium.** A bearing-only Blue Jay showed a sector and a five-decimal coordinate in the inspector. Range was unobservable. The row also appends N and E to signed numbers, producing a negative longitude with an E suffix.

![The pinned Blue Jay is marked bearing_only, while the inspector shows precise coordinates for the projected point.](evidence/bearing.png)

**Pass condition.** Age is based on the sound's timestamp. A late arrival gets a separate delay notice. Use “ID score” for the model output. A bearing without distance gets its origin, sector, angle and “Distance unknown”. A position gets its own uncertainty and measurement time. Signed coordinates need no hemisphere suffix.

[Event and receipt times](../../minimappr/core/assembly.py#L439) · [Time decoder](../../minimappr-frontend/src/state/detection_wire.rs#L43) · [Row and coordinates](../../minimappr-frontend/src/panels/detections.rs#L40) · [Map data](../../minimappr-frontend/src/layers/detections.rs#L156) · [Inspector](../../minimappr-frontend/src/inspector/mod.rs#L281)

### M4 · A click needs a durable result

**Reproduced in Chromium.** Click American Robin, then hover Song Sparrow. The inspector count dropped from one to zero. In a separate run an expanded row survived a poll and remained expanded even after the inspector disappeared. Two rows can remain open at once. The disclosure and the selected record are separate pieces of state.

At 1440 × 900, two 360 px docks and a 380 px inspector leave only 304 px between the left dock and the inspector across its height, including the effect of margins. The inspector overlaps the status ribbon at both 1440 × 900 and 1920 × 1080. The smaller viewport clips Analyze until the panel is scrolled. The resize handles respond to mouse input only.

[Original selection capture](evidence/pin.png) · [Row events](../../minimappr-frontend/src/panels/detections.rs#L109) · [Dock defaults](../../minimappr-frontend/src/workspace/layout.rs#L39) · [Resize control](../../minimappr-frontend/src/workspace/dock.rs#L59)

## Analysis

### A1 · Time and classifier change within one investigation

**Reproduced in Chromium.** Select 7d and BirdNET in Labels, then open American Robin. The list requests `window=7d&classifier=BirdNET`. Detail requests `window=30d&recent_limit=50` while the BirdNET chip remains selected. The detail API accepts a window and lacks a classifier parameter. A 30-day history is a useful deliberate choice, but the period displayed and requested must agree.

**Reproduced with temporary storage.** I ran the Daily handler's calculation and the repository's storage queries with nonempty Chicago calendar days. All three samples had an event at 14:17 UTC. The label histogram placed it under hour 14 on every date. Daily used the following local headings.

| Date in 2026 | Correct Chicago hour | Hour shown by Daily | Headings | Counts per row |
| --- | --- | --- | --- | --- |
| March 8 | 09 | 08 | 24 | 23 |
| November 1 | 08 | 09 | 24 | 25 |
| December 2 | 08 | 08 | 24 | 24 |

The route builds local clock headings while storage divides elapsed time into hours. On the fall transition the extra count can also exceed the frontend's heading array. The table records a data mismatch. A browser crash was not tested.

**Pass condition.** A rolling 24-hour view has 24 elapsed buckets. A local calendar day can have 23 or 25. Generate both counts and headings from the same boundaries and distinguish repeated hours by offset. Keep label, classifier, time range and zone through detail, copied links, review and Back. A delayed call heard at 23:59 belongs to its original day.

[Daily handler](../../minimappr/main.py#L4649) · [Elapsed buckets](../../minimappr/storage/db.py#L2347) · [UTC histogram](../../minimappr/storage/db.py#L2482) · [Detail request](../../minimappr-frontend/src/pages/analysis/labels.rs#L152) · [Detail API](../../minimappr/main.py#L4737)

### A2 · Location heatmap and Daily matrix need different fixes

**Reproduced with temporary storage.** Insert three coordinate-bearing records with distinct coordinates, one localized, one bearing-only and one node-only. Read them back to verify their modes. The geographic heatmap returned three bins of weight one. Only one record had a located source. An unlocated call may have a sensor or projected coordinate. Keep these calls discoverable in the activity list and show excluded counts beside a source-location heatmap. If sensor activity is useful, give it a separate view and legend.

**Reproduced in Chromium.** Daily's label-by-hour matrix uses buttons, including 55 empty cells among 192 in the example. Activating a populated cell opened no results. The brightest cell's text and fill measured about 1.35 to 1 contrast. Make nonempty counts open their exact events, support arrow navigation, explain the date on either side of midnight, and switch text contrast with intensity.

**Source check.** Daily totals cover the top 64 labels by default. The Labels “Share” bar divides by the largest count, so 60 and 40 display at 100% and 67% of the maximum. Rename the column “Relative count” or compute actual shares. Analytics use the model label while corrections live in separate fields. Label the default view “Model detections” and provide a distinct confirmed view that uses corrected names and excludes rejections. Neither count establishes the number of individual birds.

[Spatial modes](../../minimappr/models.py#L35) · [Heatmap query](../../minimappr/storage/db.py#L2584) · [Daily cells](../../minimappr-frontend/src/pages/analysis/daily.rs#L186) · [Top labels](../../minimappr/storage/db.py#L2359) · [Share bars](../../minimappr-frontend/src/pages/analysis/labels.rs#L93) · [Stored decisions](../../minimappr/storage/db.py#L2092)

### A3 · Review queue scope

**Source check.** The recent endpoint caps both time and count. Explicit review-state filtering also removes its usual minimum label confidence. A recent unreviewed view can include faint calls missing from the ordinary live list. State the scope and preserve that access. Use a paginated historical query for a complete queue or Daily drill-down. Show a total only when it counts the same records the user can open.

[Endpoint limits and filters](../../minimappr/main.py#L2964) · [Live list fields](../../minimappr-frontend/src/state/detection_wire.rs#L32)

## Field

### F1 · Define the latest bird independently of list order

**Source check.** The species list groups by label and uses host log order. The range filter moves unusual birds to the end before the 12-row cap. Settings says “Nothing is hidden”. A newer unusual bird can disappear behind 12 ordinary species. The notification also prefers likely species. A species summary can combine hearing phones from different calls or reuse a bearing up to 30 seconds older. The current session picture holds up to 50 calls, so a fixed five-minute history is not guaranteed.

**Pass condition.** Use a named bird call with its own ID, capture time, hearing phones and evidence. Test two robins heard by different phones, a late report, an unusual thirteenth species and an unnamed sound. The newest bird remains visible and agrees with the lock screen. If the clock is unavailable, label the order as received and the time as unknown. Preserve the lock screen's exclusion of voices and unnamed sounds. Keep optional alerts distinct from the bird headline.

[Row construction](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesRows.kt#L72) · [Sorting and limits](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveScreenModel.kt#L44) · [Notification](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/NotificationSpeciesSummary.kt#L39) · [Settings promise](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsUserFacingText.kt#L23) · [History capacity](../../minimappr-ffi/src/session_picture.rs#L56)

### F2 · Make first use recoverable

**Source check.** Android can ask for microphone, notifications, location, motion and, on some versions, local network permission together. Only the microphone is essential for solo listening. Explain the immediate request, ask for other access when its feature is used, and provide a route back from denial. Android Settings offers a built-in relay when blank, yet cellular hosting and joining require a configured address. Check availability before code entry and retain the draft during setup.

[Permission flow](../../field-app/androidApp/src/main/kotlin/com/minimappr/field/android/FieldMainActivity.kt#L237) · [Relay copy](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsUserFacingText.kt#L84) · [Connection logic](../../field-app/androidApp/src/main/kotlin/com/minimappr/field/android/AndroidSessionEntryCoordinator.kt#L51)

### F3 · Browser Field has a different result model

**Source check.** The latest classifier guess is published before the 0.25 reporting threshold. The visible feed receives local results, while incoming peer messages go to the relay log. Keep the raw guess in diagnostics. Show accepted calls with source and capture time, and describe group coverage accurately. Separate runs so an old result cannot look newly heard after restart. This requires no increase in the detection threshold.

[Classifier and feed](../../minimappr-frontend/src/field/capture_controller.rs#L238) · [Relay messages](../../minimappr-frontend/src/field/relay_session_controller.rs#L83) · [Stop behavior](../../minimappr-frontend/src/field/capture_controller.rs#L134)
