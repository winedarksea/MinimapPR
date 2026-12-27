# MinimapPR UX review

**Field should answer “What did I just hear?” in one glance. The main UI should let someone select a sound, check the evidence and see whether it is part of a pattern.** Keep the common bird names, timing, symbols and location language consistent. Let each screen devote its space to a different job.

## What changed after the second pass

**Fix the review editor before making it easier to reach.** In Chromium, Analyze → Expand left two editors for the same recording. In separate runs we entered Song Sparrow and House Finch in the visible drawer. Both confirmations sent the original American Robin label and dropped the note. The simulated server replied successfully and the UI said “Review saved”. No live record was edited. [Visible correction](evidence/edit.png) · [Save feedback](evidence/saved.png) · [Reproduction and source references](checks.md#review)

| Order | Design decision | Check before shipping |
| --- | --- | --- |
| 1 · Review | Use one editor with one draft per detection. Make direct links work on first load. | Edit, expand, confirm and reopen. The visible values survive. A pasted link loads audio tools. |
| 1 · Field | Pin one recent bird call above the plot and group setup. | At 360 × 740 dp and 1.5× text, name, age, listening state and Stop fit without scrolling. |
| 1 · Live map | Preserve bird identity, event time and location quality across views. | Two robins remain distinct. A delayed call shows its actual age. An unavailable status cannot imply healthy coverage. |
| 1 · Analysis | Preserve label, classifier, period and time zone through every link. | Counts agree with opened records, including near midnight and daylight-saving changes. |
| 2 · Navigation | Add Review, direct trends and drill-down from Daily. | Review several calls and return to the same map extent, selected bird or matrix cell. |

[Detailed evidence and acceptance checks](checks.md) distinguish browser reproductions, storage experiments and findings from source.

## Field · give birds the first screen

| Start | Listening solo | Solo at 1.5× text | Hosting over Wi-Fi |
| --- | --- | --- | --- |
| ![Start offers Join, Host and Listen solo in that order](evidence/start.png) | ![A large plot shows this phone above Birds](evidence/live-small.png) | ![The empty bird message sits just above Android navigation](evidence/large-small.png) | ![The invitation and plot leave Birds below the fold](evidence/hostlive-small.png) |

**With birds present.** The standard solo screen can show a bird without scrolling. At 1.5×, the two confidence scores compete with the name and push the call age below the fold. With a second phone, a name can appear on the plot before the actual bird list. Put a full-width common name and last-heard time above the plot. Keep both scores and the full call history in detail.

**First use.** Join and Host occupy the first two equal-weight cards. The third promises bird names even when the 80.3 MB model is missing. In Live, “Bird model missing” appears above “Nothing heard yet”. A quiet wood and an unavailable identifier look too similar. Make **Listen for birds** the large primary action when ready. With the model missing, offer **Download bird ID · 80.3 MB**, show progress and keep **Listen without bird names** available. Put Host and Join together under **Listen with others**. Keep microphone control explicit. Request optional permissions in context and provide a return path from denial. Show a relay setup action before asking for a cellular code. When Birds is disabled, use the selected sound category in the start action.

**While listening.** Keep a small fixed bar with Listening, phone count or Solo, and Stop. For hosts, put the code, address and setup help behind **Invite**. Reserve the next block for the newest *call*, for example **American Robin** with “4 s ago · Heard by this phone”. Let the rest of the screen scroll through other species, newest first, with call counts and last-heard ages. Keep a selected detail still as new calls arrive. Offer a “3 new” return affordance if the reader has scrolled away.

**Choose the headline by call time.** An unusual species can fall below the 12-row limit, and the notification can favor an older, more common bird. Use the newest eligible bird call independently of list order. Mark an unusual match in place and offer “Show all recent”. Use the same call on the lock screen, retaining its privacy exclusions. The session snapshot holds up to 50 calls, so use “Recent calls” unless the app can guarantee a timed history. [Field checks](checks.md#field)

**One call and one species mean different things.** Keep the existing grouping for the list. Open a species to see its calls and their individual location evidence. Move “best” and “last” scores to this detail. Never attach a previous robin's clearer score or position to the newest robin. Keep faint calls available. Wi-Fi problems and optional sound alerts can use a compact banner without displacing the latest bird.

**Make space respond to the evidence.** The solo plot used about 281 dp, 38% of the test screen, to display one phone and a metre scale. Replace it with a small listening indicator until a direction or position is available. Offer **Show positions** when the group has useful geometry. Label the frame “Relative to phones”, preserve both possible sides of an ambiguous bearing and make the selected call's name, age and location available to a screen reader.

**Browser Field.** At 360 × 740, a local BirdNET run with the repository's robin recording showed a classifier result above the fold, but the accepted feed started at y = 840 px. The previous label and feed were still visible immediately after stopping and restarting. Start a fresh listening view and mark older results as previous. Use accepted detections for the headline. A raw model guess may fall below the reporting threshold. [Full phone capture](evidence/web-bird.png)

The browser Field app needs the same ordering. Its capture counters, classifier timing, clip bytes, relay controls and heartbeat test precede the detection feed. Put them in **Diagnostics** and **Group**. Keep any problem preventing identification visible with a recovery action.

Implementation references include [Start](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/StartScreen.kt#L38), [Live layout](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveScreen.kt#L53), [species grouping](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesRows.kt#L78), [scene accessibility](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/CanvasLiveSceneRenderer.kt#L90) and [Field web panels](../../minimappr-frontend/src/field/mod.rs#L38).

## Main · let the map lead and the selection stay put

![At 1440 × 900 the inspector overlaps the status ribbon. The expanded row repeats these details and clips its actions. The offline grid is a test condition.](evidence/pin.png)

**Put the bird and its calls in the same workflow.** The default wildlife view can suppress an unrelated localized robin when a heard-only robin of the same species appears. Select a bird by its stable ID from the map or Heard nearby. Keep that selection as its location improves. Offer Review for the actual linked call, and show the time of the last position separately from the last sound. [Live map evidence](checks.md#live-map)

**Show the limits of the evidence.** A three-minute-old call appeared a few seconds old because the row used report time. A bearing-only call displayed precise coordinates. With the status endpoint unavailable, the ribbon counted an offline node as online. Keep one compact status line for coverage and processing, expand it on problems, and mark stale values. [Contradictory status](evidence/status.png) · [Bearing capture](evidence/bearing.png)

**Reclaim the center.** At 1440 × 900, each side dock is 360 px wide. Pinning a call adds a 380 px inspector over the map and status ribbon while expanding the same details in the right list. Only 304 px remain between the left dock and the inspector across its height. At 1920 × 1080 the inspector still overlaps the ribbon. Empty Tracks and Alerts have the same visual weight as eight detections, leaving the row's Analyze button partly clipped in the smaller viewport.

- Start with a compact node-health summary. Expand it for faults or manual inspection. Keep the existing resizable docks and saved preferences. Collapse empty sections to headers, keeping active alerts conspicuous.
- Use one right-hand activity list with a selected-event section. Put the name, age, review status, location evidence and actions above technical data. Show IDs, covariance and diagnostics on expansion. Preserve the distinction between unlocated sounds and mapped tracks.
- Separate temporary hover from committed selection. I clicked American Robin, moved over Song Sparrow and the pinned inspector disappeared. Hover may highlight a counterpart on the map. Only another explicit selection or dismissal should replace a pin.

**Give the main navigation clear jobs.** Use **Live map · Review · Analysis · Recordings · Settings**. Keep existing URLs working. The current top-level Analysis opens the Daily matrix. Audio opens Record, and its own Analysis tab sends the user back to find a detection. A reviewer has to know that the row's **Analyze** button opens a drawer that also contains Review.

- Put **Review** and **View trends** together on the selected event. Review opens the existing detection view directly. Trends opens that label's history. Offer **Show on map** from review where location evidence exists and restore the original map view on return.
- Keep **Review** available when no audio was retained. Show “No clip saved”, omit playback and render the available metadata. Avoid changing audio retention to support the UI.
- For repeated review, keep the event list beside the waveform, spectrogram and decision. Make Confirm, Correct, Reject and Skip easy to reach. Keep training inclusion opt-in and separate from the routine decision. Advance only after a successful save and preserve position on errors.
- Begin with **Recent unreviewed**. The current API accepts a review-state filter but caps results by age and count. A complete backlog badge or arbitrary historical queue needs server-side counts, filtering and pagination. The live list also needs review state in its data model.

See [dock defaults](../../minimappr-frontend/src/workspace/layout.rs#L39), [hover and pin behavior](../../minimappr-frontend/src/panels/detections.rs#L109), [audio actions](../../minimappr-frontend/src/audio/detection_actions.rs#L45), [review form](../../minimappr-frontend/src/audio/detection_analysis.rs#L634), [live detection fields](../../minimappr-frontend/src/state/detection_wire.rs#L32) and [list limits](../../minimappr/main.py#L2964).

## Analysis · make every count explainable

![The Daily matrix at 1440 × 900. Long species names truncate and numbers fade on the lightest cells.](evidence/daily.png)

**Define what the charts count.** Daily counts model detections among the top labels. Offer confirmed results as a separate view using corrections and excluding rejected calls. Show the time zone. A December call at 08:17 in Chicago appeared under 08 in Daily and 14 in label history. In March and November the Daily calculation produced 24 headings for 23 or 25 values. [Storage results](checks.md#analysis)

**Separate geographic evidence from activity.** The geographic heatmap counted all three sample coordinates even though only one sound was localized. Use located sources for density, give heard-only and direction-only calls their own counts, and offer sensor activity separately.

**Fix the misleading filter.** I selected Labels → 7d → BirdNET → American Robin detail. The BirdNET chip remained selected. The actual detail request switched to 30 days and dropped the classifier. Pass the window through, add classifier support to the detail endpoint and put the selection in the URL. Until supported, explicitly disclose the wider scope and remove the inapplicable chip.

**Connect the matrix to evidence.** A populated cell looks and behaves like a button on hover, but clicking it did nothing. Open the matching label, hour and classifier in a results panel. Include the date and time zone across midnight. Allow each result to open Review and Back to restore the cell. Link the row name to label history and offer a filtered heatmap. The heatmap API already accepts labels. Historical event retrieval needs matching server filters.

**Improve scanning.** The sample grid contained 192 buttons, including 55 empty cells. Make empty cells static and provide arrow-key navigation for the matrix. The brightest cell used text and fill with only about 1.35 to 1 contrast in the dark theme. Switch text color with cell intensity and give long names a wider, resizable first column. Keep the histogram and hourly alignment.

See [Daily cells](../../minimappr-frontend/src/pages/analysis/daily.rs#L186), [cell styling](../../minimappr-frontend/styles/page-analysis.css#L143), [label detail request](../../minimappr-frontend/src/pages/analysis/labels.rs#L152) and [analytics endpoints](../../minimappr/main.py#L4737).

## Shared visual language

Keep Field's forest green and warm paper, generous spacing and large text. Keep the main UI's slate surfaces, blue selection and compact rows. Share the bird name first, a consistent age format, a clear selected state and three location cues. A hearing symbol means **Heard nearby**, a wedge means **Direction only**, and a ring with an uncertainty area means **Estimated position**. Pair each with text. A strong species match says nothing about how accurately it was located.

## Scope

The first pass used a quiet Android API 35 emulator with a missing bird model. The second rendered the Compose screens with simulated calls, scores and a two-phone bearing. Android system dialogs obscured part of those captures, so the observations cover only visible rows and the report omits those images. The browser Field check ran local BirdNET in Chromium with a fixture recording and a simulated microphone. Desktop checks used the built UI at 1440 × 900 and 1920 × 1080 with intercepted API responses and external tiles disabled. The geographic and time checks used temporary SQLite records. Three independent source reviews informed the second pass.

This is a design review. Outdoor readability, real multi-phone localization, user task completion rates and persistence on a live server remain unverified.
