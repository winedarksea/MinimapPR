# MinimapPR Field · Android design review

12 December 2026 · [Setup and joining](#setup-and-joining) · [Review](#review-and-history) · [Settings](#settings-and-visual-design) · [Field checks](#field-checks)

**Give Live a fixed home for the latest call.** Someone looking down at a phone should immediately see whether it is listening, what it last heard and how well it located that sound. Today a host sees several ways to invite another phone before seeing whether anything has been heard.

| Wi-Fi host, default text | Same session, 1.5× text | Scrolled to the bird list |
| --- | --- | --- |
| ![The screen ends at the plot hint](field-ux/hosting.png) | ![The invitation fills most of the screen](field-ux/hosting-large.png) | ![The session controls are offscreen](field-ux/host-scrolled.png) |

On this 360 × 740 dp screen the invitation used about 180 dp at default text size and 335 dp at 1.5×. Both fallback addresses remained visible. The first bird row was below the fold at default size. At 1.5× even the phone marker was offscreen. The large-text example also uses dark mode. This was a quiet session with **one phone and no detection cards**.

## Recommended order

| Priority | Problem | First change |
| --- | --- | --- |
| 1 | Reading results hides live context. | Pin session health and the latest call. Collapse the invite and scroll the feed independently. |
| 2 | A location can look more certain or current than it is. | Separate membership, clock sync and the selected call's actual result. |
| 3 | Correcting a connection problem means starting over. | Check relay availability early, offer the fix and preserve the draft. |
| 4 | Earlier calls disappear from view. | Add Review for recent calls, with stable selection and one-tap return. |
| 5 | Settings obscure the run and when changes take effect. | Keep a live return bar and distinguish active, host-controlled and next-session values. |
| 6 | Previous sessions cannot be reopened. | Add a dated library with explicit retention controls. This requires new storage. |

## Live at a glance

[The outer column scrolls as a unit][shell]. Inside it, [Live stacks the header, chips, invite, scene and lists][live]. The [38% plot height cap][limits] uses the whole window regardless of the space taken by the invitation, warnings or a wrapped title.

**Proposed screen order**

1. **Session bar.** Lead with a microphone icon and “Listening”. Follow with “Hosting · Wi-Fi · 3 phones”. Tap the count for names and clock health. Keep Invite visible for hosts. Separate Settings from [one-tap Stop][stop]. Confirm “End session for everyone?” for a host, use “Leave session” for a guest and keep “Stop listening” directly accessible in solo.
2. **One actionable problem when needed.** Prioritize stopped capture or a lost connection over a model warning. Show the consequence, a remedy and a count for other issues. For example, “Bird names unavailable on this phone · Download”. Keep results from other phones visible. Replace secondary text when space is tight so a new chip cannot push the current tap target away.
3. **Latest call.** Reserve two lines for name, age and the strongest supported location statement, such as “Heard by 2 phones · Side uncertain”. Keep this independent of species sort order, regional rarity and selection. When quiet, show what the phone is ready to detect.
4. **Relative scene.** Allocate the space left after the bar, latest result, navigation and at least one feed row. In solo or while awaiting a second phone, replace the large empty grid with a compact activity indicator. Allow expansion on demand. In landscape, place the list beside the plot. At large text sizes collapse the plot before hiding the latest result.
5. **Recent calls.** Prefer compact rows with dividers. Follow arrivals only at the top. While someone reads further down, anchor the visible row by ID and queue arrivals behind “3 new”. Provide Live, Review and Settings while running. Live jumps to now. Back from detail restores the previous list position.

**Invitation is a task with an end.** At host startup show the advertised name or grouped code, expiry and Done in an expandable panel. Collapse it on the first join unless someone is interacting with it. Put “Show address” inside the panel. Keep Invite one tap away. A dropout should update status without reopening the panel.

### What each state should say

| State | At a glance | On tap |
| --- | --- | --- |
| Solo, missing model | Listening · Bird names unavailable | Model size and Download |
| Host, no peers | Listening · Waiting for phones | Invite and connection help. No amber sync warning for a lone host. |
| Phone joined, clocks settling | 3 phones · 2 synced | Name the waiting phone, using verified clock state. |
| Pair with two possible sides | Direction only · Either side | Show both rays and explain the ambiguity. |
| Located call | Robin · 4 s ago · Near Creek | Distance, uncertainty definition, which phones heard it and when |
| Peer link lost | Host disconnected · Last update 18 s ago | Mark old geometry stale. Show “Reconnecting” only during an actual retry. Report local listening separately. |
| Run ends during review | Session ended | Preserve the detail and offer Start. Remove the live indicator. |

Examples use illustrative data. Show unknown time or status explicitly if the source is missing.

### Trust and legibility

- **Show clock health separately from phone placement.** [Synced count is the number drawn][count], [status announces “pinpointing” at three][status] and a [past bearing can place a partner][frame]. Use the [v8 node clocks][clock], [layout age and mirror state][island] for readiness. A specific call still needs its own location evidence. A stale layout must never leave a healthy headline beside “Connection lost”.
- **Keep individual calls distinct.** [Cards take the first position with a matching label][where]. Two robins or two unidentified sounds can share that key. A species filter can highlight both. Detail should use the [call ID and its unambiguous entity link][call]. An entity's current position may differ from where it was heard earlier. If historical geometry is unavailable, say so.
- **Spend contrast on the selection.** Give the selected sound a direct label and uncertainty outline. Dim older marks and hide unrelated rays. Link a mark and its row to the same detail. Keep a scale and “Relative to phones” visible. The [scene rotates with phone placement][relative], so avoid compass or geographic pin imagery. Explain the difference between relative 1σ and the larger position contour in detail.
- **Support nonvisual use.** The [canvas description][canvas] gives counts. Add a spoken equivalent for the selected sound, location quality, ambiguity and age. Announce significant connection changes, never every timer tick. Pair color with shape and text.

## Setup and joining

| Start | Host | Join |
| --- | --- | --- |
| ![Start with a model download and three choices](field-ux/start.png) | ![Wi-Fi ready and cellular blocked](field-ux/host.png) | ![Empty Wi-Fi help above the code field](field-ux/join.png) |

**Keep the three clear choices**, direct solo entry, [one model banner][banner] and [transport readiness check][host]. Give each choice a distinctive icon, verb and one-line consequence. Use a chevron for choices that open another screen and a microphone for the action that starts capture. If the bird model is missing, replace the solo promise to name birds with “Listen on this phone · Download needed for bird names”. Preserve the option to contribute to a group.

**Host.** Lead with the decision the group can answer. “Same Wi-Fi or hotspot” and “Join by code · Internet required” are clearer than lists of network properties. State the shared earshot requirement once. Preview “Others will see Creek” with Edit before starting. Use a clear “Start on Wi-Fi” action. Give a blocked option an active repair link outside the disabled card.

**Join.** Put Nearby and Enter code at the top as two accessible choices. Show nearby hosts in stable order with name, member count if available and compatibility. Distinguish searching, no results and unavailable discovery where the platform can tell. Replace the large empty explanation with “Use the same Wi-Fi or hotspot as the host” and “Enter address”. A new discovery should never displace the code field during typing.

### Reproduced connection failure

| Entered a sample code | Submitted with keyboard Go | Tapped Back |
| --- | --- | --- |
| ![Keyboard covers the submit button](field-ux/join-keyboard.png) | ![Missing relay with only a Back action](field-ux/join-relay-error.png) | ![The entered code has disappeared](field-ux/join-after-back.png) |

1. The [Android coordinator requires a relay URL][relay]. Host correctly reports that none is set. Join accepts a complete code before reporting the missing prerequisite. [Connection → Advanced](field-ux/relay.png) says “Leave empty for the built-in relay”. **There is no built-in relay in this path.** Offer “Set up relay” from both flows, open the field directly, explain where to get the address and return to the chosen method. Offer Wi-Fi as the working alternative.
2. The [code field forces the cursor to the end][code]. Preserve grouped formatting and keyboard Go. Allow middle-character edits, paste and selection. Keep the submit button above the keyboard. Preserve the draft within the current attempt through recoverable failures or a settings detour. Clear it on success, explicit exit or expiry. Keep it out of history.
3. After [denying the microphone](field-ux/microphone-denied.png), the only action was Back. Explain why audio is required and which prompts are optional before requesting permission. Offer another prompt when possible, otherwise “Open app settings”. Recheck on return and resume the chosen path. Keep [progress and Cancel][progress].
4. The [cellular invite mapping][invite] drops relay connectivity, and [lost-peer detection][loss] depends on prior contact. A host can lose the relay before anyone joins. Show “Relay offline · Invites unavailable” in the session bar and Invite. Keep code expiry separate from connectivity.

## Review and history

**First release, recent calls.** The [list groups calls by label][rows] and [tapping only toggles a highlight][cards]. [Sorting and caps][caps] leave at most 12 bird/unknown rows, four drone rows and four other sound rows by default. An [existing test][wren] shows even the newest unusual wren falling off the list, despite Settings saying “Nothing is hidden”. Keep a short Live list with a visible link to Review across all categories.

- Default Review to individual calls in host log order. Offer a Species summary and filters for label and location quality. Give each row a time, name, result type and heard-by count. Mark unusual calls with text and preserve faint observations.
- Show one selected call's session-relative time, label, model score, phones and available location evidence. Distinguish unknown time from “just now”. Keep that selection fixed as more calls arrive. Show “Listening · 3 new” with a direct route to Live. Count distinct new calls, excluding repeat windows and updates to existing calls.
- The [picture defaults][recent] are 50 calls, 50 detection windows and 32 pair bearings. They roll over independently. Show the extent of available history. Freeze selected metadata while someone reads it, and indicate incomplete evidence. A longer list alone cannot recover evicted events.

**Later, saved sessions.** Add Sessions on Start and a session picker in Review. Index by date, duration, role and recognizable phone names. Open a summary with counts, unique labels, timeline, filters and the same per-call detail. Distinguish provisional and corrected results. Offer playback only for a retained clip.

This requires a source beyond the rolling picture. Record metadata asynchronously from accepted events with session-scoped identities, corrections and deduplication. Polling snapshots cannot guarantee completeness. Keep storage off the capture path and avoid saving continuous audio. Offer retention, expiry and deletion for summaries, details and any retained clips.

## Settings and visual design

| Solo without a model | Settings opened from Live | Connection expanded |
| --- | --- | --- |
| ![Solo shows Listening and Nothing heard yet](field-ux/solo.png) | ![Phone name shows 27/24 and the model size repeats](field-ux/settings-during-session.png) | ![Relay instructions suggest an unavailable default](field-ux/relay.png) |

[Settings leaves the run active][routes], and Back successfully returned to the host. Preserve this. The [entire page scrolls][settings], including Back. It gives no in-app indication of new calls, a lost peer or a stopped run.

- **Keep the same live return bar** on Settings and Review. Preserve the Live selection across settings and restore the review filter and scroll anchor. Distinguish Back from the deliberate jump to now.
- **Open with summaries.** Show This phone, Detection models, Chirps and Connection with one useful value each. Expand the chosen group. Put download status, size once and action together. [Model actions currently follow thresholds and licence paragraphs][models]. Keep required notices accessible beside each model and place long text in a disclosure. Keep developer tools in About.
- **Label the scope of edits.** Preserve [host-controlled read-only values][authority] for guests. Distinguish local preferences from shared settings. For [values copied at launch][launch], show “Active now” and “Next session” separately until the runner confirms a change. Use the actual advertised name in Invite. The [generated name][defaultname] displayed 27/24 on the emulator. Apply the same limit to defaults and edits.
- **Keep the forest green, warm paper and dark moss [palette][palette].** Use green for the primary action and selection, ink for headings, amber for degraded operation and red for failures requiring attention. Replace repeated filled cards with quiet row dividers. Reserve a filled panel for the active detail or a problem with an action.
- **Design for a thumb and a quick glance.** Start with 16 dp gutters, 8 dp spacing within groups and 48 dp touch targets. Use the Material type scale, one prominent result name, tabular figures for changing ages and monospace only for values someone must transcribe. Let long names wrap.

## Field checks

| Scenario | Pass condition |
| --- | --- |
| 360 × 740 dp, 1×, 1.5× and 2×, both themes, long names and a warning | Capture state, latest result or honest empty state and a live return path are readable without scrolling. |
| Missing relay, incorrect code, denied microphone | Each failure leads directly to its remedy. A correctable draft survives the detour. Keyboard Go and the visible action both work. |
| One phone, pair, three in a line, then a link drop | No unsupported location claim. Ambiguity is visible and spoken. A stale layout cannot produce healthy status. |
| Two robins, then a faint unusual thirteenth species | Each call opens its own evidence. The latest call remains discoverable regardless of sort order. |
| Review one call while 60 more arrive | Selection and scroll stay fixed. The count grows once per distinct call. One tap returns to the newest result. |
| Open Settings as host and guest, change a launch value, then end remotely | Ownership and effective value remain clear. The bar reflects the end of the run. |
| Outdoor trial with a first-time pair | Have one person host and the other join without coaching. Time first shared listen, count failed attempts, then ask both what was just heard and whether its location is known. Compare against the current build. |

## What I checked

I exercised the existing December 11 Android debug APK in an isolated API 35 emulator at 720 × 1480 px, density 320. The screenshots show real UI with a sample code and emulator addresses. I checked Start, empty Join, code entry and recovery, Wi-Fi hosting, permissions, solo, scrolling, dark mode, enlarged text, Settings and return to Live. Audio was disabled and no bird model was downloaded.

The source review included Compose, Android and Rust through Field app revision `8e07d73d`. The APK predates the December 12 picture contract. Multi-phone behavior, populated results, relay loss and retention limits are source findings. No physical group trial, detection benchmark or outdoor readability test was run. The proposed design has not been implemented in the Android app.

[shell]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/FieldServicesApp.kt#L162
[live]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveScreen.kt#L46
[limits]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/FieldAppConfiguration.kt#L185
[stop]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveHeader.kt#L73
[count]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneModel.kt#L91
[status]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveStatusModel.kt#L68
[frame]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneFrameResolution.kt#L88
[island]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/session/FieldSessionPictureJson.kt#L108
[where]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesCards.kt#L62
[relative]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneModel.kt#L16
[canvas]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/CanvasLiveSceneRenderer.kt#L95
[banner]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/StartBannerSelection.kt#L34
[host]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/HostScreenPresentation.kt#L28
[code]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/JoinScreen.kt#L77
[progress]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/SessionEntryProgressScreens.kt#L25
[invite]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/LiveInviteCardMapping.kt#L14
[loss]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveStatusModel.kt#L116
[rows]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesRows.kt#L64
[cards]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesList.kt#L36
[caps]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveScreenModel.kt#L36
[routes]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/start/FieldAppScreenResolution.kt#L46
[settings]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsScreen.kt#L49
[models]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsModelsSection.kt#L65
[authority]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsScreenStateBuilder.kt#L79
[launch]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/session/SessionLaunchParametersFromSettings.kt#L22
[palette]: ../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/theme/FieldColorSchemes.kt#L17
[clock]: ../../minimappr-ffi/src/session_picture.rs#L91
[call]: ../../minimappr-ffi/src/session_picture_calls.rs#L34
[recent]: ../../minimappr-ffi/src/session_picture.rs#L58
[relay]: ../../field-app/androidApp/src/main/kotlin/com/minimappr/field/android/AndroidSessionEntryCoordinator.kt#L50
[wren]: ../../field-app/shared/src/commonTest/kotlin/com/minimappr/field/ui/live/LiveRegionalAndScoreTest.kt#L67
[defaultname]: ../../field-app/shared/src/androidMain/kotlin/com/minimappr/field/settings/AndroidFieldUserSettingsStoreFactory.kt#L50
