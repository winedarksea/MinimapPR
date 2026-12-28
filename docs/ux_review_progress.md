# UX review: progress

Resume here. The findings are in `docs/ux_review/` (their `evidence/` images were never supplied).
Branch `ux-review`, started from `main` at `63376bb66`. One branch per package (`ux/<package>`), merged by the lead.

Contents: [Status](#status) · [Findings](#findings) · [How to use the pass conditions](#how-to-use-the-pass-conditions) ·
[Decisions, choices and deferred items](#decisions-choices-and-deferred-items) · [Files with several owners](#files-with-several-owners) ·
[Wave 0](#wave-0) · [Wave 1](#wave-1) · [Wave 2](#wave-2) · [Wave 3](#wave-3) · [Pixel checks](#pixel-checks) · [UX harness](#ux-harness)

## Status

Finished packages are stacked on `ux/w0base` (worktree `~/ux_review/wt/w0base`); checked work goes from there to `ux-review`.
A fix round is work on the branch `ux/<package>` after its check.

Waves: 0 foundations, 1 make it correct, 2 build on it, 3 phone-size UI, 4 whole-build checks.

| Package | State | Notes |
|---|---|---|
| 0A | done | checked; harness hole in known-fault tests fixed afterwards |
| 0B | done | checked |
| 0C | done | checked |
| 0D | done | checked; full suite equals the baseline |
| 0E | done | checked |
| 1A | done | wave 4 rounds checked: one look for buttons, times with offset, Show on map, failed saves told beside the buttons, which stay in place until a save succeeds. Left, low: two false "changed elsewhere" notices after a lost answer (offline retry; blank category) |
| 1B | done | condition 5 fixed in 85e24c5bf; recheck passed |
| 1C | done | rechecked in round 3 |
| 1D | done | wave 4 rounds checked: one colour and shape per node health, room for four calls, plain words, a camera that answers counts as online and can be deleted in any state, one hung camera no longer delays the status of the others (62e015e7b) |
| 1E | done | round 3 checked. Round 4: a merging crowd keeps the open or focused list. Limits: the list can lie under the side panels; a review by somebody else shows within 30 s |
| 1F | done | rounds 8 and 9 checked (round 9 read by the lead). Limit: bursts that end with 13 or more successes are not reported |
| 1G | done | checked |
| 1H | done | round 6 checked. Limits: a second Ctrl+C during saves does not end the server; a slow download reader holds the shutdown; the call relabelled while being paged, see 1H |
| 1I | done | large integers and odd ids fixed; recheck passed. Edges left: one Backspace on a masked secret empties it |
| 1J | done | checked and rechecked; safety defects fixed |
| 1K | done | cold starts no longer lose audio (dd6cfef30: 0 gaps in 11 starts on the Pixel, 260-300 ms before). Left: a call never seen with a time ranks as newest (late joiner) |
| 1L | done | rechecked. Wave 4 (eb519d705, checked on the Pixel): only adb can start a run from outside, no onnxruntime telemetry in the app |
| 1M | done | wave 4 rounds checked, the last one (3e211c098) read by the lead. Join of a phone-hosted session (host id is not 1) checked on the Pixel. Phone app and page cannot read each other's sounds; both say so. Deploy the Worker before the web page. Relay tokens readable in `wrangler tail`: accepted by the user for now. Limits, low: a sound refused by the relay after more than 5 s is lost without a notice; an address cleared in the phone's Settings comes back if the app is killed on that screen |
| 2A | done | rechecked in round 3. Left, low: a draft never sent has no Discard while its call is listed |
| 2B | done | wave 4 rounds checked: retention page and rules, see `docs/retention_policy.md`. Limits: while a policy file is broken, detections and their audio grow without a limit of their own; an artifact known only by its track loses its rule when that track is gone. Alt+Left not verified |
| 2C | done | wave 4 rounds checked: every kind of aim has its Stop in the strip. Known limits: a Stop cannot leave the browser while 4 pictures, 5 downloads or 6 writes hang; a Stop repeated before `superseded` arrives can end a newer hold; after a reload the strip does not know a running aim |
| 2D | done | round 6 checked. The lost tap after a fast drag also happens on a blank page in Chromium |
| 2E | done | rechecked; 18 device tests pass on the Pixel with the model, first run without a model looked at |
| 2F | done | round 7 checked. Not verified: two phones. Builds of rounds 6 and 7 should not share a session |
| 2G | done | every upward move keeps below the flip, whatever ordered it (dc3dbd2c2, checked; real-camera trials by the coordinator). Not bounded: a lost Stop or one 2-3 s late, a server stall of about 0.6 s at fast speed. Limits in `docs/effectors.md` |
| 3 | done | wave 4 rounds checked: selected item as one line, wider swipe lane, the map keeps its place |
| 4 | done | wave 4 rounds checked: Settings, and a long session log no longer holds up capture (0e4ff4579). Limit: a log that grows by about 500 entries a second would never finish folding again |

Last full run on 823ee51db (before the bundle and this text): browser 749 passed, 1 skipped; Firefox 740 passed, 9 skipped, 1 failed while its browser context opened and passed when repeated; smoke 4, browser Field 37, cargo 380, npm 43; core CI, workspace, semver and a clean Gradle build pass; Python fails only the 8 tests of the baseline.

Older faults left open: a camera added while the last one is still being removed (up to 8 s) is not polled until another registration or a restart; the live map's node card offers Delete only for an offline node, Settings for every camera.

Wave 4: the whole branch was reviewed in three slices, the UX specs also run in Firefox (`ux/firefox`), and the server's onnxruntime telemetry is off. Open files over 500 lines: `maplibre-interop.js`, `state/models.rs`, `pages/settings/server.rs`, `onvif_ptz.py`, `effectors/factory.py`, `cleanup_service.py`.

Baseline on `63376bb66`: 8 Python failures, all golden/parity drift: attribution_trigger, height_constrained_horizontal,
impulse_detector_family, localization_pair_coverage, subspace_bearing_floor, supplementary_covariance, tdoa_solver[30], wildlife_tracking.
Frontend `cargo test` 78 and `npm test` 20 pass. Smoke test: "transcript review" fails. Tools and the common agent brief live in `~/ux_review` (WSL).

## Findings

State of each finding of `docs/ux_review/` on the merged build. "fixed": checked by somebody who did not write it. Details and limits stand with the packages named.

| Finding | State | By | Left open or not verified |
|---|---|---|---|
| R1 visible correction discarded | fixed | 1A, 2A | two false "changed elsewhere" notices after a lost answer |
| R2 copied link loses its tools | fixed | 1B | `/analysis/labels/<name with an extension>` still answers 404 on reload, on purpose (a missing file must not look like a page) |
| R3 evidence missing in the detail | fixed | 1B, 1A | |
| M1 connection and sensing disagree | fixed | 1F, 1D | bursts of failures that end with 13 or more successes are not reported |
| M2 a second robin hides the first | fixed | 1E | the list of a crowd can lie under the side panels |
| M3 age, score and position | fixed | 1C, 1D, 1A | |
| M4 a click needs a durable result | fixed | 1D, 3 | |
| A1 time and classifier change on the way | fixed | 1G, 2B | |
| A2 heatmap and Daily matrix | fixed | 1H, 2B | resizable name column: names wrap or stay beside the counts instead |
| A3 scope of the review queue | fixed | 2A | |
| F1 latest call independent of list order | fixed | 1K, 4 | a call never seen with a time ranks as newest (late joiner) |
| F2 recoverable first use | fixed | 1L, 2E, 4 | TalkBack speech |
| F3 browser Field result model | fixed | 1M | phone app and browser cannot read each other's sounds; both say so |
| Navigation Live map · Review · Analysis · Recordings · Settings | fixed | 2A, 2B | |
| Start screen, Live order, Stop and "Heard this session" | fixed | 1K, 1L, 2E, 2F, 4 | two phones in one session |
| Room in the middle of the live map, phone-size UI | fixed | 1D, 3 | outdoor readability |
| Shared age format and location symbols | fixed | 1C, 1K, 1M | |
| Found while planning: settings, zones, alerts, camera Stop and Follow | fixed | 1I, 1J, 2C, 2D, 2G | limits in `docs/effectors.md` |

Not verified anywhere: Safari (the user's choice), two real phones in one session, TalkBack speech, real sounds outdoors.

## How to use the pass conditions

- Each numbered condition is judged PASS, FAIL or NOT VERIFIED. The ids in brackets (R1, M3 …) are the findings in `checks.md`.
  *new* marks a fault found while preparing this plan.
- "Harness" means the intercepted-data browser harness (last section). Paths are relative to the repository root;
  `src/` alone means `minimappr-frontend/src/`, `kt/` means `field-app/shared/src/commonMain/kotlin/com/minimappr/field/`.
- "Checked:" notes say what was confirmed in the source at `63376bb66`. Line numbers move, so none are given.
- Conditions that hold for **every** package: existing tests still pass except the known baseline failures; nothing tracked under
  `minimappr/frontend/` changes; no detection threshold, audio retention or hot-path change; new files are under 500 lines;
  new saved-layout or preference fields have `#[serde(default)]`.

## Decisions, choices and deferred items

**Decided by the user. Do not change.**

| Topic | Decision |
|---|---|
| Base | `main` after the PTZ camera merge |
| Native Field | built in WSL, tested on the attached Pixel 7a |
| Analysis counts | corrected results by default; toggle for raw model and confirmed only |
| Review queue | recent unreviewed birds and alert-linked calls above the normal confidence; toggles "Include faint" and "All sounds" |
| Escalate | becomes an alert action menu; first use is sending an alert's location to a PTZ camera |
| Browser Field | fix and reorder; no redesign |
| Field Stop | confirm only when hosting others; then a text-only "Heard this session" list |
| Extra scope | settings data loss, phone-size UI, zone editing, alerts and playback |

**Decided by the user during the build**

- "Uncertain" means classifier probability plus how unlikely the species is at that place. Loudness, level or SNR alone never makes a call uncertain.
- The old debug app on the Pixel was replaced; its data is not restored.
- Relay tokens may be readable in `wrangler tail` for now.
- Safari/WebKit is not tested, by choice. Firefox is used: run the UX specs in it in wave 4. It delays no fix or promotion unless it shows a real fault.
- The smoke/CO alarm classifier (`classifiers/temporal_alarm.py`) and its tests belong to a separate task; not touched here.
- `main` stays unpushed for now.

**Release notes**

- Deploy the relay Worker before, or together with, the web page: a new page cannot connect to an old Worker. No deploy is part of this work.
- Improve log security later: since 1M the relay tokens travel in the `Sec-WebSocket-Protocol` header, which Cloudflare's log redaction does not cover.
- Do not mix an old server with the new bundle or the reverse: the alert count field changed.
- Analysis totals rise: counts now include calls below `detection_min_confidence`.
- Fusion Workers is limited to 1-64.

**Found, not changed:** the smoke/CO alarm classifier (`classifiers/temporal_alarm.py`) takes 45 % of its score from tone-to-noise ratio, so a distant alarm scores lower (now a separate task). The server has no location-unlikeliness marking; only the Field app has.

**Choices in the approved plan. A checker must not report these as faults.**

- Nav is Live map · Review · Analysis · Recordings · Settings; existing URLs keep working.
- Tracks, detections and alerts stay separate lists. The floating inspector becomes a selected-item section in the right dock.
- Host and Join are smaller buttons under a large Listen button.
- The heatmap shows located calls only, with excluded counts. A call placed along a bearing at an assumed distance
  (`localization_range_projection_mode = "range_bearing_projected"`) counts as direction only, as it does for camera aiming. The live map's heat layer uses the same data.
- The time zone is the browser's, shown on the page and carried in links.
- A person's camera request outranks rules. While Follow runs, automatic cues for that camera are skipped.

**Deferred: these reviewer checks read "not met" by design. Nobody "fixes" them in this work.**

- Arrow keys in the Daily matrix. Exact map extent on Back. Telling expired clips from never-saved ones.
- Sensor-activity heatmap. Resizable label column. "3 new" in Field. A guaranteed five-minute Field history (the session picture keeps 50 calls).

**Not covered anywhere:** outdoor readability, real multi-phone sessions, the lock screen on other phones, iOS, the mini250 server,
Safari/WebKit (by the user's choice), a real camera. A browser joining a phone by code only checks that the phone counts a peer;
they use different relay lanes and exchange no calls. 360 × 740 dp is simulated.

## Files with several owners

Two packages that can run at the same time never edit the same part of a file. Order: 0B→0D, 0C→0E, 1A→1B, 1C→1D→1F, 1I (delete block)→1D, 1G→1H, 1K→2E, 1L→2E, 2E→2F, 2C→2G, 3 last.
`main.py`, `models.py`, `db.py`, `config.py`, `config_groups.py`, `pipeline_graph.py`, `main.rs`, `state.rs` and `state/*`
are Wave 0's or the lead's: later packages make the smallest change in a separate `shared: …` commit and report it.

| File | Who edits what |
|---|---|
| `minimappr-frontend/maplibre-interop.js` | 1C: `highlightCopItem` and detection hover highlight, drawn as its own small highlight layer from the given coordinates, not as paint inside `ensureDetectionLayer`. 1E: bird-entity layers and their clicks, and how detection data reaches its source (`ensureDetectionLayer`, `setDetectionLayerData`, `removeLayer`). 2D: `startZoneDraw`, `startZoneEdit`, `cancelZoneDraw`. Each adds functions beside its own; nobody reorders the file. |
| `src/panels/node_status.rs` | 1I first moves the delete button and its confirmation to a new `src/panels/node_delete.rs` and leaves one component call. 1D owns everything else and keeps that call. |
| `src/panels/alerts.rs` | 0D: status names only. 1C: row keys, hover, age and coordinate text. Then 1F: counts and scope text. Then 2C: actions and playback. 1D does not edit it. |
| `src/panels/detections.rs` | 1C. Then 1F: loading, failed and empty text only. |
| `src/workspace/mod.rs` | 1D. Then 1F: one mount line for its map banner. |
| `minimappr/core/alert_evidence.py` | 1J: records the range-projection mode in new snapshots; nothing else. |
| `minimappr/core/effectors/{manager,automatic_aim,ptz_movement}.py`, `src/panels/ptz_controls.rs` | 1J may add a call it needs; 2G owns them in Wave 2 (Follow blocks rule cues, Stop during the interlock check, Follow state in the camera panel). |
| `minimappr-frontend/tests/smoke-cop.spec.js` | 2A (navigation names). Others only when their change breaks it. |
| `src/panels/tracks.rs` | 1C (hover, keys, text). 1E edits only `src/layers/tracks.rs`. |
| `src/inspector/mod.rs` | 1D. 1E puts bird details in a new `src/inspector/selected_bird.rs` and adds one mount line, which 1D keeps when it moves the section. |
| `src/pages/analysis/labels.rs` | 1G (time, classifier, zone, Analyze without audio), then 1H (basis, totals), then 2B (navigation). 1B does not edit it. |
| `src/audio/detection_actions.rs` | 1C (Review offered without audio), then 2C (shared player). |
| `src/audio/detection_analysis/*` | 1A: `review_form.rs`, the drawer and Expand. Then 1B: record, metadata and player modules. |
| `src/api.rs`, `src/api/polling.rs` | 0C, 0E, then 1F for polling. New endpoints go in new `src/api/<topic>.rs` files plus one `mod` line. |
| `minimappr/api/alert_routes.py` | 0B, then 0D. 1J adds `alert_action_routes.py` instead. |
| `FieldCaptureForegroundService.kt` | 1K: the notification text functions. 1L: `foregroundTypeFor` and re-promotion after a grant. Then 2F: session list and stop. |
| `kt/ui/settings/FieldSettingsUserFacingText.kt` | 1K: the range-filter sentence. 1L: the relay sentences. |
| `kt/ui/live/*` | 1K in Wave 1. If 1L needs a prompt there it adds a new file and one call in `LiveScreen.kt`. Then 2E, then 2F. |
| `minimappr-frontend/styles/*` | append rules for your own classes to the file of that screen; do not restyle shared classes. 1D owns `workspace-docks.css` and `workspace-inspector.css`. 3 owns the phone breakpoint. |
| `minimappr-frontend/tests/ux/` | 0A. Later packages add `tests/ux/<package>.spec.js`; fixture changes must keep `tests/test_ux_fixture_contract.py` green. |

## Wave 0

### 0A · Pass conditions and browser harness

Owns: this file, `minimappr-frontend/tests/ux/`, `tests/test_ux_fixture_contract.py`, the `test:ux` line in `package.json`.

1. Every package in the plan has a section here with owned files and 3 to 12 numbered conditions.
2. `npm run test:ux` loads `/cop` and an analysis page in Chromium and checks names from the fixtures, at 390, 768, 1440 and 1920 px.
3. A request to an unhandled `/api` or `/ws` address fails the test and names the URL. No request leaves the machine.
4. The static server answers 404 for `/audio/d/audio-interop.js` and serves `index.html` for `/audio/d/call-0`.
5. R1 and the M4 hover fault are reproduced as `test.fail()` tests that name the package that will flip them.
6. The Python contract test fails when a fixture field is removed or renamed in a server model.

### 0B · Analytics and alert routes out of `main.py` and `db.py`

Owns: `minimappr/main.py` and `minimappr/storage/db.py` (removals), new modules in `minimappr/api/` and `minimappr/storage/`.

1. The OpenAPI document (`app.openapi()`) before and after is identical in paths, methods, parameters and response schemas.
2. For one seeded database, the responses of `/api/v1/alerts`, `PATCH /api/v1/alerts/{id}`, `/api/v1/labels`, `/api/v1/analytics/{daily,labels,labels/{label},classifiers,heatmap}` are byte-identical before and after.
3. No moved route handler or SQL text remains in `main.py` or `db.py`; both files are shorter; each new module is under 500 lines.
4. Known faults are kept, not fixed here (UTC histogram, `COALESCE`, raw heatmap grouping): 0D, 1G and 1H own them.
5. The analytics, alert and storage test files pass unchanged except for import paths.

### 0C · Frontend splits

Owns: `src/api.rs` and `src/api/`, `src/audio/detection_analysis.rs` and its folder, `src/workspace/mod.rs`, `src/workspace/zones_pane.rs`.

1. `detection_analysis.rs`, `api.rs` and `workspace/mod.rs` are split by responsibility; every resulting file is under 500 lines.
2. `/cop`, `/audio/d/call-0` and the zones pane show the same text and send the same requests before and after.
3. The poll still requests the same addresses at the same 3 s interval.
4. `cargo test` for the frontend, `npm test` and the smoke tests that passed before still pass.
5. No behaviour is corrected here: R1 is still reproducible afterwards.

### 0D · Server contracts

Owns: `minimappr/models.py`, `minimappr/main.py`, `minimappr/storage/db.py` and the 0B alert modules (after 0B), `AlertStatus` writers
(`minimappr/core/fusion_node.py` rule dispatch, `minimappr/core/effectors/automatic_aim.py`), the `CopStatus` and alert-status readers in
`src/state/models.rs`, `src/panels/alerts.rs`, `src/ui.rs`.
Agree with 0C/0E: 0D changes only the `open_alerts` field in `state/models.rs`.

Checked: `FusionNode.status()` returns, and `FusionStatusResponse` drops, `health`, `trigger_funnel`, `buffer_state`, `omni_scanner` and also
`alert_evidence`, `coyote_candidates`, `ingest_metadata_writer`, `audio_outage_recorder`. `CopStatus.open_alerts` has `alias = "recent_alert_count"`.

Rewrite the harness fixtures after these changes, and set `FAILED_ACTION_ALERT_STATUS` in `tests/ux_fixture_scene.py` to the new status.
The dot rule is also in `minimappr-frontend/tests/ux/support/static-server.js`; change both together.

1. `GET /api/v1/fusion/status` over HTTP contains `health`, with an active drought when the node reports one, and `trigger_funnel`, `buffer_state`, `omni_scanner`. (M1)
2. A test compares the keys of `FusionNode.status()` with the response model, so a key added later cannot be dropped silently. (M1)
3. `GET /api/v1/alerts?status=…` returns only the asked statuses, applied before the limit: with 60 newer dismissed rows and 1 older open row, asking for open returns that row at `limit=50`. An unknown status is 422. (M1)
4. `/api/v1/cop/status` sends an open-alert count made with the same filter as the Open list (`sent` and `action_failed`, any age). Dismissing the last open alert makes it 0 at once. `recent_alert_count` keeps its five-minute meaning. (M1)
5. The Rust `CopStatus` decodes a body with both `open_alerts` and `recent_alert_count`. The test fails while the serde alias is present (serde rejects the duplicate and the status silently disappears). (M1, new)
6. A failing rule action stores `action_failed` with its reason in `payload`; so does a failed automatic aim. Nothing in Python or the frontend writes or reads `escalated` afterwards, apart from the migration and a PATCH refusal test.
7. Migration: rows with failure evidence (`payload` has `error`, `failure_class` or `delivered: false`) become `action_failed`; other `escalated` rows (such as "operator escalation from COP triage") become `sent`. Running it twice changes nothing the second time. Other statuses, payloads and `updated_ns` are untouched.
8. `action_failed` is in the Open list, its count, and the badge styling; the `Escalate` button is gone or no longer sends `escalated`.
9. `GET /analysis/labels/St.%20Vincent%20Amazon` returns `index.html`; `GET /audio/d/audio-interop.js`, `/missing.js` and `/maplibre/none.css` return 404; `/api/v1/nope.x` returns JSON 404. (A1, new)

### 0E · Shared frontend state

Owns (after 0C): `src/state.rs`, `src/state/*`, `src/prefs.rs`, `src/workspace/layout.rs`, new shared modules.

**What it provides** (paths under `src/`; `state` is the `AppState` from context):

| Module | Use |
|---|---|
| `state/detection.rs`, `detection_wire.rs` | `Detection`: `sound_time_ns` (use for ages), `report_time_ns` (only for the delay), `label_confidence` = ID score, `confidence` = location, `review_state` (`Unknown` is not unreviewed), `review_label`, `corrected_label()`. `event_id` equals the server's `id`. Same for REST and websocket. |
| `state/location_evidence.rs` | `x.location_evidence()` on a detection, track or bird: `Located`, `DirectionOnly`, `HeardOnly`, `Unknown`. The server's camera-aim rule: an assumed distance is `DirectionOnly`. Draw a point only for `Located`. `detection.position_measured_ns()`; for a bird `last_spatial_update_ns` and `last_heard_ns`. |
| `state/entities.rs` | `BirdEntity.canonical_detection_id`: the one call to open for a bird, equal to a `Detection.event_id`. `None`: say so. |
| `state/selection.rs` | `state.select_cop_item(CopItemKind::Bird, entity_id)`, `clear_cop_selection()`. Rows: `begin_cop_hover(kind, id)` on enter and focus, `end_cop_hover(kind, id)` on leave, blur **and in `on_cleanup`** (a removed row sends no leave event). |
| | `state.selected_item.get()`: `{selection, record, is_in_feed}`. `record` is a `CopRecord` and stays after the record left the feeds; then `is_in_feed` is false. `highlighted_cop_item()` is what the map marks: hovered, else selected. |
| `state/review_drafts.rs` | `state.review_drafts`: `load_succeeded(id, saved)`, `edit(id, \|draft\| …)`, `status(id)`, `can_submit(id)`; `begin_save(id, decision)` gives the draft to send or `None` (send nothing), then `save_succeeded(id, answer)` / `save_failed(id, reason)`. `SavedReview` decodes from the detail and PATCH answers. A failed load is the loading view's own state. `unsaved_fields(id)`, `fields_changed_elsewhere(id)`: a newer record updates only fields not edited here. |
| `state/feed_health.rs` | `state.feed_health.availability(PolledFeed::Alerts)`: `Loading`, `Failed`, `Current` (only here may an empty list read "none"), `Stale`. `.of(feed)` has `last_success_ms` and `data_age_seconds(now_ms)`. New polled feed: a variant plus `refresh_feed` in `api/polling.rs`. |
| `state/feeds.rs` | `upsert_newest`, `replace_feed`: an id occurs once in `detections` and `alerts`, so rows can be keyed by it. |
| `event_text.rs` | `age_text`, `age_class`, `report_delay_notice`, `id_score_text`, `location_confidence_text`, `detection_location_text`, `located_coordinates_text`, `bearing_text`, `location_evidence_text`, `signed_coordinates_text` (nodes). Pass `js_sys::Date::now()`. They replace `ui::classify_age_from_ns`, `format_age_seconds` and local `format_age_ns` as each view is converted. |
| `analysis_filters.rs` | `AnalysisFilterValues::from_query_string(&use_location().search.get(), RollingWindow::ThirtyDays)` and `to_query_string()`: `window=7d` or `day=2026-11-01`, `classifier`, `tz`, `basis`, `label`. Not `use_query_map()`: it decodes twice. |
| `browser_time_zone.rs`, `url_encoding.rs` | `browser_time_zone()` when the address has no `tz`; `encode_uri_component_pure(label)` for path parts. |
| `workspace/layout.rs` | A new `WorkspaceLayout` field needs only a value in `Default`; stored layouts without it still load. |

Not available from the server: when a **track's** position was measured (its last update also moves when a call only confirms it), and a track's
capability tier in live events, so a new track is `Unknown` until the next poll. Say "not recorded" rather than using the last update.

1. The detection wire type keeps sound time (`timestamp_ns`) and report time (`tor_ns`) as two fields; both the REST and the WebSocket shape decode. Sound 3 min ago, reported 2 s ago gives those two ages. (M3)
2. Detections carry `review_state`, reviewed label and category; an unknown review state decodes as unknown, not "unreviewed". (R3, A2)
3. Bird entities decode `canonical_detection_id` and `last_spatial_update_ns`; a body without them still decodes. (M2)
4. Hover and selection are separate signals: setting and clearing hover never changes the selection. A bird can be selected by entity id. (M4)
5. The drafts store holds one draft per detection id, separates "not loaded" from "empty", and two detections never share a draft. (R1)
6. Each polled feed records loading, last error and last success time. After a success then a 503, the old data stays, the error is set and the last success time does not move. (M1)
7. One module makes all age, score and coordinate text: "ID score 95%", signed coordinates without N/E, no coordinate text for a bearing-only or node-only event, unknown time as words. (M3)
8. Analysis filters (window or day, classifier, zone, basis, label) go to a query string and back without loss for labels with spaces, `/`, `.`, `%`, `&` and `'`; unknown or missing parameters give the default and no panic. (A1)
9. A layout saved by the current build still loads: a stored JSON without the new fields keeps dock widths and pane order. (new)

## Wave 1

### 1A · One review draft (R1)

Owns: `src/audio/detection_analysis/review_form.rs`, `src/audio/detection_analysis.rs`, `src/audio/drawer.rs`.
Checked: the save is `PATCH /api/v1/detections/{id}/review` (not POST); Confirm reads the first element with the id `review-label-<id>` in the document.

1. Analysis → Labels → American Robin → Analyze, type "Song Sparrow", Expand, change the category, add the note "irregular chirr", Confirm: exactly one PATCH, with decision `confirmed`, label "Song Sparrow", that category and the note. (R1)
2. After Expand the drawer is closed and the page has one review form; no element id occurs twice in the document. (R1)
3. The submitted values come from the store: changing an input's DOM value without an input event does not change the request. (R1)
4. Confirm, Correct and Reject are disabled until the detection has loaded. With a detail response delayed 3 s, a click or Enter sends nothing, and the saved notes survive. (new)
5. If loading fails, the form says so and cannot be submitted.
6. A 503 on save keeps label, category, notes and focus, and shows the error; the second try sends the same draft. (R1)
7. After a successful save, closing and reopening shows the saved values from the server's answer. (R1)
8. With a second detection opened after the first, each keeps its own draft and saves to its own id. Repeat 1 with the keyboard only. (R1)
9. "Negative example" together with Reject tells the reader what is stored and is sent, not silently dropped.
10. The known-fault R1 test in `tests/ux` no longer has `faultUntil`.

### 1B · Detail evidence and asset paths (R2, R3) · after 1A

Owns: `minimappr-frontend/index.html`, `src/audio/detection_analysis/` record, metadata, player and label-suggestion modules, `src/audio/similar_detections.rs`.

1. A fresh tab at `/audio/d/call-0` requests the interop scripts and MapLibre files from the root; none is 404; `window.audioInterop` and `window.mapInterop` exist. (R2)
2. A waveform is drawn (non-blank canvas or decoded duration above 0) after in-app navigation, a pasted link and a reload. `/analysis/heatmap` pasted into a new tab creates a map. The transcript route loads its scripts. (R2)
3. `trunk build` output has no document-relative `src` or `href`; the Field build still works. (R2)
4. A detail with `source_node_id` and `classifier_scores` shows Creek and every score with its classifier or origin. (R3)
5. "No additional hits" appears only when scores are known and empty; missing scores say they were not recorded. (R3)
6. `call-4` (no audio) opens, shows metadata and review, makes no request to `/audio`, and says "No clip available". (R3)
7. A 404 and a 500 for the audio of a detection that has a clip each show a load error, not "No clip available". (R3)
8. A corrected detection shows the model's label with its score and the person's decision as two separate items. (R3)
9. The known-fault R2 test in `tests/ux` no longer has `faultUntil`.

### 1C · Live rows (M3, M4)

Owns: `src/panels/detections.rs`, `src/panels/tracks.rs`, `src/panels/alerts.rs` (rows and hover only), `src/audio/detection_actions.rs`,
`highlightCopItem` in `maplibre-interop.js`, `src/map/bindings.rs` for it.
Checked: `highlightCopItem` looks up a DOM marker `det:<id>`, but detections are GeoJSON features, so hover highlights nothing today; it needs feature state or a filter layer.

**What it provides** (`src/`): `panels/live_row.rs` (`LiveRow`: keyed row, open while selected; `row_record_memo` for a row's newest record;
`end_cop_hover_with_the_row`), `panels/live_clock.rs` (`ticking_now_ms()`, so ages move between polls), `layers/cop_highlight.rs` (the map highlight
of the hovered, else focused, else selected item, birds included; `detection_map_anchor`), `<DetectionAudioActions has_audio=false>` (Analyze without Play),
`panels/row_focus.rs` (`keep_focus_while_rows_move()`: call it in the `each` of a keyed `For` whose rows change order), `focused_cop_item` in the state.
An open row holds only its actions; location, confidence and nodes are in the selected-item section (1D).

1. Click American Robin, then hover Song Sparrow: the selected item stays American Robin; leaving the row changes nothing. (M4)
2. Hovering a detection row visibly highlights that feature on the map, and leaving removes it. Same for tracks and alerts with a position. (M4)
3. Open the American Robin row, then deliver a poll with a new detection on top: the open row is still American Robin, with the same id. Also when a row above is removed. (new)
4. Sound 3 min ago, reported 2 s ago: the row's age is 3 min, with a separate delay notice. A call reported within a few seconds shows no notice. (M3)
5. The row says "ID score 95%" for `label_confidence` 0.95; localization confidence 0.12 appears only as location confidence. A row without a species score does not present 0.12 as one. (M3)
6. The bearing-only Blue Jay row shows no coordinates. A located row shows signed coordinates with no N or E; no output ever contains `-…°E`. (M3)
7. Review/Analyze is offered on the detection without audio; Play is not. (R3)
8. Row operation works with the keyboard: focus highlights, Enter selects.
9. At most one row is open, and it is the selected item: selecting another item closes the first; dismissing the selection closes the row. (M4)
10. When a review-state or confidence filter is on, the detections list says what it shows and leaves out. (A3)

### 1D · Selected item and docks (M3, M4) · after 1C

Owns: `src/inspector/`, `src/workspace/dock.rs`, `src/workspace/registry.rs`, `src/workspace/mod.rs` layout, `src/panels/node_status.rs` except the delete block, `styles/workspace-docks.css`, `styles/workspace-inspector.css`.

**What it provides** (`src/`):

| Module | Use |
|---|---|
| `workspace/dock_section.rs` | `<DockSection title icon open feed=PolledFeed::X item_count heading summary>`: heading with "Loading…", "Not loaded", "None" or the count; the panel's body is hidden until "none" is known to be true. `SectionHeading {text, tone, starts_closed}` replaces the count. `<FeedNotice feed status>` alone, with `section_status_memo`, for any other view of a feed. |
| `workspace/section_status.rs` | The words and rules behind it, without a browser. |
| `workspace/mod.rs` | `.workspace-center` lies between the docks at any width: mount a map banner there, below `StatusRibbon`. |
| `panels/node_status/health_summary.rs` | `nodes_by_health(&nodes)`: worst first; an unknown health is never online. |
| `inspector/mod.rs` | `SelectedItemSection`; one component per kind, given a `Memo` of its record that polls renew. A bird goes in at the line marked 1E. |
| `inspector/parts.rs`, `place.rs`, `uncertainty_text.rs` | `NameAndFacts`, `ActionRow` (buttons for other pages), `TechnicalDetails`, `PlaceBlock` with its three signs, `position_uncertainty_text`. |
| `audio/track_actions.rs` | `<TrackAudioActions track_id>`, used by the track row too. |

Default dock widths are 300 px (left) and 380 px (right). Saved widths stay: two docks saved at the old 360 px leave 696 px of map at 1440.

1. The selected item is a section in the right dock. At 1440 × 900 with both docks at default width at least 700 px of map is free, and nothing overlaps the status ribbon; same at 1920 × 1080. (M4)
2. It starts with name, age, review status, location and actions, visible without scrolling at 1440 × 900. IDs, covariance and diagnostics are collapsed below. (M4)
3. The bearing-only Blue Jay shows the origin node, the angle and "Distance unknown", and no projected coordinate anywhere in the section. (M3)
4. A located item shows its uncertainty and when the position was measured, separately from when it was last heard. (M3)
5. A selection whose record leaves the poll stays, marked as no longer updating; it does not vanish or change to another record. (M4)
6. Dock widths change with arrow keys on a focusable separator (with `aria-valuenow`) and with touch pointers, stay within the limits, and survive a reload. (M4)
7. Node health is a compact summary that names the offline node (Ridge) and expands to the present cards. (M1)
8. Empty sections are collapsed to a heading with their state; a section whose feed failed is not shown as empty. (M1)
9. Open alerts are visible without scrolling the dock when there are any.
10. A saved layout from before this change loads with its widths. (new)

### 1E · Birds and raw calls on the map (M2)

Owns: `src/layers/{detections,tracks,bird_entities,omni,uncertainty}.rs`, `src/panels/heard_nearby_tray.rs`, new `src/inspector/selected_bird.rs`, bird layers in `maplibre-interop.js`.
**What it provides** (`src/`): `layers/birds_on_map.rs` (which birds are drawn, and which calls and tracks they stand in for),
`components/location_cue.rs` (`<LocationCue evidence>`, always beside `location_evidence_text`), `inspector/linked_call.rs` (the call of a bird
by id), `inspector/selected_bird.rs`. Map: calls, birds and uncertainty areas are sources of the base style, `detections` (located, clustered),
`detection-directions` (wedges), `bird-entity-areas`, `bird-entity-points`, `cop-uncertainty`; layers added later go below them.
Bird labels are buttons (`.map-bird-label[data-entity-id]`), placed by `map-bird-labels.js`: up to three in a stack, the others in a list
behind one chip (`.map-bird-crowd-chip`). `styleTakesChanges(map)` replaces `isStyleLoaded()` in the interop.
`layers/tracks_on_map.rs` holds the invariant, tested over all combinations of two birds, a track and the layers: every located call is
represented by itself, by the drawn marker of its track, or by a drawn bird with a position. `#mmp-map` is a stacking context of its own, so no
marker can cover the interface. The highlight of a direction is a dashed wedge, open while the distance is unknown; the ring is for a place.

Checked: detections are suppressed by lowercase species name; `layers/tracks.rs` hides every entity-bound track even when the bird is heard-only or its layer is off.

1. Robin `call-0` localized at Creek plus a heard-only robin entity at Orchard linked to another detection: the map keeps `call-0, call-2, call-3`. (M2)
2. An entity with a drawable position and `canonical_detection_id = call-0` hides `call-0` only, not another robin. (M2)
3. Turning the bird layer off brings `call-0` back; turning the raw layer off hides raw calls whatever the birds do. (M2)
4. A track bound to a heard-only bird, or to a bird whose layer is off, is drawn. (M2, new)
5. A bird can be selected on the map and in Heard nearby, by mouse and keyboard. (M2)
6. The selected bird stays selected through heard-only → direction only → estimated position → heard-only, delivered as WebSocket events, while an unrelated robin stays on the map. (M2)
7. A bird with a linked call offers Play and Review for exactly its `canonical_detection_id`. A bird without a linked call says that no reviewable call is available and offers no Play or Review; no request is made for another robin's detection. (M2)
8. Heard-only, direction and position differ in shape, and each has text (legend or label) with the same words. (M2)
9. A direction-only bird is never drawn as a point at a projected range. (M3)
10. Calls sent to the map appear on it. Checked in Chromium: `setDetectionLayerData` goes through `ensureDetectionLayer`, which returns
    nothing while `isStyleLoaded()` is false. That is the case whenever another source is loading, as on every poll, so the
    source stays empty. `removeLayer` gives up in the same state. `upsertGeojsonLayer` already has the right retry. (new)
11. The known-fault tests "M2" and "new: calls sent to the map appear on it" in `tests/ux` no longer have `faultUntil`.

### 1F · Honest status (M1) · after 1C

Owns: `src/workspace/status_ribbon.rs`, `src/shell/status_strip.rs`, `src/api/polling.rs`, count text in `src/panels/alerts.rs`, one new node-health helper module, a new map banner component.

**What it provides** (`src/`):

| Module | Use |
|---|---|
| `live_status/` | Pure rules with words and tone: `node_counts.rs`, `detection_state.rs`, `connection.rs`, `warnings.rs` (what the map must warn of). `open_alerts.rs`: `open_alert_count_memo(&state)`, the rows of the Open list. The summary's number is used only while a loaded list is known to be incomplete; before the list has loaded there is no number. |
| `minimappr/core/detection_progress.py` | `health` of the fusion status. `active_drought` means stopped, with `detection_stop_reason`; each stage is judged alone, and `processing_mostly_fails` means that some sounds still get through. Failures are judged by the last results, not minutes (`stage_failure_watch.py`, table below). `failed_sounds_since_one_got_through` counts the failures at a stage until a sound gets through that stage; one that an earlier stage rejects does not count as that. `seconds_since_a_sound_got_through` is the age of that sound, `seconds_since_last_failed_sound` that of the last failure. Limits: `detection_health_*` (`detection_progress_settings.py`). `has_examined_a_sound` is null where the Rust sidecar examines them. `sounds_heard_none_recognised` means that triggers were examined and rejected, which is usual on a quiet site and no warning. |
| `live_status/chips.rs` | `LiveStatusChips`, the same on the ribbon and the strip. |
| `workspace/map_warning_banner.rs` | Warnings below the ribbon; none while all is well. A new feed goes in `WATCHED_FEEDS`. |
| `api/polling.rs`, `feed_request.rs`, `feed_records.rs` | One loop per feed, 10 s timeout, never two requests of a feed at once. `read_records` keeps the good records and counts the odd ones (`FeedHealth.unreadable_record_count`). Limits in `live_feed_settings.rs`. |
| `state/alert_feed.rs` | Open (feed `Alerts`, up to 100) and handled alerts (feed `HandledAlerts`, newest 50) are asked for separately and share `state.alerts`. `is_open_alert`. |

**When a stage is reported as failing** (`stage_failure_watch.py`; a reduced grid is in `tests/test_stage_failure_watch.py`). Wanted at one sound every 0.5, 5, 60, 360 and 3600 s alike, also after a long time without a fault:

| Failures | Report | Changes to "off" while it goes on |
|---|---|---|
| 0, 10, 30, 40 % | never | – |
| 50, 60 % (grey zone) | may come: at 60 % after about 170 sounds, at 50 % in about a third of 1,500-sound runs | at most 3 in 1,500 sounds |
| 70 % | after about 75 sounds, at most 200 | none |
| 90 % | after about 26 sounds, at most 60 | none, also not after single successes |
| 100 % | with the 17th sound | none |

- Never before the failures have lasted `detection_health_stall_seconds` (60 s), which only matters with a sound every 3 s or faster.
- Silence changes nothing. After a repair the report ends after at most 13 successes in a row, at every rate.
- One rule: a likelihood ratio of the newest results against 40 % (begin) and against 70 % (end); at each change the results before it are forgotten.
- A burst that was followed by 8 or more successes in a row before it was reported looks repaired: later failures are reported only when they are half the evidence themselves (9 in a row). Traffic in bursts that each end with a few successes counts like any other.
- Not possible together: "never at 40 %" and "100 % is reported after 4 sounds at one an hour". A stage that fails at 40 % has 4 failures in a row about every 60 sounds. So 4 failures are no stop, but the chip tells them.

**What the Detection chip says** (`live_status/detection_state.rs`; the first row that is true counts). "Got through" means through the stage that failed.

| State | Text | Tone |
|---|---|---|
| Never loaded: loading / failed | "Loading…" / "Not known" | neutral / warning |
| Server says stopped (also while it no longer answers) | "Stopped (drought)", or "Mostly failing" for `processing_mostly_fails` | danger |
| No answer for more than 15 s, or it lacks the state | "Not known" | warning |
| More than 10 s / 3 s behind | "11 s behind" / "4 s behind" | danger / warning |
| No sensor online | "No sensor online" | warning |
| 4 or more sounds failed and none got through for 5 min | "Processing failed for 4 sounds" | warning |
| 1 to 3 sounds failed and none got through for 5 min | "Processing failed for 1 sound" | neutral |
| The same two, when the last failure is over 5 min ago (a late stage may be reached seldom) | "Processing failed for 1 sound, 1 d ago" / "… for 9 sounds, last 30 min ago" | as above |
| Some failed, but one got through in the last 5 min | as if none had failed: single failures at a busy site do not flicker | |
| Nothing examined since the start | "No sounds processed yet" | neutral |
| Not known what is examined (Rust backend): no detection yet / last one over 5 min ago / newer | "No detection yet" / "Last detection 2 h ago" / "Running" | neutral / neutral / ok |
| Last sound examined over 5 min ago, and none failed since | "Running, last sound 2 h ago" | ok |
| Sounds examined, all rejected | "Sounds heard, none recognised" | neutral |
| Else | "Running" | ok |

1. Creek and Orchard online, Ridge offline, `/api/v1/cop/status` 503, drought true, lag 0.2 s: the ribbon shows 2 online, 1 offline, says in words that the status summary could not be loaded and that detection has stopped (drought), and has no "ok" tone on either. (M1)
2. One helper counts nodes by health; ribbon, status strip and node pane give the same numbers for online, degraded, offline and unknown nodes. `nodes.len()` is never shown as "online". (M1)
3. Socket connection, sensor coverage and processing are three separate states with text. With the socket closed and polls working, only the first is bad. (M1)
4. `health` with an active detection drought shows a warning on the live map, and it goes when the drought ends. A quiet session without drought shows none. (M1)
5. After a success then failures, the age of the data is shown and grows; the numbers are marked stale. (M1)
6. A feed that has never loaded says loading or failed; "No alerts", "No detections" and "No nodes" appear only after a successful empty answer. (M1)
7. Every alert count names its scope (open, last 5 minutes, loaded), and the main count opens the list with exactly that many rows. (M1)
8. One dismissed alert 2 min old and one open alert 20 min old: the ribbon shows 1 open. (M1)
9. The frontend decodes a status body with `open_alerts` and `recent_alert_count` together (0D's test still passes).
10. The known-fault M1 test in `tests/ux` no longer has `faultUntil`.

### 1G · Hours and zones (A1)

Owns: Daily and label-detail routes and queries (0B's `analytics_daily_routes.py`, `analytics_label_detail_routes.py`, `detection_matrix_queries.py`, `label_detail_queries.py`), `src/pages/analysis/{daily,labels}.rs`, `pyproject.toml` (`tzdata`).

1. An event at 14:17 UTC in America/Chicago, 2026: 8 March → hour 09, 23 buckets; 1 November → 08, 25 buckets; 2 December → 08, 24 buckets. Headings and counts have equal length each time. (A1)
2. On 1 November the two 01:00 hours are separate, marked by offset (−05:00 and −06:00), with an event in each counted once. (A1)
3. A rolling 24-hour view has 24 buckets, also across both changes; headings are the buckets' own start instants. (A1)
4. The label detail histograms (hour, weekday, month) use the requested zone: 14:17 UTC on 2 December is hour 8 for Chicago. An unknown zone is refused (400 or 422), not read as UTC. (A1)
5. A call heard at 23:59 and reported after midnight is counted in the day it was heard. (A1)
6. Labels with 7d + BirdNET, then American Robin: the detail request has `window=7d`, the classifier and the zone, and the page states all three. Changing the period on the detail page changes both request and text. (A1)
7. The server filters label detail by classifier: totals, histograms and recent rows agree. (A1)
8. The daily page and label detail name the zone in use. `tzdata` is a declared dependency, and the zone tests pass without a system zone database (`PYTHONTZPATH=`). (A1)
9. Recent rows in label detail offer Analyze for a detection without audio. (R3)
10. A label link works for a label with `/`, `.`, `%` or a space: `src/pages/analysis/labels.rs` encodes it. Checked: `LabelSummaryView` formats `/analysis/labels/{label}` unencoded, while the API request is encoded. (new)

### 1H · Counts, heatmap and call lists (A2) · after 1G

Owns: `analytics_heatmap_routes.py`, `analytics_label_routes.py`, `heatmap_queries.py`, `label_summary_queries.py` and 1G's files after it, a new detections-list route and store, index module, `src/pages/analysis/heatmap.rs`, `src/layers/heatmap.rs`.
Checked: `label` is `NOT NULL`, so `COALESCE(label,'unknown')` only defeats an index; the heatmap's `GROUP BY lat, lon` binds to the raw columns, not the rounded aliases.

1. One localized, one bearing-only, one node-only and one `range_bearing_projected` record: the heatmap has 1 bin of weight 1 and excluded counts by reason adding to 3. (A2)
2. Two located calls inside one bin give one bin of weight 2; bin count does not grow with calls at the same place. (A2, new)
3. "Located" is one function or SQL fragment, used by the heatmap and agreeing with `minimappr/core/effector_aim_target.py` for the four records of 1. (A2)
4. `basis=corrected` (default) counts a robin corrected to Song Sparrow as Song Sparrow and leaves out a rejected call; `model` counts the model's label; `confirmed` counts only confirmed or corrected calls. Daily, labels, label detail and heatmap agree for each basis. An unknown basis is 422. (A2)
5. Totals cover all labels, not the top 64: with 70 labels the total equals the number of calls, and the page says how many labels are shown. (A2)
6. `GET /api/v1/analytics/detections` (label, basis, classifier, start/end or window, zone, paging) returns a total equal to the number of distinct ids over all pages, also when new calls arrive during paging. (A2, A3)
7. For every nonzero Daily cell and label total in a seeded database, the list with the same filters has exactly that total. (A2)
8. Faint calls below the normal live-list confidence are in that list. (A3)
9. `EXPLAIN QUERY PLAN` for label summary, label detail and the list uses an index for a label and time range, for the corrected label too; no query wraps `label` in `COALESCE`. (new)
10. Start-up creates the indexes on an existing database, twice without error; on a synthetic database of 500,000 detections the first start takes under 30 s more than without them (report the number).
11. The basis in use and the excluded counts are shown on the pages, which say that counts are calls, not individual birds; a failed heatmap load is not an empty map. (A2)

**What it provides.** The bases are defined in `minimappr/storage/analytics_detection_filter.py`. Every counting route
(`/api/v1/analytics/daily`, `labels`, `labels/{label}`, `heatmap`, `detections`) takes `basis`, `classifier` and `min_label_confidence`
and answers with the `basis` used. No ID score is left out by default: a count and its list both include calls with a low ID score, so they agree.

`GET /api/v1/analytics/detections`, newest heard first:

| Parameter | Meaning |
|---|---|
| `label` | the label a call counts under on this basis (the corrected name on `corrected`); absent: all labels |
| `basis` | `corrected` (default), `model`, `confirmed`; anything else is 422 |
| `classifier`, `min_label_confidence` | as on the counting routes; absent: no limit |
| `window` | `24h`, `7d` … up to now; default `30d`. Not together with `start` |
| `start`, `end` | ISO 8601, `[start, end)`; `end` defaults to now. For a Daily cell: `bucket_starts[i]` and `bucket_starts[i + 1]`, or `end` for the last one, **URL-encoded** (`+` is `%2B`) |
| `tz` | zone of a `start` or `end` without an offset; default UTC |
| `limit` | 1 to 200, default 50 |
| `cursor` | `next_cursor` of the page before, with the same other parameters; other filters or another period are 400 |

Answer: `{label, basis, classifier, tz, start_ns, end_ns, total, detections, next_cursor}`. `detections` have the shape of
`/api/v1/detections`; `next_cursor` is null on the last page. `total` is the distinct calls over all pages. Calls stored after the first page are
in none of them; show the newest page's `total`, which also follows calls deleted or merged meanwhile. A `window` is counted back from
each request, so a list opened later than its count can differ by the calls of that time.

A call whose time changes while the list is read is listed once, where it was first sent; one not yet sent stays to come, unless it is now
newer than the last call sent. The cursor needs the changes since the first page (`detection_list_changes`: a day and 50,000 entries, settings
`retention_detection_list_changes_seconds` and `detection_list_changes_kept`) and names at most `calls_named_in_a_page_cursor` (100) calls that
crossed its place and that the list has not passed since. Beyond that the
answer is 400 and the list has to be begun again; the page says so and offers it.

Known limit: a call that is relabelled or reviewed into the filter while the list is read, and whose time also moves from among the sent
calls to later in the list, is left out until the list is begun again. The change log holds times, not whether a call met the filter before.
The same goes for a call that did not match, whose time moves first and which is relabelled into the filter afterwards: the total is one short.

Analytics queries run on read-only connections of their own (`analytics_read_connections`, default 3), so they never delay the ingest. A
request gets one with `async with self._analytics_snapshot() as db`: all its statements see the database at one moment, with everything
committed before. Use it for any new query that can read many calls, with `execute_fetchall`, and do work on the rows after it.

- `_analytics_snapshot_for_period(start_ns, end_ns)` for a query that reads every call of a period: the label counts, the Daily grid, the
  heatmap, the review queue and a call list without a label. It counts first: up to `analytics_light_request_calls` (20,000: 0.27 s for the
  heatmap, 0.1 s for the others on the development machine) the request is a short one, with more it is a long one.
- `_analytics_snapshot(reads_many_calls=True)` for what always reads everything, as the classifier list. Long requests never hold the last
  connection.
- `_analytics_snapshot()` for one label or one call. Short requests wait only for each other. A long query marked as short holds up everybody.
- Put the routes of such queries on `APIRouter(route_class=EndsWithItsClientRoute)` (`minimappr/api/client_disconnect.py`): when the client goes
  away, the read is stopped and its connection is free again. Only for a GET that has nothing to finish.
- The log of the database (`-wal`) is copied back up to the oldest request that still reads, and starts over at the first write when nobody
  does. Under heavy requests without any pause it grows by all that is stored (about 90 kB a call, as with one connection); afterwards it is
  cut back to `sqlite_journal_size_limit_bytes`.
- The first start with `idx_detections_classifier_heard` reads every stored call once (8 s for 300,000 calls on the development machine).

Shutdown (`minimappr/core/server_stopping.py`): at SIGTERM the cameras are let go first, beside the open requests, and once more after them.
Reads on `EndsWithItsClientRoute` end at once with 503. An upload that has begun has `shutdown_upload_wait_seconds` (8) to arrive; then its
connection is closed before its handler has seen it complete. Everything else is finished, however long it takes, because a cancelled write
stays half done; only then the server's own shutdown follows. There is no overall limit, so the service manager's one applies, and in split
mode the 15 s after which the ingest process is killed, as before. A recording is not finished at shutdown.

- 2A: `read_detection_page` in `minimappr/storage/detection_paging.py` pages any condition on `detections` the same way; give it such a snapshot.
- Heatmap: `label` narrows it; `/analysis/heatmap?label=…` already asks for it. `excluded` has `direction_only`, `heard_only`, `no_map_position`.
- Daily: `total` and `bucket_totals` cover all `label_count` labels, `labels` the `max_labels` most heard.

### 1I · Settings that keep what you typed (new)

Owns: `src/panels/config.rs`, `src/pages/settings/` (nodes detail, wizard, audio pipeline, node list, overlays, rules, integrations, camera forms, server), new number-field component, new `src/panels/node_delete.rs`.
Checked: `parse().unwrap_or(default)` is in the config panel, node detail and wizard, overlays, rules, audio pipeline and Home Assistant forms.

1. Clear a node's latitude and save: no request is sent, the field shows an error and Save says why. Today it saves 0.
2. The same for `abc`, `1e999` and a lone `-` in one number field of each form listed above; an optional field may be blank and is then sent as null, not 0.
3. A valid value is sent exactly: `0`, `-0.5` and `41.80` reach the request as those numbers.
4. Edit two config groups, save the first: the second's draft is still there. A `config_updated` event and a poll do not erase drafts.
5. "Restart required" stays after a save, a poll and a page change until the server restarts or says it is no longer needed.
6. If the server refuses a value (422), the draft stays and the reason shows at the field or form.
7. Open the delete-node confirmation, let two polls pass: it is still open for the same node. This holds in the node pane and on the settings page.
8. A refused delete (409, 500) shows the reason and the node stays listed. Checked: the settings page ignores the error today.
9. Node links work for ids that need encoding (`/settings/nodes/<id>`).

### 1J · Alert action server

Owns: new `minimappr/api/alert_action_routes.py`, `minimappr/core/alert_actions/`, `minimappr/storage/alert_action_store.py`; `minimappr/storage/retention_cleanup_store.py` and the cleanup service's TTL map; `shared:` lines in `config*.py`, `pipeline_graph.py`, `main.py`.
Checked: cleanup is a fixed list (`_OPERATIONAL_TTL_PREDICATES` and the summary) plus TTLs in the cleanup service. Transcript rules create alerts with no detection and no track. The evidence snapshot stores `position_m` for any event with `reporting_modality = "localized"`, bearing-only ones included, and does not store the range-projection mode.

1. `GET /api/v1/alerts/{id}/actions` lists every action with `available` and, when false, a reason in words. Unknown alert: 404.
2. *Point camera* on a live located track sends the fake camera towards the track's present position; the answer names what it aimed at.
3. Without a live track it is offered as "Point to where it was heard", with the sound's age, using the stored snapshot; an alert 10 min old works (the 20 s limit of automatic cues does not apply).
4. Refused with a reason and no camera movement: heard-only (node position), bearing-only from a node farther away than `bearing_only_max_node_distance_m`, an assumed-distance position, a transcript alert ("no position"), no camera, camera position unknown.
5. A snapshot that cannot say whether its distance was assumed is not treated as located; new snapshots record it.
6. Disarmed, rate-limited and no-go-zone refusals reach the caller with the same failure class as the effector routes, and are recorded.
7. It is a manual move: a rule's cue during the hold does not replace it, and the camera is not sent home by the automatic queue.
8. *Point and save photo* stores one photo linked to the action, or reports which half failed.
9. *Send to Home Assistant* is unavailable with a reason when the bridge is off or not connected; otherwise one publish for an alert whose destination is not `cop`.
10. Requests and outcomes are only in `alert_actions`: the alert's `status`, `payload` and its own failure reason are byte-identical before and after a failed action. A crash between request and outcome leaves a row that reads as unfinished, not as success.
11. Cleanup deletes old `alert_actions` rows by its own TTL and with their alert, reports the count, and removes orphans. New settings appear once in `config_groups.py` and in `pipeline_graph.py` (`tests/test_config_structured.py`).
12. Two quick identical POSTs do not make two movements without the second being recorded as refused or as its own request.

### 1K · Field headline call (F1)

Owns: `kt/ui/live/LiveSpeciesRows.kt`, `LiveScreenModel.kt`, `LiveSpeciesList.kt`, `LiveSpeciesCards.kt`, `kt/ui/NotificationSpeciesSummary.kt`, a new latest-call module, the notification text functions of `FieldCaptureForegroundService.kt`. No Rust change.

1. Two robins heard by different phones 5 s apart: the headline is the later call with only its own phones, time and bearing. (F1)
2. A late report with an earlier capture time does not replace a headline captured later. (F1)
3. Twelve ordinary species, then an unusual thirteenth: the headline is the unusual one, marked in place. (F1)
4. An unnamed sound or a voice, newest: neither the headline nor the notification shows it. (F1)
5. For every case above, headline and notification have the same call id. (F1)
6. No session clock: the text says "received" and that the time is unknown; no age is made up. (F1)
7. The bearing shown belongs to the headline call; when that call has none, none is shown, not an older one. (F1)
8. Lists cut at the row cap offer "Show all recent"; the settings sentence about hiding matches what happens. (F1)
9. Drone and gunshot alerts stay separate from the headline.

**For 2E and 2F.** `LiveScreenModel.headlineCall` (`kt/ui/live/LiveHeadlineCall.kt`) is the call to put on top; it is not drawn yet. `timeText()` words its age.
`isHeadlineEligible` is the privacy filter for any list that must match it. The card lists in the model are complete; `LiveSpeciesList` cuts them.
A call's capture time comes from `FieldSessionStatus.callCaptureTimesNs` (by call id), never from the picture alone: the picture drops windows before calls, and
`FieldCallCaptureTimeMemory`, owned by the session controller, keeps each listed call's time. Collect from the status, so a collected call has the headline's time.

#### Field build

In WSL, with the worktree's `field-app/.local-jdk` linked. First run in a new worktree compiles Rust too; times are from this PC with other packages running.

```
source ~/ux_review/env.sh ~/ux_review/wt/<pkg>; cd $WT
export GRADLE_USER_HOME=$UXR/tools/gradle-home
export RUSTUP_HOME=$UXR/tools/rustup-field RUSTUP_TOOLCHAIN=1.92.0
G="$UXR/bin/slot gradle bash field-app/scripts/gradlew_local.sh --no-daemon"
$G :shared:jvmTest                          # 11 min first, 1-4 min after; 347 tests (337 before 1K)
$G :shared:jvmTest --tests '*ui.live*'      # one area
$G :shared:testDebugUnitTest                # 1.5 min; the 253 common tests again on the Android variant
$G :androidApp:assembleDebug                # 4.5 min first
$G :androidApp:assembleDebugAndroidTest     # 2 min
```

- **Rust 1.92.0 is required, not the default 1.100.1.** Newer cargo lays out `target/*/build` differently and Gobley 0.3.7 (the newest) fails with `FileNotFoundException: …/target/release/build/quote/<hash>/output`. 1.92.0 is in its own `RUSTUP_HOME`; the default toolchain is unchanged.
  Confirmed for CI with a clean checkout and no caches, all four Gradle tasks of `field-app.yml`: 1.101.0 fails with this error, 1.92.0 passes. `field-app.yml` therefore pins 1.92.0; the other workflows stay on stable.
  If a worktree was already built with 1.100.1 and this error appears, delete that worktree's `target` first.
- `:androidApp` has no JVM unit tests (`testDebugUnitTest` is NO-SOURCE); its tests are the device tests.
- Results: `field-app/shared/build/test-results/jvmTest/*.xml`. APKs: `field-app/androidApp/build/outputs/apk/debug/androidApp-debug.apk` and `…/apk/androidTest/debug/androidApp-debug-androidTest.apk`, arm64 only.
- The debug key is new on this PC (`~/.android/debug.keystore`, made by the build, SHA-256 `E4:2C:D6:B6…`). An app signed elsewhere cannot be updated in place: see Pixel checks, step 1.

### 1L · Field first use (F2)

Owns: `FieldMainActivity.kt`, `AndroidSessionEntryCoordinator.kt`, `foregroundTypeFor` and re-promotion in `FieldCaptureForegroundService.kt`, `kt/ui/start/` (entry, join and host screens), relay text in `FieldSettingsUserFacingText.kt`, new permission modules.
Keep every `StartFlowTestTags` value.

1. Fresh install, Listen: an explanation of the microphone, then only the microphone dialog. (F2)
2. Notifications are asked only after listening has started; denying them does not stop listening. (F2)
3. Location is asked when "unusual here" or a map feature is used, local network at host or join, motion where it is used. Solo listening works with only the microphone. (F2)
4. Granting location during a run adds the location service type without restarting the run (`dumpsys activity services` shows the types; the run id stays). (F2)
5. Microphone denied: the screen explains and offers another try; denied for good: a button opens this app's Android settings, and returning with it granted works without an app restart. (F2)
6. Cellular host or join with no relay address offers relay setup before the code entry. The words about a built-in relay match the app. (F2)
7. A typed code survives going to relay setup and back, and rotation. (F2)
8. A script launch (intent extras) never waits behind an optional dialog.

**For 2E and 2F.** `services.permissions` (`FieldPermissionFlow`, `kt/permissions/`) decides everything; the composables in `kt/ui/permissions/FieldPermissionPrompts.kt` stand alone.
`FieldEntryPermissionScreen` replaces the route while a start waits. `FieldOptionalPermissionOffer` is `LiveScreen`'s `optionalPermissionOffer` slot: keep it off the Stop button. `FieldPermissionSettingsSection` sits in Settings.
`JoinEntryDraft` is held in `FieldServicesApp`, above the routes; a new Join screen must keep using it.
Local network is never asked today: the app targets SDK 36, where `INTERNET` implies it. When the target becomes 37, declare `ACCESS_LOCAL_NETWORK` in the manifest again.
Screens can be tested without a phone: `StartFlowUiHarness` in `shared/src/jvmTest/.../ui/start/`, including activity recreation.

### 1M · Browser Field results (F3)

Owns: `src/field/`, `minimappr-frontend/tests/field-pwa.spec.js`. Fix and reorder only. Keep the existing `data-testid` values.
Checked: the latest guess is published before the 0.25 report threshold; peers' detections only go to the relay log.

1. A guess of 0.10 is not in the main results; it is in Diagnostics as a raw guess. A 0.60 call is in the main results with source and capture time. The 0.25 threshold is unchanged. (F3)
2. Accepted detections come before diagnostics in page order, at 390 px too. (F3)
3. A peer's detection message appears in the results, marked "received", with the peer's name or id and its time; a malformed one is logged and not shown. (F3)
4. Stop then Start: earlier results are marked previous, and the newest-result area does not show an old one as new. (F3)
5. A failed join (bad code, relay down, timeout) shows as failed with Retry and Leave; Retry uses the typed code; Leave returns to solo. No state says "joined" before the session key is installed. (F3)
6. "Model unavailable" and "Inference failed" stay visible while they block identification, outside Diagnostics. (F3)
7. Coverage text says what is counted (peers), and does not claim that phones share calls they do not exchange. (F3)
8. The page follows the phone's light or dark setting, also when it changes; text has a contrast of 4.5:1 in both. The newest call has an age that moves on. (after wave 4)
9. The capture rate, the peer count and "Test the connection" are in Diagnostics only; the Group card speaks of phones. A microphone that does not start says so below its button. (after wave 4)

## Wave 2

### 2A · Review page (R1, A3)

Owns: new `src/pages/review/`, new review-queue route and store on the server, `src/shell/top_bar.rs`, nav `shared:` lines in `main.rs`, the action row of the selected item in `src/inspector/`.

1. Nav reads Live map · Review · Analysis · Recordings · Settings at 1440 px; `/cop`, `/analysis/*`, `/audio`, `/audio/d/{id}` and `/settings/*` still open.
2. The queue sits beside waveform, spectrogram and decision at 1440 × 900; all four decisions (Confirm, Correct, Reject, Skip) are visible without scrolling.
3. Default queue: recent unreviewed birds and alert-linked calls above the normal confidence. "Include faint" adds lower ones; "All sounds" adds non-birds. The scope is stated in words. (A3)
4. The total equals the number of distinct records reached by paging to the end, for each toggle combination. (A3)
5. Saving moves on only after a 2xx. With 503 the draft, focus and queue position stay; with a slow answer a second click sends nothing. (R1)
6. Skip sends no request and does not change the record; a skipped record can be reached again.
7. Training use is separate, off by default and never sent unless chosen.
8. Records arriving or leaving during review do not change the selected record.
9. A call without a clip can be reviewed; the page says "No clip available". (R3)
10. The selected item on the live map has "Review", "View trends" and "Show on map", each opening that same detection or label.
11. All decisions work with the keyboard; typing in a text field does not trigger them.
12. A failed queue load is not "Nothing to review". (M1)

### 2B · Analysis pages (A1, A2)

Owns: `src/pages/analysis/`, `styles/page-analysis.css`.

1. 7d + BirdNET + basis survive label detail, opening a call, Back and reload; the URL carries them and a pasted URL gives the same page. (A1)
2. A nonzero Daily cell opens a list with exactly that many calls for that label and hour. (A2)
3. A cell on the other side of midnight names its date; the list has that date. On 1 November each 01:00 cell opens its own calls. (A1, A2)
4. Empty cells are not buttons and not in the tab order. (A2)
5. Text contrast is at least 4.5 : 1 in every cell from lowest to highest. The reviewer measured 1.35 : 1. (A2)
6. "Share" for 60 and 40 of 100 shows 60% and 40%. (A2)
7. A row name opens the label's history; a second link opens the heatmap for that label; both keep the filters. (A2)
8. Long names (Black-crowned Night Heron) are readable at 1440 px without hovering. (A2)
9. Every count shows its basis and zone. Heatmap shows excluded counts. (A2)
10. Choose A, then B, with A's answer slower: the page shows B. (new)
11. Back returns to the page and filters. Exact map extent and arrow keys are deferred.

**What it provides.** `/analysis/calls?label=…` lists the calls behind a count; `start` and `end` in the address are the part of the period
that was counted (one Daily cell). `labels`, `labels/{label}` and `heatmap` take `start`, `end` and `tz` like `detections`; a bare date is
midnight in `tz`, so a local day is `start=<day>&end=<next day>`. Links between the pages are built in `src/pages/analysis/links.rs`.

### 2C · Alerts and playback

Owns: `src/panels/alerts.rs`, `src/panels/alert_audio.rs`, `src/audio/detection_actions.rs`, new shared player and alert-action modules, `src/api/alert_actions.rs`, `styles/page-alerts.css`.

**What it provides** (`src/`):

| Module | Use |
|---|---|
| `audio/shared_player.rs` | `<PlayClipButton url name title>`: plays, or stops while it plays. `use_shared_player()` in a component body, then `.play(url, name)`. Any `<audio>` that starts pauses the one before it, so a view with a player of its own needs nothing. |
| `audio/clip_name.rs` | `call_clip_name`, `clip_name_of_call`: "American Robin, 9:59:50 AM". |
| `panels/alert_actions/` | `<AlertActionMenu alert_id now_ms>`. Actions, targets and reasons come from the server; a new action (Follow) needs its words in `action_text.rs` only. `work.rs` keeps requests and results for the whole page. |
| `camera_movements/` | One strip over every page and width, with one line and one Stop per camera. Interface for 2G below. |
| `panels/alert_text.rs` | `alert_message`, `rule_outcome_text`: what the alert itself says, for the card and the selected item. |
| `api/alert_actions.rs` | GET and POST `/actions`, the status change; each with a time limit, and "no answer" apart from "refused". |

**The camera strip, for 2G.** Take `use_camera_movements()` in a component body (not in an event handler). Whoever calls it must live as long as the page, not as long as a card (`work.rs` does).

- Follow itself is done (`camera_movements/follow.rs`, from the camera's status). For another movement that goes on: `show(CameraMovement { key, camera_id, camera_name, text, phase: MovementPhase::Running })`. The strip shows "Running: {text}" and "Stop {camera_name}". Call `show` again with the same `key` to change the text.
- It has ended: `end(key)`; the line goes 1.5 s later. The strip does not keep why it ended: show that in the menu and the camera panel.
- Nobody knows whether it ended (no answer, status not loaded): `show` with `MovementPhase::Unknown`. It stays until a Stop is confirmed.
- Stop is repeated each second until it is confirmed and every movement shown when it was pressed has ended, so call `end` as soon as the server says Follow is off. `is_stopping(camera_id)` is true meanwhile: start nothing new for that camera.
- For a Stop elsewhere (camera panel) use `<StopCameraButton camera_id camera_name text on_press?>` and `stop_state(camera_id)`: the same path, with "Stop not confirmed: …" after 1.8 s without an answer.
- A held move button: `start_held_move` and `release_held_move` (`held_move.rs`). The move is sent between two Stops; the Stop gives way only when the server has accepted the move, and wins when a further Stop was due before that.

**Requests during a Stop.** All requests of the page go through `request-guard.js` (it wraps `fetch`). Each has a limit. While a camera is being stopped, only as many reads (GET) are open as leave a connection for the Stop of each camera, the open writes and the loading pictures, because a browser has about six connections to the server; at least one. The newest ones above that are put aside and asked again, normally once at most, so that a slow server still answers each read. A repeated Stop gets a connection of its own only if nothing was answered since the last one. Stop goes first. Writes are not cut off.

`PATCH /api/v1/alerts/{id}` refuses `action_failed` (422): only the server knows what became of a rule's action.

1. Each alert has an action menu filled from `GET …/actions`; unavailable actions are shown with their reason. No "Escalate" text remains.
2. Point camera sends one POST; the result (moved, refused with reason, failed) shows on that alert and survives two polls.
3. The alert's own failure reason (`action_failed`) is shown separately from the outcome of a person's action.
4. A failed Acknowledge or Dismiss keeps the alert as it was and shows an error that survives polls.
5. One player on the page: starting a second clip stops the first. It names what is playing and has Stop.
6. A missing clip says "Clip unavailable" with the server's reason if any; a network error is different text.
7. Playback continues through polls and list changes; leaving the page stops it.
8. An alert without detection or track opens without error and offers no position actions.

### 2D · Zones

Owns: `src/workspace/zones_pane.rs`, `src/workspace/context_menu.rs` (zone draft), `src/layers/zones.rs`, zone functions in `maplibre-interop.js`, new `src/api/zones.rs`.
Checked: the interop's zone drawing has no Rust caller; the server has PUT and DELETE `/api/v1/zones/{id}`; the frontend has no delete.

1. A zone can be added from the zones pane with visible controls, without right-click, with mouse and with touch.
2. Rename changes only the name: polygon, type and properties in the PUT equal the stored ones.
3. Reshape by moving, adding and removing points; the saved polygon equals the drawn one, in the server's coordinate order. Cancel or Escape restores it and sends nothing.
4. Fewer than 3 points or a self-crossing outline cannot be saved, with a reason.
5. Delete asks first, names the zone and says if rules use it; a refused delete keeps the zone and shows the reason.
6. A failed save keeps the draft; polls do not disturb an edit in progress.
7. Add, rename and delete can be done with the keyboard; while drawing, map clicks do not select birds.

### 2E · Native Field screens

Owns: `kt/ui/start/`, `kt/ui/live/`, `kt/ui/theme` additions, their tests. After Wave 1's 1K and 1L.
Keep the test tags `START_*` (all of `StartFlowTestTags`), and `HEADER_TITLE`, `STOP`, `SETTINGS` of `LiveScreenTestTags`.

1. Start has one large Listen button naming the chosen sound type; Host and Join are smaller, below it.
2. Without a model it offers the download with progress and error with retry; listening without names is still possible.
3. Live has a fixed bar with state, phone count or "Solo", and Stop, visible while the list scrolls. The count uses connected phones, not phones ever seen.
4. The headline call is on top; "Recent calls" is grouped by species; scores are in the detail only.
5. The host's code is behind Invite, not permanently on screen.
6. Until there are positions or directions a small indicator is shown instead of an empty map; then the scene with "Relative to phones" when it has no true north or place.
7. An ambiguous bearing shows both sides and says so.
8. A screen reader hears name, age and location for the headline and each row; touch targets are at least 48 dp.
9. At 360 × 740 dp and 1.5 × text, Listen, Host, Join and Stop are visible or reachable by scrolling and not cut off.
10. The existing smoke, start-flow and accessibility device tests pass with the same tags.

**For 2F.** Stop is one button in `kt/ui/live/LiveStatusBar.kt`; `LiveScreen.kt` gives it `actions.onStopService`, so the question goes around that one call.
UI tests run off the device: `runSmallPhoneUiTest` and `LiveScreenUiFixtures` in `jvmTest/.../ui/live/`. `SmallPhoneScreenshotTest` writes pictures to `field-app/shared/build/ui-screenshots/`.

### 2F · Field Stop and session list · after 2E

Owns: `FieldCaptureForegroundService.kt` (stop and collection), new session-list module and screen, the Stop handling in `LiveScreen.kt`.
Checked: `memberCount` is the number of phones in the session picture and never drops members who left; use `session.transport.connectedPeerCount > 0`.

1. Hosting with one connected phone: Stop asks, naming the effect; Cancel keeps listening.
2. Hosting when the other phone has left: no question. Solo or joined: no question.
3. After Stop, "Heard this session" lists every named call of the run as text, also when more than 50 calls were heard (the picture keeps 50).
4. It uses the same filter as the headline: no voices, no unnamed sounds. Nothing heard: it says so.
5. Stop from the notification does not ask; the list shows when the app is next opened.
6. The list is text only: no audio is kept for it, and it does not survive into the next run as new.
7. Collection survives screen lock and rotation, and has a configured upper limit that is stated when reached.

### 2G · Camera Follow · after 2C

Owns: new `minimappr/core/effectors/follow_*.py`, its handler in `minimappr/core/alert_actions/`, `tests/test_effector_follow.py`, the Follow item in 2C's menu. **Safety relevant: every ending below has its own test with `tests/fake_reolink_camera.py`.**
Checked: Stop only sets a temporary manual hold (`manual_hold_seconds`) and raises `stop_count`; when the hold ends a naive Follow would aim again. `_check_interlocks` is awaited before `run()` reads `stop_count`, so a Stop in between is not seen by that move. Re-registering a node makes a new runtime with `stop_count` 0. Hold, centre and aim do not raise `stop_count`.

1. Follow re-aims as the live track moves, no faster than its configured interval and the camera's rate limit.
2. Stop ends it: no movement command after Stop, checked for longer than `manual_hold_seconds`. (safety)
3. Stop during the interlock check, during a movement and between re-aims: the same result. Follow reads `stop_count` and the runtime's identity before each re-aim and compares them after every wait. (safety)
4. Any other manual move (hold a direction, centre, aim, preset, calibration) ends it. (safety)
5. Disarm ends it, and arming again does not restart it. Re-registering or reconnecting the camera ends it. (safety)
6. Loss of the track, or a track that becomes heard-only or direction-only, ends it with that reason; it does not jump to another track of the same species. (safety)
7. The configured time limit ends it. Server restart does not resume it. (safety)
8. No-go zones and refusals apply to each re-aim; a refusal is recorded and does not turn into repeated attempts.
9. While it runs, rule cues for that camera are skipped, other cameras are not affected, and a second Follow for the camera replaces the first.
10. The menu and camera panel show that Follow is on, with Stop, and afterwards why it ended; the outcome is in `alert_actions`.

## Wave 3

### 3 · Phone-size main UI

Owns: the breakpoint rules in all `minimappr-frontend/styles/*`, a new bottom-switcher component, layout parts of workspace, Review and Analysis.

1. At 390 × 844, `/cop`, Review and each Analysis page have no horizontal page scroll. The Daily matrix may scroll inside itself.
2. Below 820 px the live map shows one panel at a time (map, birds/calls, alerts, nodes) with a bottom switcher; its current item is marked for screen readers.
3. Switching panels keeps the selection, the open row, an unsent review draft and the map's position.
4. Selecting an item offers its details without covering the switcher. Stop for the player and for a camera stays reachable.
5. Touch targets in the switcher and decision buttons are at least 44 px; nothing depends on hover or right-click.
6. The warning states of 1F are visible on every panel.
7. At 820 px and wider, 1440 and 1920 px look as before this package (screenshots compared). Rotating or resizing across the limit does not lose saved dock widths.
8. In Review at 390 × 420 (a phone with its keyboard open) the focused field and the decision buttons can be scrolled into view and are not covered.
9. The live map draws its map, markers and layers when it is opened from another page of the app, at 390 and 1440 px; there and back again keeps one map.
10. Every control in Layers and every line of the legend can be brought into view and used at 640 × 360, 390 × 420, 320 × 640 (with a camera and the player) and 915 × 412.
11. Every moving camera's Stop is in view without scrolling for up to six cameras with the player, at 390 × 420, 320 × 640, 640 × 360 and 915 × 412, also with long names. With more than six on a phone, and more than four elsewhere, "Stop all" is always in view and sends each camera its Stop.
12. In a low window the status and the warnings are one line each and scroll away with the page; each panel is found again where it was left. "Ack" can be reached at 320 × 256, and the "Map point" menu at 640 × 360 with three cameras.
13. At 390 × 844 with three cameras, the player, a warning and a selection the map keeps more than 200 px, its buttons are one row that leaves the map's source readable, and the item's facts can be brought into view.
14. A phone on its side (844 × 390, 915 × 412, 932 × 430 with a coarse pointer) has the phone layout; the same window with a mouse keeps its docks.
15. Back closes the audio drawer and stays on the page. Status links, buttons of alerts, of the drawer and of Review are at least 44 px. The Daily matrix opens at the newest hours on a phone.
16. After the heatmap page (opened directly or from the live map, also with browser Back and Forward) the live map has its map, markers and place again, without the heat; the heatmap page shows only the base map and the heat.
17. A warning that is not on the screen has a mark on the panel switcher, with a text for screen readers; nothing moves when it comes. A tap on the shown panel brings the warning into view.
18. In a low window with a mouse (844 × 390) "Stop all" is in view from two moving cameras on. A finger can scroll the Stop buttons at their right edge without stopping a camera.
19. A panel is found where it was left also after a visit to another page.
20. On a phone the item selected before is one line on Alerts and Nodes. A tap on it opens the details, the arrow closes them again; an item chosen there shows its details at once. The line names every kind of item (call, track, bird, alert, node, camera, zone, one that is not in the lists) and has a mark when it is not updating.
21. A finger that starts within 38 px of the window's edge scrolls the Stop buttons and stops nothing, whatever its size (Chromium gives a button touches that miss it by up to 16 px). The same distance is kept beside "Stop all".
22. The live map centres itself only on the first visit. After Review and the heatmap page it has the place and zoom it was left with. A map that somebody has moved never centres itself, also when the first record comes later.
23. A panel is found where it was left after the phone was turned and back, from either position.
24. Closing the audio drawer (Escape, Close, browser Back) returns the focus to the button that opened it, or to the row of the call when that button is gone. A panel chosen over the open drawer keeps the focus.

**What it provides.** A phone is a window under 820 px, or a phone on its side: under 1024 px wide, at most 500 px high, with a coarse pointer.
`src/shell/phone_window.rs` has the condition and `is_phone_window()`; its tests compare it with the styles. (A tablet with its keyboard open
is as low as a phone, so from 1024 px on the layout never changes: it would hide the field that is typed in.) The rules are only in
`styles/phone.css` (the frame of every page), `phone-strips.css` (Stop for cameras and player), `phone-live-map.css` and `phone-pages.css`
(Review, Analysis), which come last.
All panels stay in the page; `data-live-map-panel` on `.cop-workspace` says which one the phone styles show.

| Module (`src/`) | Use |
|---|---|
| `workspace/live_map_panels.rs` | `use_shown_live_map_panel().show(LiveMapPanel::Map)`: call it where something on the map, or in a list, is to be seen next. Wider windows ignore it. |
| `workspace/panel_switcher.rs` | The bar at the bottom of `/cop`. The strips with Stop lie above it, and both take room of their own below the page. |
| `map/map_point_button.rs` | "Map point", then a tap: the menu that a right click opens. |
| `inspector/one_line.rs` | Whether the selected item is one line on a phone. Any new selection opens it. |
| `audio/drawer_focus.rs` | Where the focus goes when the audio drawer closes. |
| `audio/drawer_history.rs` | `close_with_browser_back(is_open)`: gives something that covers the page a history entry of its own, so that Back closes it. |

In a spec: `showPanel(page, "Alerts")` from `tests/ux/support/live-map-panels.js` before using a panel; it does nothing in a wide window.
`tests/ux/support/phone-page.js` has `expectReachable`, `smallTargets` and cameras that follow a track.
Known limit of condition 17: the mark knows only whether the warning is scrolled away, not whether the Layers panel or the selected item covers it.
The browser tells a page what is out of view, not what is covered; the page would have to test points of the warning again and again.
At exactly 820 px the older layout with the centre over the docks remains, because condition 7 asks for no change there.

## Wave 4

### 4 · Field wording and buttons · after 2F

Reason: the user watched the app on the phone. Birds are its main use, but it is meant for other sounds too, and Back and other buttons did not look right.
Owns: `kt/ui/components/FieldButton.kt` and `FieldTopBar.kt`, the texts of the native Field app, the sound line on Start.

1. The main action on Start reads the same whatever is chosen ("Start listening"). A line under it, titled "Sounds to report" like the screen it opens, names the chosen sounds and says which are not ready.
2. That line opens the choice of sounds with one tap, and one Back returns to Start with the line updated. This works at font sizes 1.0, 1.3 and 2.0; TalkBack hears a button and what a tap does.
3. No text says "bird" where every kind of sound is meant; a located sound without a name is an "Unidentified sound". It stays for species, the unusual-here switch and model names. The default for a new install stays birds only (the user's decision).
4. A drone or gunshot the session reports can be the headline, the lock-screen line and an entry in "Heard this session", like a bird. Sounds nobody chose, voices and unnamed sounds never are; that includes birds (YAMNet says "Bird" also when it runs for gunshots). A joiner without the host's settings yet shows birds only.
5. Every screen except Start and Live has one Back: an arrow left of the title in the same place, at least 48 dp, spoken "Back", visible also when the screen is scrolled. It does what the phone's own Back does there; "Heard this session" has no second button for it. Settings is a gear, spoken "Settings", right of the title on Start and beside Stop on Live, at every text size. The Chirp lab run is the exception: neither Back exists there.
6. Every button is a `FieldButton` with a role: main (filled, at most one per screen), secondary (tonal), minor (text), stop (red, only for ending a run), destructive. On a coloured message a main action keeps the app's green, a secondary one is an outline in the message's text colour. `SharedButtonUseTest` fails when a screen draws its own.
7. Text on every role has a contrast of at least 4.5:1 in both themes; the five roles look different.
8. Nothing is cut off and no word is broken inside at 360 × 740 dp and font sizes 1.0 to 2.0 (the gallery test checks the words), and every target is at least 48 dp. Stop stays reachable and asks only when hosting others (2F).
9. A Wi-Fi join that nobody answers fails after 25 s (`lanHostFirstAnswerTimeoutMilliseconds`). Only somebody who typed the address is shown it and told to check it. A link lost later is retried for ever. Try again survives a new activity. The join code is in saved state only as what was typed on Join, as before.
10. Cancelling a join returns to Join with what was typed. A start that never got as far as Live shows "Heard this session" only if something was heard.
11. A direction is said with the name of a phone and which way ("toward Sam's phone, left or right of the line"), in the notification too; degrees and their uncertainty are in the details. A failed start that a second try can fix has Try again.

`ScreenGalleryScreenshotTest` draws every screen in both themes and three text sizes to `field-app/shared/build/ui-gallery/`.

## Pixel checks

For 1K, 1L, 2E, 2F and wave 4. WSL cannot see the phone: build APKs in WSL, install and run from Windows with `adb`. One agent at a time (`slot phone`).

1. **Copy the device data first and verify the copy** (file count, sizes, hashes) before anything that could uninstall. Try an in-place update; a different signing key needs an uninstall, which deletes recordings, settings and the model. Note the relay address and phone name.
2. **First run without a model is tested before the model is pushed.**
3. Push the model from `data\models\birdnet_v3` on Windows; `push_birdnet_model.sh` does not cross the WSL boundary.
4. Device tests: `adb shell am instrument -w com.minimappr.field.test/androidx.test.runner.AndroidJUnitRunner`. Judge by the printed result (`OK (n tests)` or `FAILURES!!!`), **not** by the exit code, which is 0 either way.
5. Then: microphone denied and recovered, 1.5 × text, a robin recording played aloud, notification text equal to the headline, Stop and its list.
6. Restore volume, text size and permissions. A lock screen with a PIN needs the user; report it as not verified.

## UX harness

`minimappr-frontend/tests/ux/`: the built app in Chromium, or in Firefox, against recorded server answers. No server, network or live data is used.

```
source ~/ux_review/env.sh ~/ux_review/wt/<pkg>
~/ux_review/bin/build_ui $WT                         # builds minimappr-frontend/dist-check
cd $WT/minimappr-frontend
LD_LIBRARY_PATH="$PW_LD" ~/ux_review/bin/slot e2e npm run test:ux -- [file or -g title]
UX_SHOW_FAULTS=1 … npm run test:ux -- known-faults   # shows how each known fault fails today
node tests/ux/support/serve.js 19000                 # the same scene by hand; no live socket
```

In Firefox, with the same tests:

```
FF=$PLAYWRIGHT_BROWSERS_PATH/firefox-1532/firefox    # its own libraries come first
UX_BROWSER=firefox LD_LIBRARY_PATH="$FF:$PW_LD" ~/ux_review/bin/slot e2e \
  ~/ux_review/tools/pulse/with_null_sound npm run test:ux -- [file or -g title]
```

- `with_null_sound` runs a private PulseAudio that plays into nothing (Ubuntu packages, unpacked without root). Without a sound device
  Firefox reports an error for every clip; the tests that use the fixture `sound` are then skipped.
- Tests that use the fixture `finger` (raw touch events) are skipped: Playwright can send those only to Chromium.
- `support/firefox.js` replaces two calls of Playwright that do not do in Firefox what a person does: its `page.reload()` skips
  `beforeunload` and adds a history entry, and `setViewportSize` hangs on an empty page with `isMobile`.
- Firefox often shows the page before the app has made its map: use `map`, or `waitForMap` from `support/map-probe.js`, before `__uxMaps`.

`UX_BUNDLE_DIR` selects another bundle. Rebuild after a frontend change: the harness tests the bundle, not the source.
Each worker serves on its own free port on 127.0.0.1.

**A test** imports `test`, `expect`, `describeEachViewport` from `./support/harness` and uses these fixtures:

| Fixture | Use |
|---|---|
| `open(address)` | opens a page with everything in place. An uncaught page error fails the test. |
| `scene` | this test's editable copy of the data, by fixture file name: `scene.detections.push(…)`. The next poll shows it. |
| `api.override("GET /api/v1/cop/status", answer)` | `{status, json, delayMs}`, or `body` + `contentType`, or a function of the request. Returns its undo. |
| `api.requestsTo("PATCH /api/v1/detections/:id/review")` | recorded requests with `params`, `query`, `body` |
| `live.send(event)`, `live.drop({refuse})`, `live.allow()` | `/ws/live`. `detectionEvent`, `entityEvent`, `detectionLike` in `support/scene.js` build events. |
| `map.requestedDetectionIds()` | raw calls the app chose to draw |
| `map.featureIds(sourceId)`, `map.sourceFeatures(sourceId)`, `map.sourceIds()` | what is really on the map |
| `sound` | ask for it in a test in which a clip must sound; skipped without a sound device (Firefox only) |
| `finger` | raw touch events, `finger.send("Input.dispatchTouchEvent", …)`; Chromium only |
| `clock.advance(ms)`, `clock.set(ms)` | what the page takes for "now". Timers keep running. |

Default size is 1440 × 900; `describeEachViewport` runs a block at 390, 768, 1440 and 1920 px. The page's time zone is America/Chicago.
A request without an answer, or to another host, fails the test with its address: add `api.override`, or a route in `support/api-double.js`
when several packages need it. The double applies `status` and `limit` to alerts, but no other query filters (window, classifier):
check the recorded request for those.
Map tiles are blocked, so the map says "Basemap unavailable".

**The scene** (now = 2026-06-10 10:00 Chicago): `call-0` American Robin, located near Creek, ID score 0.95, location confidence 0.12;
`call-1` another robin, heard only at Orchard, linked to the bird `entity-orchard-robin`; `call-2` Song Sparrow, located;
`call-3` Blue Jay, bearing only, range unobservable; `call-4` Northern Cardinal without audio; `call-5` Chickadee, heard 3 min ago,
reported 2 s ago. Creek and Orchard online, Ridge offline. One track (Canada Goose), one alert of each status plus an old open transcript alert
without detection or track, two zones, and older calls behind the Analysis pages, three of them reviewed.

**The fixtures are recorded, not written.** `tests/ux_fixture_scene.py` builds the scene from the server's models,
`tests/ux_fixture_recorder.py` stores it in a real database and saves what the API answers. `tests/test_ux_fixture_contract.py` fails
when the server's answer changes. After a deliberate change, or a merge conflict in `fixtures/`, run
`UX_FIXTURES_UPDATE=1 python -m pytest tests/test_ux_fixture_contract.py` and commit the difference. Never edit the JSON by hand.
A field the server does not send yet belongs in a test's override, not in the fixtures.

**Known faults** (`known-faults.spec.js`): R1 (1A), R2 (1B), M4 (1C), M2 and the dropped map data (1E), M1 (1F). The package that repairs one removes
its `faultUntil` line; a repaired fault with the line still there fails the run.

**Smoke test** (`npm run test:smoke`) against `serve.js`: 3 of 4 pass. "transcript review displays the complete persisted text" fails on this base:
`getByRole('link', { name: 'Analysis' })` matches three links (top bar, audio sub-navigation, "← Audio analysis"). 2A changes the nav and repairs the test.
