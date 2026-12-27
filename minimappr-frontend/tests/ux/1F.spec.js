// Honest status: connection, sensors and detection are separate, a failed load is never "none" or
// "fine", old numbers say so, and the count of open alerts is the length of its list.
const { VIEWPORTS, expect, test } = require("./support/harness");
const { secondsAgoNs } = require("./support/scene");

const BUSY = { status: 503, json: { detail: "database busy" } };
const EVERY_FEED = [
  "nodes", "nodes/omni-detection-summary", "tracks", "detections", "cop/status", "fusion/status", "alerts", "config",
  "zones", "zones/occupancy", "overlays", "entities", "transcripts",
].map((path) => `GET /api/v1/${path}`);
const OPEN_ALERT_LIST_LIMIT = 100;

const ribbon = (page) => page.getByLabel("Live system status");
const warnings = (page) => page.getByLabel("Warnings", { exact: true });
const section = (page, title) => page.getByRole("region", { name: title, exact: true });
const headingButton = (page, title) => section(page, title).locator(".workspace-drawer-header");
const cards = (page) => page.locator("article.alert-card");
/** The chip whose label is exactly this. */
const chipIn = (bar, label) =>
  bar.locator(".strip-chip").filter({ has: bar.page().locator(".label", { hasText: new RegExp(`^${label}$`) }) });
const chip = (page, label) => chipIn(ribbon(page), label);
const valueOf = (theChip) => theChip.locator(".value");

const fusionWith = (scene, health, lagSeconds = null) => ({
  ...scene.fusion_status,
  health: { ...scene.fusion_status.health, ...health },
  realtime: { ...scene.fusion_status.realtime, pipeline_seconds_behind_realtime: lagSeconds },
});
const alertLike = (scene, id, changes) => ({ ...structuredClone(scene.alerts[0]), id, ...changes });

test("a healthy system shows its state in words and no warning", async ({ page, open, scene }) => {
  scene.nodes.find((node) => node.id === "ridge").health_status = "online";
  scene.alerts = [];
  await open("/cop");
  await expect(valueOf(chip(page, "Live events"))).toHaveText("Connected");
  await expect(valueOf(chip(page, "Online"))).toHaveText("3");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("0");
  await expect(ribbon(page).locator(".warn, .danger")).toHaveCount(0);
  await expect(chip(page, "Offline")).toHaveCount(0);
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
});

test("a failed summary and a drought are said in words, and neither looks fine", async ({ page, open, api, scene }) => {
  api.override("GET /api/v1/cop/status", BUSY);
  scene.fusion_status = fusionWith(scene, { active_drought: true, seconds_since_last_emission: 720 }, 0.2);
  await open("/cop");
  await expect(valueOf(chip(page, "Online"))).toHaveText("2");
  await expect(valueOf(chip(page, "Offline"))).toHaveText("1");
  await expect(chip(page, "Status summary")).toContainText("Could not be loaded");
  await expect(chip(page, "Detection")).toContainText("Stopped (drought)");
  for (const label of ["Status summary", "Detection"]) await expect(chip(page, label)).not.toHaveClass(/\bok\b/);
  await expect(warnings(page)).toContainText("Detection has stopped");
  await expect(warnings(page)).toContainText("for 12 min");
});

test("the drought warning goes when the drought ends", async ({ page, open, scene }) => {
  scene.fusion_status = fusionWith(scene, { active_drought: true });
  await open("/cop");
  await expect(warnings(page)).toContainText("Detection has stopped");
  scene.fusion_status = fusionWith(scene, { active_drought: false });
  await expect(warnings(page)).not.toContainText("Detection has stopped");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running");
});

test("ribbon, strip and node pane count every kind of health alike", async ({ page, open, scene }) => {
  const [creek] = scene.nodes;
  scene.nodes = ["online", "online", "degraded", "offline", "offline", "offline", "asleep"].map((health, index) => ({
    ...structuredClone(creek), id: `node-${index}`, health_status: health,
  }));
  const expected = { Online: "2", Degraded: "1", Offline: "3", "Health unknown": "1" };
  await open("/cop");
  for (const [label, count] of Object.entries(expected)) await expect(valueOf(chip(page, label))).toHaveText(count);
  await expect(headingButton(page, "Nodes")).toContainText("3 offline · 1 degraded · 1 unknown");
  await page.getByRole("link", { name: "Settings" }).click();
  const strip = page.getByLabel("System status");
  for (const [label, count] of Object.entries(expected)) await expect(valueOf(chipIn(strip, label))).toHaveText(count);
});

test("a closed socket is the only thing that is bad while the polls work", async ({ page, open, live, scene }) => {
  await open("/cop");
  await expect(valueOf(chip(page, "Live events"))).toHaveText("Connected");
  await live.drop({ refuse: true });
  await expect(valueOf(chip(page, "Live events"))).toHaveText("Not connected");
  await expect(chip(page, "Live events")).toHaveClass(/\bwarn\b/);
  await expect(page.locator(".ws-pill")).toHaveText("No live events");
  scene.transcripts.unshift({
    id: "missed", node_id: "creek", end_ns: secondsAgoNs(2), text: "missed while offline", trigger_confidence: 0.8,
  });
  await headingButton(page, "Speech").click();
  await expect(section(page, "Speech")).toContainText("missed while offline");
  await expect(valueOf(chip(page, "Online"))).toHaveText("2");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
  await expect(ribbon(page).locator(".status-chip-age")).toHaveCount(0);
  live.allow();
  await expect(valueOf(chip(page, "Live events"))).toHaveText("Connected");
});

test("numbers of a feed that stopped answering are marked with a growing age", async ({ page, open, api, clock }) => {
  await open("/cop");
  await expect(valueOf(chip(page, "Online"))).toHaveText("2");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running");
  for (const feed of EVERY_FEED) api.override(feed, BUSY);
  await clock.advance(40_000);
  for (const label of ["Online", "Offline", "Detection", "Open alerts", "Tracks"]) {
    await expect(chip(page, label)).toContainText("40 s old");
    await expect(chip(page, label)).not.toHaveClass(/\bok\b/);
  }
  await expect(valueOf(chip(page, "Online"))).toHaveText("2");
  await expect(warnings(page)).toContainText("No data from the server");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(1);
  await clock.advance(140_000);
  await expect(chip(page, "Online")).toContainText("3 min old");
  await expect(warnings(page)).toContainText("3 min ago");
});

test("nothing reads as none or zero when nothing ever loaded", async ({ page, open, api }) => {
  for (const feed of EVERY_FEED) api.override(feed, BUSY);
  await open("/cop");
  await expect(warnings(page)).toContainText("Nothing has been loaded yet (HTTP 503)");
  for (const label of ["Online", "Open alerts", "Tracks"]) await expect(valueOf(chip(page, label))).toHaveText("Not loaded");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Not known");
  await expect(page.getByText(/^(No (alerts|open alerts|active|recent|detections|nodes)|None\b|0$)/).filter({ visible: true })).toHaveCount(0);
});

/** The page's time limit of a request waits until `window.letLimitPass()`, however slow the machine is. */
async function holdRequestLimit(page) {
  await page.addInitScript((limitMs) => {
    const { setTimeout: realSetTimeout, clearTimeout: realClearTimeout } = window;
    const held = new Map();
    window.setTimeout = (callback, delayMs, ...values) => {
      if (delayMs !== limitMs) return realSetTimeout(callback, delayMs, ...values);
      const id = 1_000_000_000 + Math.floor(Math.random() * 1_000_000_000);
      held.set(id, () => callback(...values));
      return id;
    };
    window.clearTimeout = (id) => { if (!held.delete(Number(id))) realClearTimeout(id); };
    window.letLimitPass = () => { for (const [id, callback] of [...held]) { held.delete(id); callback(); } };
  }, 10_000);
}

test("while loading nothing reads as none", async ({ page, open, api }) => {
  // Longer than the test: after the time limit of a request a feed counts as failing.
  for (const feed of EVERY_FEED) api.override(feed, { ...BUSY, delayMs: 280_000 });
  await holdRequestLimit(page);
  await open("/cop");
  await expect(valueOf(chip(page, "Online"))).toHaveText("Loading…");
  for (const label of ["Open alerts", "Tracks", "Detection"]) {
    await expect(valueOf(chip(page, label))).toHaveText("Loading…");
  }
  await expect(headingButton(page, "Alerts")).toContainText("Loading…");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
});

test("a server that does not report the detection state is not called fine", async ({ page, open, scene }) => {
  scene.fusion_status = { ...scene.fusion_status, health: {} };
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Not known");
  await expect(warnings(page)).toContainText("not known whether detection is running");
});

test("one old open alert among newer dismissed ones is counted and listed", async ({ page, open, scene }) => {
  scene.alerts = [
    ...Array.from({ length: 60 }, (_, index) =>
      alertLike(scene, `done-${index}`, { status: "dismissed", timestamp_ns: secondsAgoNs(120 + index) })),
    alertLike(scene, "still-open", { status: "sent", timestamp_ns: secondsAgoNs(1200) }),
  ];
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("1");
  await expect(headingButton(page, "Alerts")).toContainText("1 open");
  await expect(cards(page)).toHaveCount(1);
  await expect(page.locator("#cop-alert-still-open")).toBeVisible();
  await page.getByRole("button", { name: "Dismissed", exact: true }).click();
  await expect(cards(page)).toHaveCount(50);
  await expect(section(page, "Alerts")).toContainText("only the newest 50 are listed");
});

test("the count opens the list with that many rows, also from another page", async ({ page, open }) => {
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("3");
  await page.getByRole("button", { name: "Dismissed", exact: true }).click();
  await headingButton(page, "Alerts").click();
  await expect(headingButton(page, "Alerts")).toHaveAttribute("aria-expanded", "false");
  await chip(page, "Open alerts").click();
  await expect(cards(page).filter({ visible: true })).toHaveCount(3);

  await headingButton(page, "Alerts").click();
  await page.getByRole("link", { name: "Settings" }).click();
  await chipIn(page.getByLabel("System status"), "Open alerts").click();
  await expect(page).toHaveURL(/\/cop$/);
  await expect(cards(page).filter({ visible: true })).toHaveCount(3);
});

test("more open alerts than the list holds: the count is true and the list says what it lacks", async ({ page, open, scene }) => {
  scene.alerts = Array.from({ length: 137 }, (_, index) =>
    alertLike(scene, `open-${index}`, { status: "sent", timestamp_ns: secondsAgoNs(index) }));
  scene.cop_status.open_alerts = 137;
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("137");
  await expect(cards(page)).toHaveCount(OPEN_ALERT_LIST_LIMIT);
  await expect(section(page, "Alerts")).toContainText("Shows 100 of 137 open alerts");
});

test("dismissing the last open alert empties the count at once", async ({ page, open, scene }) => {
  scene.alerts = [alertLike(scene, "only", { status: "sent" })];
  await open("/cop");
  await cards(page).getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("0");
  await expect(headingButton(page, "Alerts")).toContainText("None open");
});

test("handled alerts that failed to load are not reported as none", async ({ page, open, api, scene }) => {
  api.override("GET /api/v1/alerts", ({ query }) =>
    query.getAll("status").includes("sent") ? { json: scene.alerts.filter(({ status }) => status === "sent") } : BUSY);
  await open("/cop");
  await page.getByRole("button", { name: "Acked", exact: true }).click();
  await expect(section(page, "Alerts")).toContainText("Could not be loaded (HTTP 503)");
  await expect(section(page, "Alerts").getByText(/^No acknowledged/)).toHaveCount(0);
  await expect(warnings(page)).toContainText("handled alerts (not loaded)");
});

test("one hung feed holds back no other, is not asked twice, and is soon called failing", async ({ page, open, api }) => {
  test.setTimeout(300_000);
  api.override("GET /api/v1/detections", { json: [], delayMs: 280_000 });
  // A slow machine may need longer than the page's limit for a few polls.
  await holdRequestLimit(page);
  await open("/cop");
  await expect(valueOf(chip(page, "Online"))).toHaveText("2", { timeout: 60_000 });
  for (const feed of ["nodes", "tracks", "cop/status"]) {
    await expect.poll(() => api.requestsTo(`GET /api/v1/${feed}`).length, { timeout: 120_000 }).toBeGreaterThan(2);
  }
  expect(api.requestsTo("GET /api/v1/detections")).toHaveLength(1);
  await expect(section(page, "Detections")).not.toContainText("Could not be loaded");
  await page.evaluate(() => window.letLimitPass());
  await expect(section(page, "Detections")).toContainText("Could not be loaded (no answer within 10 s)");
  await expect(warnings(page)).toContainText("detections (not loaded)");
});

test("a node change reported during a node request is asked for again, not at the same time", async ({ page, open, api, live, scene }) => {
  let running = 0;
  let mostAtOnce = 0;
  await open("/cop");
  await expect(valueOf(chip(page, "Online"))).toHaveText("2");
  api.override("GET /api/v1/nodes", async () => {
    running += 1;
    mostAtOnce = Math.max(mostAtOnce, running);
    const nodes = structuredClone(scene.nodes);
    await new Promise((resolve) => setTimeout(resolve, 1500));
    running -= 1;
    return { json: nodes };
  });
  await expect.poll(() => running).toBe(1);
  scene.nodes.find((node) => node.id === "ridge").health_status = "online";
  for (let event = 0; event < 3; event += 1) await live.send({ type: "node_updated", node_id: "ridge" });
  await expect(valueOf(chip(page, "Online"))).toHaveText("3");
  expect(mostAtOnce).toBe(1);
});

test("odd records leave the good ones on the page and are counted", async ({ page, open, scene }) => {
  scene.detections.push(
    { ...structuredClone(scene.detections[0]), id: "odd-a", event_id: "odd-a", contributors: null },
    { ...structuredClone(scene.detections[0]), id: "odd-b", event_id: "odd-b", contributors: [{ node_id: "creek" }] },
  );
  scene.tracks.push({ ...structuredClone(scene.tracks[0]), id: "odd-c", position_covariance_m2: [[null]] });
  await open("/cop");
  await expect(page.locator('details[id$="call-0"]')).toBeVisible();
  await expect(section(page, "Detections")).toContainText("2 records could not be read");
  await expect(section(page, "Tracks")).toContainText("1 record could not be read");
  await expect(section(page, "Tracks")).toContainText("Canada Goose");
  await expect(warnings(page)).toContainText("tracks (1), detections (2)");
});

test("a quiet site where every sound was rejected is neither stopped nor alarming", async ({ page, open, scene }) => {
  const quiet = { active_drought: false, sounds_heard_none_recognised: true, seconds_since_last_emission: 25_000 };
  scene.fusion_status = fusionWith(scene, quiet);
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Sounds heard, none recognised");
  await expect(chip(page, "Detection")).toHaveClass(/\bneutral\b/);
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
});

test("a fault tells its age, and no or old sounds are not proof that it runs", async ({ page, open, scene }) => {
  const show = (health) => { scene.fusion_status = fusionWith(scene, health); };
  show({ active_drought: true, detection_stop_reason: "processing_fails", seconds_since_last_emission: 1800, seconds_since_stop_began: 1200 });
  await open("/cop");
  await expect(warnings(page)).toContainText("It began 20 min ago.");
  show({ active_drought: false, detection_stop_reason: null, has_examined_a_sound: false });
  await expect(valueOf(chip(page, "Detection"))).toHaveText("No sounds processed yet");
  await expect(chip(page, "Detection")).not.toHaveClass(/\b(ok|warn|danger)\b/);
  show({ has_examined_a_sound: true, seconds_since_last_examined_sound: 7200 });
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running, last sound 2 h ago");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
});

test("a sound that failed is told, not the age of an older one, and early rejected wind does not hide it", async ({ page, open, scene }) => {
  const show = (count, health) => {
    scene.fusion_status = fusionWith(scene, {
      failed_sounds_since_one_got_through: count, seconds_since_a_sound_got_through: count * 3600,
      seconds_since_last_examined_sound: count * 3600, ...health,
    });
  };
  show(1);
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Processing failed for 1 sound");
  await expect(chip(page, "Detection")).not.toHaveClass(/\b(ok|warn|danger)\b/);
  show(4);
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Processing failed for 4 sounds");
  await expect(chip(page, "Detection")).toHaveClass(/\bwarn\b/);
  show(5, { seconds_since_last_examined_sound: 1, sounds_heard_none_recognised: true });
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Processing failed for 5 sounds");
  show(1, { seconds_since_last_examined_sound: 1, seconds_since_last_failed_sound: 86_400 });
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Processing failed for 1 sound, 1 d ago");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(0);
});

test("a server that does not know what was examined is not called running without a detection", async ({ page, open, scene }) => {
  const unknown = { has_examined_a_sound: null, seconds_since_last_examined_sound: null, seconds_since_a_sound_got_through: null };
  scene.fusion_status = fusionWith(scene, { ...unknown, seconds_since_last_emission: null });
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("No detection yet");
  await expect(chip(page, "Detection")).not.toHaveClass(/\b(ok|warn|danger)\b/);
  scene.fusion_status = fusionWith(scene, { ...unknown, seconds_since_last_emission: 7200 });
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Last detection 2 h ago");
});

test("a pipeline that mostly fails is reported, but not as if nothing came out", async ({ page, open, scene }) => {
  scene.fusion_status = fusionWith(scene, {
    active_drought: true, detection_stop_reason: "processing_mostly_fails", seconds_since_last_emission: 5,
  });
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Mostly failing");
  await expect(chip(page, "Detection")).toHaveClass(/\bdanger\b/);
  await expect(warnings(page)).toContainText("Most sounds fail in processing");
  await expect(warnings(page)).toContainText("Last detection 5 s ago");
  await expect(warnings(page)).not.toContainText("has stopped");
  await expect(warnings(page)).not.toContainText("No detection");
});

test("a stop tells its reason", async ({ page, open, scene }) => {
  scene.fusion_status = fusionWith(scene, { active_drought: true, detection_stop_reason: "processing_fails" });
  await open("/cop");
  await expect(warnings(page)).toContainText("Detection has stopped");
  await expect(warnings(page)).toContainText("processing them fails");
});

for (const [name, healths, headline] of [
  ["all offline", ["offline", "offline"], "No sensor is online"],
  ["all of unknown health", ["asleep", "asleep"], "No sensor is online"],
  ["no node at all", [], "There is no sensor yet"],
]) {
  test(`${name}: nothing about hearing looks healthy`, async ({ page, open, scene }) => {
    const [creek] = scene.nodes;
    scene.nodes = healths.map((health, index) => ({ ...structuredClone(creek), id: `node-${index}`, health_status: health }));
    await open("/cop");
    await expect(warnings(page)).toContainText(headline);
    await expect(valueOf(chip(page, "Detection"))).toHaveText("No sensor online");
    for (const label of ["Online", "Detection"]) await expect(chip(page, label)).toHaveClass(/\b(warn|danger)\b/);
  });
}

test("a detection process that is gone and a large lag do not look healthy", async ({ page, open, api, clock, scene }) => {
  await open("/cop");
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Running");
  api.override("GET /api/v1/fusion/status", BUSY);
  await clock.advance(40_000);
  await expect(valueOf(chip(page, "Detection"))).toHaveText("Not known");
  await expect(chip(page, "Detection")).toHaveClass(/\bwarn\b/);
  await expect(warnings(page)).toContainText("not known whether detection is running");
  await expect(warnings(page).locator(".map-warning")).toHaveCount(1);
  api.override("GET /api/v1/fusion/status", { json: fusionWith(scene, {}, 75) });
  await expect(warnings(page)).toContainText("Detection is far behind");
  await expect(warnings(page)).not.toContainText("not known");
});

/** Collects each text that the chip of the open alerts shows. */
async function noteOpenAlertCounts(page) {
  const seen = [];
  await page.exposeFunction("noteCount", (text) => seen.push(text));
  await page.addInitScript(() => new MutationObserver(() => {
    for (const label of document.querySelectorAll(".strip-chip .label")) {
      if (label.textContent === "Open alerts") window.noteCount(label.nextElementSibling?.textContent);
    }
  }).observe(document, { childList: true, subtree: true, characterData: true }));
  return seen;
}

test("the open count never tells of alerts that the list does not show", async ({ page, open, api, scene }) => {
  scene.cop_status.open_alerts = 99;
  api.override("GET /api/v1/alerts", { ...BUSY, delayMs: 2500 });
  const seen = await noteOpenAlertCounts(page);
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("Not loaded");
  await expect(headingButton(page, "Alerts")).toContainText("Not loaded");
  await expect(cards(page)).toHaveCount(0);
  api.override("GET /api/v1/alerts", ({ query }) =>
    ({ json: scene.alerts.filter(({ status }) => query.getAll("status").includes(status)) }));
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("3");
  api.override("GET /api/v1/alerts", BUSY);
  await expect(chip(page, "Open alerts")).toHaveClass(/\bstatus-chip-old\b/);
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("3");
  await expect(cards(page)).toHaveCount(3);
  expect(seen.length).toBeGreaterThan(0);
  expect(seen.filter((text) => text?.includes("99"))).toEqual([]);
});

test("dismissing one of more open alerts than the list holds never shows a smaller count", async ({ page, open, scene }) => {
  scene.alerts = Array.from({ length: 137 }, (_, index) => alertLike(scene, `open-${index}`, { status: "sent" }));
  scene.cop_status.open_alerts = 137;
  const seen = await noteOpenAlertCounts(page);
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("137");
  seen.length = 0;
  await cards(page).first().getByRole("button", { name: "Dismiss", exact: true }).click();
  await page.waitForTimeout(6000);
  await expect(cards(page)).toHaveCount(OPEN_ALERT_LIST_LIMIT);
  expect(seen.length).toBeGreaterThan(0);
  expect(seen.filter((text) => !/^13[67]$/.test(text))).toEqual([]);
});

for (const [name, listKnowsAtOnce] of [["the list does not know yet", false], ["the list knows as well", true]]) {
  test(`a summary that has a dismissal before its own answer is not reduced twice: ${name}`, async ({ page, open, api, scene }) => {
    const answerMs = 7000;
    const before = Array.from({ length: 137 }, (_, index) => alertLike(scene, `open-${index}`, { status: "sent" }));
    scene.alerts = structuredClone(before);
    scene.cop_status.open_alerts = 137;
    let answeredAt = Infinity;
    // Stored at once, answered late: several summaries are asked for and answered in between.
    api.override("PATCH /api/v1/alerts/:id", ({ params, query }) => {
      const alert = scene.alerts.find(({ id }) => id === params.id);
      alert.status = query.get("status");
      scene.cop_status.open_alerts = 136;
      answeredAt = Date.now() + answerMs;
      return { json: { ok: true, alert_id: alert.id, status: alert.status }, delayMs: answerMs };
    });
    api.override("GET /api/v1/alerts", ({ query }) => {
      const alerts = listKnowsAtOnce || Date.now() >= answeredAt ? scene.alerts : before;
      const wanted = alerts.filter(({ status }) => query.getAll("status").includes(status));
      return { json: structuredClone(wanted.slice(0, Number(query.get("limit")))) };
    });
    const seen = await noteOpenAlertCounts(page);
    await open("/cop");
    await expect(valueOf(chip(page, "Open alerts"))).toHaveText("137");
    seen.length = 0;
    await cards(page).first().getByRole("button", { name: "Dismiss", exact: true }).click();
    await page.waitForTimeout(answerMs + 5000);
    await expect(valueOf(chip(page, "Open alerts"))).toHaveText("136");
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.filter((text) => !/^13[67]$/.test(text))).toEqual([]);
  });
}

test("an answer that was asked for before a dismissal does not bring the alert back", async ({ page, open, api, scene }) => {
  const answerAsNow = ({ query }) => ({
    json: structuredClone(scene.alerts.filter(({ status }) => query.getAll("status").includes(status))),
    delayMs: 3000,
  });
  const seen = await noteOpenAlertCounts(page);
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("3");
  api.override("GET /api/v1/alerts", answerAsNow);
  const askedBefore = api.requestsTo("GET /api/v1/alerts").length;
  await expect.poll(() => api.requestsTo("GET /api/v1/alerts").length, { intervals: [50] }).toBeGreaterThan(askedBefore + 1);
  await cards(page).first().getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("2");
  seen.length = 0;
  await page.waitForTimeout(9000);
  await expect(cards(page)).toHaveCount(2);
  expect(seen.filter((text) => text !== "2")).toEqual([]);
});

test("dismissing one of exactly as many open alerts as the list holds never says that rows are missing", async ({ page, open, api, scene }) => {
  scene.alerts = Array.from({ length: OPEN_ALERT_LIST_LIMIT }, (_, index) => alertLike(scene, `open-${index}`, { status: "sent" }));
  api.override("GET /api/v1/cop/status", () => ({
    json: { ...scene.cop_status, open_alerts: scene.alerts.filter(({ status }) => status === "sent").length },
  }));
  const texts = [];
  await page.exposeFunction("noteListText", (text) => texts.push(text));
  await page.addInitScript(() => new MutationObserver(() => {
    const note = document.body?.innerText.match(/Shows \d+[^\n]*/)?.[0];
    if (note) window.noteListText(note);
  }).observe(document, { childList: true, subtree: true, characterData: true }));
  await open("/cop");
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("100");
  texts.length = 0;
  await cards(page).first().getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(valueOf(chip(page, "Open alerts"))).toHaveText("99");
  await page.waitForTimeout(5000);
  expect(texts).toEqual([]);
});

function answerRecordingPage(api) {
  for (const path of ["cameras", "recordings"]) api.override(`GET /api/v1/${path}`, { json: [] });
}

test("the settings and the recording page say that the nodes could not be loaded", async ({ page, open, api }) => {
  answerRecordingPage(api);
  api.override("GET /api/v1/nodes", BUSY);
  await open("/settings/nodes");
  const content = page.locator(".nodes-page");
  await expect(content).toContainText("Could not be loaded (HTTP 503)");
  await expect(content).toContainText("Not loaded");
  await expect(content.getByText(/No nodes yet|0 registered/)).toHaveCount(0);
  await open("/audio/record");
  await expect(page.locator(".recording-page")).toContainText("The list of nodes could not be loaded");
  await expect(page.getByText(/No nodes available/)).toHaveCount(0);
});

test("both pages say none only when the server has none", async ({ page, open, api, scene }) => {
  answerRecordingPage(api);
  scene.nodes = [];
  await open("/settings/nodes");
  await expect(page.locator(".nodes-page")).toContainText("0 registered");
  await expect(page.locator(".nodes-page")).toContainText("No nodes yet.");
  await open("/audio/record");
  await expect(page.locator(".recording-page")).toContainText("No nodes available");
});

for (const { name, path, endpoint, answer } of [
  { name: "server", path: "server", endpoint: "GET /api/v1/system/diagnostics", answer: {} },
  { name: "logs", path: "logs", endpoint: "GET /api/v1/system/logs", answer: { records: [] } },
  { name: "pipeline", path: "pipeline", endpoint: "GET /api/v1/pipeline/graph",
    answer: { fusion_available: true, nodes: [], edges: [], groups: [] } },
]) {
  test(`the ${name} page stops asking the server when it is left`, async ({ page, open, api }) => {
    api.override(endpoint, { json: answer });
    await open(`/settings/${path}`);
    const asked = () => api.requestsTo(endpoint).length;
    await expect.poll(asked, { timeout: 10_000 }).toBeGreaterThan(2);
    await page.getByRole("link", { name: "Nodes", exact: true }).click();
    await expect(page).toHaveURL(/\/settings\/nodes$/);
    await page.waitForTimeout(500);
    const whenLeft = asked();
    await page.waitForTimeout(7000);
    expect(asked()).toBe(whenLeft);
  });
}

for (const [name, viewport] of Object.entries({ laptop: VIEWPORTS.laptop, phone: VIEWPORTS.phone })) {
  test.describe(`${name} ${viewport.width}px`, () => {
    test.use({ viewport });

    test("a drought warning is not covered by anything", async ({ page, open, scene }) => {
      scene.fusion_status = fusionWith(scene, { active_drought: true, seconds_since_last_emission: 720 }, 0.2);
      await open("/cop");
      const warning = warnings(page).locator(".map-warning").first();
      await expect(warning).toContainText("Detection has stopped");
      const isOnTop = () => warning.evaluate((element) => {
        const box = element.getBoundingClientRect();
        const points = [[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]];
        return points.every(([x, y]) =>
          element.contains(document.elementFromPoint(box.left + box.width * x, box.top + box.height * y)));
      });
      await expect.poll(isOnTop).toBe(true);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    });
  });
}
