// Package 2G: a camera that follows a track, in the strip, on the alert and in the camera panel.
const { expect, test } = require("./support/harness");
const { SCENE_NOW_NS, secondsAgoNs } = require("./support/scene");

const GET_ACTIONS = "GET /api/v1/alerts/:id/actions";
const POST_ACTION = "POST /api/v1/alerts/:id/actions";
const STOP = "POST /api/v1/nodes/:id/effector/stop";
const PAGES = ["/cop", "/review", "/analysis/daily", "/audio/record", "/settings/config"];

const card = (page) => page.locator("#cop-alert-alert-open");
const menuButton = (page) => card(page).getByRole("button", { name: "Actions" });
const panel = (page) => card(page).getByRole("group", { name: "Actions for this alert" });
const strip = (page) => page.getByRole("region", { name: "Moving cameras" });
const stopButton = (page) => strip(page).getByRole("button", { name: "Stop cam-1", exact: true });

const offer = {
  action: "follow_with_camera", destination: "camera", label: "Follow for up to 5 min", target_id: "cam-1", target_name: "cam-1",
  available: true, failure_class: null, reason: null,
  aimed_at: {
    basis: "live_track", label: "Coyote", track_id: "trk-1", position_m: [10, 0, 2], heard_from_node_id: null, bearing_deg: null,
    heard_ns: secondsAgoNs(5), age_seconds: 5,
  },
};
const row = (changes = {}) => ({
  id: "act-1", alert_id: "alert-open", action: "follow_with_camera", destination: "camera", target_id: "cam-1",
  requested_ns: SCENE_NOW_NS, finished_ns: null, status: "UNFINISHED", execution_id: "x", failure_class: null, detail: null,
  result_refs: [], aimed_at: null, reason: null, recorded: true, running: true, ...changes,
});
const ended = (detail, reason, changes = {}) =>
  row({ status: "COMPLETED", finished_ns: SCENE_NOW_NS, detail, reason, running: false, ...changes });
const STOPPED = ended("stopped", "The camera was stopped.");
const following = (changes = {}) => ({
  active: true, track_id: "trk-1", label: "Coyote", alert_id: "alert-open", started_ns: secondsAgoNs(30),
  until_ns: SCENE_NOW_NS + 270e9, ended_ns: null, ended_reason: null, ended_reason_text: null, ...changes,
});
const status = (follow) => ({ state: "idle", armed: true, pan_deg: 1, tilt_deg: 2, follow });

/** The server: its history, the camera's status, and what a Stop does to both. */
function serveCamera(api, scene, { follow = null } = {}) {
  const [camera] = scene.nodes;
  Object.assign(camera, { id: "cam-1", capabilities: [...camera.capabilities, "ptz_camera"], ptz_status: status(follow) });
  const server = { history: [], camera };
  api.override(GET_ACTIONS, () => ({ json: { alert_id: "alert-open", actions: [offer], history: server.history } }));
  api.override(STOP, () => {
    server.history = server.history.map((item) => (item.running ? STOPPED : item));
    camera.ptz_status = status(following({ active: false, ended_ns: SCENE_NOW_NS, ended_reason: "stopped", ended_reason_text: "The camera was stopped." }));
    return { json: { status: "COMPLETED" } };
  });
  return server;
}

async function startFollow(page, api, server) {
  api.override(POST_ACTION, () => {
    server.history = [row()];
    server.camera.ptz_status = status(following());
    return { status: 202, json: row() };
  });
  await menuButton(page).click();
  await panel(page).getByRole("button", { name: "Follow for up to 5 min: cam-1" }).click();
  await expect(card(page)).toContainText("Following: Follow for up to 5 min: cam-1");
}

test("Follow says what it does, is asked for once, and its Stop is there before the first aim", async ({ page, open, api, scene }) => {
  const server = serveCamera(api, scene);
  let arrive;
  const arrived = new Promise((resolve) => { arrive = resolve; });
  api.override(POST_ACTION, async () => {
    await arrived;
    server.history = [row()];
    server.camera.ptz_status = status(following());
    return { status: 202, json: row() };
  });
  await open("/cop");
  await menuButton(page).click();
  await expect(panel(page)).toContainText("Keeps cam-1 on Coyote, last heard 5 s ago, until somebody stops it");
  await panel(page).getByRole("button", { name: /^Follow/ }).click();
  await expect(strip(page)).toContainText("Running: Follow");
  await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
  arrive();
  await expect(card(page)).toContainText("Following: Follow for up to 5 min: cam-1");
  await menuButton(page).click();
  // Longer than any re-aim interval of the server, and than the line of an ended movement stays.
  for (let second = 0; second < 8; second += 1) {
    await page.waitForTimeout(1_000);
    await expect(strip(page).getByText("Running: Follow", { exact: true })).toHaveCount(1);
  }
  await expect(strip(page)).not.toContainText(/Ended|unknown/);
  expect(api.requestsTo(POST_ACTION).map((request) => request.body)).toEqual([{ action: "follow_with_camera", target_id: "cam-1" }]);
  expect(api.requestsTo("POST /api/v1/nodes/:id/effector/aim")).toHaveLength(0);

  await stopButton(page).click();
  await expect(strip(page)).toHaveCount(0);
  await expect(card(page)).toContainText("Ended: Follow for up to 5 min: cam-1. The camera was stopped.");
  await expect(card(page)).not.toContainText("Done");
  const sent = api.requestsTo(STOP).length;
  await page.waitForTimeout(3_000);
  expect(api.requestsTo(STOP)).toHaveLength(sent);
});

test("a Stop pressed before the first aim is repeated until Follow has ended", async ({ page, open, api, scene }) => {
  const server = serveCamera(api, scene);
  let arrive;
  const arrived = new Promise((resolve) => { arrive = resolve; });
  // The Stop overtakes the request: the first ones find nothing to stop.
  let stops = 0;
  api.override(STOP, () => {
    stops += 1;
    if (server.history.length && stops > 4) {
      server.history = [STOPPED];
      server.camera.ptz_status = status(null);
    }
    return { json: { status: "COMPLETED" } };
  });
  api.override(POST_ACTION, async () => {
    await arrived;
    server.history = [row()];
    return { status: 202, json: row() };
  });
  await open("/cop");
  await menuButton(page).click();
  await panel(page).getByRole("button", { name: /^Follow/ }).click();
  await stopButton(page).click();
  await expect.poll(() => stops).toBeGreaterThan(0);
  arrive();
  await expect.poll(() => stops, { timeout: 15_000 }).toBeGreaterThan(4);
  await expect(strip(page)).toHaveCount(0);
  await expect(card(page)).toContainText("Ended: Follow for up to 5 min: cam-1. The camera was stopped.");
});

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  test.describe(`${viewport.width} px`, () => {
    test.use({ viewport });
    test("a Follow that another browser started has its Stop on every page", async ({ page, open, api, scene }) => {
      serveCamera(api, scene, { follow: following() });
      for (const path of ["cameras", "recordings"]) api.override(`GET /api/v1/${path}`, { json: [] });
      for (const address of PAGES) {
        await open(address);
        await expect(strip(page), address).toContainText("Running: Follow");
        await expect(stopButton(page), address).toBeInViewport({ ratio: 1 });
      }
      await stopButton(page).click();
      await expect(strip(page)).toHaveCount(0);
      expect(api.requestsTo(STOP)[0].params.id).toBe("cam-1");
      expect(api.requestsTo(POST_ACTION)).toHaveLength(0);
    });
  });
}

test("a live event starts and ends the line; without the camera's status it reads as unknown", async ({ page, open, api, scene, live }) => {
  const { camera } = serveCamera(api, scene);
  const tell = (follow) => {
    camera.ptz_status = status(follow);
    live.send({ type: "node_capability_status", node_id: "cam-1", capability: "ptz_camera", status: camera.ptz_status });
  };
  await open("/review");
  await expect.poll(() => live.connections.size).toBeGreaterThan(0);
  await expect.poll(() => api.requestsTo("GET /api/v1/nodes").length).toBeGreaterThan(0);
  await expect(strip(page)).toHaveCount(0);
  await page.waitForTimeout(500);
  tell(following());
  await expect(strip(page)).toContainText("Running: Follow");
  const undo = api.override("GET /api/v1/nodes", { status: 503, json: { detail: "busy" } });
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn: Follow", { timeout: 60_000 });
  await expect(stopButton(page)).toBeVisible();
  undo();
  await expect(strip(page)).toContainText("Running: Follow", { timeout: 60_000 });
  tell(following({ active: false, ended_ns: SCENE_NOW_NS, ended_reason: "track_lost", ended_reason_text: "The track was lost." }));
  await expect(strip(page)).toHaveCount(0);
});

for (const [name, item, words] of [
  ["the track is lost", ended("track_lost", "The track was lost: nothing was heard from it recently."),
    "Ended: Follow: cam-1. The track was lost: nothing was heard from it recently."],
  ["a later aim is refused", ended("followed_until_refused", "The camera may not point there: it is a no-go zone.", { status: "REJECTED", failure_class: "interlock:no_go_zone" }),
    "Ended: Follow: cam-1. The next aim was not possible. The camera may not point there: it is a no-go zone."],
  ["it ends before the first aim", ended(null, "Someone moved the camera another way.", { status: "REJECTED", failure_class: "manual_move" }),
    "Ended: Follow: cam-1. It had not aimed yet. Someone moved the camera another way."],
  ["the server went away", row({ running: false }), "Outcome unknown: Follow: cam-1. The server ended before it stored a result."],
]) {
  test(`the list of the alert says why it ended: ${name}`, async ({ page, open, api, scene }) => {
    serveCamera(api, scene).history = [item];
    await open("/cop");
    await menuButton(page).click();
    await expect(panel(page)).toContainText(words);
    await expect(panel(page)).not.toContainText("Done");
    await expect(strip(page)).toHaveCount(0);
  });
}

test("the ending reaches the alert without anybody asking, with the list closed", async ({ page, open, api, scene }) => {
  const server = serveCamera(api, scene);
  await open("/cop");
  await startFollow(page, api, server);
  await menuButton(page).click();
  const reason = "Its distance is not measured now, so its place is not known.";
  server.history = [ended("track_not_measured", reason)];
  server.camera.ptz_status = status(null);
  await expect(card(page)).toContainText(`Ended: Follow for up to 5 min: cam-1. ${reason}`);
  await expect(strip(page)).toHaveCount(0);
});

test("the camera panel shows whom it follows, with Stop, and afterwards why it ended", async ({ page, open, api, scene, live }) => {
  const { camera } = serveCamera(api, scene, { follow: following() });
  // Without manual controls, as an ONVIF camera: Follow and its Stop must not depend on them.
  api.override("GET /api/v1/nodes/:id/effector/status", { json: { capabilities: { extra: {} }, status: { state: "idle" } } });
  api.override("GET /api/v1/nodes/:id/effector/snapshot.jpg", { status: 503, json: { detail: "No picture" } });
  api.override("GET /api/v1/nodes/:id/effector/calibration", { status: 404, json: { detail: "No camera" } });
  api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [] } });
  api.override("GET /api/v1/nodes/:id/safety", { status: 503, json: { detail: "Not part of this test" } });
  await open("/settings/nodes/cam-1");
  const state = page.locator(".ptz-follow-state");
  await expect(state).toContainText(/Following Coyote, until \d\d:\d\d:\d\d [−+]\d\d:\d\d at the latest\./);
  await state.getByRole("button", { name: "Stop following" }).click();
  await expect(state).toContainText(/Follow of Coyote ended at \d\d:\d\d:\d\d [−+]\d\d:\d\d\. The camera was stopped\./);
  await expect(state.getByRole("button")).toHaveCount(0);
  expect(api.requestsTo(STOP)[0].params.id).toBe("cam-1");

  camera.ptz_status = status(following({ active: false, ended_ns: SCENE_NOW_NS, ended_reason: "interlock:no_go_zone" }));
  live.send({ type: "node_capability_status", node_id: "cam-1", capability: "ptz_camera", status: camera.ptz_status });
  await expect(state).toContainText("That point is in a no-go zone.");
});

// --- Without the list of devices ---------------------------------------------------------------------

const NO_LIST = { status: 503, json: { detail: "busy" } };
const NOT_KNOWN = "It is not known whether a camera moves";
const LIST = "/api/v1/nodes?";

/** Call before `open`. `stopPolling()` ends the page's own repeats, so that only "Try again" can load the list. */
async function controlPolling(page) {
  await page.addInitScript(() => {
    const setTimer = window.setTimeout;
    window.setTimeout = (callback, delayMs, ...rest) =>
      setTimer(() => { if (!(window.isPollingStopped && delayMs === 3_000)) callback(...rest); }, delayMs);
  });
  let open = 0;
  const count = (change) => (request) => { if (request.url().includes(LIST)) open += change; };
  page.on("request", count(1));
  page.on("requestfinished", count(-1));
  page.on("requestfailed", count(-1));
  return async () => {
    await page.evaluate(() => { window.isPollingStopped = true; });
    // One that was sent before could still bring the list.
    await expect.poll(() => open).toBe(0);
  };
}

test("without the list of devices the strip says so, stops a camera known from an alert, and asks again", async ({ page, open, api, scene }) => {
  serveCamera(api, scene, { follow: following() });
  const undo = api.override("GET /api/v1/nodes", NO_LIST);
  const stopPolling = await controlPolling(page);
  await open("/cop");
  await expect(strip(page)).toContainText(NOT_KNOWN);
  await expect(strip(page)).toContainText("HTTP 503");
  await expect(strip(page)).not.toContainText(/Running|Outcome unknown|Ended/);
  await expect(stopButton(page)).toHaveCount(0);
  await menuButton(page).click();
  await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
  await expect(strip(page)).not.toContainText(/Running|Outcome unknown|Ended/);
  await stopButton(page).click();
  await expect(strip(page)).toContainText("Stop confirmed.");
  expect(api.requestsTo(STOP)[0].params.id).toBe("cam-1");

  await stopPolling();
  undo();
  scene.nodes[0].ptz_status = status(following());
  const loads = api.requestsTo("GET /api/v1/nodes").length;
  await strip(page).getByRole("button", { name: "Try again" }).click();
  await expect(strip(page)).toContainText("Running: Follow");
  expect(api.requestsTo("GET /api/v1/nodes")).toHaveLength(loads + 1);
  await expect(strip(page)).not.toContainText(NOT_KNOWN);
});

test("a camera from an earlier visit has its Stop on every page without the list of devices", async ({ page, open, api, scene }) => {
  serveCamera(api, scene);
  for (const path of ["cameras", "recordings"]) api.override(`GET /api/v1/${path}`, { json: [] });
  await open("/cop");
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage).join())).toContain("known_cameras");
  await expect(strip(page)).toHaveCount(0);
  const undo = api.override("GET /api/v1/nodes", NO_LIST);
  const stopPolling = await controlPolling(page);
  for (const address of PAGES) {
    await open(address);
    await expect(strip(page), address).toContainText(NOT_KNOWN);
    await expect(stopButton(page), address).toBeInViewport({ ratio: 1 });
  }
  // Removed meanwhile: with the list back it is forgotten.
  await stopPolling();
  undo();
  scene.nodes[0].capabilities = [];
  await strip(page).getByRole("button", { name: "Try again" }).click();
  await expect(strip(page)).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => localStorage.getItem("mmp.known_cameras.v1"))).toBe("{}");
});

test("Stop of a camera whose state is not known says whether it was confirmed", async ({ page, open, api, scene }) => {
  serveCamera(api, scene);
  api.override("GET /api/v1/nodes", NO_LIST);
  await page.addInitScript(() => localStorage.setItem("mmp.known_cameras.v1", JSON.stringify({ "cam-1": "cam-1", "cam-2": "cam-2" })));
  await open("/review");
  const line = (camera) => strip(page).locator(".camera-strip-line").filter({ hasText: `Stop ${camera}` });
  // Noted by the page itself: a slow computer could look too late.
  await page.evaluate(() => {
    window.shownStopTexts = [];
    new MutationObserver(() => {
      const text = document.querySelector(".camera-strip-stop-state")?.textContent ?? null;
      if (window.shownStopTexts.at(-1)?.text !== text) window.shownStopTexts.push({ text, atMs: performance.now() });
    }).observe(document.body, { childList: true, subtree: true, characterData: true });
  });
  const shown = () => page.evaluate(() => window.shownStopTexts);
  await expect(line("cam-1")).toContainText("State not known.");
  await stopButton(page).click();
  // Then it is gone again: it was about that press only.
  await expect.poll(async () => (await shown()).map((item) => item.text).slice(-2)).toEqual(["Stop confirmed.", null]);
  const [confirmed, gone] = (await shown()).slice(-2);
  expect(gone.atMs - confirmed.atMs).toBeGreaterThan(3_000);
  await expect(line("cam-1")).toContainText("State not known.");
  expect(api.requestsTo(STOP)).toHaveLength(1);

  const undo = api.override(STOP, { status: 409, json: { status: "FAILED", failure_class: "unreachable" } });
  await stopButton(page).click();
  await expect(line("cam-1")).toContainText("Stop not confirmed: The camera cannot be reached on the network. Sending it again.");
  await expect(line("cam-1")).not.toContainText("Stop confirmed.");
  await expect(line("cam-2")).not.toContainText(/Stop (not )?confirmed/);
  undo();
  await expect(line("cam-1")).toContainText("Stop confirmed.");
});

test("another reason for the missing list leaves its button in place", async ({ page, open, api, scene }) => {
  serveCamera(api, scene);
  let httpStatus = 503;
  api.override("GET /api/v1/nodes", () => ({ status: httpStatus, json: { detail: "busy" } }));
  await open("/review");
  await expect(strip(page)).toContainText("HTTP 503");
  const button = await strip(page).getByRole("button", { name: "Try again" }).elementHandle();
  httpStatus = 502;
  await expect(strip(page)).toContainText("HTTP 502");
  expect(await button.evaluate((element) => element.isConnected)).toBe(true);
});

// --- A lost answer -----------------------------------------------------------------------------------

/** The server follows, but its answer does not arrive. */
async function loseTheAnswer(page, api, server) {
  api.override(POST_ACTION, () => {
    server.history = [row(), ...server.history];
    server.camera.ptz_status = status(following());
    return { status: 502, contentType: "text/html", body: "<html>" };
  });
  await menuButton(page).click();
  await panel(page).getByRole("button", { name: "Follow for up to 5 min: cam-1" }).click();
}

test("after a lost answer the history of the alert says that it runs and how it ended", async ({ page, open, api, scene }) => {
  const server = serveCamera(api, scene);
  // An earlier Follow of the same alert is not taken for this one.
  server.history = [ended("track_lost", "The track was lost.", { id: "act-0" })];
  await open("/cop");
  await loseTheAnswer(page, api, server);
  await expect(card(page)).toContainText("Following: Follow for up to 5 min: cam-1");
  await expect(strip(page).getByText("Running: Follow", { exact: true })).toHaveCount(1);
  await expect(strip(page)).not.toContainText("Outcome unknown");
  await menuButton(page).click();
  server.history = [ended("manual_move", "Someone asked the camera for another move."), ...server.history.slice(1)];
  server.camera.ptz_status = status(following({ active: false, ended_ns: SCENE_NOW_NS, ended_reason: "manual_move" }));
  await expect(card(page)).toContainText("Ended: Follow for up to 5 min: cam-1. Someone asked the camera for another move.");
  await expect(card(page)).not.toContainText("Outcome unknown");
  await expect(strip(page)).toHaveCount(0);
});

test("after a lost answer without the history the camera's status says how it ended", async ({ page, open, api, scene }) => {
  // The Follow before it, from the same alert, is over as well and proves nothing.
  const before = following({ active: false, started_ns: secondsAgoNs(900), ended_ns: secondsAgoNs(800), ended_reason: "track_lost", ended_reason_text: "The track was lost." });
  const server = serveCamera(api, scene, { follow: before });
  await open("/cop");
  await menuButton(page).click();
  await expect(panel(page).getByRole("button", { name: /^Follow/ })).toBeEnabled();
  await menuButton(page).click();
  api.override(POST_ACTION, () => {
    api.override(GET_ACTIONS, { status: 503, json: { detail: "busy" } });
    return { status: 502, contentType: "text/html", body: "<html>" };
  });
  await menuButton(page).click();
  await panel(page).getByRole("button", { name: /^Follow/ }).click();
  await expect(card(page)).toContainText("Outcome unknown: Follow for up to 5 min: cam-1");
  await page.waitForTimeout(4_000);
  await expect(card(page)).toContainText("Outcome unknown: Follow for up to 5 min: cam-1");
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn: Follow");
  server.camera.ptz_status = status(following({ active: false, ended_ns: SCENE_NOW_NS, ended_reason: "disarmed", ended_reason_text: "The camera was disarmed." }));
  await expect(card(page)).toContainText("Ended: Follow for up to 5 min: cam-1. The camera was disarmed.", { timeout: 30_000 });
  await expect(strip(page)).toHaveCount(0);
});

test("a click long after the first does not start a Follow that still runs once more", async ({ page, open, api, scene }) => {
  const server = serveCamera(api, scene);
  await open("/cop");
  await startFollow(page, api, server);
  const button = panel(page).getByRole("button", { name: /^Follow/ });
  // Longer than the pause after an answer.
  await page.waitForTimeout(2_500);
  await expect(panel(page)).toContainText("Not now: this runs already.");
  await button.dispatchEvent("click", { detail: 1 });
  await button.press("Enter");
  await page.waitForTimeout(500);
  expect(api.requestsTo(POST_ACTION)).toHaveLength(1);
  server.history = [STOPPED];
  server.camera.ptz_status = status(null);
  await expect(card(page)).toContainText("Ended: Follow");
  await button.click();
  await expect.poll(() => api.requestsTo(POST_ACTION).length).toBe(2);
});
