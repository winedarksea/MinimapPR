// Package 2C: what a person can do with an alert, and what became of it.
const { expect, test } = require("./support/harness");
const { showPanel } = require("./support/live-map-panels");
const { SCENE_NOW_NS, secondsAgoNs } = require("./support/scene");

const card = (page, id) => page.locator(`#cop-alert-${id}`);
const actionsButton = (locator) => locator.getByRole("button", { name: "Actions" });
const panelOf = (locator) => locator.getByRole("group", { name: "Actions for this alert" });
const GET_ACTIONS = "GET /api/v1/alerts/:id/actions";
const POST_ACTION = "POST /api/v1/alerts/:id/actions";
const STOP = "POST /api/v1/nodes/:id/effector/stop";

/** Over every page; one line and one Stop per camera. */
const strip = (page) => page.getByRole("region", { name: "Moving cameras" });
const stopButton = (page, camera = "Barn camera") => strip(page).getByRole("button", { name: `Stop ${camera}`, exact: true });
const answerLater = () => {
  let finish;
  const finished = new Promise((resolve) => { finish = resolve; });
  return { finish, finished };
};

const HEARD = {
  basis: "where_heard", label: "American Robin", track_id: null, position_m: [10, 0, 2], heard_from_node_id: null,
  bearing_deg: null, heard_ns: secondsAgoNs(600), age_seconds: 600,
};
const pointCamera = (changes = {}) => ({
  action: "point_camera", destination: "camera", label: "Point to where it was heard", target_id: "cam-1",
  target_name: "Barn camera", available: true, failure_class: null, reason: null, aimed_at: HEARD, ...changes,
});
const homeAssistantOff = {
  action: "send_to_home_assistant", destination: "home_assistant", label: "Send to Home Assistant", target_id: null,
  target_name: null, available: false, failure_class: "bridge_disabled", reason: "Home Assistant is not set up.", aimed_at: null,
};
const savePhoto = (changes = {}) =>
  pointCamera({ action: "point_camera_and_save_photo", label: "Point to where it was heard and save photo", ...changes });
const outcome = (changes = {}) => ({
  id: "act-1", alert_id: "alert-open", action: "point_camera", destination: "camera", target_id: "cam-1",
  requested_ns: SCENE_NOW_NS, finished_ns: SCENE_NOW_NS, status: "COMPLETED", execution_id: "x", failure_class: null,
  detail: null, result_refs: [], aimed_at: HEARD, reason: null, recorded: true, ...changes,
});
const offers = (actions, history = []) => ({ json: { alert_id: "alert-open", actions, history } });

async function nextPolls(page, api, count = 2) {
  const before = api.requestsTo("GET /api/v1/alerts").length;
  // Each poll asks twice: for the open and for the handled alerts.
  await expect.poll(() => api.requestsTo("GET /api/v1/alerts").length, { timeout: 30_000 }).toBeGreaterThan(before + count * 2);
}

test("the menu is loaded when opened, not with each poll, and says why something is not possible", async ({ page, open, api }) => {
  const far = pointCamera({
    target_id: "cam-2", target_name: "Gate camera", available: false, failure_class: "interlock:disarmed",
    reason: "The camera is disarmed.", aimed_at: null, label: "Point camera",
  });
  api.override(GET_ACTIONS, offers([pointCamera(), far, homeAssistantOff]));
  await open("/cop");
  const alert = card(page, "alert-open");
  await expect(alert).toBeVisible();
  await nextPolls(page, api);
  expect(api.requestsTo(GET_ACTIONS)).toHaveLength(0);

  await actionsButton(alert).click();
  const panel = panelOf(alert);
  const available = panel.getByRole("button", { name: "Point to where it was heard: Barn camera" });
  await expect(available).toBeEnabled();
  // What will move, and to where.
  await expect(panel).toContainText("Turns Barn camera to where American Robin was heard 10 min ago");
  await expect(panel.getByRole("button", { name: "Point camera: Gate camera" })).toBeDisabled();
  await expect(panel).toContainText("The camera is disarmed.");
  await expect(panel.getByRole("button", { name: "Send to Home Assistant" })).toBeDisabled();
  await expect(panel).toContainText("Home Assistant is not set up.");
  await expect(page.getByText(/escalate/i)).toHaveCount(0);
  await nextPolls(page, api);
  expect(api.requestsTo(GET_ACTIONS)).toHaveLength(1);
  expect(api.requestsTo(POST_ACTION)).toHaveLength(0);
});

test("pointing sends one request, shows it as running with Stop, and its result survives polls", async ({ page, open, api }) => {
  let finish;
  const arrived = new Promise((resolve) => { finish = resolve; });
  api.override(GET_ACTIONS, offers([pointCamera(), homeAssistantOff]));
  api.override(POST_ACTION, async () => { await arrived; return { json: outcome() }; });
  api.override(STOP, { json: { status: "COMPLETED" } });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  const point = panelOf(alert).getByRole("button", { name: "Point to where it was heard: Barn camera" });
  await point.dblclick();
  await point.click({ force: true });
  await point.press("Enter");
  await expect(alert).toContainText("Running: Point to where it was heard: Barn camera");
  // Reachable with the menu closed, too.
  await actionsButton(alert).click();
  await expect(panelOf(alert)).toHaveCount(0);
  await stopButton(page).click();
  await expect.poll(() => api.requestsTo(STOP).length).toBeGreaterThan(0);
  expect(api.requestsTo(STOP)[0].params.id).toBe("cam-1");
  await expect(alert).toContainText("Running");
  await actionsButton(alert).click();
  // Later than the pause after an answer: while the first one runs, a click sends nothing.
  await page.waitForTimeout(2_000);
  await point.dispatchEvent("click", { detail: 1 });
  // A press meant for Stop, which has just gone, starts nothing. Pressed by the page itself when
  // the result appears: on a busy computer a press from here comes after the pause, as a new wish.
  const pressed = page.evaluate(() => new Promise((resolve) => {
    const card = document.querySelector("#cop-alert-alert-open");
    const observer = new MutationObserver(() => {
      if (!card.textContent.includes("Done")) return;
      observer.disconnect();
      const button = [...card.querySelectorAll(".alert-action-list button")].find((item) => item.textContent.includes("Point to where it was heard"));
      button.dispatchEvent(new MouseEvent("click", { bubbles: true, detail: 1 }));
      resolve(true);
    });
    observer.observe(card, { childList: true, subtree: true, characterData: true });
  }));
  finish();
  expect(await pressed).toBe(true);
  await expect(alert).toContainText("Done: Point to where it was heard: Barn camera");
  await expect(strip(page)).toHaveCount(0);
  await nextPolls(page, api);
  await expect(alert).toContainText("Done: Point to where it was heard: Barn camera");
  expect(api.requestsTo(POST_ACTION).map((request) => request.body)).toEqual([{ action: "point_camera", target_id: "cam-1" }]);
});

test("a refusal, a failure and half a success each say so, apart from the alert's own failure", async ({ page, open, api, scene }) => {
  api.override(GET_ACTIONS, offers([pointCamera(), savePhoto()]));
  await open("/cop");
  const alert = card(page, "alert-failed");
  await expect(alert).toContainText("The rule's own action failed: camera offline");
  await expect(alert).toContainText("Point camera at Canada Goose");
  await actionsButton(alert).click();
  const run = (name) => panelOf(alert).getByRole("button", { name, exact: true }).click();

  api.override(POST_ACTION, { status: 409, json: outcome({ status: "REJECTED", failure_class: "interlock:no_go_zone", reason: "The camera may not point there: it is a no-go zone." }) });
  await run("Point to where it was heard: Barn camera");
  await expect(alert).toContainText("Refused: Point to where it was heard: Barn camera. The camera may not point there: it is a no-go zone.");
  await expect(alert).toContainText("The rule's own action failed: camera offline");
  await nextPolls(page, api);
  await expect(alert).toContainText("it is a no-go zone.");

  api.override(POST_ACTION, { status: 409, json: outcome({ status: "FAILED", failure_class: "timeout", reason: "The camera did not finish in time." }) });
  await run("Point to where it was heard: Barn camera");
  await expect(alert).toContainText("Failed: Point to where it was heard: Barn camera. The camera did not finish in time.");
  await expect(alert).not.toContainText("no-go zone");

  const photo = "Point to where it was heard and save photo: Barn camera";
  api.override(POST_ACTION, { status: 409, json: outcome({
    action: "point_camera_and_save_photo", status: "FAILED", failure_class: "timeout", detail: "aimed_without_still", reason: "The camera did not finish in time.",
  }) });
  await run(photo);
  await expect(alert).toContainText("The camera turned, but no photo was saved. The camera did not finish in time.");
  api.override(POST_ACTION, { json: outcome({ action: "point_camera_and_save_photo", result_refs: ["art 1"], detail: "camera_moved_during_still" }) });
  await run(photo);
  await expect(alert.getByRole("link", { name: "Open photo" })).toHaveAttribute("href", "/api/v1/node-artifacts/art%201");
  await expect(alert).toContainText("The camera was moved while the photo was taken.");
  expect(scene.alerts.find((item) => item.id === "alert-failed").status).toBe("action_failed");
});

test("no answer, and an unfinished row, read as unknown, never as failed or done", async ({ page, open, api }) => {
  const unfinished = outcome({ id: "act-0", status: "UNFINISHED", finished_ns: null, running: false, requested_ns: secondsAgoNs(120) });
  api.override(GET_ACTIONS, offers([pointCamera()], [unfinished]));
  await page.route("**/api/v1/alerts/*/actions", (route) =>
    route.request().method() === "POST" ? route.abort("connectionreset") : route.fallback());
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await expect(panelOf(alert)).toContainText("Outcome unknown");
  await panelOf(alert).getByRole("button", { name: /^Point to where/ }).click();
  await expect(alert).toContainText("Outcome unknown: Point to where it was heard: Barn camera");
  await expect(alert).toContainText("The camera may have moved.");
  await expect(stopButton(page)).toBeVisible();
  await expect(alert).not.toContainText(/Done|Failed:/);
});

test("a camera that somebody else moves is in the strip until it has ended", async ({ page, open, api }) => {
  const row = outcome({ id: "act-2", status: "UNFINISHED", finished_ns: null, running: true, requested_ns: secondsAgoNs(4) });
  const undo = api.override(GET_ACTIONS, offers([pointCamera()], [row]));
  api.override(STOP, { status: 409, json: { status: "FAILED", failure_class: "unreachable" } });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await expect(panelOf(alert)).toContainText("Still running");
  await actionsButton(alert).click();
  await stopButton(page).click();
  await expect(strip(page)).toContainText("Stop not confirmed: The camera cannot be reached on the network. Sending it again.");
  api.override(STOP, { json: { status: "COMPLETED" } });
  await expect(strip(page)).toContainText("Stop confirmed.");
  undo();
  api.override(GET_ACTIONS, offers([pointCamera()], [{ ...row, status: "REJECTED", failure_class: "stopped", running: false }]));
  await expect(strip(page)).toHaveCount(0);
});

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  test.describe(`${viewport.width} px`, () => {
    test.use({ viewport });
    test("Stop stays in reach when the card, the alert and the page are gone", async ({ page, open, api, scene }) => {
      const { finish, finished } = answerLater();
      api.override(GET_ACTIONS, offers([pointCamera()]));
      api.override(POST_ACTION, async () => { await finished; return { json: outcome({ status: "REJECTED", failure_class: "stopped", reason: "Stopped." }) }; });
      api.override(STOP, { json: { status: "COMPLETED" } });
      await open("/cop");
      const alert = card(page, "alert-open");
      await expect(alert).toBeAttached();
      await showPanel(page, "Alerts");
      await actionsButton(alert).click();
      await panelOf(alert).getByRole("button", { name: /^Point to where/ }).click();
      await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
      await alert.getByRole("button", { name: "Ack" }).click();
      await expect(alert).toHaveCount(0);
      await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
      scene.alerts.splice(0);
      await nextPolls(page, api);
      await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
      await page.evaluate(() => { document.querySelector('a[href="/settings"], a[href^="/settings"]').click(); });
      await expect(page).toHaveURL(/settings/);
      await expect(strip(page)).toContainText("Barn camera");
      expect(api.requestsTo(STOP)).toHaveLength(0);
      await stopButton(page).click();
      await expect.poll(() => api.requestsTo(STOP).length).toBeGreaterThan(0);
      finish();
      await expect(strip(page)).toHaveCount(0);
    });
  });
}

test("a Stop without an answer is given up, repeated, and called not confirmed", async ({ page, open, api }) => {
  const running = answerLater();
  api.override(GET_ACTIONS, offers([pointCamera()]));
  api.override(POST_ACTION, async () => { await running.finished; return { json: outcome() }; });
  const undo = api.override(STOP, { delayMs: 60_000, json: { status: "COMPLETED" } });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await panelOf(alert).getByRole("button", { name: /^Point to where/ }).click();
  await stopButton(page).click();
  await expect(strip(page)).toContainText("Stop not confirmed: no answer within 1.8 s. Sending it again.", { timeout: 6_000 });
  await expect.poll(() => api.requestsTo(STOP).length, { timeout: 12_000 }).toBeGreaterThan(2);
  undo();
  api.override(STOP, { json: { status: "COMPLETED" } });
  await expect(strip(page)).toContainText("Stop confirmed.");
  running.finish();
  await expect(strip(page)).toHaveCount(0);
  const sent = api.requestsTo(STOP).length;
  await page.waitForTimeout(3_000);
  expect(api.requestsTo(STOP)).toHaveLength(sent);
});

test("one press, by pointer or key, leaves one repeating Stop; nothing new starts meanwhile", async ({ page, open, api }) => {
  const running = answerLater();
  const sentAtMs = [];
  api.override(GET_ACTIONS, offers([pointCamera()]));
  api.override(POST_ACTION, async () => { await running.finished; return { json: outcome() }; });
  api.override(STOP, () => { sentAtMs.push(Date.now()); return { json: { status: "COMPLETED" } }; });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await panelOf(alert).getByRole("button", { name: /^Point to where/ }).click();
  // On press, before the button is let go.
  await stopButton(page).hover();
  await page.mouse.down();
  await expect.poll(() => sentAtMs.length).toBe(1);
  await page.mouse.up();
  await stopButton(page).press("Enter");
  await stopButton(page).press("Space");
  // Another alert may not send the camera off while it is being stopped.
  const other = card(page, "alert-failed");
  await actionsButton(other).click();
  await expect(panelOf(other)).toContainText("Not now: this camera is being stopped.");
  await panelOf(other).getByRole("button", { name: /^Point to where/ }).evaluate((button) => button.click());
  await page.waitForTimeout(1_000);
  // One loop sends one each second; the presses above must not have left more. Not counted per
  // time: drawing the map can hold up the page for seconds here.
  const before = sentAtMs.length;
  await expect.poll(() => sentAtMs.length, { timeout: 25_000 }).toBeGreaterThanOrEqual(before + 4);
  const pauses = sentAtMs.slice(before + 1).map((at, index) => at - sentAtMs[before + index]);
  expect(Math.min(...pauses)).toBeGreaterThan(500);
  expect(api.requestsTo(POST_ACTION)).toHaveLength(1);
  running.finish();
  await expect(strip(page)).toHaveCount(0);
});

test("another action does not clear an unknown outcome or its Stop; a confirmed Stop does", async ({ page, open, api }) => {
  api.override(GET_ACTIONS, offers([pointCamera(), pointCamera({ target_id: "cam-2", target_name: "Gate camera" })]));
  let isLost = true;
  api.override(POST_ACTION, () =>
    isLost ? { status: 502, body: "<html>", contentType: "text/html" } : { json: outcome({ target_id: "cam-2" }) });
  api.override(STOP, { json: { status: "COMPLETED" } });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await panelOf(alert).getByRole("button", { name: /Barn camera$/ }).click();
  await expect(alert).toContainText("Outcome unknown: Point to where it was heard: Barn camera");
  isLost = false;
  await panelOf(alert).getByRole("button", { name: /Gate camera$/ }).click();
  await expect(alert).toContainText("Done: Point to where it was heard: Gate camera");
  await expect(alert).toContainText("Outcome unknown: Point to where it was heard: Barn camera");
  await expect(stopButton(page, "Gate camera")).toHaveCount(0);
  await expect(stopButton(page)).toBeVisible();
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn");
  await stopButton(page).click();
  await expect(strip(page)).toHaveCount(0);
});

test("the Stop of the camera panel is repeated and reported too", async ({ page, open, api, scene }) => {
  const [camera] = scene.nodes;
  camera.capabilities = [...camera.capabilities, "ptz_camera"];
  api.override("GET /api/v1/nodes/:id/effector/status", { json: { capabilities: { extra: { manual_controls: true } }, status: { state: "idle" } } });
  api.override("GET /api/v1/nodes/:id/effector/snapshot.jpg", { status: 503, json: { detail: "No picture" } });
  api.override("GET /api/v1/nodes/:id/effector/calibration", { status: 404, json: { detail: "No camera" } });
  api.override("POST /api/v1/nodes/:id/effector/move", { json: { status: "COMPLETED" } });
  const hung = { delayMs: 60_000, json: { status: "COMPLETED" } };
  let stopAnswer = hung;
  api.override(STOP, () => stopAnswer);
  api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [] } });
  api.override("GET /api/v1/nodes/:id/safety", { status: 503, json: { detail: "Not part of this test" } });
  await open(`/settings/nodes/${camera.id}`);
  const stop = page.locator(".ptz-pad").getByRole("button", { name: "Stop", exact: true });
  await stop.click();
  await expect(page.locator(".ptz-controls").getByRole("alert")).toContainText("Stop not confirmed: no answer within 1.8 s", { timeout: 6_000 });
  await expect(stopButton(page, camera.id)).toBeVisible();
  await expect.poll(() => api.requestsTo(STOP).length, { timeout: 12_000 }).toBeGreaterThan(2);
  // The other half: letting go of a move button.
  const releases = () => api.requestsTo(STOP).filter((request) => request.body.hold_id);
  const up = page.locator(".ptz-pad").getByRole("button", { name: "Look up" });
  stopAnswer = { json: { status: "COMPLETED" } };
  await expect(stopButton(page, camera.id)).toHaveCount(0);
  stopAnswer = hung;
  await up.hover();
  await page.mouse.down();
  await expect.poll(() => api.requestsTo("POST /api/v1/nodes/:id/effector/move").length).toBeGreaterThan(0);
  await page.mouse.up();
  await expect.poll(() => releases().length, { timeout: 15_000 }).toBeGreaterThan(2);
  await expect(page.locator(".ptz-controls").getByRole("alert")).toContainText("Stop not confirmed: no answer");
});

test("Enter and Space on the menu button never run an action, held keys neither", async ({ page, open, api }) => {
  api.override(GET_ACTIONS, offers([pointCamera()]));
  api.override(POST_ACTION, { status: 409, json: outcome({ status: "REJECTED", failure_class: "rate_limited", reason: "The camera moved a moment ago." }) });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).focus();
  await page.keyboard.press("Enter");
  await expect(panelOf(alert).getByRole("button", { name: /^Point/ })).toBeVisible();
  await expect(actionsButton(alert)).toBeFocused();
  await expect(actionsButton(alert)).toHaveAttribute("aria-expanded", "true");
  await page.keyboard.press("Space");
  await page.keyboard.press("Enter");
  expect(api.requestsTo(POST_ACTION)).toHaveLength(0);

  const point = panelOf(alert).getByRole("button", { name: /^Point/ });
  await point.focus();
  // Held: the first press runs it, the repeats do nothing even after the answer.
  await page.keyboard.down("Enter");
  await expect(alert).toContainText("Refused:");
  await page.keyboard.down("Enter");
  await page.keyboard.down("Enter");
  await page.keyboard.up("Enter");
  await expect(point).toBeFocused();
  expect(api.requestsTo(POST_ACTION)).toHaveLength(1);
  await page.keyboard.press("Escape");
  await expect(panelOf(alert)).toHaveCount(0);
  await expect(actionsButton(alert)).toBeFocused();
});

test("a menu that cannot be loaded says so and can be tried again", async ({ page, open, api }) => {
  const undo = api.override(GET_ACTIONS, { status: 503, json: { detail: "database busy" } });
  await open("/cop");
  const alert = card(page, "alert-open");
  await actionsButton(alert).click();
  await expect(panelOf(alert)).toContainText("The actions could not be loaded: HTTP 503: database busy");
  undo();
  api.override(GET_ACTIONS, offers([pointCamera()]));
  await panelOf(alert).getByRole("button", { name: "Try again" }).click();
  await expect(panelOf(alert).getByRole("button", { name: /^Point/ })).toBeEnabled();
});

test("an alert without a call or track opens and offers nothing that needs a position", async ({ page, open, api }) => {
  const reason = "This alert has no stored position. Alerts from speech text and older alerts have none.";
  api.override(GET_ACTIONS, offers([
    pointCamera({ label: "Point camera", available: false, failure_class: "no_position", reason, aimed_at: null }), homeAssistantOff,
  ]));
  await open("/cop");
  const alert = card(page, "alert-transcript");
  await expect(alert).toContainText('Speech transcript contained "help me"');
  await expect(alert).toContainText("Clip unavailable");
  await actionsButton(alert).click();
  await expect(panelOf(alert)).toContainText(reason);
  await expect(panelOf(alert).getByRole("button", { name: "Point camera: Barn camera" })).toBeDisabled();
  await alert.locator(".alert-card-select").click();
  await expect(page.getByLabel("Selected entity inspector")).toContainText("speech-help");
});

test("a failed Acknowledge or Dismiss leaves the alert as it was and stays readable", async ({ page, open, api, scene }) => {
  const undo = api.override("PATCH /api/v1/alerts/:id", { status: 503, body: "", contentType: "text/plain" });
  await open("/cop");
  const alert = card(page, "alert-open");
  await alert.getByRole("button", { name: "Ack" }).click();
  await expect(alert).toContainText("Not acknowledged: HTTP 503");
  await nextPolls(page, api);
  // Another list, and back: the card is built anew.
  await page.getByLabel("Which alerts to show").selectOption("Acknowledged");
  await expect(alert).toHaveCount(0);
  await page.getByLabel("Which alerts to show").selectOption("Open");
  await expect(alert).toContainText("Not acknowledged: HTTP 503");
  await expect(alert.getByText("sent", { exact: true })).toBeVisible();
  await alert.getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(alert).toContainText("Not dismissed: HTTP 503");
  expect(scene.alerts.find((item) => item.id === "alert-open").status).toBe("sent");
  undo();
  await alert.getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(alert).toHaveCount(0);
});
