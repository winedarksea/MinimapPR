// Package 2C: when Stop is sent, how often, and what may take its place.
const path = require("node:path");
const { expect, test } = require("./support/harness");
const { ApiDouble, answerBody } = require("./support/api-double");
const { loadScene, SCENE_NOW_MS } = require("./support/scene");
const { startStaticServer } = require("./support/static-server");

const STOP = "POST /api/v1/nodes/:id/effector/stop";
const MOVE = "POST /api/v1/nodes/:id/effector/move";
const COMPLETED = { json: { status: "COMPLETED" } };
const UNANSWERED = { ...COMPLETED, delayMs: 120_000 };
const REFUSED = { status: 500, json: { detail: "The camera did not answer" } };

const strip = (page) => page.getByRole("region", { name: "Moving cameras" });
const pad = (page) => page.locator(".ptz-pad");
const lookUp = (page) => pad(page).getByRole("button", { name: "Look up" });
const panelStop = (page) => pad(page).getByRole("button", { name: "Stop", exact: true });
const goTo = (page, address) =>
  page.evaluate((to) => { history.pushState({}, "", to); dispatchEvent(new PopStateEvent("popstate")); }, address);

/** The node page of a camera with move buttons. `requests` has each Stop and move with its time. */
async function openCamera({ page, open, api, scene }, { stop = COMPLETED, move = COMPLETED } = {}) {
  const [camera] = scene.nodes;
  camera.capabilities = [...camera.capabilities, "ptz_camera"];
  const server = { stop, move, requests: [] };
  const answer = (kind) => async ({ body }) => {
    server.requests.push({ kind, holdId: body.hold_id, pressId: body.press_id, atMs: Date.now() });
    return server[kind];
  };
  api.override("GET /api/v1/nodes/:id/effector/status", { json: { capabilities: { extra: { manual_controls: true } }, status: { state: "idle" } } });
  api.override("GET /api/v1/nodes/:id/effector/snapshot.jpg", { status: 503, json: { detail: "No picture" } });
  api.override("GET /api/v1/nodes/:id/effector/calibration", { status: 404, json: { detail: "No camera" } });
  api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [] } });
  api.override("GET /api/v1/nodes/:id/safety", { status: 503, json: { detail: "Not part of this test" } });
  api.override("GET /api/v1/system/logs", { json: { records: [] } });
  api.override(STOP, answer("stop"));
  api.override(MOVE, answer("move"));
  await open(`/settings/nodes/${camera.id}`);
  await expect(lookUp(page)).toBeVisible();
  server.count = (kind) => server.requests.filter((request) => request.kind === kind).length;
  return server;
}

test("one press is one Stop, whatever makes it", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: { ...COMPLETED, delayMs: 1_000 } });
  const presses = {
    pointer: () => panelStop(page).click(),
    "Enter key": () => panelStop(page).press("Enter"),
    "space bar": () => panelStop(page).press("Space"),
    "click of a screen reader": () => panelStop(page).evaluate((button) => button.click()),
  };
  for (const [name, press] of Object.entries(presses)) {
    const before = server.count("stop");
    await press();
    await page.waitForTimeout(600);
    expect(server.count("stop") - before, name).toBe(1);
    await page.waitForTimeout(800);
  }
});

test("a Stop that a newer move superseded is not repeated; a new press is a new Stop", async ({ page, open, api, scene }) => {
  const superseded = { status: 409, json: { status: "REJECTED", failure_class: "superseded" } };
  const server = await openCamera({ page, open, api, scene }, { stop: superseded });
  for (const pressCount of [1, 2]) {
    await panelStop(page).click();
    await expect(strip(page)).toContainText("A newer request moves the camera now. Press Stop to end that too.");
    await expect(page.getByText("Stop not confirmed")).toHaveCount(0);
    await page.waitForTimeout(3_000);
    expect(server.count("stop")).toBe(pressCount);
  }
  await expect(strip(page)).toHaveCount(0);
});

test("a refused move does not end an unconfirmed Stop", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: REFUSED, move: REFUSED });
  await panelStop(page).click();
  await expect(page.getByRole("alert").filter({ hasText: "Stop not confirmed" })).toBeVisible();
  await lookUp(page).hover();
  await page.mouse.down();
  await expect.poll(() => server.count("move")).toBe(1);
  await page.waitForTimeout(500);
  const before = server.count("stop");
  await page.waitForTimeout(3_500);
  expect(server.count("stop") - before).toBeGreaterThanOrEqual(2);
  await expect(strip(page)).toContainText("Stop not confirmed: The camera did not answer. Sending it again.");
  await page.mouse.up();
});

test("an accepted move ends the repeats, is not stopped by one, and letting go stops it", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: { ...REFUSED, delayMs: 700 } });
  await panelStop(page).click();
  await expect(strip(page)).toContainText("Stop not confirmed");
  await lookUp(page).hover();
  // While one is open. Just before the next one is due the press would be refused.
  const stopCount = server.count("stop");
  await expect.poll(() => server.count("stop"), { intervals: [20] }).toBeGreaterThan(stopCount);
  await page.mouse.down();
  await expect.poll(() => server.count("move")).toBeGreaterThan(5);
  const firstMove = server.requests.findIndex((request) => request.kind === "move");
  expect(server.requests.slice(firstMove).map((request) => request.kind)).not.toContain("stop");
  // Nor was a Stop still on its way when the move was sent.
  expect(server.requests[firstMove].atMs - server.requests[firstMove - 1].atMs).toBeGreaterThanOrEqual(690);
  await expect(strip(page)).toHaveCount(0);
  await page.mouse.up();
  const { holdId } = server.requests[firstMove];
  await expect.poll(() => server.requests.at(-1).kind).toBe("stop");
  expect(server.requests.at(-1).holdId).toBe(holdId);
});

test("a move that has waited 2 s for a Stop without an answer is refused, not started later", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: UNANSWERED });
  await panelStop(page).click();
  // The third one is waited for the longest.
  await expect.poll(() => server.count("stop"), { timeout: 15_000 }).toBe(3);
  await lookUp(page).hover();
  await page.mouse.down();
  await expect(page.getByText("Not moved: the camera has not confirmed the last Stop yet. Press and hold again.")).toBeVisible({ timeout: 3_500 });
  await page.waitForTimeout(4_000);
  expect(server.count("move")).toBe(0);
  await page.mouse.up();
});

// Without a Stop the pages show their data, so with one they must too.
const SLOW_ANSWER_MS = 2_500;
for (const [stopText, stop] of [["refused", REFUSED], ["not answered", UNANSWERED]]) {
  for (const address of ["/cop", "/review", "/settings/nodes"]) {
    test(`a slow server is heard on ${address} while Stop is ${stopText}`, async ({ page, open, api, scene }) => {
      let isSlow = false;
      await page.route("**/api/**", async (route) => {
        if (route.request().method() === "GET" && isSlow) await new Promise((resolve) => setTimeout(resolve, SLOW_ANSWER_MS));
        await route.fallback().catch(() => {});
      });
      await openCamera({ page, open, api, scene }, { stop });
      await panelStop(page).click();
      await expect(strip(page)).toContainText("Stop not confirmed", { timeout: 10_000 });
      const isRead = (request) => request.method() === "GET" && request.url().includes("/api/");
      let answeredCount = 0, putAsideCount = 0;
      page.on("requestfinished", (request) => { if (isRead(request)) answeredCount += 1; });
      page.on("requestfailed", (request) => { if (isRead(request)) putAsideCount += 1; });
      isSlow = true;
      await goTo(page, address);
      await page.waitForTimeout(25_000);
      expect(answeredCount).toBeGreaterThan(20);
      expect(putAsideCount).toBeLessThan(answeredCount / 3);
      await expect(page.getByText(/no answer within 10 s|No data from the server|Loading the queue/)).toHaveCount(0);
    });
  }
}

for (const [failureClass, text] of [
  ["near_the_top", "Not moved. The camera is near the top, where it would flip over."],
  ["position_unknown", "Not moved. The camera did not tell in time where it points, so it was not moved up."],
]) {
  test(`a tap that the camera could not follow says why, also after letting go: ${failureClass}`, async ({ page, open, api, scene }) => {
    const refusal = { status: 409, json: { status: "REJECTED", failure_class: failureClass }, delayMs: 700 };
    const server = await openCamera({ page, open, api, scene }, { move: refusal });
    await lookUp(page).hover();
    await page.mouse.down();
    await expect.poll(() => server.count("move")).toBe(1);
    await page.mouse.up();
    await expect(page.getByText(text)).toBeVisible();
    // The next press starts afresh.
    server.move = COMPLETED;
    await page.mouse.down();
    await expect(page.getByText(text)).toHaveCount(0);
    await page.mouse.up();
  });
}

test("a move without an answer before the next Stop is stopped", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: REFUSED, move: { ...COMPLETED, delayMs: 2_500 } });
  await panelStop(page).click();
  await expect(strip(page)).toContainText("Stop not confirmed");
  await lookUp(page).hover();
  await page.mouse.down();
  await expect(page.getByText("The camera was still being stopped. Press and hold again.")).toBeVisible();
  const { holdId } = server.requests.find((request) => request.kind === "move");
  await expect.poll(() => server.requests.some((request) => request.kind === "stop" && request.holdId === holdId)).toBe(true);
  expect(server.count("move")).toBe(1);
  await page.mouse.up();
});

test("leaving the page while a button is held still stops the camera", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: { ...COMPLETED, delayMs: 800 } });
  const givenUp = [];
  page.on("requestfailed", (request) => { if (request.url().endsWith("/stop")) givenUp.push(request.url()); });
  await lookUp(page).hover();
  await page.mouse.down();
  await expect.poll(() => server.count("move")).toBeGreaterThan(1);
  await goTo(page, "/settings/logs");
  await expect.poll(() => server.count("stop")).toBeGreaterThan(0);
  const moves = server.count("move");
  await page.waitForTimeout(1_500);
  expect(server.count("move")).toBe(moves);
  expect(server.count("stop")).toBe(1);
  expect(givenUp).toEqual([]);
});

for (const [name, focus] of [
  ["a move button", (page) => lookUp(page).focus()],
  ["a field that was typed in", (page) => page.locator(".number-field input").first().fill("1.5")],
]) {
  test(`leaving the page with the focus on ${name} raises no error`, async ({ page, open, api, scene }) => {
    const server = await openCamera({ page, open, api, scene });
    await focus(page);
    await goTo(page, "/settings/logs");
    await expect(pad(page)).toHaveCount(0);
    // `open` fails the test on an uncaught error.
    await page.waitForTimeout(1_000);
    expect(server.count("stop")).toBe(0);
  });
}

// The server asks the camera again by itself, and answers after 7.5 s at the latest.
for (const [answerMs, stopCount] of [[2_500, 2], [7_000, 3]]) {
  test(`a Stop that the server confirms after ${answerMs / 1_000} s is shown as confirmed`, async ({ page, open, api, scene }) => {
    const server = await openCamera({ page, open, api, scene }, { stop: { ...COMPLETED, delayMs: answerMs } });
    await panelStop(page).click();
    await expect(strip(page)).toContainText("Stop not confirmed: no answer within 1.8 s");
    await expect(strip(page)).toHaveCount(0, { timeout: answerMs });
    expect(server.count("stop")).toBe(stopCount);
    // A new press is repeated as soon as the first one was.
    await panelStop(page).click();
    await expect.poll(() => server.count("stop")).toBe(stopCount + 2);
    const [first, second] = server.requests.slice(-2);
    expect(second.atMs - first.atMs).toBeLessThan(3_000);
  });
}

for (const [address, shown] of [
  ["/cop", (page) => page.locator("#cop-alert-alert-open")],
  ["/review", (page) => page.getByText("Loading the queue…")],
  ["/settings/nodes", (page) => page.getByText("orchard").first()],
  ["/audio", (page) => page.getByRole("heading").first()],
]) {
  test(`a read that hangs while a Stop is unconfirmed does not hold up ${address}`, async ({ page, open, api, scene }) => {
    await openCamera({ page, open, api, scene }, { stop: REFUSED });
    for (const empty of ["cameras", "recordings"]) api.override(`GET /api/v1/${empty}`, { json: [] });
    let hungCount = 0;
    api.override("GET /api/v1/slow-read", () => { hungCount += 1; return new Promise(() => {}); });
    await panelStop(page).click();
    await expect(strip(page)).toContainText("Stop not confirmed");
    await page.evaluate(() => { fetch("/api/v1/slow-read").catch(() => {}); });
    await expect.poll(() => hungCount).toBeGreaterThan(0);
    await goTo(page, address);
    // Longer than the limit of a poll.
    await page.waitForTimeout(13_000);
    await expect(page.getByText(/no answer within 10 s|No data from the server/)).toHaveCount(0);
    if (address === "/review") await expect(shown(page)).toHaveCount(0);
    else await expect(shown(page)).toBeVisible();
    await expect(strip(page)).toContainText("Stop not confirmed: The camera did not answer. Sending it again.");
  });
}

/** For the end of a connection to reach the server, also on a busy machine. Repeats are over 1 s apart. */
const CLOSING_TIME_MS = 700;

/** Not intercepted: only then does the browser share its connections between the requests. */
test("with a server that does not answer, each Stop leaves the browser at once", async ({ browser }) => {
  test.setTimeout(120_000);
  const api = new ApiDouble(loadScene());
  const offer = (id, name) => ({ action: "point_camera", destination: "camera", label: "Point camera", target_id: id, target_name: name, available: true });
  const stops = [];
  const pressedAtMs = {};
  let isHung = false;
  const server = await startStaticServer({
    bundleDirectory: path.resolve(process.env.UX_BUNDLE_DIR || path.join(__dirname, "..", "..", "dist-check")),
    answerApi: async (request, response) => {
      const isStop = request.url.endsWith("/effector/stop");
      if (isStop) {
        const stop = { atMs: Date.now(), url: request.url, closedMs: Infinity };
        stops.push(stop);
        response.on("close", () => { stop.closedMs = Date.now(); });
      }
      if (isStop || isHung || (request.method === "POST" && request.url.endsWith("/actions"))) return true;
      const answer = request.url.endsWith("/actions")
        ? { json: { actions: [offer("cam-1", "Barn camera"), offer("cam-2", "Gate camera")], history: [] } }
        : await api.answer({ method: request.method, url: `http://localhost${request.url}`, bodyText: "" });
      response.writeHead(answer.status ?? 200, { "content-type": answer.contentType ?? "application/json" });
      response.end(answerBody(answer));
      return true;
    },
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  try {
    await page.route(/openstreetmap/, (route) => route.abort());
    await page.clock.setFixedTime(SCENE_NOW_MS);
    await page.goto(`${server.url}/cop`);
    for (const [alert, camera] of [["alert-open", "Barn camera"], ["alert-failed", "Gate camera"]]) {
      const card = page.locator(`#cop-alert-${alert}`);
      await card.getByRole("button", { name: /^Actions/ }).evaluate((button) => button.click());
      await card.getByRole("button", { name: `Point camera: ${camera}` }).evaluate((button) => button.click());
    }
    isHung = true;
    // Enough polls to take every connection.
    await page.waitForTimeout(8_000);
    for (const [id, camera] of [["cam-1", "Barn camera"], ["cam-2", "Gate camera"], ["cam-1", "Barn camera"], ["cam-2", "Gate camera"]]) {
      const pressedMs = Date.now();
      pressedAtMs[id] = pressedMs;
      await page.getByRole("button", { name: `Stop ${camera}`, exact: true }).click();
      await expect.poll(() => stops.some((stop) => stop.atMs >= pressedMs && stop.url.includes(id)), { timeout: 15_000 }).toBe(true);
      expect(stops.find((stop) => stop.atMs >= pressedMs && stop.url.includes(id)).atMs - pressedMs).toBeLessThan(1_000);
    }
    await page.waitForTimeout(10_000);
    for (const id of ["cam-1", "cam-2"]) {
      const times = stops.filter((stop) => stop.url.includes(id)).map((stop) => stop.atMs);
      // The first repeat of the last press follows soon; later ones wait longer for the answer.
      const last = times.findLastIndex((at) => pressedAtMs[id] <= at && at < pressedAtMs[id] + 1_000);
      expect(times[last + 1] - times[last]).toBeLessThan(2_200);
      expect(Math.max(...times.slice(1).map((at, index) => at - times[index]))).toBeLessThan(4_500);
    }
    // One is listened to while it is repeated, and no more. The server can see a new one before the
    // end of the one that it replaces: they come over different connections.
    const openCounts = stops.map((stop) =>
      stops.filter((other) => other.url === stop.url && other.atMs <= stop.atMs && other.closedMs > stop.atMs + CLOSING_TIME_MS).length);
    expect(Math.max(...openCounts), `open Stops of one camera: ${openCounts}`).toBeLessThanOrEqual(2);
  } finally {
    await page.close();
    await server.close();
  }
});

test("a repeat says which press it belongs to, and the server can end the repeats for a newer move", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: UNANSWERED });
  const sent = [];
  page.on("request", (request) => {
    if (request.method() !== "POST" || !/\/effector\/(stop|move)$/.test(request.url())) return;
    sent.push({ kind: request.url().split("/").at(-1), page: request.headers()["x-minimappr-page"], ...request.postDataJSON() });
  });
  await panelStop(page).click();
  await expect.poll(() => server.count("stop")).toBe(1);
  // What the server says to a repeat when somebody else moves the camera since the press.
  server.stop = { status: 409, json: { status: "REJECTED", failure_class: "superseded" } };
  await expect(strip(page)).toContainText("A newer request moves the camera now. Press Stop to end that too.", { timeout: 4_000 });
  await page.waitForTimeout(5_000);
  expect(sent).toHaveLength(2);
  expect(sent[0].press_id).toBeTruthy();
  expect(sent[1].press_id).toBe(sent[0].press_id);

  server.stop = COMPLETED;
  await panelStop(page).click();
  await expect.poll(() => sent.length).toBe(3);
  expect(sent[2].press_id).not.toBe(sent[0].press_id);

  await page.waitForTimeout(500);
  await lookUp(page).hover();
  await page.mouse.down();
  await expect.poll(() => sent.some((request) => request.kind === "move")).toBe(true);
  await page.mouse.up();
  await expect.poll(() => sent.at(-1).kind).toBe("stop");
  // The end of a held move is known by its own id.
  expect(sent.at(-1).hold_id).toBeTruthy();
  expect(sent.at(-1).press_id ?? null).toBeNull();
  // So that the server can tell this page's own movements from those of other people.
  expect(new Set(sent.map((request) => request.page)).size).toBe(1);
  expect(sent[0].page).toBeTruthy();
});

test("letting go goes on with the press on Stop that was still unconfirmed", async ({ page, open, api, scene }) => {
  const server = await openCamera({ page, open, api, scene }, { stop: REFUSED, move: UNANSWERED });
  await panelStop(page).click();
  await expect(page.getByRole("alert").filter({ hasText: "Stop not confirmed" })).toBeVisible();
  await lookUp(page).hover();
  await page.mouse.down();
  await expect.poll(() => server.count("move")).toBe(1);
  await page.mouse.up();
  await expect.poll(() => server.requests.filter((request) => request.holdId && request.kind === "stop").length).toBeGreaterThan(1);
  const stops = server.requests.filter((request) => request.kind === "stop");
  expect(stops[0].pressId).toBeTruthy();
  expect(new Set(stops.map((request) => request.pressId)).size).toBe(1);
});
