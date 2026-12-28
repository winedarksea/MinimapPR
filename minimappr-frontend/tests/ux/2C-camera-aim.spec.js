// Package 2C: a camera sent to a map point, to a track or to a point of its picture has its Stop in
// the strip, and nobody misses the answer.
const { expect, test } = require("./support/harness");

const AIM = "POST /api/v1/nodes/:id/effector/aim";
const CENTER = "POST /api/v1/nodes/:id/effector/center";
const STOP = "POST /api/v1/nodes/:id/effector/stop";
const COMPLETED = { json: { status: "COMPLETED" } };
const DISARMED = { status: 409, json: { status: "REJECTED", failure_class: "interlock:disarmed" } };
const SUPERSEDED = { status: 409, json: { status: "REJECTED", failure_class: "superseded" } };
const STOPPED = { status: 409, json: { status: "REJECTED", failure_class: "stopped" } };
const PROXY_FAULT = { status: 502, json: { detail: "Bad gateway" } };
const PIXEL = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==", "base64",
);

const strip = (page) => page.getByRole("region", { name: "Moving cameras" });
const stopButton = (page) => strip(page).getByRole("button", { name: "Stop cam-1", exact: true });
const menu = (page) => page.locator(".map-context-menu");
const aimHere = (page) => menu(page).getByRole("button", { name: /^cam-1/ });
const track = (page) => page.locator('details[id^="cop-track-"]', { hasText: "Canada Goose" });
const liveView = (page) => page.locator(".effector-live-view");
const goTo = (page, address) =>
  page.evaluate((to) => { history.pushState({}, "", to); dispatchEvent(new PopStateEvent("popstate")); }, address);

/** A camera whose moves wait until the test answers them, the oldest first. */
function serveCamera(api, scene) {
  const [camera] = scene.nodes;
  Object.assign(camera, {
    id: "cam-1", capabilities: [...camera.capabilities, "ptz_camera"], ptz_status: { state: "idle", armed: true, pan_deg: 1, tilt_deg: 2 },
  });
  const waiting = [];
  const wait = () => new Promise((resolve) => { waiting.push(resolve); });
  api.override(AIM, wait);
  api.override(CENTER, wait);
  api.override(STOP, COMPLETED);
  api.override("GET /api/v1/nodes/:id/effector/status", { json: { capabilities: { extra: { manual_controls: true } }, status: { state: "idle" } } });
  api.override("GET /api/v1/nodes/:id/effector/snapshot.jpg", { contentType: "image/png", body: PIXEL });
  return {
    waiting,
    async answer(answer) {
      await expect.poll(() => waiting.length).toBeGreaterThan(0);
      waiting.shift()(answer);
    },
  };
}

/** Opens the menu of a place, as fractions of the map. */
async function openMenuAt(page, map, x, y) {
  await expect.poll(() => map.zoomAtRest()).not.toBeNull();
  const box = await page.locator("#mmp-map").boundingBox();
  await page.mouse.click(box.x + box.width * x, box.y + box.height * y, { button: "right" });
  await expect(menu(page)).toBeVisible();
  return menu(page).locator("code").textContent();
}

test("a menu says only what happens at its own point, and a late refusal is in the strip", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  const pointA = await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await expect(menu(page)).toContainText("Aiming cam-1");
  await expect(strip(page)).toContainText(`Running: Aim at map point ${pointA}`);
  const pointB = await openMenuAt(page, map, 0.3, 0.7); // Beside the open menu.
  expect(pointB).not.toBe(pointA);
  await expect(menu(page)).not.toContainText("Aiming");
  await camera.answer(DISARMED);
  await expect(strip(page)).toContainText(`Not done: Aim at map point ${pointA}. The camera is disarmed. Arm it first.`);
  await expect(strip(page)).not.toContainText("Running");
  await expect(menu(page)).toContainText(pointB);
  await expect(menu(page)).not.toContainText("disarmed. Arm");
});

test("a refusal reaches the person after the menu is closed, also on another page", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await menu(page).getByRole("button", { name: "Close context menu" }).click();
  await goTo(page, "/review");
  await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
  await camera.answer(DISARMED);
  await expect(strip(page)).toContainText("The camera is disarmed. Arm it first.");
  // Long enough to read, then it leaves by itself.
  await page.waitForTimeout(4_000);
  await expect(strip(page)).toContainText("The camera is disarmed. Arm it first.");
  await expect(strip(page)).toHaveCount(0);
});

test("an open menu shows its own refusal once, and an arrival closes it", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await camera.answer(DISARMED);
  await expect(menu(page)).toContainText("The camera is disarmed. Arm it first.");
  await expect(strip(page)).toHaveCount(0);
  await aimHere(page).click();
  await camera.answer(COMPLETED);
  await expect(menu(page)).toHaveCount(0);
  await expect(strip(page)).toHaveCount(0);
});

test("Stop ends an aim at a map point, and is repeated until the aim has ended", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await stopButton(page).click();
  await expect.poll(() => api.requestsTo(STOP).length).toBeGreaterThan(2);
  // Another aim would be stopped, or would undo the Stop.
  await aimHere(page).click();
  await expect(menu(page)).toContainText("Not now: this camera is being stopped.");
  expect(api.requestsTo(AIM)).toHaveLength(1);
  await camera.answer(STOPPED);
  await expect(strip(page)).toHaveCount(0);
  const sent = api.requestsTo(STOP).length;
  await page.waitForTimeout(3_000);
  expect(api.requestsTo(STOP)).toHaveLength(sent);
});

test("without an answer the strip keeps the camera until a Stop is confirmed", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await camera.answer(PROXY_FAULT);
  await expect(menu(page)).toContainText("Outcome unknown");
  await expect(menu(page)).toContainText("The camera may still turn.");
  await page.waitForTimeout(3_000);
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn: Aim at map point");
  await stopButton(page).click();
  await expect(strip(page)).toHaveCount(0);
});

test("an aim at a track has its Stop, and its refusal outlives the closed page", async ({ page, open, api, scene }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await track(page).locator("summary").click();
  await track(page).getByRole("button", { name: /Aim camera/ }).click();
  await expect(strip(page)).toContainText("Running: Aim at Canada Goose");
  await expect(stopButton(page)).toBeInViewport({ ratio: 1 });
  await camera.answer(DISARMED);
  await expect(track(page)).toContainText("The camera is disarmed. Arm it first.");
  await expect(strip(page)).toHaveCount(0);

  await track(page).getByRole("button", { name: /Aim camera/ }).click();
  await expect(strip(page)).toContainText("Running: Aim at Canada Goose");
  await goTo(page, "/review");
  await expect(track(page)).toHaveCount(0);
  await camera.answer(DISARMED);
  await expect(strip(page)).toContainText("Not done: Aim at Canada Goose. The camera is disarmed. Arm it first.");
});

test("a click into the picture has its Stop; the one it replaced does not speak for it", async ({ page, open, api, scene }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await track(page).locator("summary").click();
  await track(page).getByRole("button", { name: /Aim camera/ }).click();
  await camera.answer(COMPLETED);
  await expect(liveView(page).locator(".is-clickable")).toBeVisible();
  await expect(strip(page)).toHaveCount(0);
  const picture = liveView(page).locator(".effector-live-view-frame");
  await picture.click();
  await expect(strip(page)).toContainText("Running: Center a point of the picture");
  await expect(liveView(page)).toContainText("Centering…");
  await picture.click();
  await expect.poll(() => camera.waiting.length).toBe(2);
  await camera.answer(SUPERSEDED);
  await page.waitForTimeout(2_500);
  await expect(strip(page)).toContainText("Running: Center a point of the picture");
  await expect(liveView(page)).toContainText("Centering…");
  await stopButton(page).click();
  await camera.answer(STOPPED);
  await expect(liveView(page)).toContainText("Stopped.");
  await expect(strip(page)).toHaveCount(0);
});

// The server's own final Stop may be what failed.
for (const failureClass of ["timeout", "unreachable", "command_refused", "camera_busy", "SomeNewError"]) {
  test(`after the camera fault ${failureClass} the camera keeps its Stop until one is confirmed`, async ({ page, open, api, scene, map }) => {
    const camera = serveCamera(api, scene);
    await open("/cop");
    await openMenuAt(page, map, 0.4, 0.35);
    await aimHere(page).click();
    await camera.answer({ status: 409, json: { status: "FAILED", failure_class: failureClass } });
    await expect(menu(page)).toContainText(/Outcome unknown: .+\. The camera may still turn\./);
    await page.waitForTimeout(3_000);
    await expect(strip(page)).toContainText("Outcome unknown, it may still turn: Aim at map point");
    await stopButton(page).click();
    await expect(strip(page)).toHaveCount(0);
  });
}

test("a fault of an alert's camera action keeps the Stop too", async ({ page, open, api, scene }) => {
  serveCamera(api, scene);
  const offer = {
    action: "point_camera", destination: "camera", label: "Point to where it was heard", target_id: "cam-1", target_name: "cam-1",
    available: true, failure_class: null, reason: null, aimed_at: null,
  };
  const row = {
    id: "act-1", alert_id: "alert-open", action: "point_camera", destination: "camera", target_id: "cam-1", requested_ns: 1, finished_ns: 2,
    status: "FAILED", execution_id: "x", failure_class: "unreachable", detail: null, result_refs: [], aimed_at: null,
    reason: "The camera cannot be reached on the network.", recorded: true, running: false,
  };
  api.override("GET /api/v1/alerts/:id/actions", { json: { alert_id: "alert-open", actions: [offer], history: [] } });
  api.override("POST /api/v1/alerts/:id/actions", { status: 409, json: row });
  await open("/cop");
  const alert = page.locator("#cop-alert-alert-open");
  await alert.getByRole("button", { name: "Actions" }).click();
  await alert.getByRole("button", { name: /^Point to where it was heard/ }).click();
  await expect(alert).toContainText("The camera cannot be reached on the network.");
  await page.waitForTimeout(3_000);
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn: Point to where it was heard");
  await stopButton(page).click();
  await expect(strip(page)).toHaveCount(0);
});

/** Cameras that follow a track, next to cam-1, which rests. */
function addFollowingCameras(scene, ids) {
  const [camera] = scene.nodes;
  const follow = {
    active: true, track_id: "trk-1", label: "Coyote", alert_id: "alert-open", started_ns: 1, until_ns: 2, ended_ns: null, ended_reason: null, ended_reason_text: null,
  };
  for (const id of ids) scene.nodes.push({ ...structuredClone(camera), id, ptz_status: { ...camera.ptz_status, follow } });
}

test("Stop all leaves out a camera that has only a refusal", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  const following = ["cam-2", "cam-3", "cam-4", "cam-5"];
  addFollowingCameras(scene, following);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await expect(strip(page).getByRole("button", { name: "Stop all 5 cameras" })).toBeVisible();
  await menu(page).getByRole("button", { name: "Close context menu" }).click();
  await camera.answer(DISARMED);
  await expect(strip(page)).toContainText("Not done: Aim at map point");
  await strip(page).getByRole("button", { name: "Stop all 4 cameras" }).click();
  await expect.poll(() => new Set(api.requestsTo(STOP).map(({ params }) => params.id)).size).toBe(4);
  expect(api.requestsTo(STOP).map(({ params }) => params.id)).not.toContain("cam-1");
});

test("a strip of many cameras leaves the camera buttons of a map menu in reach", async ({ page, open, api, scene, map }) => {
  serveCamera(api, scene);
  addFollowingCameras(scene, ["cam-2", "cam-3", "cam-4", "cam-5", "cam-6", "cam-7", "cam-8"]);
  await open("/cop");
  await expect(strip(page).getByRole("button", { name: "Stop all 7 cameras" })).toBeInViewport({ ratio: 1 });
  await openMenuAt(page, map, 0.4, 0.35);
  const buttons = menu(page).locator(".map-context-effector-list button");
  await expect(buttons).toHaveCount(8);
  for (const button of await buttons.all()) await button.click({ trial: true, timeout: 5_000 });
  const last = strip(page).getByRole("button", { name: "Stop cam-8", exact: true });
  await last.scrollIntoViewIfNeeded();
  await last.click({ trial: true });
  await expect(strip(page).getByRole("button", { name: "Stop all 7 cameras" })).toBeInViewport({ ratio: 1 });
});

test("an aim above the safe top is told and over, because the camera rests", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await camera.answer({ status: 409, json: { status: "FAILED", failure_class: "target_above_safe_top" } });
  await expect(menu(page)).toContainText("It went as far up as it can.");
  await expect(strip(page)).toHaveCount(0);
});

test("Stop of a camera that was removed says so once and is not repeated", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.4, 0.35);
  await aimHere(page).click();
  await camera.answer(PROXY_FAULT);
  await expect(strip(page)).toContainText("Outcome unknown, it may still turn");
  api.override(STOP, { status: 409, json: { status: "FAILED", failure_class: "not_found" } });
  await stopButton(page).click();
  await expect(strip(page)).toContainText("The camera is no longer there.");
  await expect(strip(page)).not.toContainText("Stop not confirmed");
  await expect(strip(page)).toHaveCount(0);
  await page.waitForTimeout(3_000);
  expect(api.requestsTo(STOP)).toHaveLength(1);
});

test("Stop all includes a camera that something else moves, as its refusal says", async ({ page, open, api, scene, map }) => {
  const camera = serveCamera(api, scene);
  addFollowingCameras(scene, ["cam-2", "cam-3", "cam-4", "cam-5"]); // With five lines "Stop all" shows.
  await open("/cop");
  for (const failureClass of ["held_by_calibration", "held_by_follow", "held_by_manual"]) {
    await openMenuAt(page, map, 0.4, 0.35);
    await aimHere(page).click();
    await expect(strip(page)).toContainText("Running: Aim at map point");
    await menu(page).getByRole("button", { name: "Close context menu" }).click();
    await camera.answer({ status: 409, json: { status: "REJECTED", failure_class: failureClass } });
    await expect(strip(page)).toContainText("Not done: Aim at map point");
    // Longer than the line of the ended request stays.
    await page.waitForTimeout(2_500);
    await expect(strip(page), failureClass).toContainText("Not done: Aim at map point");
    await expect(strip(page).getByRole("button", { name: "Stop all 5 cameras" }), failureClass).toBeVisible();
  }
  await strip(page).getByRole("button", { name: "Stop all 5 cameras" }).click();
  await expect.poll(() => new Set(api.requestsTo(STOP).map(({ params }) => params.id))).toEqual(new Set(["cam-1", "cam-2", "cam-3", "cam-4", "cam-5"]));
});

for (const [width, height] of [[1280, 720], [1024, 768], [1440, 900]]) {
  for (const count of [4, 8]) {
    test(`the menu of a map point keeps clear of ${count} moving cameras at ${width}x${height}`, async ({ page, open, api, scene, map }) => {
      await page.setViewportSize({ width, height });
      serveCamera(api, scene);
      // Long names wrap, which makes the lines high.
      addFollowingCameras(scene, Array.from({ length: count }, (_, index) => `camera-at-the-far-end-of-the-old-orchard-by-the-creek-${index + 1}`));
      await open("/cop");
      await expect(strip(page)).toBeVisible();
      for (const y of [0.35, 0.5]) {
        await openMenuAt(page, map, 0.45, y);
        const buttons = menu(page).locator(".map-context-effector-list button");
        await expect(buttons).toHaveCount(count + 1);
        for (const button of [...await buttons.all(), menu(page).getByRole("button", { name: "Close context menu" })]) {
          await button.click({ trial: true, timeout: 5_000 });
        }
        await menu(page).getByRole("button", { name: "Close context menu" }).click();
      }
    });
  }
}

test("an open menu makes room when the strip appears", async ({ page, open, api, scene, map }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  serveCamera(api, scene);
  await open("/cop");
  await openMenuAt(page, map, 0.45, 0.6);
  await aimHere(page).click();
  await expect(strip(page)).toBeVisible();
  const gap = async () => {
    const [menuBox, stripBox] = [await menu(page).boundingBox(), await strip(page).boundingBox()];
    return stripBox.y - (menuBox.y + menuBox.height);
  };
  await expect.poll(gap).toBeGreaterThanOrEqual(0);
});
