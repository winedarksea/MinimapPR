// What the specs of the phone layout share: fingers, what covers what, and moving cameras.
const { expect } = require("@playwright/test");
const { panelButton } = require("./live-map-panels");
const { secondsAgoNs } = require("./scene");

const PANELS = ["Map", "Birds & calls", "Alerts", "Nodes"];
const LEAST_TARGET_PX = 44;
const BUSY = { status: 503, json: { detail: "database busy" } };
const PHONE = { width: 390, height: 844 };
const WITH_KEYBOARD = { width: 390, height: 420 };
const SMALL_PHONE = { width: 320, height: 640 };
const ON_ITS_SIDE = { width: 640, height: 360 };

const selectedItem = (page) => page.getByLabel("Selected entity inspector");
const row = (page, kind, id) => page.locator(`#cop-${kind}-${id}`);
const strips = (page) => page.locator(".page-strips");

async function show(page, name) {
  await panelButton(page, name).tap();
  await expect(panelButton(page, name)).toHaveAttribute("aria-current", "true");
}

/** What a finger at the middle and near each corner of the element would touch is the element. */
const isUncovered = (locator) =>
  locator.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const inset = 6;
    return [
      [box.x + box.width / 2, box.y + box.height / 2], [box.left + inset, box.top + inset], [box.right - inset, box.top + inset],
      [box.left + inset, box.bottom - inset], [box.right - inset, box.bottom - inset],
    ].every(([x, y]) => {
      const hit = document.elementFromPoint(x, y);
      return hit && (element.contains(hit) || hit.contains(element) && getComputedStyle(element).borderRadius !== "0px");
    });
  });
const expectReachable = async (locator) => {
  // Not 1: where it is scrolled into view, up to a pixel at each edge can lie behind the end of a list.
  await expect(locator).toBeInViewport({ ratio: 0.95 });
  await expect.poll(() => isUncovered(locator)).toBe(true);
};

const smallTargets = (locator) =>
  locator.evaluateAll((elements, least) => elements
    .map((element) => ({ text: element.textContent.trim().slice(0, 40), box: element.getBoundingClientRect() }))
    .filter(({ box }) => box.width > 0 && (box.width < least - 0.5 || box.height < least - 0.5))
    .map(({ text, box }) => `${text}: ${Math.round(box.width)} × ${Math.round(box.height)}`), LEAST_TARGET_PX);

/** `count` cameras that follow a track, as another browser started it; `ids` in place of "cam-1" and so on. */
function serveFollowingCameras(api, scene, count, ids = []) {
  for (let number = 1; number <= count; number += 1) {
    const camera = { ...structuredClone(scene.nodes[0]), id: ids[number - 1] ?? `cam-${number}` };
    camera.capabilities = [...camera.capabilities, "ptz_camera"];
    const follow = {
      active: true, track_id: "trk-1", label: "Coyote", alert_id: "alert-open", started_ns: secondsAgoNs(30),
      until_ns: secondsAgoNs(-270), ended_ns: null, ended_reason: null, ended_reason_text: null,
    };
    camera.ptz_status = { state: "idle", armed: true, pan_deg: 1, tilt_deg: 2, follow };
    scene.nodes.push(camera);
  }
  api.override("POST /api/v1/nodes/:id/effector/stop", { json: { status: "COMPLETED" } });
}

/** The clip never arrives, so the player stays, with its Stop. */
const holdClips = (api) => api.override("GET /api/v1/detections/:id/audio", { ...BUSY, delayMs: 120_000 });

const followingCameras = (count) => Array.from({ length: count }, (_, index) => `cam-${index + 1}`);

/** The Stop of a moving camera; without a name that of the player. */
const stopOf = (page, camera) =>
  camera
    ? page.getByRole("button", { name: `Stop ${camera}`, exact: true })
    : page.getByRole("region", { name: "Player" }).getByRole("button", { name: "Stop" });

/** Selects a call and plays its clip. */
async function startPlayer(page) {
  await show(page, "Birds & calls");
  const call = row(page, "detection", "call-0");
  await call.locator("summary").first().tap();
  const play = call.getByTitle("Play detection audio");
  await play.scrollIntoViewIfNeeded();
  await play.tap();
  await expect(stopOf(page)).toBeVisible();
}

/** Opens a call in the audio drawer. */
async function analyze(page) {
  await show(page, "Birds & calls");
  const call = row(page, "detection", "call-0");
  if ((await call.getAttribute("open")) === null) await call.locator("summary").first().tap();
  await call.getByRole("button", { name: "Open clip" }).tap();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expect(drawer).toBeVisible();
  return drawer;
}

module.exports = {
  BUSY, ON_ITS_SIDE, PANELS, PHONE, SMALL_PHONE, WITH_KEYBOARD, analyze, expectReachable, followingCameras, holdClips, isUncovered,
  row, selectedItem, serveFollowingCameras, show, smallTargets, startPlayer, stopOf, strips,
};
