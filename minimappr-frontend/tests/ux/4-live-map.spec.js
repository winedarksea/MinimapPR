// The live map as the review of the merged build found it: one colour per node health, room for the
// calls beside open alerts, nothing over the buttons of the map, and words without jargon.
const { expect, test } = require("./support/harness");
const { panelButton, showPanel, switcher } = require("./support/live-map-panels");
const { secondsAgoNs } = require("./support/scene");

const alertCard = (page) => page.locator("#cop-alert-alert-open");
const callRows = (page) => page.locator("[id^='cop-detection-'] > summary");

/** How many pixels of the element's height are on screen and not cut off by a scrolling ancestor. */
const shownPart = (locator) =>
  locator.evaluate((element) => {
    const box = element.getBoundingClientRect();
    let [top, bottom] = [Math.max(0, box.top), Math.min(innerHeight, box.bottom)];
    for (let parent = element.parentElement; parent; parent = parent.parentElement) {
      if (getComputedStyle(parent).overflowY === "visible") continue;
      const clip = parent.getBoundingClientRect();
      [top, bottom] = [Math.max(top, clip.top), Math.min(bottom, clip.bottom)];
    }
    return Math.max(0, bottom - top) / box.height;
  });

/** What lies over the element at its center and near its four corners. */
const coveredBy = (locator) =>
  locator.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const inset = 5;
    const xs = [box.left + inset, box.left + box.width / 2, box.right - inset];
    const ys = [box.top + inset, box.top + box.height / 2, box.bottom - inset];
    return [[0, 0], [2, 0], [1, 1], [0, 2], [2, 2]].flatMap(([x, y]) => {
      const top = document.elementFromPoint(xs[x], ys[y]);
      return top && (element.contains(top) || top.contains(element)) ? [] : [top?.className || String(top)];
    });
  });

function withOpenAlerts(scene, count) {
  const [first] = scene.alerts;
  for (let index = scene.alerts.filter((alert) => ["sent", "action_failed"].includes(alert.status)).length; index < count; index += 1) {
    scene.alerts.push({ ...structuredClone(first), id: `alert-more-${index}`, timestamp_ns: secondsAgoNs(600 + index) });
  }
}

/** A camera that somebody else moves: its Stop is in the strip once the actions of an alert were loaded. */
function withMovingCamera(api) {
  const aimedAt = {
    basis: "where_heard", label: "American Robin", track_id: null, position_m: [10, 0, 2], heard_from_node_id: null,
    bearing_deg: null, heard_ns: secondsAgoNs(600), age_seconds: 600,
  };
  const camera = { action: "point_camera", destination: "camera", target_id: "cam-1", aimed_at: aimedAt, failure_class: null, reason: null };
  api.override("GET /api/v1/alerts/:id/actions", { json: {
    alert_id: "alert-open",
    actions: [{ ...camera, label: "Point to where it was heard", target_name: "Barn camera", available: true }],
    history: [{ ...camera, id: "act-2", alert_id: "alert-open", requested_ns: secondsAgoNs(4), finished_ns: null,
      status: "UNFINISHED", execution_id: "x", detail: null, result_refs: [], recorded: true, running: true }],
  } });
}
const stopButton = (page) => page.getByRole("region", { name: "Moving cameras" }).getByRole("button", { name: "Stop Barn camera", exact: true });
async function showMovingCamera(page) {
  await showPanel(page, "Alerts");
  const actions = alertCard(page).getByRole("button", { name: "Actions" });
  await actions.click();
  await expect(stopButton(page)).toBeVisible();
  await actions.click();
}

test("map, legend and panel give each node health the same colour, and each its own symbol", async ({ page, open, scene }) => {
  const [node] = scene.nodes;
  scene.nodes = [node];
  await open("/cop");
  await page.getByRole("button", { name: "Overlay legend" }).click();
  const marker = page.locator(".mmpr-map-icon-node rect");
  const chip = page.locator(".node-health-group > .health-chip");
  const colours = new Map();
  // Colour alone is lost on people who do not see red apart from amber.
  const symbols = new Map();
  const symbolOf = (locator, part) => locator.evaluate((element, part) => getComputedStyle(element, part).maskImage, part);
  for (const [health, text] of [
    ["online", "online"], ["degraded", "degraded"], ["offline", "offline"], ["bit_fail", "self-test failed"], ["asleep", "unknown"],
  ]) {
    node.health_status = health;
    await expect(chip).toHaveText(text, { timeout: 15_000 });
    const legendItem = page.locator(".legend-item", { has: page.getByText(new RegExp(`^${text}$`, "i")) });
    const legendColour = await legendItem.locator(".legend-shape-node").evaluate((shape) => getComputedStyle(shape).borderTopColor);
    await expect.poll(() => marker.evaluate((rect) => getComputedStyle(rect).stroke), health).toBe(legendColour);
    const chipColour = await chip.evaluate((element) => getComputedStyle(element).getPropertyValue("--node-health-color"));
    const legendSource = await legendItem.locator(".legend-shape-node").evaluate((shape) => getComputedStyle(shape).getPropertyValue("--node-health-color"));
    expect(chipColour, health).toBe(legendSource);
    colours.set(health, legendColour);
    const symbol = await symbolOf(legendItem.locator(".legend-shape-node"), "::after");
    expect(symbol, health).toContain("data:image/svg+xml");
    expect(await symbolOf(page.locator(".mmpr-map-icon-node .node-health-symbol"), null), health).toBe(symbol);
    expect(await symbolOf(chip, "::before"), health).toBe(symbol);
    symbols.set(health, symbol);
  }
  expect(new Set(colours.values()).size).toBe(colours.size);
  expect(new Set(symbols.values()).size).toBe(symbols.size);
});

for (const viewport of [{ width: 1440, height: 900 }, { width: 1280, height: 720 }]) {
  for (const alertCount of [3, 12]) {
    for (const hasMovingCamera of [false, true]) {
      const camera = hasMovingCamera ? " and a moving camera" : "";
      test(`${viewport.width} × ${viewport.height} shows four calls and the first alert beside ${alertCount} alerts${camera}`, async ({ page, open, scene, api }) => {
        withOpenAlerts(scene, alertCount);
        if (hasMovingCamera) withMovingCamera(api);
        await page.setViewportSize(viewport);
        await open("/cop");
        await expect(callRows(page).nth(3)).toBeAttached();
        if (hasMovingCamera) await showMovingCamera(page);
        for (let index = 0; index < 4; index += 1) {
          expect(await shownPart(callRows(page).nth(index)), `call ${index}`).toBeGreaterThan(0.97);
        }
        const firstAlert = page.locator(".alert-card").first();
        const parts = ["Acknowledge", "Dismiss", "Actions"].map((name) => firstAlert.getByRole("button", { name }));
        for (const part of [firstAlert.locator(".alert-card-title"), ...parts]) {
          expect(await shownPart(part), String(part)).toBeGreaterThan(0.97);
        }
        await expect(page.locator(".alert-card")).toHaveCount(alertCount);
        await page.locator(".alert-card").last().scrollIntoViewIfNeeded();
        expect(await shownPart(callRows(page).nth(3))).toBeGreaterThan(0.97);
      });
    }
  }
}

for (const [width, height] of [[390, 844], [768, 1024], [1280, 720], [1440, 900], [1920, 1080]]) {
  test(`${width} × ${height}: nothing covers zoom, Stop or the notice of the map's source`, async ({ page, open, api, scene }) => {
    withOpenAlerts(scene, 12);
    withMovingCamera(api);
    await page.setViewportSize({ width, height });
    await open("/cop");
    await expect(alertCard(page)).toBeAttached();
    await showMovingCamera(page);
    await showPanel(page, "Map");
    const parts = {
      "zoom in": page.locator(".maplibregl-ctrl-zoom-in"), "zoom out": page.locator(".maplibregl-ctrl-zoom-out"),
      Stop: stopButton(page), notice: page.locator(".maplibregl-ctrl-attrib"),
    };
    const expectAllInTheOpen = async (when) => {
      for (const [name, part] of Object.entries(parts)) expect(await coveredBy(part), `${name}, ${when}`).toEqual([]);
    };
    await expectAllInTheOpen("nothing open");
    const isPhone = await switcher(page).isVisible();
    // On a phone an open panel takes the map, and its button gives it back.
    if (!isPhone) {
      for (const name of ["Overlay legend", "Map layers"]) {
        await page.getByRole("button", { name }).click();
        await expectAllInTheOpen(`${name} open`);
        await page.getByRole("button", { name }).click();
      }
      await callRows(page).first().click();
      await expectAllInTheOpen("a call selected");
    }
  });
}

test("the zoom buttons show on the dark map", async ({ page, open }) => {
  await page.addInitScript(() => localStorage.setItem("mmp.theme", "dark"));
  await open("/cop");
  const filter = await page.locator(".maplibregl-ctrl-zoom-in .maplibregl-ctrl-icon").evaluate((icon) => getComputedStyle(icon).filter);
  expect(filter).toBe("invert(1)");
});

test("the live map speaks of sounds and calls, without jargon", async ({ page, open, scene }) => {
  scene.nodes[0].audio_debug = { ...scene.nodes[0].audio_debug, status: "no_audio" };
  await open("/cop");
  for (const name of ["Overlay legend", "Map layers"]) await page.getByRole("button", { name }).click();
  await page.getByRole("button", { name: scene.nodes[0].id, exact: true }).click();
  await expect(page.getByLabel("Selected entity inspector")).toContainText("No audio received");
  await callRows(page).first().click();
  const text = await page.locator("body").innerText();
  for (const word of [/\bCOP\b/i, /\bCFM\b/, /\bAck\b/, /\b(birds?|animals?|species)\b/i, /unlocalized/i, /Audio offline/i, /⤢/]) expect(text).not.toMatch(word);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(panelButton(page, "Sounds")).toBeVisible();
});

test("1440 × 900 with a selected track shows the first alert's buttons and more than one call", async ({ page, open, scene }) => {
  withOpenAlerts(scene, 3);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open("/cop");
  await expect(callRows(page).nth(3)).toBeAttached();
  await page.locator("[id^='cop-track-']").first().click();
  await expect(page.locator(".selected-item")).toBeVisible();
  const firstAlert = page.locator(".alert-card").first();
  for (const name of ["Acknowledge", "Dismiss", "Actions"]) {
    expect(await shownPart(firstAlert.getByRole("button", { name })), name).toBeGreaterThan(0.97);
  }
  for (const index of [0, 1]) expect(await shownPart(callRows(page).nth(index)), `call ${index}`).toBeGreaterThan(0.97);
  for (const button of await page.locator(".selected-item-actions").first().locator("button, a").all()) {
    expect(await shownPart(button), "action of the selected track").toBeGreaterThan(0.97);
  }
});

test("the keyboard goes on to the next alert once one was handled, and at the end to the heading", async ({ page, open, scene }) => {
  withOpenAlerts(scene, 3);
  await open("/cop");
  const cards = page.locator(".alert-card");
  await expect(cards).toHaveCount(3);
  const ids = await cards.evaluateAll((all) => all.map((card) => card.id));
  const button = (id, name) => page.locator(`#${id}`).getByRole("button", { name });
  await button(ids[1], "Dismiss").focus();
  await page.keyboard.press("Enter");
  await expect(cards).toHaveCount(2);
  await expect(button(ids[2], "Dismiss")).toBeFocused();
  await button(ids[2], "Acknowledge").focus();
  await page.keyboard.press("Enter");
  await expect(cards).toHaveCount(1);
  await expect(button(ids[0], "Acknowledge")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(cards).toHaveCount(0);
  await expect(page.locator(".workspace-drawer[aria-label='Alerts'] .workspace-drawer-header")).toBeFocused();
});

test("the menu of a map point lists every camera that has a place", async ({ page, open, scene }) => {
  for (let number = 1; number <= 6; number += 1) {
    const camera = structuredClone(scene.nodes[0]);
    scene.nodes.push({ ...camera, id: `cam-${number}`, capabilities: ["ptz_camera"], ptz_status: { state: "idle", armed: true } });
  }
  await open("/cop");
  await page.locator("#mmp-map").click({ button: "right", position: { x: 700, y: 500 } });
  const menu = page.locator(".map-context-menu");
  await expect(menu).toContainText("Aim a camera here: 6, nearest first");
  for (let number = 1; number <= 6; number += 1) {
    const camera = menu.getByRole("button", { name: `cam-${number}` });
    await camera.scrollIntoViewIfNeeded();
    expect(await coveredBy(camera), `cam-${number}`).toEqual([]);
  }
});

test("the server says whether a camera is in contact, and a camera can be deleted in Settings all the same", async ({ page, open, scene, api }) => {
  const [sensor] = scene.nodes;
  const camera = {
    ...structuredClone(sensor), id: "cam-1", capabilities: ["ptz_camera"], health_status: "degraded",
    last_seen_ns: secondsAgoNs(20), audio_debug: null, ptz_status: { state: "error", armed: true, last_seen_ns: secondsAgoNs(20) },
  };
  // Its camera answers, its sensors do not: the last contact is that of the sensors.
  Object.assign(sensor, {
    id: "both", capabilities: ["audio", "ptz_camera"], health_status: "offline", last_seen_ns: secondsAgoNs(7200),
    ptz_status: { state: "idle", armed: true, last_seen_ns: secondsAgoNs(4) },
  });
  scene.nodes = [sensor, camera];
  api.override("DELETE /api/v1/nodes/:id", { json: { ok: true, node_id: "cam-1" } });
  await open("/cop");
  const groups = page.locator(".node-health-group");
  await expect(groups.filter({ hasText: "both" })).toContainText("offline");
  await expect(groups.filter({ hasText: "both" })).toContainText("last contact 2 h ago");
  await expect(groups.filter({ hasText: "cam-1" }).locator(".health-chip")).toHaveText("degraded");
  await expect(page.locator('[data-warning="NoSensorOnline"]')).toBeVisible();
  await open("/settings/nodes");
  await expect(page.locator("tr", { hasText: "both" }).getByRole("button", { name: /^Delete/ })).toBeVisible();
  const row = page.locator("tr", { hasText: "cam-1" });
  const ask = row.getByRole("button", { name: "Delete camera cam-1" });
  const cancel = row.getByRole("button", { name: "Cancel" });
  await ask.click();
  await expect(row).toContainText("Stop and remove the camera cam-1 and its records?");
  // The question follows what the camera does while it is open.
  camera.health_status = "offline";
  await expect(row).toContainText("Delete the camera cam-1 and its records?", { timeout: 15_000 });
  camera.ptz_status.state = "slewing";
  await expect(row).toContainText("Stop and remove the camera cam-1 and its records?", { timeout: 15_000 });
  await cancel.click();
  await ask.click();
  await row.getByRole("button", { name: "Confirm delete" }).click();
  await expect.poll(() => api.requestsTo("DELETE /api/v1/nodes/:id").map(({ params }) => params.id)).toEqual(["cam-1"]);
});

test("a node with sensors that is in contact is not offered for deletion", async ({ page, open, scene }) => {
  const sensor = { ...scene.nodes[0], id: "sensor-1", health_status: "online" };
  scene.nodes = [sensor];
  await open("/settings/nodes");
  const row = page.locator("tr", { hasText: "sensor-1" });
  await expect(row.getByRole("link", { name: "Configure" })).toBeVisible();
  await expect(row.getByRole("button", { name: /^Delete/ })).toHaveCount(0);
  // A failed self-test does not say whether the node is in contact; the server does.
  Object.assign(sensor, { health_status: "bit_fail", in_contact: true });
  await expect(row).toContainText("self-test failed", { timeout: 15_000 });
  await expect(row.getByRole("button", { name: /^Delete/ })).toHaveCount(0);
  sensor.in_contact = false;
  await expect(row.getByRole("button", { name: /^Delete/ })).toBeVisible({ timeout: 15_000 });
});

test("the alerts' badge says that it counts open ones where others are listed too", async ({ page, open }) => {
  await open("/cop");
  const badge = page.getByTitle("Open alerts of critical or high severity");
  await expect(badge).toHaveText(/^\d+ critical or high$/);
  await page.getByLabel("Which alerts to show").selectOption("All");
  await expect(badge).toHaveText(/^\d+ open critical or high$/);
  await page.setViewportSize({ width: 390, height: 844 });
  await showPanel(page, "Alerts");
  const [choice, count] = [await page.getByLabel("Which alerts to show").boundingBox(), await badge.boundingBox()];
  expect(count.y, "beside the choice").toBeLessThan(choice.y + choice.height);
});

for (const viewport of [{ width: 960, height: 600 }, { width: 911, height: 512 }]) {
  test(`${viewport.width} × ${viewport.height} (150 % zoom) shows the first alert's buttons and a call`, async ({ page, open, scene }) => {
    withOpenAlerts(scene, 3);
    await page.setViewportSize(viewport);
    await open("/cop");
    await expect(callRows(page).first()).toBeAttached();
    for (const name of ["Acknowledge", "Dismiss"]) {
      expect(await shownPart(page.locator(".alert-card").first().getByRole("button", { name })), name).toBeGreaterThan(0.97);
    }
    expect(await shownPart(callRows(page).first()), "the first call").toBeGreaterThan(0.97);
  });
}
