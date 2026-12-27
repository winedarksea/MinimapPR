// The main UI on a phone: one panel of the live map at a time, nothing wider than the screen,
// Stop and the warnings always in reach, and nothing lost on the way.
const { expect, test } = require("./support/harness");
const { panelButton, switcher } = require("./support/live-map-panels");
const { secondsAgoNs } = require("./support/scene");
const { button, editor, geoAt, points, serveZones, waitForStillMap, zonesSection } = require("./support/zones-page");

const PANELS = ["Map", "Birds & calls", "Alerts", "Nodes"];
const LAYOUT_KEY = "mmp.workspace.v1";
const LEAST_TARGET_PX = 44;
/** Two taps on one place within this time zoom the map. */
const DOUBLE_TAP_MS = 600;
const BUSY = { status: 503, json: { detail: "database busy" } };
const PHONE = { width: 390, height: 844 };
const WITH_KEYBOARD = { width: 390, height: 420 };
const ON_ITS_SIDE = { width: 640, height: 360 };

const selectedItem = (page) => page.getByLabel("Selected entity inspector");
const row = (page, kind, id) => page.locator(`#cop-${kind}-${id}`);
const mapBox = (page) => page.locator("#mmp-map").boundingBox();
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
  // Not 1: a part of a pixel can lie behind the edge of a list.
  await expect(locator).toBeInViewport({ ratio: 0.98 });
  await expect.poll(() => isUncovered(locator)).toBe(true);
};

/** Everything that reaches past the right edge, or scrolls sideways, except the Daily matrix. */
const sidewaysOverflow = (page) =>
  page.evaluate(() => {
    const found = [];
    if (document.documentElement.scrollWidth > innerWidth) found.push("the page");
    for (const element of document.querySelectorAll("body *")) {
      if (element.closest(".daily-card, #mmp-map, .maplibregl-map, svg")) continue;
      const style = getComputedStyle(element);
      if (style.display === "none" || style.visibility === "hidden") continue;
      const box = element.getBoundingClientRect();
      if (box.width === 0 || box.height === 0) continue;
      const name = `${element.tagName.toLowerCase()}.${element.className}`;
      if (["auto", "scroll"].includes(style.overflowX) && element.scrollWidth > element.clientWidth + 1) found.push(`${name} scrolls`);
      if (box.right > innerWidth + 1 || box.left < -1) found.push(`${name} at ${Math.round(box.left)}-${Math.round(box.right)}`);
    }
    return found;
  });

const smallTargets = (locator) =>
  locator.evaluateAll((elements, least) => elements
    .map((element) => ({ text: element.textContent.trim().slice(0, 40), box: element.getBoundingClientRect() }))
    .filter(({ box }) => box.width > 0 && (box.width < least - 0.5 || box.height < least - 0.5))
    .map(({ text, box }) => `${text}: ${Math.round(box.width)} × ${Math.round(box.height)}`), LEAST_TARGET_PX);

/** `count` cameras that follow a track, as another browser started it. */
function serveFollowingCameras(api, scene, count) {
  for (let number = 1; number <= count; number += 1) {
    const camera = { ...structuredClone(scene.nodes[0]), id: `cam-${number}` };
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
/** Pixels between a call and the middle of the part of the map that shows. */
const distanceFromMapCenter = (page, call) =>
  page.evaluate(({ lat, lon }) => {
    const map = globalThis.__uxMaps.at(-1);
    const box = map.getContainer().getBoundingClientRect();
    const at = map.project([lon, lat]);
    return Math.hypot(at.x - box.width / 2, at.y - box.height / 2);
  }, call.position_geo);

/** The clip never arrives, so the player stays, with its Stop. */
const holdClips = (api) => api.override("GET /api/v1/detections/:id/audio", { ...BUSY, delayMs: 120_000 });

test.use({ hasTouch: true, isMobile: true, viewport: PHONE });

for (const width of [320, 390, 600, 819]) {
  test(`nothing is wider than a ${width} px window`, async ({ page, open }) => {
    test.setTimeout(180_000);
    await page.setViewportSize({ width, height: 844 });
    await open("/cop");
    for (const name of PANELS) {
      await show(page, name);
      expect(await sidewaysOverflow(page), name).toEqual([]);
    }
    for (const [address, ready] of [
      ["/review", ".detection-review-actions"], ["/analysis/daily", ".daily-cell"], ["/analysis/labels", ".labels-table"],
      ["/analysis/labels/American%20Robin", ".label-recent-table"], ["/analysis/heatmap", ".heatmap-map-wrap"],
      ["/analysis/calls?label=American%20Robin", ".label-recent-table"],
    ]) {
      await open(address);
      await expect(page.locator(ready).first()).toBeVisible();
      await expect.poll(() => sidewaysOverflow(page), { message: address }).toEqual([]);
      await expect(switcher(page)).toHaveCount(0);
    }
  });
}

test("one panel shows at a time, and the switcher tells which", async ({ page, open }) => {
  await open("/cop");
  const contents = {
    Map: page.locator("#mmp-map"),
    "Birds & calls": page.getByRole("region", { name: "Detections", exact: true }),
    Alerts: page.getByRole("region", { name: "Alerts", exact: true }),
    Nodes: page.getByRole("region", { name: "Nodes", exact: true }),
  };
  await expect(panelButton(page, "Map")).toHaveAttribute("aria-current", "true");
  await expect(panelButton(page, "Alerts")).toHaveAccessibleName(/^Alerts \d+$/);
  for (const name of [...PANELS, "Map"]) {
    await show(page, name);
    await expect(switcher(page).locator("[aria-current]")).toHaveCount(1);
    for (const [other, content] of Object.entries(contents)) await expect(content).toBeVisible({ visible: other === name });
  }
  await show(page, "Birds & calls");
  await expect(page.getByLabel("Heard nearby")).toBeVisible();
});

test("a change of panel keeps the selection, the open row and the place of the map", async ({ page, open }) => {
  await open("/cop");
  await waitForStillMap(page);
  const camera = () => page.evaluate(() => {
    const map = globalThis.__uxMaps.at(-1);
    return { lat: map.getCenter().lat.toFixed(6), lon: map.getCenter().lng.toFixed(6), zoom: map.getZoom(), maps: globalThis.__uxMaps.length };
  });
  await show(page, "Birds & calls");
  await row(page, "detection", "call-2").locator("summary").first().tap();
  await waitForStillMap(page);
  await page.evaluate(() => globalThis.__uxMaps.at(-1).jumpTo({ center: [-88.001, 40.001], zoom: 15.5 }));
  const before = await camera();
  for (const name of [...PANELS, "Birds & calls"]) {
    await show(page, name);
    await expect(selectedItem(page)).toContainText("Song Sparrow");
  }
  await expect(row(page, "detection", "call-2")).toHaveAttribute("open", "");
  await show(page, "Map");
  expect(await camera()).toEqual(before);
});

test("an unsent review draft survives a change of panel", async ({ page, open }) => {
  await open("/cop");
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  const analyze = async () => {
    await show(page, "Birds & calls");
    if ((await row(page, "detection", "call-0").getAttribute("open")) === null) {
      await row(page, "detection", "call-0").locator("summary").first().tap();
    }
    await row(page, "detection", "call-0").getByRole("button", { name: "Analyze" }).tap();
  };
  await analyze();
  await drawer.getByLabel("Notes").fill("two birds");
  await expectReachable(panelButton(page, "Alerts"));
  await show(page, "Alerts");
  await expect(drawer).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Alerts", exact: true })).toBeVisible();
  await analyze();
  await expect(drawer.getByLabel("Notes")).toHaveValue("two birds");
});

test("the details of an item leave the switcher free, on the map and in a list", async ({ page, open, scene }) => {
  // Here and below: each step redraws the map, which takes seconds on a loaded machine.
  test.slow();
  await open("/cop");
  await waitForStillMap(page);
  const nodes = page.locator(".mmpr-map-icon-node");
  await expect(nodes.first()).toBeVisible();
  await nodes.first().tap();
  await expect(selectedItem(page)).toContainText("Selected node");
  await expect(panelButton(page, "Map")).toHaveAttribute("aria-current", "true");
  for (const name of PANELS) await expectReachable(panelButton(page, name));
  expect((await mapBox(page)).height, "a map that is still of use").toBeGreaterThan(200);
  await selectedItem(page).getByTitle("Close inspector").tap();

  await show(page, "Birds & calls");
  await row(page, "detection", "call-0").locator("summary").first().tap();
  await expect(selectedItem(page)).toContainText("American Robin");
  for (const name of PANELS) await expectReachable(panelButton(page, name));
  await expectReachable(row(page, "detection", "call-0").locator("summary").first());
  await selectedItem(page).getByRole("button", { name: "Show on map" }).tap();
  await expect(panelButton(page, "Map")).toHaveAttribute("aria-current", "true");
  await expect(page.locator("#mmp-map")).toBeVisible();
  // In the middle of what is left of the map, not behind the details.
  await expect.poll(() => distanceFromMapCenter(page, scene.detections.find((call) => call.id === "call-0"))).toBeLessThan(5);
  await show(page, "Birds & calls");
  await selectedItem(page).getByTitle("Close inspector").tap();
  await row(page, "detection", "call-2").locator("summary").first().tap();
  await show(page, "Map");
  await expect.poll(() => distanceFromMapCenter(page, scene.detections.find((call) => call.id === "call-2"))).toBeLessThan(5);
});

for (const viewport of [PHONE, { width: 320, height: 640 }, WITH_KEYBOARD, ON_ITS_SIDE]) {
  test(`Stop of the player and of three cameras stays in reach at ${viewport.width} × ${viewport.height}`, async ({
    page, open, api, scene,
  }) => {
    test.slow();
    await page.setViewportSize(viewport);
    serveFollowingCameras(api, scene, 3);
    holdClips(api);
    await open("/cop");
    await show(page, "Birds & calls");
    await row(page, "detection", "call-0").locator("summary").first().tap();
    await row(page, "detection", "call-0").getByTitle("Play detection audio").tap();
    const stopPlayer = page.getByRole("region", { name: "Player" }).getByRole("button", { name: "Stop" });
    for (const name of PANELS) {
      await show(page, name);
      await expectReachable(stopPlayer);
      for (const other of PANELS) await expectReachable(panelButton(page, other));
      for (const camera of ["cam-1", "cam-2", "cam-3"]) {
        const stop = page.getByRole("button", { name: `Stop ${camera}`, exact: true });
        await stop.scrollIntoViewIfNeeded();
        await expectReachable(stop);
      }
    }
    expect(await smallTargets(strips(page).getByRole("button"))).toEqual([]);
    const area = await page.locator(".cop-workspace").boundingBox();
    expect(area.height, "room for the page itself").toBeGreaterThan(viewport.height * (viewport === ON_ITS_SIDE ? 0.3 : 0.2));
  });
}

test("what is tapped to choose or decide is large enough for a finger", async ({ page, open, api }) => {
  api.override("GET /api/v1/alerts/:id/actions", { json: { alert_id: "alert-open", actions: [], history: [] } });
  await open("/cop");
  expect(await smallTargets(switcher(page).getByRole("button"))).toEqual([]);
  expect(await smallTargets(page.getByRole("navigation", { name: "Primary" }).getByRole("link"))).toEqual([]);
  await show(page, "Alerts");
  await page.locator("#cop-alert-alert-open").getByRole("button", { name: "Actions" }).tap();
  expect(await smallTargets(page.locator(".alert-card-actions button, .alert-filter-row button"))).toEqual([]);
  await show(page, "Birds & calls");
  await row(page, "detection", "call-0").locator("summary").first().tap();
  expect(await smallTargets(page.locator(".selected-item-actions :is(a, button), .live-row-actions :is(a, button)"))).toEqual([]);
  await open("/review");
  await expect(page.locator(".detection-review-actions")).toBeVisible();
  expect(await smallTargets(page.locator(".detection-review-actions button"))).toEqual([]);
});

test("the menu of a place on the map opens without a right button", async ({ page, open }) => {
  await open("/cop");
  await waitForStillMap(page);
  const [node] = await page.locator(".mmpr-map-icon-node").evaluateAll((elements) => elements.map((element) => {
    const box = element.getBoundingClientRect();
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  }));
  const [lat, lon] = await geoAt(page, node.x, node.y);
  await page.getByRole("button", { name: "Map point" }).tap();
  // On a node: it is the place that is asked for, not the node.
  await page.touchscreen.tap(node.x, node.y);
  const menu = page.locator(".map-context-menu");
  await expect(menu).toContainText(`${lat.toFixed(5).slice(0, -1)}`);
  await expect(menu).toContainText(`${lon.toFixed(5).slice(0, -1)}`);
  await expect(menu).toBeInViewport({ ratio: 1 });
  await expect(selectedItem(page)).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Map point" })).toHaveAttribute("aria-pressed", "false");
  await menu.getByRole("button", { name: "Close context menu" }).tap();
  // The next tap selects again.
  await page.waitForTimeout(DOUBLE_TAP_MS);
  await page.touchscreen.tap(node.x, node.y);
  await expect(selectedItem(page)).toContainText("Selected node");
});

test("drawing a zone shows the map, and the list of zones afterwards", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await show(page, "Birds & calls");
  const heading = page.getByRole("heading", { name: /Zones/ }).getByRole("button");
  await heading.tap();
  await button(zonesSection(page), "Add zone").tap();
  await expect(editor(page)).toBeVisible();
  await expect(panelButton(page, "Map")).toHaveAttribute("aria-current", "true");
  await waitForStillMap(page);
  const box = await mapBox(page);
  await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
  await expect(points(page)).toHaveCount(1);
  // A look at the alerts keeps the outline.
  await show(page, "Alerts");
  await expect(editor(page)).toBeHidden();
  await show(page, "Map");
  await expect(points(page)).toHaveCount(1);
  await button(editor(page), "Cancel").tap();
  await expect(panelButton(page, "Birds & calls")).toHaveAttribute("aria-current", "true");
  await expect(button(zonesSection(page), "Add zone")).toBeFocused();
});

test("the warnings show on every panel and cover nothing", async ({ page, open, api, scene }) => {
  for (const path of ["cop/status", "detections"]) api.override(`GET /api/v1/${path}`, BUSY);
  for (const node of scene.nodes) node.health_status = "offline";
  await open("/cop");
  const warnings = page.getByRole("status", { name: "Warnings" });
  await expect(warnings).toContainText("Not everything here is up to date");
  for (const name of PANELS) {
    await show(page, name);
    await expectReachable(warnings.locator(".map-warning").first());
    await expect(page.getByLabel("Live system status")).toBeInViewport({ ratio: 1 });
    const headings = page.locator(".workspace-drawer-header:visible");
    if ((await headings.count()) > 0) await expectReachable(headings.first());
  }
});

for (const viewport of [WITH_KEYBOARD, { width: 640, height: 360 }, { width: 320, height: 640 }]) {
  test(`a low window of ${viewport.width} × ${viewport.height} still shows the warnings, the item and the matrix`, async ({
    page, open, api,
  }) => {
    test.slow();
    api.override("GET /api/v1/cop/status", BUSY);
    await page.setViewportSize(viewport);
    await open("/cop");
    const headline = page.getByRole("status", { name: "Warnings" }).getByText("Not everything here is up to date");
    await expect(headline).toBeVisible();
    await show(page, "Birds & calls");
    await row(page, "detection", "call-0").locator("summary").first().tap();
    await expectReachable(selectedItem(page).getByText("American Robin"));
    for (const name of PANELS) {
      await show(page, name);
      await expectReachable(headline);
    }
    await show(page, "Map");
    const legend = page.getByRole("button", { name: "Overlay legend" });
    await legend.scrollIntoViewIfNeeded();
    await expect(legend).toBeInViewport({ ratio: 0.98 });
    const [buttonBox, noticeBox] = [await legend.boundingBox(), await page.locator(".maplibregl-ctrl-attrib").boundingBox()];
    expect(buttonBox.y + buttonBox.height, "the map's source stays readable").toBeLessThanOrEqual(noticeBox.y);
    await selectedItem(page).getByRole("button", { name: "Show on map" }).scrollIntoViewIfNeeded();
    await expectReachable(headline);
    await open("/analysis/daily");
    const card = page.locator(".daily-card");
    await expect(card).toBeVisible();
    expect((await card.boundingBox()).height).toBeGreaterThan(200);
    const cell = page.locator("a.daily-cell").first();
    await cell.scrollIntoViewIfNeeded();
    await expectReachable(cell);
  });
}

test("the number of open alerts leads to their panel, from the map and from another page", async ({ page, open }) => {
  await open("/cop");
  await page.getByTitle("Show the open alerts").tap();
  await expect(panelButton(page, "Alerts")).toHaveAttribute("aria-current", "true");
  await open("/analysis/daily");
  await page.getByTitle("Show the open alerts").tap();
  await expect(panelButton(page, "Alerts")).toHaveAttribute("aria-current", "true");
  await expect(row(page, "alert", "alert-open")).toBeVisible();
});

test("crossing the limit keeps the dock widths, the selection and the panel", async ({ page, open }) => {
  test.slow();
  await page.addInitScript(([key, layout]) => {
    if (!localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify(layout));
  }, [LAYOUT_KEY, { left_dock_width_px: 340, right_dock_width_px: 460 }]);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open("/cop");
  await expect(switcher(page)).toBeHidden();
  const widths = async () => [
    Math.round((await page.locator(".workspace-dock-left").boundingBox()).width),
    Math.round((await page.locator(".workspace-dock-right").boundingBox()).width),
  ];
  expect(await widths()).toEqual([340, 460]);
  await row(page, "detection", "call-2").locator("summary").first().click();
  for (let turn = 0; turn < 2; turn += 1) {
    await page.setViewportSize({ width: 819, height: 1000 });
    await expect(switcher(page)).toBeVisible();
    await show(page, "Nodes");
    await expect(selectedItem(page)).toContainText("Song Sparrow");
    await page.setViewportSize({ width: 820, height: 1000 });
    await expect(switcher(page)).toBeHidden();
    await expect(row(page, "detection", "call-2")).toBeVisible();
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect.poll(widths).toEqual([340, 460]);
  }
  await page.reload();
  // The first picture of a second map took 27 s on a loaded machine.
  await expect.poll(widths, { timeout: 60_000 }).toEqual([340, 460]);
});

for (const viewport of [PHONE, WITH_KEYBOARD]) {
  test(`in Review every field and decision can be brought into view at ${viewport.width} × ${viewport.height}`, async ({
    page, open, api, scene,
  }) => {
    serveFollowingCameras(api, scene, 1);
    await open("/review");
    const review = page.getByRole("region", { name: "Call under review" });
    await expect(button(review, "Confirm")).toBeEnabled();
    await page.setViewportSize(viewport);
    for (const field of [review.getByLabel("Label", { exact: true }), review.getByLabel("Category"), review.getByLabel("Notes")]) {
      // As the browser does it for a tapped field: focus, and no more scrolling than needed.
      await field.focus();
      await expectReachable(field);
    }
    for (const name of [/^Confirm/, /^Correct/, /^Reject/, /^Skip/]) {
      const decision = review.getByRole("button", { name });
      await decision.scrollIntoViewIfNeeded();
      await expectReachable(decision);
    }
  });
}
