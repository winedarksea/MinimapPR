// The main UI on a phone with much going on or little height: cameras that move, the player,
// warnings, an open panel over the map, a phone on its side.
const { expect, test } = require("./support/harness");
const { panelButton, switcher } = require("./support/live-map-panels");
const {
  BUSY, ON_ITS_SIDE, PANELS, PHONE, SMALL_PHONE, WITH_KEYBOARD, analyze, expectReachable, followingCameras, holdClips, isUncovered,
  row, selectedItem, serveFollowingCameras, show, smallTargets, startPlayer, stopOf, strips,
} = require("./support/phone-page");
const { button, serveZones, waitForStillMap, zonesSection } = require("./support/zones-page");

const PIXEL_ON_ITS_SIDE = { width: 915, height: 412 };
const SHORTEST = { width: 320, height: 256 };
const LONG_NAMES = ["north-pasture-gate", "barn-entrance-overview-2", "pond", "coyote_ridge_east_ptz", "yard", "reolink-machine-shed"];

const inWords = ({ width, height }) => `${width} × ${height}`;

test.use({ hasTouch: true, isMobile: true, viewport: PHONE });

const stoppedCameras = (api) => api.requestsTo("POST /api/v1/nodes/:id/effector/stop").map(({ path }) => path.split("/")[4]);

/** Each camera's Stop as it is, without scrolling. */
async function expectEveryStopInView(page, cameras) {
  for (const camera of cameras) await expectReachable(stopOf(page, camera));
}

for (const viewport of [WITH_KEYBOARD, SMALL_PHONE, ON_ITS_SIDE, PIXEL_ON_ITS_SIDE]) {
  test(`six cameras and the player: one tap stops any of them at ${inWords(viewport)}`, async ({ page, open, api, scene }) => {
    test.slow();
    await page.setViewportSize(viewport);
    serveFollowingCameras(api, scene, 6);
    holdClips(api);
    await open("/cop");
    await startPlayer(page);
    for (const name of ["Map", "Alerts"]) {
      await show(page, name);
      await expectEveryStopInView(page, followingCameras(6));
      await expectReachable(stopOf(page));
      for (const other of PANELS) await expectReachable(panelButton(page, other));
    }
    expect(await smallTargets(strips(page).getByRole("button"))).toEqual([]);
    const area = await page.locator(".cop-workspace").boundingBox();
    expect(area.height, "room for the page itself").toBeGreaterThan(90);
    await stopOf(page, "cam-6").tap();
    await expect.poll(() => stoppedCameras(api)).toContain("cam-6");
    // The buttons stay where they are when one tells what became of it.
    await expectEveryStopInView(page, followingCameras(6));
  });
}

test("long camera names keep every Stop in view and readable", async ({ page, open, api, scene }) => {
  test.slow();
  serveFollowingCameras(api, scene, LONG_NAMES.length, LONG_NAMES);
  await open("/cop");
  for (const viewport of [SMALL_PHONE, WITH_KEYBOARD, { width: 600, height: 420 }]) {
    await page.setViewportSize(viewport);
    await expectEveryStopInView(page, LONG_NAMES);
    const cutOff = await strips(page).getByRole("button").evaluateAll((buttons) => buttons
      .filter((element) => element.scrollWidth > element.clientWidth + 1 || element.scrollHeight > element.clientHeight + 1)
      .map((element) => element.textContent));
    expect(cutOff, inWords(viewport)).toEqual([]);
  }
});

for (const viewport of [WITH_KEYBOARD, SMALL_PHONE, PIXEL_ON_ITS_SIDE, { width: 1440, height: 900 }]) {
  test(`with twelve cameras one button stops them all at ${inWords(viewport)}`, async ({ page, open, api, scene }) => {
    test.slow();
    await page.setViewportSize(viewport);
    serveFollowingCameras(api, scene, 12);
    await open("/cop");
    const stopAll = page.getByRole("button", { name: "Stop all 12 cameras" });
    await expectReachable(stopAll);
    // It stays while the others are scrolled, and each of those can be brought into view.
    await stopOf(page, "cam-12").scrollIntoViewIfNeeded();
    await expectReachable(stopOf(page, "cam-12"));
    await expectReachable(stopAll);
    await stopAll.tap();
    await expect
      .poll(() => [...new Set(stoppedCameras(api))].sort())
      .toEqual(followingCameras(12).sort());
  });
}

test("up to four cameras need no button for all", async ({ page, open, api, scene }) => {
  serveFollowingCameras(api, scene, 4);
  await page.setViewportSize({ width: 1440, height: 900 });
  await open("/cop");
  await expectEveryStopInView(page, followingCameras(4));
  await expect(page.getByRole("button", { name: /^Stop all/ })).toHaveCount(0);
});

for (const viewport of [ON_ITS_SIDE, WITH_KEYBOARD, SMALL_PHONE, PIXEL_ON_ITS_SIDE]) {
  test(`all of Layers and Legend can be used at ${inWords(viewport)}`, async ({ page, open, api, scene }) => {
    test.slow();
    await page.setViewportSize(viewport);
    serveFollowingCameras(api, scene, 1);
    holdClips(api);
    await open("/cop");
    await startPlayer(page);
    await show(page, "Map");
    const layers = page.locator(".workspace-map-controls");
    const legend = page.locator(".map-floating-panel");
    for (const [name, panel, parts] of [
      [/layers/i, layers, layers.locator("input, button, select")],
      [/legend/i, legend, legend.locator(".legend-item")],
    ]) {
      const toggle = page.locator(".map-overlay-stack").getByRole("button", { name }).first();
      await toggle.scrollIntoViewIfNeeded();
      await toggle.tap();
      await expect(panel).toBeVisible();
      const count = await parts.count();
      expect(count).toBeGreaterThan(5);
      const outOfReach = [];
      for (let index = 0; index < count; index += 1) {
        const part = parts.nth(index);
        await part.scrollIntoViewIfNeeded();
        if (!(await isUncovered(part))) outOfReach.push(await part.evaluate((element) => element.closest("label, .legend-item, button")?.textContent ?? element.outerHTML));
      }
      expect(outOfReach).toEqual([]);
      const seen = (await panel.boundingBox()).height;
      expect(seen, "enough of it at once").toBeGreaterThan(80);
      await toggle.scrollIntoViewIfNeeded();
      await toggle.tap();
      await expect(panel).toHaveCount(0);
    }
  });
}

for (const [viewport, cameras] of [[WITH_KEYBOARD, 3], [ON_ITS_SIDE, 3], [SHORTEST, 0]]) {
  test(`a busy low window of ${inWords(viewport)} leaves its height to what is read`, async ({ page, open, api, scene }) => {
    test.slow();
    api.override("GET /api/v1/cop/status", BUSY);
    await page.setViewportSize(viewport);
    serveFollowingCameras(api, scene, cameras);
    api.override("POST /api/v1/nodes/:id/effector/stop", BUSY);
    holdClips(api);
    await open("/cop");
    if (cameras > 0) {
      await startPlayer(page);
      for (const camera of followingCameras(cameras)) await stopOf(page, camera).tap();
      await expect(strips(page)).toContainText("Stop not confirmed");
      await selectedItem(page).getByTitle("Close inspector").tap();
    }
    await expect(page.getByRole("status", { name: "Warnings" })).toBeVisible();
    await show(page, "Alerts");
    const acknowledge = page.locator("#cop-alert-alert-open").getByRole("button", { name: /^Ack/ });
    await acknowledge.scrollIntoViewIfNeeded();
    await expectReachable(acknowledge);
    // Scrolled to the list, nothing else lies over it.
    const [area, covered] = await page.locator(".cop-workspace").evaluate((workspace) => {
      const box = workspace.getBoundingClientRect();
      const others = [...workspace.querySelectorAll(".live-status, .map-warnings")].map((element) => element.getBoundingClientRect());
      return [box.height, others.reduce((sum, other) => sum + Math.max(0, Math.min(box.bottom, other.bottom) - Math.max(box.top, other.top)), 0)];
    });
    expect(area - covered, "room for the list").toBeGreaterThan(viewport === SHORTEST ? 70 : 100);
    // Each panel is found again where it was left.
    const scrolled = () => page.locator(".cop-workspace").evaluate((workspace) => Math.round(workspace.scrollTop));
    const place = await scrolled();
    expect(place).toBeGreaterThan(0);
    await show(page, "Map");
    await expect.poll(scrolled).toBe(0);
    await show(page, "Alerts");
    await expect.poll(scrolled).toBe(place);
  });
}

for (const viewport of [PHONE, WITH_KEYBOARD, ON_ITS_SIDE]) {
  test(`the selected item is one line on Alerts and Nodes, and a tap opens it, at ${inWords(viewport)}`, async ({ page, open }) => {
    test.slow();
    await page.setViewportSize(viewport);
    await open("/cop");
    await show(page, "Birds & calls");
    const call = row(page, "detection", "call-2");
    await call.locator("summary").first().tap();
    const item = selectedItem(page);
    const facts = item.locator(".selected-item-facts");
    await expect(facts).toBeVisible();
    const height = async () => (await item.boundingBox()).height;
    for (const name of ["Alerts", "Nodes"]) {
      await show(page, name);
      await expect(item.getByText("Song Sparrow").filter({ visible: true })).toBeVisible();
      await expect(facts).toBeHidden();
      expect(await height()).toBeLessThan(56);
      await expectReachable(item.getByRole("button", { name: "Close inspector" }));
      const details = item.getByRole("button", { name: "Details", exact: true });
      await expect(details).toHaveAttribute("aria-expanded", "false");
      await item.getByText("Song Sparrow").filter({ visible: true }).tap({ force: true }); // The button lies over the whole line.
      await expect(facts).toBeVisible();
      await expect(details).toHaveAttribute("aria-expanded", "true");
      await details.tap();
      await expect(facts).toBeHidden();
    }
    await show(page, "Alerts");
    await row(page, "alert", "alert-open").locator(".alert-card-select").tap();
    await expect(item).toContainText("Selected alert");
    await expect(facts, "chosen here, so it is what the reader wants to see").toBeVisible();
    await show(page, "Birds & calls");
    await expect(facts).toBeVisible();
  });
}

const TURNED = { width: PHONE.height, height: PHONE.width };
for (const [held, turned] of [[PHONE, TURNED], [TURNED, PHONE]]) {
  test(`a panel is where it was left after the phone was turned from ${inWords(held)} and back`, async ({ page, open }) => {
    await page.setViewportSize(held);
    await open("/cop");
    await show(page, "Birds & calls");
    // Upright the list scrolls, on its side the page.
    const scrolled = page.locator(held === PHONE ? ".workspace-dock-right > .workspace-dock-sections" : ".cop-workspace");
    const place = () => scrolled.evaluate((element) => element.scrollTop);
    await expect(row(page, "detection", "call-0")).toBeAttached();
    await page.locator(".workspace-dock-right .workspace-drawer-header").last().scrollIntoViewIfNeeded();
    const before = await place();
    expect(before).toBeGreaterThan(50);
    const nextFrames = () => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    await nextFrames(); // Its scroll event comes with one of them.
    await page.setViewportSize(turned);
    await expect.poll(place).toBe(0);
    await nextFrames();
    await page.setViewportSize(held);
    await expect.poll(async () => Math.abs((await place()) - before)).toBeLessThan(3);
  });
}

test("a warning that comes while the list is scrolled has a mark on the switcher", async ({ page, open, api }) => {
  test.slow();
  await page.setViewportSize(ON_ITS_SIDE);
  await open("/cop");
  await show(page, "Birds & calls");
  const workspace = page.locator(".cop-workspace");
  await expect(row(page, "detection", "call-0")).toBeVisible();
  await workspace.evaluate((element) => element.scrollTo(0, 200));
  const boxes = () => switcher(page).getByRole("button").evaluateAll((buttons) => buttons.map((element) => {
    const { x, y, width, height } = element.getBoundingClientRect();
    return [x, y, width, height].map(Math.round);
  }));
  const before = await boxes();
  const shown = panelButton(page, "Birds & calls");
  await expect(shown).toHaveAccessibleName("Birds & calls");
  api.override("GET /api/v1/cop/status", BUSY);
  await expect(shown).toHaveAccessibleName(/warning above: Not everything here is up to date/, { timeout: 60_000 });
  await expect(page.locator(".panel-switcher-warning")).toBeInViewport({ ratio: 1 });
  await expect(page.locator(".panel-switcher-warning")).toHaveCount(1);
  expect(await boxes()).toEqual(before);
  await shown.tap();
  await expectReachable(page.getByRole("status", { name: "Warnings" }).getByText("Not everything here is up to date"));
  await expect(page.locator(".panel-switcher-warning")).toHaveCount(0);
  await expect(shown).toHaveAccessibleName("Birds & calls");
});

for (const viewport of [WITH_KEYBOARD, PHONE]) {
  test(`a panel is where it was left after a visit to another page at ${inWords(viewport)}`, async ({ page, open }) => {
    await page.setViewportSize(viewport);
    await open("/cop");
    await show(page, "Birds & calls");
    await expect(row(page, "detection", "call-0")).toBeVisible();
    const list = ".workspace-dock-right > .workspace-dock-sections";
    const last = page.locator(`${list} .workspace-drawer-header`).last();
    await last.scrollIntoViewIfNeeded();
    const scrolled = await page.locator(`.cop-workspace, ${list}`).evaluateAll((elements) => elements.map((element) => element.scrollTop));
    expect(Math.max(...scrolled)).toBeGreaterThan(50);
    const place = async () => Math.round((await last.boundingBox()).y);
    const before = await place();
    const primary = page.getByRole("navigation", { name: "Primary" });
    await primary.getByRole("link", { name: /Review/ }).tap();
    await expect(page.locator(".detection-review-actions")).toBeVisible();
    await primary.getByRole("link", { name: /Live/ }).tap();
    await expect(last).toBeInViewport({ ratio: 0.95 });
    await expect.poll(async () => Math.abs((await place()) - before)).toBeLessThan(3);
  });
}

// Chromium gives a finger's touch to the nearest button up to a finger's radius away.
for (const [fromTheEdgePx, radiusX] of [[14, 1], [28, 1], [31, 1], [31, 12], [38, 20]]) {
  test(`a finger of ${radiusX} px radius scrolls the Stop buttons ${fromTheEdgePx} px from the edge without stopping a camera`, async ({ page, open, api, scene, context }) => {
    serveFollowingCameras(api, scene, 12);
    await open("/cop");
    const lines = page.locator(".camera-strip-lines");
    await expect(lines).toBeVisible();
    const box = await lines.boundingBox();
    const finger = await context.newCDPSession(page);
    const x = PHONE.width - fromTheEdgePx;
    const touch = (type, y) =>
      finger.send("Input.dispatchTouchEvent", { type, touchPoints: y === undefined ? [] : [{ x, y, radiusX, radiusY: radiusX }] });
    await touch("touchStart", box.y + box.height - 10);
    for (const part of [0.75, 0.5, 0.25, 0.1]) await touch("touchMove", box.y + box.height * part);
    await touch("touchEnd");
    await expect.poll(() => lines.evaluate((element) => element.scrollTop)).toBeGreaterThan(20);
    expect(stoppedCameras(api)).toEqual([]);
  });
}

for (const [fromTheEdgePx, radiusX] of [[31, 20], [38, 20]]) {
  test(`a swipe from just below "Stop all" ${fromTheEdgePx} px from the edge stops no camera`, async ({ page, open, api, scene, context }) => {
    serveFollowingCameras(api, scene, 8);
    await open("/cop");
    const box = await page.locator(".camera-strip-lines").boundingBox();
    const finger = await context.newCDPSession(page);
    const touch = (type, y) => finger.send("Input.dispatchTouchEvent", {
      type, touchPoints: y === undefined ? [] : [{ x: PHONE.width - fromTheEdgePx, y, radiusX, radiusY: radiusX }],
    });
    await touch("touchStart", box.y + 8);
    for (const moved of [18, 36, 54]) await touch("touchMove", box.y + 8 + moved);
    await touch("touchEnd");
    // A Stop would be sent by the press, so before the answer to this one.
    await page.getByRole("button", { name: "Stop cam-1", exact: true }).tap();
    await expect.poll(() => stoppedCameras(api)).toContain("cam-1");
    expect(stoppedCameras(api)).toEqual(["cam-1"]);
  });
}

test("the menu of a place opens on a phone on its side with three cameras", async ({ page, open, api, scene }) => {
  test.slow();
  await page.setViewportSize(ON_ITS_SIDE);
  serveFollowingCameras(api, scene, 3);
  await open("/cop");
  await waitForStillMap(page);
  const pick = page.getByRole("button", { name: "Map point" });
  await pick.scrollIntoViewIfNeeded();
  await expect(pick).toBeInViewport({ ratio: 0.98 });
  await pick.tap();
  const place = await page.locator("#mmp-map").evaluate((map) => {
    const box = map.getBoundingClientRect();
    for (let y = box.top + 4; y < box.bottom; y += 4) {
      const hit = document.elementFromPoint(box.x + box.width / 2, y);
      if (hit && map.contains(hit)) return { x: box.x + box.width / 2, y: y + 4 };
    }
    return null;
  });
  await page.touchscreen.tap(place.x, place.y);
  const menu = page.locator(".map-context-menu");
  for (const action of await menu.getByRole("button").all()) {
    await action.scrollIntoViewIfNeeded();
    await expectReachable(action);
  }
  await menu.getByRole("button", { name: "Close context menu" }).tap();
  await expect(menu).toHaveCount(0);
});

test("a busy upright phone keeps a map of use, its source and the facts of the item", async ({ page, open, api, scene }) => {
  test.slow();
  api.override("GET /api/v1/cop/status", BUSY);
  serveFollowingCameras(api, scene, 3);
  holdClips(api);
  await open("/cop");
  await startPlayer(page);
  await show(page, "Map");
  await expect(page.getByRole("status", { name: "Warnings" })).toBeVisible();
  const map = await page.locator("#mmp-map").boundingBox();
  expect(map.height).toBeGreaterThan(200);
  const source = await page.locator(".maplibregl-ctrl-attrib").boundingBox();
  const buttons = await page.locator(".map-overlay-stack button").evaluateAll((elements) => elements.map((element) => {
    const { top, bottom } = element.getBoundingClientRect();
    return { top, bottom };
  }));
  expect(Math.max(...buttons.map(({ bottom }) => bottom)), "the map's source stays readable").toBeLessThanOrEqual(source.y);
  expect(Math.max(...buttons.map(({ bottom }) => bottom)) - Math.min(...buttons.map(({ top }) => top)), "buttons in one row").toBeLessThan(60);
  await show(page, "Birds & calls");
  const fact = selectedItem(page).getByText("Estimated position").first();
  await fact.scrollIntoViewIfNeeded();
  await expectReachable(fact);
});

for (const viewport of [{ width: 844, height: 390 }, PIXEL_ON_ITS_SIDE, { width: 932, height: 430 }]) {
  test(`a phone on its side at ${inWords(viewport)} shows one panel at a time`, async ({ page, open }) => {
    await page.setViewportSize(viewport);
    await open("/cop");
    for (const name of PANELS) {
      await show(page, name);
      for (const other of PANELS) await expectReachable(panelButton(page, other));
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    }
    expect(await smallTargets(switcher(page).getByRole("button"))).toEqual([]);
    expect(await smallTargets(page.getByRole("navigation", { name: "Primary" }).getByRole("link"))).toEqual([]);
  });
}

test.describe("with a mouse", () => {
  test.use({ hasTouch: false, isMobile: false });
  for (const count of [2, 4]) {
    test(`${count} unconfirmed Stops at 844 × 390: each Stop, or one for all, is in view`, async ({ page, open, api, scene }) => {
      test.slow();
      await page.setViewportSize({ width: 844, height: 390 });
      serveFollowingCameras(api, scene, count);
      api.override("POST /api/v1/nodes/:id/effector/stop", BUSY);
      await open("/cop");
      const stopAll = page.getByRole("button", { name: `Stop all ${count} cameras` });
      await expectReachable(stopAll);
      await stopAll.click();
      await expect(strips(page).getByText(/Stop not confirmed/)).toHaveCount(count);
      await expectReachable(stopAll);
      expect([...new Set(stoppedCameras(api))].sort()).toEqual(followingCameras(count));
      const last = stopOf(page, `cam-${count}`);
      await last.scrollIntoViewIfNeeded();
      await expectReachable(last);
    });
  }

  test("a low window of 844 × 390 keeps its docks", async ({ page, open }) => {
    await page.setViewportSize({ width: 844, height: 390 });
    await open("/cop");
    await expect(page.getByRole("region", { name: "Detections", exact: true })).toBeVisible();
    await expect(switcher(page)).toBeHidden();
  });
});

test("lesser buttons and links are large enough for a finger too", async ({ page, open, api }) => {
  test.slow();
  api.override("GET /api/v1/alerts/:id/actions", { json: { alert_id: "alert-open", actions: [], history: [] } });
  await open("/cop");
  // The chip is small and the tap counts over the height of its line.
  const chip = page.locator(".live-status > :is(a, button)").first();
  await chip.scrollIntoViewIfNeeded();
  const reach = await chip.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const x = box.x + box.width / 2;
    const middle = box.y + box.height / 2;
    return [-21, 0, 21].filter((away) => !element.contains(document.elementFromPoint(x, middle + away)));
  });
  expect(reach, "44 px around a status that is a link").toEqual([]);
  await show(page, "Alerts");
  const alert = page.locator("#cop-alert-alert-open");
  if ((await alert.locator("summary").count()) > 0) await alert.locator("summary").first().tap();
  // Not the title: a tap anywhere on the card does the same.
  expect(await smallTargets(alert.locator("a, button:not(.alert-card-select)"))).toEqual([]);
  const drawer = await analyze(page);
  await expect(drawer.getByRole("link", { name: "Full page" })).toBeVisible();
  expect(await smallTargets(drawer.locator("a, button"))).toEqual([]);
  await open("/review");
  await expect(page.locator(".detection-review-actions")).toBeVisible();
  expect(await smallTargets(page.locator(".review-page .btn-sm"))).toEqual([]);
});

test("the Daily matrix opens at the newest hours", async ({ page, open }) => {
  await open("/analysis/daily");
  const hours = page.locator(".daily-hour-axis .hour-tick");
  await expect(hours.last()).toBeInViewport({ ratio: 0.9 });
});

test("the name of a new zone is free at 640 × 360", async ({ page, open, api, scene }) => {
  test.slow();
  await page.setViewportSize(ON_ITS_SIDE);
  serveZones(api, scene);
  await open("/cop");
  await show(page, "Birds & calls");
  await page.getByRole("heading", { name: /Zones/ }).getByRole("button").tap();
  await button(zonesSection(page), "Add zone").tap();
  const name = page.locator(".zone-editor").getByLabel("Name", { exact: true });
  await name.focus();
  await expectReachable(name);
});
