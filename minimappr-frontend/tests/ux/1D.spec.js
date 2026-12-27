// The docks and the selected item: room for the map, what comes first, honest places, resizing,
// node health, and sections that tell "none" from "not loaded".
const { expect, test } = require("./support/harness");
const { panelButton, showPanel } = require("./support/live-map-panels");
const { secondsAgoNs } = require("./support/scene");

const LAYOUT_KEY = "mmp.workspace.v1";
const LEAST_FREE_MAP_WIDTH_PX = 700;
const BUSY = { status: 503, json: { detail: "database busy" } };
const row = (page, kind, id) => page.locator(`#cop-${kind}-${id}`);
const select = (page, kind, id) => row(page, kind, id).locator("summary").first().click();
/** Clicks with the mouse and leaves the pointer where it was. */
async function clickAndRest(page, kind, id) {
  const summary = row(page, kind, id).locator("summary").first();
  await summary.scrollIntoViewIfNeeded();
  const box = await summary.boundingBox();
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
}
const selectedItem = (page) => page.getByLabel("Selected entity inspector");
const section = (page, title) => page.getByRole("region", { name: title, exact: true });
const headingButton = (page, title) => section(page, title).locator(".workspace-drawer-header");
const separator = (page, side) => page.getByRole("separator", { name: `Resize ${side} dock` });
const overlaps = (a, b) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

async function twoMorePolls(api, path) {
  const before = api.requestsTo(path).length;
  await expect.poll(() => api.requestsTo(path).length, { timeout: 15_000 }).toBeGreaterThan(before + 1);
}

/** Every corner of the element is on screen and not cut off by a scrolling or clipping ancestor. */
const isWhollyVisible = (locator) =>
  locator.evaluate((element) => {
    const box = element.getBoundingClientRect();
    if (box.width === 0 || box.height === 0) return false;
    let [left, top, right, bottom] = [0, 0, innerWidth, innerHeight];
    for (let parent = element.parentElement; parent; parent = parent.parentElement) {
      if (getComputedStyle(parent).overflow === "visible") continue;
      const clip = parent.getBoundingClientRect();
      [left, top] = [Math.max(left, clip.left), Math.max(top, clip.top)];
      [right, bottom] = [Math.min(right, clip.right), Math.min(bottom, clip.bottom)];
    }
    const tolerance = 1;
    return box.left >= left - tolerance && box.top >= top - tolerance &&
      box.right <= right + tolerance && box.bottom <= bottom + tolerance;
  });

for (const viewport of [{ width: 1440, height: 900 }, { width: 1920, height: 1080 }]) {
  test.describe(`${viewport.width} × ${viewport.height}`, () => {
    test.use({ viewport });

    test("a selected call leaves the map and the status ribbon free", async ({ page, open }) => {
      await open("/cop");
      await select(page, "detection", "call-0");
      await expect(selectedItem(page)).toContainText("American Robin");
      const boxOf = (selector) => page.locator(selector).boundingBox();
      const [left, right, ribbon, tray] = await Promise.all(
        [".workspace-dock-left", ".workspace-dock-right", ".workspace-status-ribbon", ".heard-nearby-tray"].map(boxOf),
      );
      expect(right.x - (left.x + left.width)).toBeGreaterThanOrEqual(LEAST_FREE_MAP_WIDTH_PX);
      const item = await selectedItem(page).boundingBox();
      expect(item.x).toBeGreaterThanOrEqual(right.x - 1);
      expect(item.x + item.width).toBeLessThanOrEqual(right.x + right.width + 1);
      for (const other of [left, right, item, tray]) expect(overlaps(ribbon, other)).toBe(false);
    });

    test("name, age, review status, place and actions show without scrolling", async ({ page, open }) => {
      await open("/cop");
      for (const [id, name, hasAudio] of [
        ["call-0", "American Robin", true], ["call-3", "Blue Jay", true], ["call-4", "Northern Cardinal", false],
      ]) {
        await select(page, "detection", id);
        const item = selectedItem(page);
        await expect(item.getByRole("heading", { name })).toBeVisible();
        const first = [
          item.getByRole("heading", { name }), item.getByText(/^Heard .* ago$/), item.getByText("Unreviewed"),
          item.locator(".selected-item-place"),
          item.getByRole("button", { name: hasAudio ? "Open clip" : "Open call" }),
          ...(hasAudio ? [item.getByTitle("Play detection audio")] : []),
        ];
        for (const part of first) expect(await isWhollyVisible(part), `${id}: ${part}`).toBe(true);
        const technical = item.locator("details");
        await expect(technical).not.toHaveAttribute("open");
        await expect(technical.getByText(id)).toBeHidden();
      }
    });

    test("open alerts show without scrolling, also beside a selected call", async ({ page, open }) => {
      await open("/cop");
      await select(page, "detection", "call-0");
      await expect(headingButton(page, "Alerts")).toContainText("3 open");
      expect(await isWhollyVisible(row(page, "alert", "alert-open").getByRole("button", { name: "robin-near-creek" }))).toBe(true);
    });
  });
}

test("a bearing tells its origin and angle, and no place", async ({ page, open }) => {
  await open("/cop");
  await select(page, "detection", "call-3");
  const item = selectedItem(page);
  await expect(item).toContainText("Direction only");
  await expect(item).toContainText("060° ± 12°");
  await expect(item).toContainText("orchard");
  await expect(item).toContainText("Distance unknown");
  await item.locator("details > summary").click();
  await expect(item).toContainText("call-3");
  const markup = await item.evaluate((element) => element.outerHTML);
  for (const projected of ["40.000", "87.99", "193.3", "227"]) expect(markup).not.toContain(projected);
});

test("a located call tells its uncertainty and when it was measured; a track's time is not known", async ({ page, open }) => {
  await open("/cop");
  await select(page, "detection", "call-0");
  const item = selectedItem(page);
  await expect(item).toContainText("Estimated position");
  await expect(item).toContainText("40.00016, -87.99972");
  await expect(item).toContainText(/± 3 m/);
  await expect(item).toContainText("Position measured 20 s ago");
  await expect(item).toContainText("Heard 20 s ago");
  await expect(item).toContainText("ID score 95%");
  await expect(item).toContainText("Location confidence 12%");

  await select(page, "track", "track-goose");
  await expect(item).toContainText("Canada Goose");
  await expect(item).toContainText("Last heard 3 s ago");
  await expect(item).toContainText("Time of the position not recorded");
  await expect(item).not.toContainText("Position measured");
});

test("what was opened in the selected item stays open and focused through polls", async ({ page, open, api, scene }) => {
  await open("/cop");
  await select(page, "detection", "call-0");
  const technical = selectedItem(page).locator("details");
  await technical.locator("summary").click();
  const analyze = selectedItem(page).getByRole("button", { name: "Open clip" });
  await analyze.focus();
  scene.detections.find((detection) => detection.id === "call-0").review_state = "confirmed";
  await expect(selectedItem(page)).toContainText("Confirmed");
  await twoMorePolls(api, "GET /api/v1/detections");
  await expect(technical).toHaveAttribute("open", "");
  await expect(analyze).toBeFocused();
});

test("a call that left the list stays, says so, and gives its place to no other", async ({ page, open, api, scene }) => {
  await open("/cop");
  await select(page, "detection", "call-0");
  scene.detections = scene.detections.filter((detection) => detection.id !== "call-0");
  const item = selectedItem(page);
  await expect(item).toContainText("No longer updating");
  await twoMorePolls(api, "GET /api/v1/detections");
  await expect(item.getByRole("heading", { name: "American Robin" })).toBeVisible();
  await item.locator("details > summary").click();
  await expect(item).toContainText("call-0");
});

test("a selection whose feed stopped answering says that it is not updating", async ({ page, open, api }) => {
  await open("/cop");
  await select(page, "detection", "call-0");
  await expect(selectedItem(page)).not.toContainText("Not updating");
  api.override("GET /api/v1/detections", BUSY);
  await expect(selectedItem(page)).toContainText("Not updating");
  await expect(selectedItem(page)).toContainText("American Robin");
});

test("docks resize with the arrow keys, within limits, and keep the width", async ({ page, open }) => {
  await open("/cop");
  const widthOf = async (side) => Math.round((await page.locator(`.workspace-dock-${side}`).boundingBox()).width);
  for (const [side, wider, narrower] of [["left", "ArrowRight", "ArrowLeft"], ["right", "ArrowLeft", "ArrowRight"]]) {
    const handle = separator(page, side);
    await handle.focus();
    const start = Number(await handle.getAttribute("aria-valuenow"));
    expect(await widthOf(side)).toBe(start);
    await page.keyboard.press(wider);
    const widened = Number(await handle.getAttribute("aria-valuenow"));
    expect(widened).toBeGreaterThan(start);
    expect(await widthOf(side)).toBe(widened);
    await page.keyboard.press(narrower);
    await expect(handle).toHaveAttribute("aria-valuenow", String(start));
    for (let press = 0; press < 60; press += 1) await page.keyboard.press(wider);
    await expect(handle).toHaveAttribute("aria-valuenow", await handle.getAttribute("aria-valuemax"));
    await page.keyboard.press("Home");
    await expect(handle).toHaveAttribute("aria-valuenow", await handle.getAttribute("aria-valuemin"));
  }
  await separator(page, "right").focus();
  await page.keyboard.press("ArrowLeft");
  const chosen = await separator(page, "right").getAttribute("aria-valuenow");
  await page.reload();
  await expect(separator(page, "right")).toHaveAttribute("aria-valuenow", chosen);
  expect(await widthOf("right")).toBe(Number(chosen));
});

test.describe("touch", () => {
  test.use({ hasTouch: true });

  test("docks resize with a finger", async ({ page, open }) => {
    await open("/cop");
    const handle = separator(page, "right");
    const start = Number(await handle.getAttribute("aria-valuenow"));
    const box = await handle.boundingBox();
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    const devtools = await page.context().newCDPSession(page);
    const touch = (type, touchX) =>
      devtools.send("Input.dispatchTouchEvent", { type, touchPoints: type === "touchEnd" ? [] : [{ x: touchX, y }] });
    await touch("touchStart", x);
    for (const moved of [10, 20, 30, 40]) await touch("touchMove", x - moved);
    await touch("touchEnd");
    await expect(handle).toHaveAttribute("aria-valuenow", String(start + 40));
    await page.mouse.move(400, 400);
    await expect(handle).toHaveAttribute("aria-valuenow", String(start + 40));
  });
});

test("a layout saved before this version keeps its widths and panes", async ({ page, open }) => {
  await page.addInitScript(([key, layout]) => localStorage.getItem(key) ?? localStorage.setItem(key, layout), [LAYOUT_KEY, JSON.stringify({
    nodes_open: true, tracks_open: false, detections_open: true, alerts_open: false, zones_open: true, rf_open: false,
    seismic_open: false, speech_open: false, left_dock_width_px: 300, right_dock_width_px: 420,
  })]);
  await open("/cop");
  await expect(separator(page, "left")).toHaveAttribute("aria-valuenow", "300");
  await expect(separator(page, "right")).toHaveAttribute("aria-valuenow", "420");
  await expect(row(page, "detection", "call-0")).toBeVisible();
  await expect(headingButton(page, "Tracks")).toHaveAttribute("aria-expanded", "false");
  await expect(headingButton(page, "Alerts")).toHaveAttribute("aria-expanded", "false");
  await expect(headingButton(page, "Zones")).toHaveAttribute("aria-expanded", "true");
});

test("node health names the offline node and opens to the cards", async ({ page, open, api, scene }) => {
  scene.nodes.find((node) => node.id === "creek").audio_debug.sensor_count = 2;
  await open("/cop");
  const nodes = section(page, "Nodes");
  await expect(nodes).toContainText("ridge");
  await expect(nodes).toContainText("offline");
  await expect(headingButton(page, "Nodes")).toContainText("1 offline");
  await expect(nodes.locator(".node-card")).toHaveCount(0);
  await headingButton(page, "Nodes").click();
  await expect(nodes.locator(".node-card")).toHaveCount(3);
  const creek = nodes.locator(".node-card", { hasText: "creek" });
  await creek.getByText("Show details").click();
  await creek.getByRole("button", { name: "Ch 1", exact: true }).focus();
  await twoMorePolls(api, "GET /api/v1/nodes");
  await expect(creek.locator("details")).toHaveAttribute("open", "");
  await expect(creek.getByRole("button", { name: "Ch 1", exact: true })).toBeFocused();
  await expect(nodes.locator("details[open]")).toHaveCount(1);
});

test("an empty section is a heading with its state and can still be opened", async ({ page, open, scene }) => {
  scene.tracks = [];
  scene.alerts = [];
  await open("/cop");
  for (const title of ["Tracks", "Alerts"]) {
    await expect(headingButton(page, title)).toContainText("None");
    await expect(headingButton(page, title)).toHaveAttribute("aria-expanded", "false");
  }
  await headingButton(page, "Tracks").click();
  await expect(section(page, "Tracks")).toContainText("No active tracks");
  scene.alerts = [{
    id: "alert-new", rule_id: "owl", priority: "high", status: "sent", timestamp_ns: secondsAgoNs(1), payload: {},
  }];
  await expect(row(page, "alert", "alert-new")).toBeVisible();
  await expect(headingButton(page, "Alerts")).toContainText("1 open");
});

test("a section that never loaded says so and never reads as none", async ({ page, open, api }) => {
  for (const feed of ["detections", "tracks", "alerts", "nodes", "zones"]) api.override(`GET /api/v1/${feed}`, BUSY);
  await open("/cop");
  for (const title of ["Detections", "Tracks", "Alerts", "Nodes", "Zones"]) {
    await expect(section(page, title)).toContainText("Could not be loaded (HTTP 503)");
    await expect(section(page, title).getByText(/\bNone\b|^No /).filter({ visible: true })).toHaveCount(0);
  }
});

test("a section keeps its rows when its feed stops answering, and says how old they are", async ({ page, open, api, clock }) => {
  await open("/cop");
  await expect(row(page, "detection", "call-0")).toBeVisible();
  api.override("GET /api/v1/detections", BUSY);
  await clock.advance(40_000);
  await expect(section(page, "Detections")).toContainText(/Not updating.*40 s/);
  await expect(row(page, "detection", "call-0")).toBeVisible();
});

test("a site without nodes says so", async ({ page, open, scene }) => {
  scene.nodes = [];
  await open("/cop");
  await expect(headingButton(page, "Nodes")).toContainText("None");
  await headingButton(page, "Nodes").click();
  await expect(section(page, "Nodes").getByText("No nodes reported yet")).toBeVisible();
});

test("an alert leads to its call, also when that is older than the lists", async ({ page, open, scene }) => {
  scene.alerts.find((alert) => alert.id === "alert-open").detection_id = "call/from last week";
  await open("/cop");
  await row(page, "alert", "alert-open").getByRole("button", { name: "robin-near-creek" }).click();
  await expect(selectedItem(page).getByRole("heading", { name: "robin-near-creek" })).toBeVisible();
  await selectedItem(page).getByRole("button", { name: "Show its call" }).click();
  await expect(selectedItem(page)).toContainText("not in the live lists");
  await expect(selectedItem(page).getByRole("link", { name: "Open this call" })).toHaveAttribute(
    "href", "/audio/d/call%2Ffrom%20last%20week",
  );
});

test("closing the selected item gives the focus back to its row", async ({ page, open }) => {
  await open("/cop");
  await select(page, "detection", "call-2");
  await selectedItem(page).getByTitle("Close inspector").click();
  await expect(selectedItem(page)).toHaveCount(0);
  await expect(row(page, "detection", "call-2").locator("summary").first()).toBeFocused();
});

test("a list that shifts under a resting pointer highlights no other row", async ({ page, open, map }) => {
  await open("/cop");
  // The lists make room for the selected item, which moves another row under the pointer.
  await clickAndRest(page, "detection", "call-0");
  await expect(selectedItem(page)).toBeVisible();
  await expect.poll(() => map.featureIds("cop-highlight")).toEqual(["call-0"]);
  await page.waitForTimeout(1000);
  expect(await map.featureIds("cop-highlight")).toEqual(["call-0"]);
});

const NARROWEST_CENTER_PX = 280;
for (const width of [1181, 1024, 900]) {
  test(`docks chosen at their widest leave the center its room in a ${width} px window`, async ({ page, open }) => {
    await page.setViewportSize({ width: 1600, height: 900 });
    await open("/cop");
    for (const side of ["left", "right"]) {
      await separator(page, side).focus();
      await page.keyboard.press("End");
      await expect(separator(page, side)).toHaveAttribute("aria-valuenow", "520");
    }
    const boxOf = (selector) => page.locator(selector).boundingBox();
    await page.setViewportSize({ width, height: 900 });
    await expect.poll(async () => (await boxOf(".workspace-center")).width).toBeGreaterThanOrEqual(NARROWEST_CENTER_PX);
    const ribbon = await boxOf(".workspace-status-ribbon");
    for (const side of ["left", "right"]) {
      const dock = await boxOf(`.workspace-dock-${side}`);
      expect(overlaps(ribbon, dock)).toBe(false);
      await expect(separator(page, side)).toHaveAttribute("aria-valuenow", String(Math.round(dock.width)));
    }
    // Still the reader's choice, also when they press on against the limit.
    await separator(page, "left").focus();
    await page.keyboard.press("ArrowRight");
    const saved = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)), LAYOUT_KEY);
    expect([saved.left_dock_width_px, saved.right_dock_width_px]).toEqual([520, 520]);
    await page.setViewportSize({ width: 1600, height: 900 });
    for (const side of ["left", "right"]) await expect(separator(page, side)).toHaveAttribute("aria-valuenow", "520");
  });
}

test("a zone's type names the zone once", async ({ page, open }) => {
  await open("/cop");
  await headingButton(page, "Zones").click();
  await section(page, "Zones").locator("summary", { hasText: "Pond" }).click();
  await expect(selectedItem(page).locator(".selected-item-facts")).toContainText("Interest zone");
  await expect(selectedItem(page)).not.toContainText("zone zone");
});

const closeSelected = (page) => selectedItem(page).getByTitle("Close inspector").click();

test("closing a zone, a node or a bird gives the focus back to where it was chosen", async ({ page, open, api }) => {
  await open("/cop");
  await headingButton(page, "Zones").click();
  const zone = section(page, "Zones").locator("summary", { hasText: "Pond" });
  const node = section(page, "Nodes").getByRole("button", { name: "ridge", exact: true });
  const bird = page.locator(".heard-nearby-row").first();
  for (const control of [zone, node, bird]) {
    await control.click();
    await closeSelected(page);
    await expect(selectedItem(page)).toHaveCount(0);
    await expect(control).toBeFocused();
  }
  await zone.focus();
  await twoMorePolls(api, "GET /api/v1/zones");
  await expect(zone).toBeFocused();
});

test("closing gives the focus to the list's heading when the row does not show", async ({ page, open }) => {
  await open("/cop");
  await headingButton(page, "Zones").click();
  await section(page, "Zones").locator("summary", { hasText: "Pond" }).click();
  await headingButton(page, "Zones").click();
  await closeSelected(page);
  await expect(headingButton(page, "Zones")).toBeFocused();
});

test("closing a bird chosen on the map gives the focus back to its label", async ({ page, open, scene }) => {
  Object.assign(scene.entities.entities[0], {
    state: "pinpointed", position_geo: { lat: 40.0002, lon: -88.0, alt_m: 0 }, horizontal_uncertainty_m: 0.3,
  });
  await open("/cop");
  const label = page.locator(".map-bird-label").first();
  await label.focus();
  await page.keyboard.press("Enter");
  await expect(selectedItem(page)).toContainText("± 0.3 m");
  await closeSelected(page);
  await expect(label).toBeFocused();
});

test("a long unbroken rule name does not make the alerts scroll sideways", async ({ page, open, scene }) => {
  scene.alerts.find((alert) => alert.id === "alert-open").rule_id = "owl_near_the_creek_".repeat(12);
  await open("/cop");
  await expect(row(page, "alert", "alert-open")).toBeVisible();
  const body = section(page, "Alerts").locator(".workspace-drawer-body");
  expect(await body.evaluate((element) => element.scrollWidth - element.clientWidth)).toBe(0);
  expect(await row(page, "alert", "alert-open").evaluate((card) => card.scrollWidth - card.clientWidth)).toBe(0);
});

/** Nothing else lies over the middle of the element. */
const isUncovered = (locator) =>
  locator.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const top = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
    return element.contains(top) || Boolean(top?.contains(element));
  });

test("at 960 × 540 a selected call leaves the open alerts' count and its actions in view", async ({ page, open }) => {
  await page.setViewportSize({ width: 960, height: 540 });
  await open("/cop");
  for (const id of ["call-0", "call-3"]) {
    await select(page, "detection", id);
    const item = selectedItem(page);
    await expect(item.getByRole("button", { name: "Open clip" })).toBeVisible();
    await page.waitForTimeout(300);
    for (const part of [
      headingButton(page, "Alerts"), item.locator(".selected-item-name"),
      item.getByRole("button", { name: "Open clip" }), row(page, "detection", id).locator("summary").first(),
    ]) expect(await isWhollyVisible(part), `${id}: ${part}`).toBe(true);
    for (const part of [".workspace-drawer-title", ".workspace-drawer-badge"]) {
      expect(await isUncovered(headingButton(page, "Alerts").locator(part)), `${id}: ${part}`).toBe(true);
    }
    await expect(headingButton(page, "Alerts")).toContainText("3 open");
  }
});

// A phone shows one panel at a time: the switcher has the count, and the alerts are one tap away.
test("at 720 × 450 a selected call leaves the open alerts' count in view and their actions in reach", async ({ page, open }) => {
  await page.setViewportSize({ width: 720, height: 450 });
  await open("/cop");
  const item = selectedItem(page);
  const analyze = item.getByRole("button", { name: "Open clip" });
  const alerts = panelButton(page, "Alerts");
  for (const id of ["call-0", "call-3"]) {
    await showPanel(page, "Birds & calls");
    await select(page, "detection", id);
    await expect(analyze).toBeVisible();
    await page.waitForTimeout(300);
    await expect(alerts).toHaveAccessibleName("Alerts 3");
    for (const part of [alerts, item.locator(".selected-item-name"), row(page, "detection", id).locator("summary").first()]) {
      expect(await isWhollyVisible(part), `${id}: ${part}`).toBe(true);
      expect(await isUncovered(part), `${id}: ${part}`).toBe(true);
    }
    await analyze.scrollIntoViewIfNeeded();
    expect(await isUncovered(analyze), id).toBe(true);
    await showPanel(page, "Alerts");
    await expect(item).toBeVisible();
    await expect(headingButton(page, "Alerts")).toContainText("3 open");
    // The panel is found where it was left, so the second time not at its heading.
    await headingButton(page, "Alerts").scrollIntoViewIfNeeded();
    expect(await isUncovered(headingButton(page, "Alerts")), id).toBe(true);
    const acknowledge = row(page, "alert", "alert-open").getByRole("button", { name: /^Ack/ });
    await acknowledge.scrollIntoViewIfNeeded();
    expect(await isUncovered(acknowledge), id).toBe(true);
  }
});
