// Zones: adding, renaming, reshaping and deleting them, with mouse, touch and keyboard.
const { expect, test } = require("./support/harness");

const PUT_ZONE = "PUT /api/v1/zones/:id";
const DELETE_ZONE = "DELETE /api/v1/zones/:id";
const ZONE_USAGE = "GET /api/v1/zones/:id/usage";
const UNUSED = {
  zone_id: "", no_go_node_ids: [], speech_capture: null, rules: [], discards_sounds: "none",
  has_sounds_reported_only_inside: false,
};
/** Longer than two polls. */
const TWO_POLLS_MS = 11_000;

const zonesSection = (page) => page.getByRole("region", { name: "Zones", exact: true });
const editor = (page) => page.locator(".zone-editor");
const points = (page) => page.locator(".zone-point");
const sides = (page) => page.locator(".zone-side:visible");
const button = (scope, name) => scope.getByRole("button", { name, exact: true });

/** Stores as the server does; `usage` by zone id. */
function serveZones(api, scene, usage = {}) {
  api.override(PUT_ZONE, ({ params, body }) => {
    const index = scene.zones.findIndex((zone) => zone.id === params.id);
    const saved = { ...structuredClone(body), created_ns: index < 0 ? 1 : scene.zones[index].created_ns };
    if (index < 0) scene.zones.push(saved);
    else scene.zones[index] = saved;
    return { json: { ok: true, zone_id: params.id } };
  });
  api.override(DELETE_ZONE, ({ params }) => {
    if (!scene.zones.some((zone) => zone.id === params.id)) return { status: 404, json: { detail: "Zone not found" } };
    scene.zones = scene.zones.filter((zone) => zone.id !== params.id);
    return { json: { ok: true, zone_id: params.id } };
  });
  api.override(ZONE_USAGE, ({ params }) => ({ json: { ...UNUSED, zone_id: params.id, ...usage[params.id] } }));
}

async function openZones(page) {
  const heading = page.getByRole("heading", { name: /Zones/ }).getByRole("button");
  await expect(heading).toContainText(/\d|None/);
  if ((await heading.getAttribute("aria-expanded")) !== "true") await heading.click();
  await expect(button(zonesSection(page), "Add zone")).toBeVisible();
}

async function openZone(page, name) {
  await openZones(page);
  const row = zonesSection(page).locator("details").filter({ hasText: name });
  await row.locator("summary").click();
  await expect(row).toHaveAttribute("open", "");
  return row;
}

/** The map stands still, so that places on the screen stay where they are. */
async function waitForStillMap(page) {
  await expect.poll(() => page.evaluate(() => {
    const map = globalThis.__uxMaps.at(-1);
    return map.loaded() && !map.isMoving();
  })).toBe(true);
}

const geoAt = (page, x, y) => page.evaluate(([left, top]) => {
  const map = globalThis.__uxMaps.at(-1);
  const box = map.getContainer().getBoundingClientRect();
  const place = map.unproject([left - box.left, top - box.top]);
  return [place.lat, place.lng];
}, [x, y]);

/** Moves the map so that a bird's call is at `place`; answers where it and the nearest node are then. */
async function showBirdAndNodeAt(page, place) {
  await page.evaluate(({ x, y }) => {
    const map = globalThis.__uxMaps.at(-1);
    const call = map.queryRenderedFeatures().find((feature) => feature.geometry.type === "Point");
    const box = map.getContainer().getBoundingClientRect();
    const at = map.project(call.geometry.coordinates);
    map.panBy([at.x + box.left - x, at.y + box.top - y], { duration: 0 });
  }, place);
  await waitForStillMap(page);
  const nodes = await page.locator(".mmpr-map-icon-node").evaluateAll((elements) => elements.map((element) => {
    const box = element.getBoundingClientRect();
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  }));
  const distance = (node) => Math.hypot(node.x - place.x, node.y - place.y);
  const node = nodes.sort((one, other) => distance(one) - distance(other))[0];
  // Where a click selects them when no zone is drawn.
  const inspector = page.getByRole("region", { name: "Selected entity inspector" });
  await page.mouse.click(place.x, place.y);
  await expect(inspector).toHaveCount(1);
  await inspector.getByTitle("Close inspector").click();
  await expect(inspector).toHaveCount(0);
  return { bird: place, node };
}

async function centerOf(locator) {
  const box = await locator.boundingBox();
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

async function drag(page, locator, dx, dy) {
  const from = await centerOf(locator);
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + dx / 2, from.y + dy / 2, { steps: 4 });
  await page.mouse.move(from.x + dx, from.y + dy, { steps: 4 });
  await page.mouse.up();
}

const drawnRing = async (map) => (await map.sourceFeatures("zone-draft"))[0]?.geometry.coordinates[0] ?? [];

function expectSamePlaces(actual, expected, digits = 6) {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((point, index) => point.forEach((value, axis) => expect(value).toBeCloseTo(expected[index][axis], digits)));
}

test("a zone is added with the mouse, and the clicks place points instead of selecting birds", async ({
  page, open, api, scene, map,
}) => {
  serveZones(api, scene);
  await open("/cop");
  await openZones(page);
  await waitForStillMap(page);
  const { bird, node } = await showBirdAndNodeAt(page, { x: 680, y: 600 });
  await button(zonesSection(page), "Add zone").click();
  await expect(editor(page)).toContainText("0 points");
  await expect(button(zonesSection(page), "Add zone")).toBeDisabled();
  const corners = [bird, { x: 950, y: 600 }, { x: 950, y: 800 }, { x: 540, y: 800 }, node];
  const expected = [];
  for (const corner of corners) {
    expected.push(await geoAt(page, corner.x, corner.y));
    await page.mouse.click(corner.x, corner.y);
    await expect(points(page)).toHaveCount(expected.length);
  }
  await expect(page.getByRole("region", { name: "Selected entity inspector" })).toHaveCount(0);
  await editor(page).getByLabel("Name", { exact: true }).fill("Orchard edge");
  await editor(page).getByLabel("Type").selectOption("alert_zone");
  await page.screenshot({ path: test.info().outputPath("adding.png") });
  await button(editor(page), "Save zone").click();
  await expect(editor(page)).toHaveCount(0);

  const [request] = api.requestsTo(PUT_ZONE);
  expect(request.body).toMatchObject({ name: "Orchard edge", zone_type: "alert_zone", properties: {} });
  expect(request.params.id).toBe(request.body.id);
  expectSamePlaces(request.body.polygon_geo, expected);
  await expect(zonesSection(page).getByText("Orchard edge")).toBeVisible();
  await expect.poll(() => map.sourceIds()).toContain(`zone:${request.body.id}`);
  expect(await drawnRing(map)).toEqual([]);
});

test.describe("touch", () => {
  test.use({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } });

  test("a zone is added and a point moved with a finger on a phone", async ({ page, open, api, scene, context }) => {
    serveZones(api, scene);
    await open("/cop");
    await waitForStillMap(page);
    const heading = page.getByRole("heading", { name: /Zones/ }).getByRole("button");
    await heading.scrollIntoViewIfNeeded();
    if ((await heading.getAttribute("aria-expanded")) !== "true") await heading.tap();
    await button(zonesSection(page), "Add zone").tap();
    await expect(editor(page)).toBeVisible();
    const below = (await editor(page).boundingBox()).y + (await editor(page).boundingBox()).height;
    expect(below, "room for the map").toBeLessThan(560);
    const corners = [[80, below + 60], [310, below + 60], [310, below + 220]];
    for (const [index, [x, y]] of corners.entries()) {
      await page.touchscreen.tap(x, y);
      await expect(points(page)).toHaveCount(index + 1);
    }
    const target = await geoAt(page, 60, below + 230);
    const from = await centerOf(points(page).nth(0));
    const finger = await context.newCDPSession(page);
    const touch = (type, at) => finger.send("Input.dispatchTouchEvent", { type, touchPoints: at ? [at] : [] });
    await touch("touchStart", from);
    for (const part of [0.3, 0.6, 1]) {
      await touch("touchMove", { x: from.x + (60 - from.x) * part, y: from.y + (below + 230 - from.y) * part });
    }
    await touch("touchEnd");
    await expect(points(page)).toHaveCount(3);
    await editor(page).getByLabel("Name", { exact: true }).fill("Gate");
    await page.screenshot({ path: test.info().outputPath("phone.png") });
    await button(editor(page), "Save zone").tap();
    await expect(editor(page)).toHaveCount(0);
    const [request] = api.requestsTo(PUT_ZONE);
    expect(request.body.polygon_geo).toHaveLength(3);
    expectSamePlaces([request.body.polygon_geo[0]], [target], 5);
  });
});

test("a rename sends the stored polygon, type and properties unchanged", async ({ page, open, api, scene }) => {
  scene.zones[0].polygon_geo[0] = [40.00012345678901, -88.00040000000001];
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Rename").click();
  const name = row.getByLabel("New name");
  await expect(name).toBeFocused();
  await name.fill("  ");
  await name.press("Enter");
  await expect(row.getByRole("alert")).toHaveText("Enter a name.");
  await name.fill("Duck pond");
  // Someone else moves the zone meanwhile: that must stay.
  scene.zones[0].polygon_geo[1] = [40.0002, -87.9996];
  scene.zones[0].properties = { note: "nesting", count: 3 };
  const stored = structuredClone(scene.zones[0]);
  await page.waitForTimeout(TWO_POLLS_MS);
  await expect(name).toHaveValue("Duck pond");
  await name.press("Enter");
  await expect(zonesSection(page).getByText("Duck pond")).toBeVisible();
  const requests = api.requestsTo(PUT_ZONE);
  expect(requests).toHaveLength(1);
  expect(requests[0].body).toEqual({ ...stored, name: "Duck pond" });
});

test("a refused rename keeps what was typed, and a name changed by someone else is not overwritten unseen", async ({
  page, open, api, scene,
}) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Rename").click();
  const allow = api.override(PUT_ZONE, { status: 503, json: { detail: "database is locked" } });
  const name = zonesSection(page).getByLabel("New name");
  await name.fill("Lake");
  await name.press("Enter");
  await expect(zonesSection(page).getByRole("alert")).toContainText("Not saved: HTTP 503: database is locked");
  await expect(name).toHaveValue("Lake");
  allow();
  scene.zones[0].name = "Mere";
  const before = api.requestsTo(PUT_ZONE).length;
  await name.press("Enter");
  await expect(zonesSection(page).getByRole("alert")).toContainText("renamed this zone to “Mere”");
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(before);
  await name.press("Enter");
  await expect.poll(() => scene.zones[0].name).toBe("Lake");
});

test("an outline is reshaped by moving, adding and removing points, whatever polls bring", async ({
  page, open, api, scene, map,
}) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await expect(points(page)).toHaveCount(4);
  await waitForStillMap(page);
  await expect(sides(page)).toHaveCount(4);
  await page.screenshot({ path: test.info().outputPath("reshaping.png") });
  const original = structuredClone(scene.zones[0].polygon_geo);

  const target = await centerOf(points(page).nth(2));
  const moved = await geoAt(page, target.x - 40, target.y + 30);
  await drag(page, points(page).nth(2), -40, 30);
  await expect(button(editor(page), "Remove point 3")).toBeEnabled();
  await page.waitForTimeout(TWO_POLLS_MS);
  await expect(points(page)).toHaveCount(4);

  await sides(page).nth(0).click();
  await expect(points(page)).toHaveCount(5);
  // A click beside the outline is no point.
  await page.mouse.click(600, 860);
  await expect(points(page)).toHaveCount(5);
  await points(page).nth(4).click();
  await button(editor(page), "Remove point 5").click();
  await expect(points(page)).toHaveCount(4);

  const drawn = (await drawnRing(map)).slice(0, -1).map(([lon, lat]) => [lat, lon]);
  await button(editor(page), "Save outline").click();
  await expect(editor(page)).toHaveCount(0);
  const [request] = api.requestsTo(PUT_ZONE);
  const { polygon_geo: polygon, ...rest } = request.body;
  expect(polygon).toEqual(drawn);
  expect([polygon[0], polygon[2]]).toEqual([original[0], original[1]]);
  expect(polygon[1][0]).toBeCloseTo(original[0][0], 6);
  expectSamePlaces([polygon[3]], [moved], 6);
  expect(rest).toMatchObject({ id: "zone-pond", name: "Pond", zone_type: "interest_zone", properties: { note: "nesting" } });
});

test("Cancel and Escape restore the outline and send nothing", async ({ page, open, api, scene, map }) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  for (const leave of [() => button(editor(page), "Cancel").click(), () => page.keyboard.press("Escape")]) {
    await button(row, "Edit outline").click();
    await waitForStillMap(page);
    await drag(page, points(page).nth(1), 30, -30);
    await expect(button(editor(page), "Remove point 2")).toBeEnabled();
    await leave();
    await expect(editor(page)).toHaveCount(0);
    await expect(points(page)).toHaveCount(0);
    expect(await drawnRing(map)).toEqual([]);
  }
  const [shown] = await map.sourceFeatures("zone:zone-pond");
  expect(shown.geometry.coordinates[0].slice(0, 4).map(([lon, lat]) => [lat, lon])).toEqual(scene.zones[0].polygon_geo);
  expect(api.requestsTo(PUT_ZONE)).toEqual([]);
});

test("a crossing outline and one with two points are not saved, with the reason", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await waitForStillMap(page);
  const [first, second] = [await centerOf(points(page).nth(0)), await centerOf(points(page).nth(1))];
  // Point 1 to the far side of point 2.
  await drag(page, points(page).nth(0), second.x - first.x + 60, -60);
  await expect(editor(page).getByRole("status")).toContainText("crosses itself");
  await button(editor(page), "Save outline").click();
  await expect(editor(page).getByRole("alert")).toContainText("Not saved. The outline crosses itself");
  await button(editor(page), "Remove point 1").click();
  await points(page).nth(0).focus();
  await page.keyboard.press("Delete");
  await expect(points(page)).toHaveCount(2);
  await button(editor(page), "Save outline").click();
  await expect(editor(page).getByRole("alert")).toContainText("at least 3 points: add 1 more point");
  expect(api.requestsTo(PUT_ZONE)).toEqual([]);
});

test("a failed save keeps the drawn outline, also over a visit to another page", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  const allow = api.override(PUT_ZONE, { status: 500, json: { detail: "disk full" } });
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await waitForStillMap(page);
  await drag(page, points(page).nth(1), 30, -30);
  await button(editor(page), "Save outline").click();
  await expect(editor(page).getByRole("alert")).toContainText("Not saved: HTTP 500: disk full");
  const refused = api.requestsTo(PUT_ZONE)[0].body.polygon_geo;
  await page.locator('a[href^="/settings"]').first().click();
  await expect(editor(page)).toHaveCount(0);
  await page.locator('a[href="/cop"]').first().click();
  await expect(points(page)).toHaveCount(4);
  await waitForStillMap(page);
  allow();
  await button(editor(page), "Save outline").click();
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones[0].polygon_geo).toEqual(refused);
});

test("deleting asks, names the zone and says who uses it; a refusal keeps it", async ({ page, open, api, scene }) => {
  serveZones(api, scene, {
    "zone-pond": {
      no_go_node_ids: ["porch-camera"], speech_capture: "denied", rules: [{ id: "drone-alert", enabled: true }],
    },
  });
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Delete").click();
  const question = row.getByRole("group", { name: "Delete zone Pond?" });
  await expect(question).toContainText("the camera porch-camera may not aim into it. Once it is deleted, the camera can aim");
  await expect(question).toContainText("Speech is never captured in it");
  await expect(question).toContainText("“drone-alert”");
  await page.screenshot({ path: test.info().outputPath("deleting.png") });
  await button(question, "Keep it").click();
  await expect(question).toHaveCount(0);
  expect(api.requestsTo(DELETE_ZONE)).toEqual([]);

  const allow = api.override(DELETE_ZONE, { status: 500, json: { detail: "database is locked" } });
  await button(row, "Delete").click();
  await button(question, "Delete zone").click();
  await expect(row.getByRole("alert")).toContainText("Not deleted: HTTP 500: database is locked");
  await expect(row).toBeVisible();
  allow();
  await button(row, "Delete").click();
  await button(question, "Delete zone").click();
  await expect(row).toHaveCount(0);
  await expect(zonesSection(page).getByText("Road")).toBeVisible();
  await expect(button(zonesSection(page), "Add zone")).toBeFocused();
});

test("a delete asks again when a camera came to depend on the zone, and says when it could not check", async ({
  page, open, api, scene,
}) => {
  const usage = {};
  serveZones(api, scene, usage);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Delete").click();
  await expect(row).toContainText("No alert rule, camera or speech setting uses it.");
  usage["zone-pond"] = { no_go_node_ids: ["porch-camera"] };
  await button(row, "Delete zone").click();
  await expect(row).toContainText("Camera no-go zone");
  await expect(row.getByRole("alert")).toContainText("Not deleted yet");
  expect(api.requestsTo(DELETE_ZONE)).toEqual([]);
  await button(row, "Keep it").click();
  api.override(ZONE_USAGE, { status: 503, json: { detail: "busy" } });
  await button(row, "Delete").click();
  await expect(row).toContainText("Could not check what uses this zone (HTTP 503: busy)");
});

test("a new outline for a camera no-go zone is confirmed first", async ({ page, open, api, scene }) => {
  serveZones(api, scene, { "zone-pond": { no_go_node_ids: ["porch-camera"] } });
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await waitForStillMap(page);
  await drag(page, points(page).nth(1), 30, -30);
  await button(editor(page), "Save outline").click();
  await expect(editor(page).getByRole("alert")).toContainText("the camera can aim at everything outside it");
  await page.screenshot({ path: test.info().outputPath("confirming.png") });
  await page.keyboard.press("Escape");
  await expect(button(editor(page), "Save outline")).toBeVisible();
  expect(api.requestsTo(PUT_ZONE)).toEqual([]);
  await button(editor(page), "Save outline").click();
  await button(editor(page), "Save new outline").click();
  await expect(editor(page)).toHaveCount(0);
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
});

test("add, move, rename and delete with the keyboard alone", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await openZones(page);
  await waitForStillMap(page);
  await button(zonesSection(page), "Add zone").focus();
  await page.keyboard.press("Enter");
  await expect(editor(page)).toBeFocused();
  await page.keyboard.press("Tab");
  await page.keyboard.type("Barn");
  const halfWidth = editor(page).getByLabel("Half-width in metres");
  await halfWidth.focus();
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.press("Delete");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(editor(page).getByRole("alert")).toContainText("enter a number");
  await expect(points(page)).toHaveCount(0);
  await halfWidth.focus();
  await page.keyboard.type("40");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(points(page)).toHaveCount(4);
  await waitForStillMap(page);
  await points(page).nth(0).focus();
  const before = await centerOf(points(page).nth(0));
  await page.keyboard.press("ArrowLeft");
  await expect.poll(async () => Math.round((await centerOf(points(page).nth(0))).x - before.x)).toBe(-8);
  await expect(points(page).nth(0)).toBeFocused();
  await button(editor(page), "Save zone").focus();
  await page.keyboard.press("Enter");
  await expect(editor(page)).toHaveCount(0);
  const [saved] = api.requestsTo(PUT_ZONE);
  const heightM = (saved.body.polygon_geo[2][0] - saved.body.polygon_geo[1][0]) * 111_195;
  expect(heightM).toBeCloseTo(80, 0);

  const row = zonesSection(page).locator("details").filter({ hasText: "Barn" });
  await expect(row.locator("summary")).toBeFocused();
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(row.getByLabel("New name")).toBeFocused();
  await page.keyboard.type("Stable");
  await page.keyboard.press("Enter");
  const renamed = zonesSection(page).locator("details").filter({ hasText: "Stable" });
  await expect(renamed.locator("summary")).toBeFocused();
  await button(renamed, "Delete").focus();
  await page.keyboard.press("Enter");
  await expect(button(renamed, "Keep it")).toBeFocused();
  await expect(button(renamed, "Delete zone")).toBeEnabled();
  await page.keyboard.press("Shift+Tab");
  await page.keyboard.press("Enter");
  await expect(renamed).toHaveCount(0);
  expect(api.requestsTo(DELETE_ZONE)).toHaveLength(1);
});

test("a zone without an outline says so and can be drawn", async ({ page, open, api, scene }) => {
  scene.zones[0].polygon_geo = [];
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await expect(row).toContainText("no outline yet");
  await button(row, "Edit outline").click();
  await expect(editor(page)).toContainText("Click or tap the map to place points");
});

test("the map menu starts a zone as a square around the point; a blank size is not a size", async ({
  page, open, api, scene,
}) => {
  serveZones(api, scene);
  await open("/cop");
  await openZones(page);
  await waitForStillMap(page);
  const place = await geoAt(page, 700, 640);
  await page.mouse.click(700, 640, { button: "right" });
  await page.getByRole("button", { name: "Draw zone from here" }).click();
  await expect(points(page)).toHaveCount(4);
  await editor(page).getByLabel("Name", { exact: true }).fill("Around here");
  const halfWidth = editor(page).getByLabel("Half-width in metres");
  await halfWidth.fill("");
  await expect(editor(page).getByRole("alert")).toContainText("enter a number");
  await button(editor(page), "Save zone").click();
  await expect(editor(page)).toContainText("Not saved. Half-width: enter a number");
  expect(api.requestsTo(PUT_ZONE)).toEqual([]);
  await halfWidth.fill("50");
  await button(editor(page), "Save zone").click();
  await expect(editor(page)).toHaveCount(0);
  const polygon = api.requestsTo(PUT_ZONE)[0].body.polygon_geo;
  expect((polygon[2][0] - polygon[0][0]) * 111_195).toBeCloseTo(100, 0);
  expect((polygon[2][0] + polygon[0][0]) / 2).toBeCloseTo(place[0], 6);
});
