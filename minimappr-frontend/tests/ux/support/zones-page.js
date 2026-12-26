// What the specs about zones share: the zones pane, the outline editor and a server that keeps zones.
const { expect } = require("./harness");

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

/** By its whole name: "Stable" is not "BarnStable". */
const zoneRow = (page, name) => zonesSection(page).locator("details").filter({ has: page.getByText(name, { exact: true }) });

async function openZones(page) {
  const heading = page.getByRole("heading", { name: /Zones/ }).getByRole("button");
  await expect(heading).toContainText(/\d|None/);
  if ((await heading.getAttribute("aria-expanded")) !== "true") await heading.click();
  await expect(button(zonesSection(page), "Add zone")).toBeVisible();
}

async function openZone(page, name) {
  await openZones(page);
  const row = zoneRow(page, name);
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

async function centerOf(locator) {
  const box = await locator.boundingBox();
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

/** A new zone called `name`, with a square of the usual size on the map. */
async function drawSquare(page, name) {
  await openZones(page);
  await waitForStillMap(page);
  await button(zonesSection(page), "Add zone").click();
  await button(editor(page), "Place in the middle of the map").click();
  await expect(points(page)).toHaveCount(4);
  await editor(page).getByLabel("Name", { exact: true }).fill(name);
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

module.exports = {
  DELETE_ZONE,
  PUT_ZONE,
  TWO_POLLS_MS,
  ZONE_USAGE,
  button,
  centerOf,
  drag,
  drawSquare,
  drawnRing,
  editor,
  expectSamePlaces,
  geoAt,
  openZone,
  openZones,
  points,
  serveZones,
  sides,
  waitForStillMap,
  zoneRow,
  zonesSection,
};
