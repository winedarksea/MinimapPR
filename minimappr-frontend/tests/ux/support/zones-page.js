// What the specs about zones share: the zones pane, the outline editor and a server that keeps zones.
const { expect } = require("./harness");
const { showPanel } = require("./live-map-panels");

const PUT_ZONE = "PUT /api/v1/zones/:id";
const DELETE_ZONE = "DELETE /api/v1/zones/:id";
const ZONE_USAGE = "GET /api/v1/zones/:id/usage";
const UNUSED = {
  zone_id: "", no_go_node_ids: [], speech_capture: null, rules: [], discards_sounds: "none",
  has_sounds_reported_only_inside: false,
};
const LIST_ZONES = "GET /api/v1/zones";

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
  await showPanel(page, "Birds & calls");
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

/** Longer than it takes from a click to the start of the movement it causes. */
const STILL_MAP_MS = 300;

// The waits below have no limit of their own, only that of the test: how long a page takes depends
// on what else the machine does.

/**
 * The map stands still, so that places on the screen stay where they are. Not `map.loaded()`: on a
 * loaded machine that is hardly ever true, as each poll gives the map new data to draw.
 */
async function waitForStillMap(page) {
  await page.evaluate(async (stillMs) => {
    const camera = () => {
      const map = globalThis.__uxMaps?.at(-1);
      return map?.getSource("zone-draft") && !map.isMoving() && JSON.stringify([map.getCenter(), map.getZoom()]);
    };
    for (let before = null, now = camera(); !now || now !== before; now = camera()) {
      before = now;
      await new Promise((resolve) => setTimeout(resolve, stillMs));
      await new Promise((resolve) => requestAnimationFrame(resolve));
    }
  }, STILL_MAP_MS);
}

/** Two more answers with the stored zones, asked for after this moment. */
async function waitForTwoPolls(api) {
  const before = api.requestsTo(LIST_ZONES).length;
  // The third request is sent after the second answer.
  await expect.poll(() => api.requestsTo(LIST_ZONES).length, { timeout: 0 }).toBeGreaterThanOrEqual(before + 3);
}

const PAGE_REQUEST_LIMIT_MS = 10_000;

/** From now on the page waits for an answer as long as the test takes to give it. */
const waitForAnswersWithoutLimit = (page) => page.evaluate((limitMs) => {
  const setTimer = globalThis.setTimeout;
  globalThis.setTimeout = (task, delayMs, ...rest) => (delayMs === limitMs ? 0 : setTimer(task, delayMs, ...rest));
}, PAGE_REQUEST_LIMIT_MS);

/** The next request to `key` is carried out by `store`, and its answer lost. Afterwards the server answers again. */
function loseNextAnswer(api, key, store) {
  const undo = api.override(key, (request) => {
    undo();
    store(request);
    return { status: 504, json: { detail: "gateway timeout" } };
  });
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
  // Each move redraws the map, which takes seconds on a loaded machine: no more than a drag needs.
  await page.mouse.move(from.x + dx / 2, from.y + dy / 2);
  await page.mouse.move(from.x + dx, from.y + dy);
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
  ZONE_USAGE,
  button,
  centerOf,
  drag,
  drawSquare,
  drawnRing,
  editor,
  expectSamePlaces,
  geoAt,
  loseNextAnswer,
  openZone,
  openZones,
  points,
  serveZones,
  sides,
  waitForAnswersWithoutLimit,
  waitForStillMap,
  waitForTwoPolls,
  zoneRow,
  zonesSection,
};
