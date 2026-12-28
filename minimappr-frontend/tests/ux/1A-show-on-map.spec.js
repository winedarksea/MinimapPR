// From the page of a call to its place on the live map.
const { expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");
const { waitForStillMap } = require("./support/zones-page");

const DETAIL = "GET /api/v1/detections/:id";
const actionBar = (page) => page.getByRole("group", { name: "Decision" });
const button = (root, name) => root.getByRole("button", { name, exact: true });
const inspector = (page) => page.getByLabel("Selected entity inspector");
const mapLink = (page) => page.getByRole("link", { name: "Show on map" });

const MAP_PLACES = [["call-2", "Song Sparrow", true], ["call-3", "Blue Jay", true], ["call-1", "American Robin", false]];
for (const [id, name, isOffered] of MAP_PLACES) {
  test(`from Review to the map: ${id}, ${name}`, async ({ page, open, map, scene }) => {
    // Older than what the live lists hold.
    const [stored] = findDetection(scene, id);
    scene.analytics_label_detail.recent.push(stored);
    await open(`/review?call=${id}`);
    await expect(button(actionBar(page), "Confirm")).toBeEnabled();
    const link = page.getByRole("link", { name: "Show on map" });
    if (!isOffered) return expect(link).toHaveCount(0);
    scene.detections = scene.detections.filter((call) => call.id !== id);
    await link.click();
    await expect(page).toHaveURL(new RegExp(`/cop\\?call=${id}$`));
    await expect.poll(() => map.featureIds("cop-highlight")).toEqual([id]);
    await expect(page.getByLabel("Selected entity inspector")).toContainText(name);
    const place = id === "call-3" ? stored.feature_summary.localization_solve_bearing.origin_geo : stored.position_geo;
    await expect.poll(() => page.evaluate(({ lat, lon }) => {
      const center = globalThis.__uxMaps.at(-1).getCenter();
      return Math.abs(center.lat - lat) + Math.abs(center.lng - lon);
    }, place)).toBeLessThan(1e-4);
  });
}

for (const modifier of ["Control", "Shift"]) {
  test(`${modifier} and a click open another tab with the call, and change nothing in this one`, async ({ page, open, context }) => {
    await open("/review?call=call-2");
    const opened = context.waitForEvent("page");
    await mapLink(page).click({ modifiers: [modifier] });
    const other = await opened;
    await expect(inspector(other)).toContainText("Song Sparrow");
    await expect(page).toHaveURL(/\/review\?call=call-2/);
    await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: /Live/ }).click();
    await expect(page.locator("#mmp-map")).toBeVisible();
    await expect(inspector(page)).toHaveCount(0);
  });
}

test("a call that was deleted meanwhile is said to be gone, with nothing to play or review", async ({ page, open, api, scene }) => {
  await open("/review?call=call-2");
  await expect(mapLink(page)).toBeVisible();
  scene.detections = scene.detections.filter((call) => call.id !== "call-2");
  api.override(DETAIL, ({ params }) => params.id === "call-2" && { status: 404, json: { detail: "Detection not found" } });
  await mapLink(page).click();
  await expect(inspector(page)).toContainText("This call is no longer stored, so there is nothing to play or review.");
  await expect(inspector(page).getByRole("link")).toHaveCount(0);
  await expect(inspector(page).locator(".selected-item-body").getByRole("button")).toHaveCount(0);
});

test("a call that could not be loaded is not called gone, and can be asked for again", async ({ page, open, api, scene }) => {
  // In no live list, so nothing is known of it but what the server answers.
  scene.analytics_label_detail.recent.push(findDetection(scene, "call-2")[0]);
  scene.detections = scene.detections.filter((call) => call.id !== "call-2");
  await open("/review?call=call-2");
  await expect(mapLink(page)).toBeVisible();
  const undo = api.override(DETAIL, { status: 503, json: { detail: "busy" } });
  await mapLink(page).click();
  await expect(inspector(page).getByRole("alert")).toContainText("could not be loaded: HTTP 503: busy");
  await expect(inspector(page)).not.toContainText("no longer stored");
  undo();
  await button(inspector(page), "Try again").click();
  await expect(inspector(page)).toContainText("Song Sparrow");
});

test("the drawer and the page of a call keep the zone of the table", async ({ page, open }) => {
  await open("/analysis/labels/American%20Robin?tz=Asia%2FKolkata");
  const row = page.locator(".label-recent-table tbody tr").first();
  const shown = "2026-06-10 20:29:40 +05:30";
  await expect(row.locator("time")).toHaveText(shown);
  await button(row, "Open clip").click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expect(drawer.locator("time")).toHaveText([shown, shown]);
  await drawer.getByRole("link", { name: "Full page" }).click();
  await expect(page).toHaveURL(/\/audio\/d\/call-0\?tz=Asia%2FKolkata$/);
  await expect(page.locator(".audio-layout time")).toHaveText([shown, shown]);
  await page.goBack();
  await expect(row).toBeVisible();
  await row.getByRole("link", { name: "Full page" }).click();
  await expect(page.locator(".audio-layout time")).toHaveText([shown, shown]);
});

test("a call that cannot be loaded is still named, by its id", async ({ page, open, api }) => {
  api.override(DETAIL, { status: 503, json: { detail: "busy" } });
  await open("/audio/d/call-0");
  await expect(page.getByRole("heading", { level: 2 })).toHaveText("Call call-0");
});

const center = (page) => page.evaluate(() => {
  const { lng, lat } = globalThis.__uxMaps.at(-1).getCenter();
  return [lng.toFixed(5), lat.toFixed(5)];
});
async function dragMap(page) {
  const box = await page.locator("#mmp-map").boundingBox();
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
  const atFirst = await center(page);
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 90, y + 60, { steps: 6 });
  await page.mouse.up();
  await expect.poll(() => center(page)).not.toEqual(atFirst);
  await waitForStillMap(page);
}

test("a map moved while the call was loading stays there; the next “Show on map” goes to the call", async ({ page, open, api, scene }) => {
  const [stored] = findDetection(scene, "call-2");
  scene.analytics_label_detail.recent.push(stored);
  scene.detections = scene.detections.filter((call) => call.id !== "call-2");
  await open("/review?call=call-2");
  await expect(mapLink(page)).toBeVisible();
  let answer;
  const undo = api.override(DETAIL, () => new Promise((resolve) => { answer = () => resolve({ status: 200, json: stored }); }));
  await mapLink(page).click();
  await expect(inspector(page)).toContainText("Loading this call");
  await expect(page.locator("#mmp-map .mmpr-map-icon-node").first()).toBeAttached();
  await waitForStillMap(page);
  await dragMap(page);
  const moved = await center(page);
  answer();
  undo();
  await expect(inspector(page)).toContainText("Song Sparrow");
  await page.waitForTimeout(800);
  expect(await center(page)).toEqual(moved);
  await inspector(page).getByRole("link", { name: "Review" }).click();
  await mapLink(page).click();
  const near = (value) => Number(value).toFixed(3);
  await expect.poll(async () => (await center(page)).map(near))
    .toEqual([near(stored.position_geo.lon), near(stored.position_geo.lat)]);
});

test("a map moved while the node of a call was loading stays there", async ({ page, open, scene }) => {
  const { nodes, detections, tracks } = scene;
  const [heard] = findDetection(scene, "call-1");
  scene.analytics_label_detail.recent.push(heard);
  Object.assign(scene, { nodes: [], detections: [], tracks: [] });
  await open("/cop?call=call-1");
  await expect(inspector(page)).toContainText("American Robin");
  await waitForStillMap(page);
  await dragMap(page);
  const moved = await center(page);
  Object.assign(scene, { nodes, detections, tracks });
  await expect(page.locator("#mmp-map .mmpr-map-icon-node").first()).toBeAttached();
  await page.waitForTimeout(800);
  expect(await center(page)).toEqual(moved);
});

test("a call that is gone stays gone after a visit to another page", async ({ page, open, api, scene }) => {
  scene.detections = scene.detections.filter((call) => call.id !== "call-2");
  api.override(DETAIL, ({ params }) => params.id === "call-2" && { status: 404, json: { detail: "Detection not found" } });
  await open("/cop?call=call-2");
  const gone = "This call is no longer stored, so there is nothing to play or review.";
  await expect(inspector(page)).toContainText(gone);
  const goTo = (name) => page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name }).click();
  await goTo(/Review/);
  await expect(page).toHaveURL(/\/review/);
  await goTo(/Live/);
  await expect(page).toHaveURL(/\/cop$/);
  await expect(inspector(page)).toContainText(gone);
  await expect(inspector(page).getByRole("link")).toHaveCount(0);
});
