// The live map when it is reached from another page of the app, not by loading its address.
const { VIEWPORTS, expect, test } = require("./support/harness");
const { waitForStillMap } = require("./support/zones-page");

const linkTo = (page, name) => page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name });

/** Maps that still hold their memory; `maplibregl.Map.remove()` sets `_removed`. */
const livingMaps = (page) => page.evaluate(() => globalThis.__uxMaps.filter((map) => !map._removed).length);

const layersThat = (page, areShown) => page.evaluate((shown) => globalThis.__uxMaps.at(-1).getStyle().layers
  .filter((layer) => (layer.layout?.visibility !== "none") === shown).map((layer) => layer.id).sort(), areShown);
const shownLayers = (page) => layersThat(page, true);
const hiddenLayers = (page) => layersThat(page, false);

async function expectWholeMap(page, map, viewport) {
  await expect(page.locator("#mmp-map canvas.maplibregl-canvas")).toBeVisible();
  // It fills its place, which it did not have when it was made.
  await expect
    .poll(() => page.evaluate(() => {
      const place = document.querySelector("#mmp-map");
      const canvas = place.querySelector("canvas.maplibregl-canvas");
      return Math.abs(canvas.clientWidth - place.clientWidth) + Math.abs(canvas.clientHeight - place.clientHeight);
    }))
    .toBeLessThan(4);
  expect((await page.locator("#mmp-map").boundingBox()).width).toBeGreaterThan(viewport.width / 4);
  const nodesInView = () => page.locator("#mmp-map .mmpr-map-icon-node").evaluateAll((markers) => markers.filter((marker) => {
    const [box, place] = [marker, document.querySelector("#mmp-map")].map((element) => element.getBoundingClientRect());
    return box.left > place.left && box.right < place.right && box.top > place.top && box.bottom < place.bottom;
  }).length);
  await expect.poll(nodesInView).toBeGreaterThan(0);
  const birdsAndCalls = async () => (await map.featureIds("detections")).length + (await map.featureIds("bird-entity-points")).length;
  await expect.poll(birdsAndCalls).toBeGreaterThan(0);
  await expect.poll(() => map.sourceIds()).toContain("zone-draft");
  await expect(page.locator(".maplibregl-map")).toHaveCount(1);
  expect(await livingMaps(page)).toBe(1);
}

for (const [size, viewport] of [["phone", VIEWPORTS.phone], ["laptop", VIEWPORTS.laptop]]) {
  for (const address of ["/analysis/daily", "/review", "/settings/config"]) {
    test(`from ${address} the live map shows at once on a ${size}`, async ({ page, open, map }) => {
      test.slow();
      await page.setViewportSize(viewport);
      await open(address);
      const live = linkTo(page, /Live/);
      await expect(live).toBeVisible();
      await live.click();
      await expect(page).toHaveURL(/\/(cop)?$/);
      await expectWholeMap(page, map, viewport);
    });
  }

  test(`the heatmap page and the live map share one map on a ${size}`, async ({ page, open, map, scene }) => {
    test.slow();
    await page.setViewportSize(viewport);
    const live = async () => {
      await linkTo(page, /Live/).click();
      await expectWholeMap(page, map, viewport);
      expect(await map.sourceIds(), "no heat on the live map").not.toContain("heatmap");
      expect(await hiddenLayers(page)).toEqual([]);
    };
    const heatmap = async () => {
      await expect.poll(async () => (await map.sourceFeatures("heatmap")).length).toBe(scene.analytics_heatmap.bins.length);
      await expect(page.locator("#mmp-map canvas.maplibregl-canvas")).toBeVisible();
      await expect(page.locator(".maplibregl-marker:visible")).toHaveCount(0);
      await expect.poll(() => shownLayers(page)).toEqual(["osm", "heatmap"].sort());
      expect(await livingMaps(page)).toBe(1);
    };
    await open("/analysis/heatmap");
    await heatmap();
    await live();
    await page.evaluate(() => globalThis.__uxMaps.at(-1).stop().jumpTo({ zoom: 15.5 }));
    await linkTo(page, /Analysis/).click();
    await page.getByRole("link", { name: "Heatmap", exact: true }).click();
    await heatmap();
    await live();
    expect(await page.evaluate(() => globalThis.__uxMaps.at(-1).getZoom()), "the zoom of the live map").toBeCloseTo(15.5, 3);
    await page.goBack();
    await heatmap();
    await page.goForward();
    await expectWholeMap(page, map, viewport);
    expect(await map.sourceIds()).not.toContain("heatmap");
  });

  test(`the live map keeps the place it was moved to after a visit to another page on a ${size}`, async ({ page, open, map, scene }) => {
    test.slow();
    await page.setViewportSize(viewport);
    await open("/review");
    const live = async () => {
      await linkTo(page, /Live/).click();
      await expect(page.locator("#mmp-map canvas.maplibregl-canvas")).toBeVisible();
      await waitForStillMap(page);
    };
    const camera = () => page.evaluate(() => {
      const liveMap = globalThis.__uxMaps.at(-1);
      return [liveMap.getCenter().lng.toFixed(5), liveMap.getCenter().lat.toFixed(5), liveMap.getZoom().toFixed(3)];
    });
    await live();
    await expectWholeMap(page, map, viewport); // The first visit goes to where something is.
    await page.evaluate(() => globalThis.__uxMaps.at(-1).jumpTo({ center: [-88.004, 40.003], zoom: 15.5 }));
    const moved = await camera();
    await linkTo(page, /Review/).click();
    await expect(page.locator("#mmp-map")).toHaveCount(0);
    await live();
    expect(await camera(), "after Review").toEqual(moved);
    await linkTo(page, /Analysis/).click();
    await page.getByRole("link", { name: "Heatmap", exact: true }).click();
    await expect.poll(async () => (await map.sourceFeatures("heatmap")).length).toBe(scene.analytics_heatmap.bins.length);
    await live();
    expect(await camera(), "after the heatmap page").toEqual(moved);
  });

  test(`there and back again keeps one map on a ${size}`, async ({ page, open, map }) => {
    test.slow();
    await page.setViewportSize(viewport);
    await open("/analysis/daily");
    for (let turn = 0; turn < 3; turn += 1) {
      await linkTo(page, /Live/).click();
      await expectWholeMap(page, map, viewport);
      await linkTo(page, /Review/).click();
      await expect(page).toHaveURL(/\/review/);
      await expect(page.locator("#mmp-map")).toHaveCount(0);
    }
  });
}

const center = (page) => page.evaluate(() => {
  const { lng, lat } = globalThis.__uxMaps.at(-1).getCenter();
  return [lng.toFixed(5), lat.toFixed(5)];
});
const zoom = (page) => page.evaluate(() => globalThis.__uxMaps.at(-1).getZoom());

/** Until the server's lists have something in them; returns what puts it there. */
function emptyLists(scene) {
  const { nodes, detections, tracks } = scene;
  Object.assign(scene, { nodes: [], detections: [], tracks: [] });
  return () => Object.assign(scene, { nodes, detections, tracks });
}

async function drag(page, [x, y]) {
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 60, y + 40, { steps: 6 });
  await page.mouse.up();
}

const waysToMove = {
  "a drag": drag,
  "a notch of the wheel": async (page, middle) => {
    await page.mouse.move(...middle);
    await page.mouse.wheel(0, -100);
  },
  "ctrl and the wheel": async (page, middle) => {
    await page.mouse.move(...middle);
    await page.keyboard.down("Control");
    await page.mouse.wheel(0, -100);
    await page.keyboard.up("Control");
  },
  // With the keyboard: in the window of this test a dock lies over one of them.
  "the + button": (page) => page.getByRole("button", { name: "Zoom in" }).press("Enter"),
  "the - button": (page) => page.getByRole("button", { name: "Zoom out" }).press("Enter"),
};
for (const [way, move] of Object.entries(waysToMove)) {
  for (const visit of ["the same visit", "a later visit"]) {
    test(`after ${way} the map does not centre itself when the first record comes in ${visit}`, async ({ page, open, scene }) => {
      const fillLists = emptyLists(scene);
      await open("/cop");
      await waitForStillMap(page);
      const box = await page.locator("#mmp-map").boundingBox();
      const atFirst = [await center(page), await zoom(page)];
      await move(page, [box.x + box.width / 2, box.y + box.height / 2]);
      await expect.poll(async () => [await center(page), await zoom(page)]).not.toEqual(atFirst);
      await waitForStillMap(page);
      const moved = await center(page);
      if (visit === "a later visit") {
        await linkTo(page, /Review/).click();
        await expect(page.locator("#mmp-map")).toHaveCount(0);
      }
      fillLists();
      if (visit === "a later visit") await linkTo(page, /Live/).click();
      await expect(page.locator("#mmp-map .mmpr-map-icon-node").first()).toBeAttached();
      await waitForStillMap(page);
      expect(await center(page)).toEqual(moved);
    });
  }
}

test("a wheel on the heatmap page leaves the live map its first centring", async ({ page, open, map }) => {
  await open("/analysis/heatmap");
  await expect(page.locator("#mmp-map canvas.maplibregl-canvas")).toBeVisible();
  await waitForStillMap(page);
  const box = await page.locator("#mmp-map").boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -100);
  await waitForStillMap(page);
  await linkTo(page, /Live/).click();
  await expectWholeMap(page, map, page.viewportSize());
});

test("after “Show on map” the map stays where it is moved to while the lists are empty", async ({ page, open, api, scene }) => {
  await open("/review?call=call-2");
  emptyLists(scene);
  // Whatever arrived before is gone with the reload.
  await page.reload();
  await page.getByRole("link", { name: "Show on map" }).click();
  await expect(page.getByLabel("Selected entity inspector")).toContainText("Song Sparrow");
  await waitForStillMap(page);
  const box = await page.locator("#mmp-map").boundingBox();
  const atFirst = await center(page);
  await drag(page, [box.x + box.width / 2, box.y + box.height / 2]);
  await expect.poll(() => center(page), { intervals: [50] }).not.toEqual(atFirst);
  for (const list of ["nodes", "tracks", "detections"]) {
    const before = api.requestsTo(`GET /api/v1/${list}`).length;
    await expect.poll(() => api.requestsTo(`GET /api/v1/${list}`).length).toBeGreaterThan(before + 1);
  }
  await waitForStillMap(page);
  expect(await center(page), "not back at the call").not.toEqual(atFirst);
});
