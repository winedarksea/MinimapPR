// The live map when it is reached from another page of the app, not by loading its address.
const { VIEWPORTS, expect, test } = require("./support/harness");

const linkTo = (page, name) => page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name });

/** Maps that still hold their memory; `maplibregl.Map.remove()` sets `_removed`. */
const livingMaps = (page) => page.evaluate(() => globalThis.__uxMaps.filter((map) => !map._removed).length);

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
