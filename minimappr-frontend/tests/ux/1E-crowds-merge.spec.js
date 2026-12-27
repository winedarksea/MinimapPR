// Crowds of birds that merge or split while a list is in use, and where the focus goes.
const { expect, test } = require("./support/harness");
const { secondsAgoNs } = require("./support/scene");

const PLACE = { lat: 40.0001619, lon: -87.9997182, alt_m: 226 };
/** A crowd of its own at zoom 18, one crowd with the birds at `PLACE` at zoom 14. */
const PLACE_FURTHER_NORTH = { ...PLACE, lat: PLACE.lat + 0.0016 };
const BETWEEN = [PLACE.lon, PLACE.lat + 0.0008];

const birdLabel = (page, id) => page.locator(`.map-bird-label[data-entity-id="${id}"]`);
const crowdChip = (page) => page.locator(".map-bird-crowd-chip");
const openList = (page) => page.locator(".map-bird-crowd-list:not([hidden])");
const mapCanvas = (page) => page.locator(".maplibregl-canvas");

function birdsAt(prefix, count, position, firstHeardSecondsAgo) {
  return Array.from({ length: count }, (_, index) => ({
    id: `${prefix}-${index}`, state: "pinpointed", label_category: "wildlife", species_top_label: `${prefix} ${index}`,
    species_top_probability: 0.9, species_belief: {}, reporting_node_id: "creek", reporting_node_ids: ["creek"],
    position_m: null, position_geo: { ...position }, horizontal_uncertainty_m: 7.6, uncertainty_ellipse: null, bearing: null,
    track_id: null, canonical_detection_id: null, detection_count: 2, absorbed_detection_count: 1,
    first_heard_ns: secondsAgoNs(firstHeardSecondsAgo - index), last_heard_ns: secondsAgoNs(5),
    last_pulse_ns: secondsAgoNs(5), last_spatial_update_ns: secondsAgoNs(65),
  }));
}

/** 12 birds in the south (9 listed) and 8 in the north (5 listed). */
const twoCrowds = (north = PLACE_FURTHER_NORTH) => [...birdsAt("south", 12, PLACE, 400), ...birdsAt("north", 8, north, 200)];

const jumpTo = (page, center, zoom) => page.evaluate(
  (view) => { globalThis.__uxMaps.at(-1).jumpTo(view); }, { center, zoom },
);

async function openTwoCrowds({ page, open, scene }) {
  scene.entities.entities = twoCrowds();
  await open("/cop");
  await expect(birdLabel(page, "north-0")).toBeVisible();
  await jumpTo(page, BETWEEN, 18);
  await expect(crowdChip(page)).toHaveCount(2);
}

async function openListWith(page, id) {
  await page.locator(".map-bird-crowd").filter({ has: birdLabel(page, id) }).locator(".map-bird-crowd-chip").focus();
  await page.keyboard.press("Enter");
  await birdLabel(page, id).focus();
}

const isWithinItsList = (page, id) => birdLabel(page, id).evaluate((label) => {
  const [box, list] = [label, label.parentElement].map((element) => element.getBoundingClientRect());
  return box.top >= list.top - 1 && box.bottom <= list.bottom + 1;
});

async function expectFocusInOpenList(page, id, crowdCount) {
  await expect(crowdChip(page)).toHaveCount(crowdCount);
  await expect(openList(page)).toHaveCount(1);
  await expect(openList(page).locator(birdLabel(page, id))).toBeFocused();
  expect(await isWithinItsList(page, id)).toBe(true);
}

for (const id of ["north-7", "south-7"]) {
  test(`the list with ${id} focused stays open when zooming merges and splits crowds`, async ({ page, open, scene }) => {
    await openTwoCrowds({ page, open, scene });
    await openListWith(page, id);
    await jumpTo(page, BETWEEN, 14);
    await expectFocusInOpenList(page, id, 1);
    await jumpTo(page, BETWEEN, 18);
    await expectFocusInOpenList(page, id, 2);
  });
}

test("the list in use stays open when the birds themselves come together and part", async ({ page, open, scene }) => {
  await openTwoCrowds({ page, open, scene });
  await openListWith(page, "north-7");
  scene.entities.entities = twoCrowds(PLACE);
  await expectFocusInOpenList(page, "north-7", 1);
  scene.entities.entities = twoCrowds();
  await expectFocusInOpenList(page, "north-7", 2);
});

test("an open list without the focus stays open when a larger, closed one joins it", async ({ page, open, scene }) => {
  await openTwoCrowds({ page, open, scene });
  await openListWith(page, "north-7");
  await mapCanvas(page).focus();
  await jumpTo(page, BETWEEN, 14);
  await expect(crowdChip(page)).toHaveCount(1);
  await expect(openList(page)).toHaveCount(1);
  await expect(mapCanvas(page)).toBeFocused();
});

test("when a focused label on the map is gone, the focus goes to the nearest one, then to the map", async ({ page, open, scene }) => {
  scene.entities.entities = [...birdsAt("south", 2, PLACE, 400), ...birdsAt("north", 1, PLACE_FURTHER_NORTH, 200)];
  await open("/cop");
  await expect(birdLabel(page, "north-0")).toBeVisible();
  await jumpTo(page, BETWEEN, 18);
  await birdLabel(page, "south-0").focus();
  for (const [goneId, nextFocus] of [
    ["south-0", birdLabel(page, "south-1")], ["south-1", birdLabel(page, "north-0")], ["north-0", mapCanvas(page)],
  ]) {
    scene.entities.entities = scene.entities.entities.filter((entity) => entity.id !== goneId);
    await expect(birdLabel(page, goneId)).toHaveCount(0);
    await expect(nextFocus).toBeFocused();
  }
});

test("an open list stays on the map when its chip leaves it", async ({ page, open, scene }) => {
  scene.entities.entities = birdsAt("south", 12, PLACE, 400);
  await open("/cop");
  await expect(crowdChip(page)).toHaveCount(1);
  await jumpTo(page, [PLACE.lon, PLACE.lat], 18);
  await openListWith(page, "south-7");
  const { width, height } = await mapCanvas(page).boundingBox();
  for (const [x, y] of [[0, height], [0, -height], [width, 0], [-width, 0]]) {
    await jumpTo(page, [PLACE.lon, PLACE.lat], 18);
    await page.evaluate((offset) => { globalThis.__uxMaps.at(-1).panBy(offset, { duration: 0 }); }, [x, y]);
    const sidesOutside = () => openList(page).evaluate((list) => {
      const [box, map] = [list, globalThis.__uxMaps.at(-1).getContainer()].map((element) => element.getBoundingClientRect());
      return Object.entries({
        left: box.left < map.left, right: box.right > map.right, top: box.top < map.top, bottom: box.bottom > map.bottom,
        flat: box.height < 60,
      }).filter(([, isFault]) => isFault).map(([side]) => side);
    });
    await expect.poll(sidesOutside, { message: `map moved by ${x}, ${y}` }).toEqual([]);
  }
});
