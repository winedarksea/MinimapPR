// Birds close together on the map, what stands in for a call, and what a selected bird says later.
const { expect, test } = require("./support/harness");
const { waitForMap } = require("./support/map-probe");
const { detectionLike, entityEvent, secondsAgoNs } = require("./support/scene");

const CREEK = { lat: 40.0, lon: -88.0, alt_m: 220 };
const ROBIN_POSITION = { lat: 40.0001619, lon: -87.9997182, alt_m: 226 };
const SPECIES = [
  "American Robin", "Veery", "Wood Thrush", "Blue Jay", "House Wren", "Northern Cardinal",
  "Black-capped Chickadee", "American Goldfinch", "Red-winged Blackbird", "Song Sparrow", "Mourning Dove", "Downy Woodpecker",
];

const tray = (page) => page.getByLabel("Heard nearby");
const birdLabel = (page, id) => page.locator(`.map-bird-label[data-entity-id="${id}"]`);
const selectedBird = (page) => page.getByRole("region", { name: "Selected source" });
const crowdChip = (page) => page.locator(".map-bird-crowd-chip");
const trackMarkers = (page) => page.locator(".mmpr-map-icon-track");

function bird(id, state, changes = {}) {
  return {
    id, state, label_category: "wildlife", species_top_label: "American Robin", species_top_probability: 0.9,
    species_belief: {}, reporting_node_id: "creek", reporting_node_ids: ["creek"], position_m: null,
    position_geo: ROBIN_POSITION, horizontal_uncertainty_m: 7.6, uncertainty_ellipse: null,
    bearing: {
      origin_node_id: "creek", origin_geo: CREEK, bearing_deg: 53, half_width_deg: 12, range_min_m: null, range_max_m: null,
    },
    track_id: null, canonical_detection_id: null, detection_count: 2, absorbed_detection_count: 1,
    first_heard_ns: secondsAgoNs(90), last_heard_ns: secondsAgoNs(5), last_pulse_ns: secondsAgoNs(5),
    last_spatial_update_ns: secondsAgoNs(65), ...changes,
  };
}

const directionsAtCreek = () => SPECIES.map((name, index) => bird(`bird-${index}`, "direction_known", {
  species_top_label: name, first_heard_ns: secondsAgoNs(200 - index),
  bearing: { ...bird("x", "direction_known").bearing, bearing_deg: index * 30 },
}));

async function drawnCallIds(map) {
  const ids = await Promise.all(["detections", "detection-directions"].map((source) => map.featureIds(source)));
  return [...new Set(ids.flat())].sort();
}

async function setLayer(page, id, isShown) {
  const toggle = page.locator(`#map-layer-${id}`);
  if (!(await toggle.isVisible())) await page.getByRole("button", { name: "Map layers" }).click();
  await toggle.setChecked(isShown);
}

async function centerMapOn(page, { lat, lon }) {
  await waitForMap(page);
  await page.evaluate((center) => globalThis.__uxMaps.at(-1).jumpTo({ center, zoom: 18 }), [lon, lat]);
}

/** Ids of the bird labels that are not on top at their own middle. */
const coveredLabelIds = (page) => page.locator(".map-bird-label:visible").evaluateAll((labels) => labels.filter((label) => {
  const box = label.getBoundingClientRect();
  const onTop = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
  return !label.contains(onTop);
}).map((label) => label.dataset.entityId));

for (const tier of [null, "classification_only"]) {
  test(`a located call on a track of tier ${tier} stays on the map beside a direction`, async ({ page, open, map, scene }) => {
    scene.tracks[0].capability_tier = tier;
    scene.detections.push(detectionLike(scene, "call-0", { id: "call-on-track", track_id: "track-goose" }));
    scene.entities.entities = [bird("bird-goose", "direction_known", { track_id: "track-goose" })];
    await open("/cop");
    await expect(birdLabel(page, "bird-goose")).toBeVisible();
    await expect.poll(() => drawnCallIds(map)).toEqual(["call-0", "call-2", "call-3", "call-on-track"]);
  });
}

test("without the track layer a bird hides its linked call only", async ({ page, open, map, scene }) => {
  scene.detections.push(
    detectionLike(scene, "call-0", { id: "call-linked", track_id: "track-goose" }),
    detectionLike(scene, "call-0", { id: "call-other-bird", track_id: "track-goose" }),
    detectionLike(scene, "call-0", { id: "call-lost-track", track_id: "track-not-in-the-list" }),
  );
  scene.entities.entities = [
    bird("bird-goose", "pinpointed", { track_id: "track-goose", canonical_detection_id: "call-linked" }),
  ];
  await open("/cop");
  await expect(birdLabel(page, "bird-goose")).toBeVisible();
  await expect.poll(() => drawnCallIds(map)).toEqual(["call-0", "call-2", "call-3", "call-lost-track"]);
  await expect(trackMarkers(page)).toHaveCount(0);
  await setLayer(page, "tracks", false);
  await expect.poll(() => drawnCallIds(map)).toEqual(["call-0", "call-2", "call-3", "call-lost-track", "call-other-bird"]);
});

test("birds within a metre of each other can each be clicked", async ({ page, open, scene }) => {
  scene.entities.entities = [0, 1, 2, 3].map((index) => bird(`bird-${index}`, "pinpointed", {
    species_top_label: SPECIES[index], position_geo: { ...ROBIN_POSITION, lat: ROBIN_POSITION.lat + index * 0.000002 },
  }));
  await open("/cop");
  await expect(birdLabel(page, "bird-3")).toBeVisible();
  await centerMapOn(page, ROBIN_POSITION);
  await expect.poll(() => coveredLabelIds(page)).toEqual([]);
  for (const index of [0, 1, 2, 3]) {
    await birdLabel(page, `bird-${index}`).click();
    await expect(selectedBird(page)).toContainText(SPECIES[index]);
  }
});

test("many birds at one node are a short stack and a chip with the others", async ({ page, open, scene }) => {
  scene.entities.entities = directionsAtCreek();
  await open("/cop");
  await expect(crowdChip(page)).toHaveText("9 more birds");
  await centerMapOn(page, CREEK);
  await expect(page.locator(".map-bird-label:visible")).toHaveCount(3);
  await expect.poll(() => coveredLabelIds(page)).toEqual([]);

  await crowdChip(page).focus();
  await page.keyboard.press("Enter");
  await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator(".map-bird-label:visible")).toHaveCount(12);
  // A poll must not close the list or take the focus.
  await birdLabel(page, "bird-7").focus();
  scene.entities.entities[7].species_top_label = "Pine Siskin";
  await expect(birdLabel(page, "bird-7")).toContainText("Pine Siskin");
  await expect(birdLabel(page, "bird-7")).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(crowdChip(page)).toBeFocused();
  await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "false");

  await page.keyboard.press("Enter");
  await birdLabel(page, "bird-7").focus();
  await page.keyboard.press("Enter");
  await expect(selectedBird(page)).toContainText("Pine Siskin");
  // Now it has a label of its own on the map.
  await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "false");
  await expect(birdLabel(page, "bird-7")).toBeVisible();
  await expect(birdLabel(page, "bird-7")).toBeFocused();
  await expect(crowdChip(page)).toHaveText("9 more birds");
});

test("the open list is on the side of the chip where the map has room, also after a move", async ({ page, open, scene }) => {
  scene.entities.entities = directionsAtCreek();
  await open("/cop");
  await expect(crowdChip(page)).toHaveText("9 more birds");
  await centerMapOn(page, CREEK);
  await crowdChip(page).click();
  const listIsBelowTheChip = async () => {
    const [chip, list] = await Promise.all([crowdChip(page), page.locator(".map-bird-crowd-list")].map((part) => part.boundingBox()));
    return list.y > chip.y;
  };
  await expect.poll(listIsBelowTheChip).toBe(true);
  const panBy = (y) => page.evaluate((offset) => globalThis.__uxMaps.at(-1).panBy([0, offset], { duration: 0 }), y);
  await panBy(-400);
  await expect.poll(listIsBelowTheChip).toBe(false);
  await panBy(400);
  await expect.poll(listIsBelowTheChip).toBe(true);
});

const ROW_STEP_LAT = 0.0003;
const rowCentre = { lat: ROBIN_POSITION.lat + 2.5 * ROW_STEP_LAT, lon: ROBIN_POSITION.lon };

/** Six birds about 33 m apart: a label each when zoomed in, a stack and a list when zoomed out. */
async function openWithBirdsInARow({ page, open, scene }) {
  scene.entities.entities = [0, 1, 2, 3, 4, 5].map((index) => bird(`bird-${index}`, "pinpointed", {
    species_top_label: SPECIES[index], first_heard_ns: secondsAgoNs(200 - index),
    position_geo: { ...ROBIN_POSITION, lat: ROBIN_POSITION.lat + index * ROW_STEP_LAT },
  }));
  await open("/cop");
  await centerMapOn(page, rowCentre);
  await expect(crowdChip(page)).toHaveCount(0);
  await expect(page.locator(".map-bird-label:visible")).toHaveCount(6);
}

const zoomTo = (page, zoom) => page.evaluate(({ zoom, geo }) => {
  globalThis.__uxMaps.at(-1).jumpTo({ center: [geo.lon, geo.lat], zoom });
}, { zoom, geo: rowCentre });

/** From the bird's place on the map to the left middle of its label, in pixels. */
const labelOffset = (page, index) => birdLabel(page, `bird-${index}`).evaluate((label, geo) => {
  const map = globalThis.__uxMaps.at(-1);
  const [canvas, box, point] = [map.getCanvas().getBoundingClientRect(), label.getBoundingClientRect(), map.project(geo)];
  // Adding zero turns -0 into 0.
  return [Math.round(box.x - canvas.x - point.x) + 0, Math.round(box.y + box.height / 2 - canvas.y - point.y) + 0];
}, [ROBIN_POSITION.lon, ROBIN_POSITION.lat + index * ROW_STEP_LAT]);

/** Ids of the listed birds that are not inside the width of the open list, one below the other. */
const misplacedInList = (page) => page.locator(".map-bird-crowd-list").evaluate((list) => {
  const box = list.getBoundingClientRect();
  let lastBottom = -Infinity;
  return [...list.querySelectorAll(".map-bird-label")].filter((label) => {
    const own = label.getBoundingClientRect();
    const isInPlace = own.left >= box.left && own.right <= box.right && own.top >= lastBottom && own.height > 0;
    lastBottom = own.bottom;
    return !isInPlace;
  }).map((label) => label.dataset.entityId);
});

test("a label that moves into the list is seen there, and is back at its place after zooming in", async ({ page, open, scene }) => {
  await openWithBirdsInARow({ page, open, scene });
  const offsetsBefore = await Promise.all([3, 4, 5].map((index) => labelOffset(page, index)));
  await zoomTo(page, 13);
  await expect(crowdChip(page)).toHaveText("3 more birds");
  await crowdChip(page).click();
  expect(await misplacedInList(page)).toEqual([]);
  expect(await coveredLabelIds(page)).not.toContain("bird-3");

  await page.evaluate(() => globalThis.__uxMaps.at(-1).panBy([60, 40], { duration: 0 }));
  await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "true");
  expect(await misplacedInList(page)).toEqual([]);

  await zoomTo(page, 18);
  await expect(crowdChip(page)).toHaveCount(0);
  await expect(page.locator(".map-bird-label:visible")).toHaveCount(6);
  expect(await Promise.all([3, 4, 5].map((index) => labelOffset(page, index)))).toEqual(offsetsBefore);
});

test("a listed bird is on the map while it is selected, and in the list again afterwards", async ({ page, open, scene }) => {
  await openWithBirdsInARow({ page, open, scene });
  await zoomTo(page, 13);
  for (const index of [4, 5]) {
    await crowdChip(page).click();
    expect(await misplacedInList(page)).toEqual([]);
    await birdLabel(page, `bird-${index}`).click();
    await expect(selectedBird(page)).toContainText(SPECIES[index]);
    await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "false");
    await expect(birdLabel(page, `bird-${index}`)).toBeVisible();
    expect(await labelOffset(page, index)).toEqual([16, 0]);
    // The bird that gave up its label for it is in the list.
    await crowdChip(page).click();
    await expect(page.locator(".map-bird-crowd-list").locator(birdLabel(page, "bird-2"))).toBeVisible();
    expect(await misplacedInList(page)).toEqual([]);
    await page.getByTitle("Close inspector").click();
    await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "false");
    await expect(birdLabel(page, "bird-2")).toBeVisible();
  }
});

const openList = (page) => page.locator(".map-bird-crowd-list:not([hidden])");

/** Birds at one position, with the list of those without a label open. */
async function openListOfBirds({ page, open, scene }, count) {
  scene.entities.entities = SPECIES.slice(0, count).map((name, index) => bird(`bird-${index}`, "pinpointed", {
    species_top_label: name, first_heard_ns: secondsAgoNs(200 - index),
  }));
  await open("/cop");
  await expect(crowdChip(page)).toHaveText(`${count - 3} more birds`);
  await centerMapOn(page, ROBIN_POSITION);
  await crowdChip(page).focus();
  await page.keyboard.press("Enter");
  await expect(openList(page)).toHaveCount(1);
}

for (const width of [390, 1440]) {
  test(`the open list stays inside the map at each edge, ${width} px wide`, async ({ page, open, scene }) => {
    await page.setViewportSize({ width, height: 844 });
    await openListOfBirds({ page, open, scene }, 12);
    const placeChipAt = async (x, y) => {
      const chip = await crowdChip(page).boundingBox();
      await page.evaluate((offset) => globalThis.__uxMaps.at(-1).panBy(offset, { duration: 0 }), [chip.x - x, chip.y - y]);
    };
    const chipWidth = (await crowdChip(page).boundingBox()).width;
    // On a phone the map ends above the panel switcher.
    const { top, bottom } = await page.evaluate(() => {
      const box = globalThis.__uxMaps.at(-1).getCanvas().getBoundingClientRect();
      return { top: box.top, bottom: box.bottom };
    });
    for (const [x, y] of [[4, 400], [width - chipWidth - 4, 400], [width / 2, bottom - 44], [width / 2, top + 12]]) {
      await placeChipAt(x, y);
      const sidesOutside = () => openList(page).evaluate((list) => {
        const [box, map] = [list, globalThis.__uxMaps.at(-1).getCanvas()].map((element) => element.getBoundingClientRect());
        return {
          left: box.left < map.left, right: box.right > map.right, top: box.top < map.top, bottom: box.bottom > map.bottom,
        };
      });
      await expect.poll(sidesOutside, { message: `chip at ${x}, ${y}` })
        .toEqual({ left: false, right: false, top: false, bottom: false });
    }
  });
}

test("an open list stays as it is while the first bird in it moves a little", async ({ page, open, scene, api }) => {
  await openListOfBirds({ page, open, scene }, 12);
  await birdLabel(page, "bird-10").focus();
  const scrolledTo = await openList(page).evaluate((list) => list.scrollTop);
  expect(scrolledTo).toBeGreaterThan(0);
  for (const step of [1, 2]) {
    scene.entities.entities[3].position_geo = { ...ROBIN_POSITION, lat: ROBIN_POSITION.lat + step * 0.000001 };
    scene.entities.entities[3].species_top_label = `Moved ${step}`;
    await expect(birdLabel(page, "bird-3")).toContainText(`Moved ${step}`);
    await expect(crowdChip(page)).toHaveAttribute("aria-expanded", "true");
    await expect(birdLabel(page, "bird-10")).toBeFocused();
    expect(await openList(page).evaluate((list) => list.scrollTop)).toBe(scrolledTo);
  }
});

test("when the focused bird of a list is gone, the focus goes to the one next to it", async ({ page, open, scene }) => {
  await openListOfBirds({ page, open, scene }, 7);
  const expire = async (id) => {
    scene.entities.entities = scene.entities.entities.filter((entity) => entity.id !== id);
    await expect(birdLabel(page, id)).toHaveCount(0);
  };
  await birdLabel(page, "bird-4").focus();
  await expire("bird-4");
  await expect(birdLabel(page, "bird-5")).toBeFocused();
  await birdLabel(page, "bird-6").focus();
  await expire("bird-6");
  await expect(birdLabel(page, "bird-5")).toBeFocused();
  // One bird needs no list: it gets a label on the map, and keeps the focus there.
  await expire("bird-5");
  await expect(crowdChip(page)).toHaveCount(0);
  await expect(birdLabel(page, "bird-3")).toBeFocused();
});

test("map labels stay below the status ribbon and Heard nearby", async ({ page, open, scene }) => {
  scene.entities.entities = [...directionsAtCreek(), ...scene.entities.entities];
  await open("/cop");
  await expect(birdLabel(page, "bird-0")).toBeVisible();
  for (const target of [page.locator(".workspace-status-ribbon"), tray(page).locator(".heard-nearby-header")]) {
    const covered = async () => {
      const box = await target.boundingBox();
      const middle = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
      // Bring the labels' node right below it, so that they lie under it.
      await page.evaluate(({ middle, geo }) => {
        const map = globalThis.__uxMaps.at(-1);
        map.jumpTo({ center: geo, zoom: 18 });
        const canvas = map.getCanvas().getBoundingClientRect();
        const node = map.project(geo);
        map.panBy([canvas.left + node.x - middle.x - 80, canvas.top + node.y - middle.y - 10], { duration: 0 });
      }, { middle, geo: [CREEK.lon, CREEK.lat] });
      return target.evaluate((element, point) => {
        const stack = document.elementsFromPoint(point.x, point.y);
        const label = stack.findIndex((item) => item.closest(".map-bird-label"));
        return { labelIsThere: label >= 0, targetIsOnTop: element.contains(stack[0]) };
      }, middle);
    };
    await expect.poll(covered).toEqual({ labelIsThere: true, targetIsOnTop: true });
  }
});

/** The bird's linked call is not in the live list; its record can be changed. */
async function selectBirdWithStoredCall({ page, open, api, scene }) {
  const linked = scene.detections.find((call) => call.id === "call-1");
  scene.detections = scene.detections.filter((call) => call.id !== "call-1");
  api.override("GET /api/v1/detections/:id", ({ params }) => (params.id === "call-1" ? { json: linked } : null));
  await open("/cop");
  await tray(page).getByRole("button", { name: /American Robin/ }).click();
  await expect(selectedBird(page).getByRole("button", { name: "Open clip" })).toBeVisible();
  return linked;
}

async function selectAgain(page) {
  await page.getByTitle("Close inspector").click();
  await expect(selectedBird(page)).toHaveCount(0);
  await tray(page).getByRole("button", { name: /American Robin/ }).click();
}

test("a review made in the analysis drawer shows in the bird at once and later", async ({ page, open, api, scene }) => {
  const linked = await selectBirdWithStoredCall({ page, open, api, scene });
  api.override("PATCH /api/v1/detections/:id/review", ({ body }) => {
    Object.assign(linked, { review_state: body.review_state, review_updated_ns: secondsAgoNs(0) });
    return { json: linked };
  });
  await expect(selectedBird(page)).toContainText("Unreviewed");
  await selectedBird(page).getByRole("button", { name: "Open clip" }).click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await drawer.getByRole("button", { name: /confirm/i }).first().click();
  await expect(selectedBird(page)).toContainText("Confirmed");
  await page.keyboard.press("Escape");
  await selectAgain(page);
  await expect(selectedBird(page)).toContainText("Confirmed");
  await expect(selectedBird(page)).not.toContainText("Unreviewed");
});

test("a review somebody else made later replaces the one loaded here", async ({ page, open, scene }) => {
  await open("/cop");
  await tray(page).getByRole("button", { name: /American Robin/ }).click();
  // Loads the review into this browser's store.
  await selectedBird(page).getByRole("button", { name: "Open clip" }).click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expect(drawer.getByRole("button", { name: /confirm/i }).first()).toBeEnabled();
  await page.keyboard.press("Escape");
  await expect(selectedBird(page)).toContainText("Unreviewed");
  Object.assign(scene.detections.find((call) => call.id === "call-1"), {
    review_state: "confirmed", review_updated_ns: secondsAgoNs(0),
  });
  await expect(selectedBird(page)).toContainText("Confirmed", { timeout: 15_000 });
  await expect(selectedBird(page)).not.toContainText("Unreviewed");
});

test("a later review by somebody else also reaches a call outside the live list", async ({ page, open, api, scene, clock }) => {
  const linked = await selectBirdWithStoredCall({ page, open, api, scene });
  await expect(selectedBird(page)).toContainText("Unreviewed");
  await selectedBird(page).getByRole("button", { name: "Open clip" }).focus();
  Object.assign(linked, { review_state: "confirmed", review_updated_ns: secondsAgoNs(0) });
  await clock.advance(31_000);
  await expect(selectedBird(page)).toContainText("Confirmed");
  await expect(selectedBird(page).getByRole("button", { name: "Open clip" })).toBeFocused();
});

test("a linked call deleted since the last look has no buttons", async ({ page, open, api, scene }) => {
  await selectBirdWithStoredCall({ page, open, api, scene });
  api.override("GET /api/v1/detections/:id", { status: 404, json: { detail: "not found" } });
  await selectAgain(page);
  await expect(selectedBird(page)).toContainText("no longer stored");
  await expect(selectedBird(page).getByRole("button", { name: /^Open (clip|call)$/ })).toHaveCount(0);
});

test("the buttons keep the focus when the linked call leaves the live list", async ({ page, open, api, scene }) => {
  const all = scene.detections;
  api.override("GET /api/v1/detections/:id", ({ params }) => ({ json: all.find((call) => call.id === params.id), delayMs: 1_000 }));
  await open("/cop");
  await tray(page).getByRole("button", { name: /American Robin/ }).click();
  const analyze = selectedBird(page).getByRole("button", { name: "Open clip" });
  await analyze.focus();
  await analyze.evaluate((element) => { element.dataset.mark = "same element"; });
  scene.detections = all.filter((call) => call.id !== "call-1");
  await expect.poll(() => api.requestsTo("GET /api/v1/detections/:id").length, { timeout: 15_000 }).toBeGreaterThan(0);
  await page.waitForTimeout(1_500);
  await expect(analyze).toHaveAttribute("data-mark", "same element");
  await expect(analyze).toBeFocused();
});

test("a selected direction is marked as a wedge and not as a place", async ({ page, open, map, scene }) => {
  scene.entities.entities = [bird("bird-creek", "direction_known")];
  await open("/cop");
  await birdLabel(page, "bird-creek").click();
  await expect.poll(() => map.featureIds("cop-highlight")).toEqual(["bird-creek"]);
  const [wedge] = await map.sourceFeatures("cop-highlight");
  expect(wedge.geometry.type).toBe("LineString");
  // Its distance is unknown: two sides from the node, and no line that joins their ends.
  expect(wedge.geometry.coordinates).toHaveLength(3);
  expect(wedge.geometry.coordinates[1]).toEqual([CREEK.lon, CREEK.lat]);
});

test("Heard nearby says that its feed fails, and never that there are no birds", async ({ page, open, api, scene, live }) => {
  scene.entities.entities = [];
  const restore = api.override("GET /api/v1/entities", { status: 503, json: { detail: "busy" } });
  await open("/cop");
  await expect(tray(page)).toContainText("Could not be loaded");
  await expect(tray(page)).toContainText("Not loaded");
  await expect(tray(page)).not.toContainText("Nothing is waiting");
  live.send(entityEvent(bird("bird-live", "heard_nearby"), "created"));
  await expect(tray(page).getByRole("button", { name: /American Robin/ })).toBeVisible();
  await expect(tray(page)).toContainText("Only what arrived live is shown");
  restore();
  await expect(tray(page)).toContainText("Nothing is waiting for a place on the map.", { timeout: 15_000 });
  await expect(tray(page)).not.toContainText("loaded");
  api.override("GET /api/v1/entities", { status: 503, json: { detail: "busy" } });
  await expect(tray(page)).toContainText("Not updating. Last loaded", { timeout: 15_000 });
  await expect(tray(page)).not.toContainText("Nothing is waiting");
});
