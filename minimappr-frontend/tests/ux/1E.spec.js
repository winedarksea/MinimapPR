// Birds and raw calls on the map: which are drawn, as what, and what selecting a bird does.
const { expect, test } = require("./support/harness");
const { detectionLike, entityEvent, secondsAgoNs } = require("./support/scene");

const CREEK = { lat: 40.0, lon: -88.0, alt_m: 220 };
const ROBIN_POSITION = { lat: 40.0001619, lon: -87.9997182, alt_m: 226 };
const DRAWN_CALL_SOURCES = ["detections", "detection-directions"];

const tray = (page) => page.getByLabel("Heard nearby");
const trayRow = (page, name) => tray(page).getByRole("button", { name });
const birdLabel = (page, id) => page.locator(`.map-bird-label[data-entity-id="${id}"]`);
const selectedBird = (page) => page.getByRole("region", { name: "Selected source" });
const trackMarkers = (page) => page.locator(".mmpr-map-icon-track");

/** A robin in `state`. The position is there in every state, as an old or careless server might send it. */
function robin(state, changes = {}) {
  return {
    id: "bird-creek", state, label_category: "wildlife", species_top_label: "American Robin",
    species_top_probability: 0.9, species_belief: {}, reporting_node_id: "creek", reporting_node_ids: ["creek"],
    position_m: null, position_geo: ROBIN_POSITION, horizontal_uncertainty_m: 7.6,
    uncertainty_ellipse: { semi_major_m: 18, semi_minor_m: 8, orientation_deg: 30 },
    bearing: {
      origin_node_id: "creek", origin_geo: CREEK, bearing_deg: 53, half_width_deg: 12,
      range_min_m: null, range_max_m: null,
    },
    track_id: null, canonical_detection_id: "call-0", detection_count: 2, absorbed_detection_count: 1,
    first_heard_ns: secondsAgoNs(90), last_heard_ns: secondsAgoNs(5), last_pulse_ns: secondsAgoNs(5),
    last_spatial_update_ns: secondsAgoNs(65),
    ...changes,
  };
}

/** Ids that are really on the map as raw calls, whatever their shape. */
async function drawnCallIds(map) {
  const ids = await Promise.all(DRAWN_CALL_SOURCES.map((source) => map.featureIds(source)));
  return [...new Set(ids.flat())].sort();
}

async function setLayer(page, id, isShown) {
  const toggle = page.locator(`#map-layer-${id}`);
  if (!(await toggle.isVisible())) await page.getByRole("button", { name: "Map layers" }).click();
  await toggle.setChecked(isShown);
}

/** Clicks the map at a place, after moving that place to the free middle of the screen. */
async function clickMapAt(page, geo) {
  const point = await page.evaluate(({ lat, lon }) => {
    const mapOnScreen = globalThis.__uxMaps.at(-1);
    mapOnScreen.stop();
    mapOnScreen.jumpTo({ center: [lon, lat], zoom: 18 });
    const projected = mapOnScreen.project([lon, lat]);
    const canvas = mapOnScreen.getCanvas().getBoundingClientRect();
    return new Promise((resolve) => {
      // The ring is drawn some frames after the jump; a click before that hits nothing.
      mapOnScreen.once("idle", () => resolve({ x: canvas.left + projected.x, y: canvas.top + projected.y }));
      mapOnScreen.triggerRepaint();
    });
  }, geo);
  await page.mouse.click(point.x, point.y);
}

test("a heard-only robin hides no call, and every sent call is on the map", async ({ page, open, map }) => {
  await open("/cop");
  await expect(trayRow(page, /American Robin/)).toBeVisible();
  await expect.poll(() => map.requestedDetectionIds()).toEqual(["call-0", "call-2", "call-3"]);
  await expect.poll(() => map.featureIds("detections"), { timeout: 10_000 }).toEqual(["call-0", "call-2"]);
  // The bearing-only Jay: a wedge, and no point anywhere.
  await expect.poll(async () => new Set(await map.featureIds("detection-directions"))).toEqual(new Set(["call-3"]));
  const jay = await map.sourceFeatures("detection-directions");
  expect(jay.map((feature) => feature.geometry.type).sort()).toEqual(["LineString", "Polygon"]);
});

test("a drawn bird replaces its linked call only, and the layers are independent", async ({ page, open, map, scene }) => {
  scene.entities.entities.push(robin("pinpointed"));
  scene.detections.push(detectionLike(scene, "call-0", { id: "call-robin-2", heardSecondsAgo: 40 }));
  await open("/cop");
  await expect(birdLabel(page, "bird-creek")).toBeVisible();
  await expect.poll(() => drawnCallIds(map)).toEqual(["call-2", "call-3", "call-robin-2"]);
  await setLayer(page, "bird_entities", false);
  await expect.poll(() => drawnCallIds(map)).toEqual(["call-0", "call-2", "call-3", "call-robin-2"]);
  await expect(birdLabel(page, "bird-creek")).toHaveCount(0);
  await expect(tray(page)).toContainText("1 hidden: source layer is off");
  await setLayer(page, "detections", false);
  await expect.poll(() => drawnCallIds(map)).toEqual([]);
  await setLayer(page, "bird_entities", true);
  await expect(birdLabel(page, "bird-creek")).toBeVisible();
  expect(await drawnCallIds(map)).toEqual([]);
});

test("a direction does not take a measured call off the map", async ({ page, open, map, scene }) => {
  scene.entities.entities.push(robin("direction_known"));
  await open("/cop");
  await expect(birdLabel(page, "bird-creek")).toBeVisible();
  await expect.poll(() => drawnCallIds(map)).toEqual(["call-0", "call-2", "call-3"]);
});

test("a track is hidden only by a bird that is drawn", async ({ page, open, scene }) => {
  const goose = (state) => robin(state, { id: "bird-goose", species_top_label: "Canada Goose", track_id: "track-goose" });
  scene.entities.entities = [goose("heard_nearby")];
  await open("/cop");
  await expect(trayRow(page, /Canada Goose/)).toBeVisible();
  await expect(trackMarkers(page)).toHaveCount(1);
  scene.entities.entities = [goose("pinpointed")];
  await expect(birdLabel(page, "bird-goose")).toBeVisible();
  await expect(trackMarkers(page)).toHaveCount(0);
  await setLayer(page, "bird_entities", false);
  await expect(trackMarkers(page)).toHaveCount(1);
});

test("a bird is selected in Heard nearby by mouse and keyboard", async ({ page, open, map }) => {
  await open("/cop");
  const row = trayRow(page, /American Robin/);
  await row.click();
  await expect(row).toHaveAttribute("aria-pressed", "true");
  await expect(selectedBird(page)).toContainText("American Robin");
  await expect(selectedBird(page)).toContainText("Heard by orchard; place unknown");
  await expect.poll(() => map.featureIds("cop-highlight")).toEqual(["entity-orchard-robin"]);
  await row.focus();
  await page.keyboard.press("Enter");
  await expect(selectedBird(page)).toHaveCount(0);
  await page.keyboard.press("Enter");
  await expect(selectedBird(page)).toContainText("American Robin");
  await expect(row).toBeFocused();
});

test("a bird is selected on the map by its label, its ring and the keyboard", async ({ page, open, scene, map }) => {
  scene.entities.entities.push(robin("pinpointed"));
  // A zone under the bird must not win the click.
  const span = 0.001;
  scene.zones.push({
    ...structuredClone(scene.zones[0]), id: "zone-under-the-robin", name: "Under the robin",
    polygon_geo: [[-span, -span], [-span, span], [span, span], [span, -span]].map(([lat, lon]) => [
      ROBIN_POSITION.lat + lat, ROBIN_POSITION.lon + lon,
    ]),
  });
  await open("/cop");
  const label = birdLabel(page, "bird-creek");
  await label.focus();
  await page.keyboard.press("Enter");
  await expect(selectedBird(page)).toContainText("40.00016, -87.99972 (± 8 m)");
  await expect(selectedBird(page)).toContainText("1 min ago");
  await expect(label).toHaveAttribute("aria-pressed", "true");
  await expect(label).toBeFocused();
  await page.getByTitle("Close inspector").click();
  await expect(selectedBird(page)).toHaveCount(0);

  await expect.poll(() => map.sourceIds()).toContain("zone:zone-under-the-robin");
  await clickMapAt(page, ROBIN_POSITION);
  await expect(selectedBird(page)).toContainText("American Robin");
  await page.getByTitle("Close inspector").click();
  await label.click();
  await expect(selectedBird(page)).toContainText("American Robin");
});

test("a raw call is selected by clicking its ring", async ({ page, open, map }) => {
  await open("/cop");
  await expect.poll(() => map.featureIds("detections")).toContain("call-0");
  await clickMapAt(page, ROBIN_POSITION);
  await expect(page.locator("#cop-detection-call-0")).toHaveAttribute("open", "");
});

test("a selected bird stays selected while its location improves and is lost", async ({ page, open, live, map, scene }) => {
  const show = (state) => {
    const bird = robin(state, { canonical_detection_id: "call-1" });
    // Also in the polled list, or the next poll undoes it.
    scene.entities.entities = [bird];
    live.send(entityEvent(bird, "state_changed"));
  };
  scene.entities.entities = [robin("heard_nearby", { canonical_detection_id: "call-1" })];
  await open("/cop");
  await trayRow(page, /American Robin/).click();
  await expect(selectedBird(page)).toContainText("Heard nearby");
  await expect.poll(() => drawnCallIds(map)).toContain("call-0");

  show("direction_known");
  await expect(selectedBird(page)).toContainText("Direction only");
  await expect(selectedBird(page)).toContainText("053° ± 12° from creek · Distance unknown");
  await expect(selectedBird(page)).not.toContainText("40.0");
  await expect(birdLabel(page, "bird-creek")).toHaveAttribute("aria-pressed", "true");
  await expect(birdLabel(page, "bird-creek")).toContainText("Direction only");
  expect(await map.featureIds("bird-entity-points")).toEqual([]);
  expect(await drawnCallIds(map)).toContain("call-0");

  show("pinpointed");
  await expect(selectedBird(page)).toContainText("Estimated position");
  await expect(birdLabel(page, "bird-creek")).toContainText("Estimated position");
  await expect.poll(() => map.featureIds("bird-entity-points")).toEqual(["bird-creek"]);
  expect(await drawnCallIds(map)).toContain("call-0");

  show("heard_nearby");
  await expect(selectedBird(page)).toContainText("Heard nearby");
  await expect(trayRow(page, /American Robin/)).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => map.featureIds("bird-entity-points")).toEqual([]);
  await expect(birdLabel(page, "bird-creek")).toHaveCount(0);
  expect(await drawnCallIds(map)).toContain("call-0");
});

test("a bird offers Play and Review for its linked call and no other", async ({ page, open, api }) => {
  await open("/cop");
  await trayRow(page, /American Robin/).click();
  await expect(selectedBird(page).getByTitle("Play detection audio")).toBeVisible();
  await selectedBird(page).getByTitle("Play detection audio").click();
  await expect.poll(() => api.requestsTo("GET /api/v1/detections/:id/audio").map((r) => r.params.id)).toContain("call-1");
  await selectedBird(page).getByRole("button", { name: "Open clip" }).click();
  await expect(page.getByRole("dialog", { name: "Audio analysis drawer" })).toBeVisible();
  await expect.poll(() => api.requestsTo("GET /api/v1/detections/:id").map((r) => r.params.id)).toContain("call-1");
  const askedFor = api.requests.map((r) => r.path).filter((path) => /\/detections\/[^/]+/.test(path));
  expect(askedFor.every((path) => path.includes("/call-1"))).toBe(true);
});

test("a bird without a linked call says so and asks for none", async ({ page, open, api, scene }) => {
  scene.entities.entities[0].canonical_detection_id = null;
  await open("/cop");
  await trayRow(page, /American Robin/).click();
  await expect(selectedBird(page)).toContainText("No reviewable call is available for this source.");
  await expect(selectedBird(page).getByTitle("Play detection audio")).toHaveCount(0);
  await expect(selectedBird(page).getByRole("button", { name: /^Open (clip|call)$/ })).toHaveCount(0);
  expect(api.requestsTo("GET /api/v1/detections/:id")).toEqual([]);
});

test("a linked call that left the live list is fetched by its id", async ({ page, open, api, scene, live }) => {
  const [linked] = scene.detections.filter((call) => call.id === "call-1");
  scene.detections = scene.detections.filter((call) => call.id !== "call-1");
  const restore = api.override("GET /api/v1/detections/:id", { status: 503, json: { detail: "busy" } });
  await open("/cop");
  await trayRow(page, /American Robin/).click();
  await expect(selectedBird(page).getByRole("alert")).toContainText("HTTP 503: busy");
  await expect(selectedBird(page).getByRole("button", { name: /^Open (clip|call)$/ })).toHaveCount(0);
  restore();
  api.override("GET /api/v1/detections/:id", ({ params }) => (params.id === "call-1" ? { json: linked } : null));
  await selectedBird(page).getByRole("button", { name: "Try again" }).click();
  await expect(selectedBird(page).getByRole("button", { name: "Open clip" })).toBeVisible();
  const requestCount = api.requestsTo("GET /api/v1/detections/:id").length;
  // The bird sings again: the known answer stays, without a new request.
  scene.entities.entities[0].last_heard_ns = secondsAgoNs(0);
  live.send(entityEvent(scene.entities.entities[0], "absorbed"));
  await expect(selectedBird(page)).toContainText("just now");
  await expect(selectedBird(page).getByRole("button", { name: "Open clip" })).toBeVisible();
  expect(api.requestsTo("GET /api/v1/detections/:id")).toHaveLength(requestCount);
});

test("a linked call the server no longer has is said to be gone", async ({ page, open, scene }) => {
  scene.entities.entities[0].canonical_detection_id = "call-deleted";
  await open("/cop");
  await trayRow(page, /American Robin/).click();
  await expect(selectedBird(page)).toContainText("no longer stored");
  await expect(selectedBird(page).getByTitle("Play detection audio")).toHaveCount(0);
  await expect(selectedBird(page).getByRole("button", { name: /^Open (clip|call)$/ })).toHaveCount(0);
});

test("the three cues have one word each, in the legend, on the map and in the list", async ({ page, open, scene }) => {
  scene.entities.entities.push(
    robin("pinpointed"),
    robin("direction_known", { id: "bird-wren", species_top_label: "House Wren", canonical_detection_id: null }),
    robin("direction_known", { id: "bird-veery", species_top_label: "Veery", canonical_detection_id: null }),
  );
  await open("/cop");
  await expect(birdLabel(page, "bird-creek")).toContainText("Estimated position");
  await expect(birdLabel(page, "bird-wren")).toContainText("Direction only");
  await expect(trayRow(page, /American Robin/)).toContainText("Heard nearby");
  await page.getByRole("button", { name: "Overlay legend" }).click();
  const legend = page.locator(".location-legend");
  for (const [cue, word] of [["position", "Estimated position"], ["direction", "Direction only"], ["heard", "Heard nearby"]]) {
    await expect(legend.locator(".legend-item").filter({ has: page.locator(`.location-cue-${cue}`) })).toContainText(word);
  }
  const boxes = await Promise.all(["bird-wren", "bird-veery"].map((id) => birdLabel(page, id).boundingBox()));
  expect(Math.abs(boxes[0].y - boxes[1].y)).toBeGreaterThanOrEqual(Math.min(boxes[0].height, boxes[1].height));
});

test("only a located call has an uncertainty area, and it goes with the selection", async ({ page, open, map, scene }) => {
  const jay = scene.detections.find((call) => call.id === "call-3");
  jay.position_covariance_m2 = [[25, 0, 0], [0, 25, 0], [0, 0, 25]];
  scene.detections.find((call) => call.id === "call-0").position_covariance_m2 = jay.position_covariance_m2;
  await open("/cop");
  await page.locator("#cop-detection-call-0 summary").first().click();
  await expect.poll(() => map.featureIds("cop-uncertainty")).toEqual(["call-0"]);
  await page.locator("#cop-detection-call-3 summary").first().click();
  await expect.poll(() => map.featureIds("cop-uncertainty")).toEqual([]);
});

test("without Field Mode birds a node that heard something has a chip, not an area", async ({ page, open, scene, map }) => {
  scene.entities = { ...scene.entities, enabled: false, entities: [] };
  await open("/cop");
  const chip = page.locator(".map-heard-only-chip").first();
  await expect(chip).toContainText("Heard nearby");
  expect((await map.sourceIds()).filter((id) => id.startsWith("omni"))).toEqual([]);
  await setLayer(page, "omni", false);
  await expect(page.locator(".map-heard-only-chip")).toHaveCount(0);
});
