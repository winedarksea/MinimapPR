// Live rows: what a row says, and what hovering, selecting and polling do to it.
const { expect, test } = require("./support/harness");
const { detectionLike, secondsAgoNs } = require("./support/scene");

const HIGHLIGHT_SOURCE = "cop-highlight";
const row = (page, kind, id) => page.locator(`#cop-${kind}-${id}`);
const call = (page, id) => row(page, "detection", id);
const summaryOf = (locator) => locator.locator("summary").first();
const inspectorOf = (page) => page.getByLabel("Selected entity inspector");
const openRows = (page) => page.locator("details.compact-row[open]");

/** A list that fills later moves the rows below it, away from the pointer. */
async function openWithAllLists(page, open) {
  await open("/cop");
  for (const [kind, id] of [["alert", "alert-open"], ["track", "track-goose"], ["detection", "call-5"]]) {
    await expect(row(page, kind, id)).toBeAttached();
  }
}

/** To the middle of the top bar. */
const leaveAllRows = (page) => page.mouse.move(720, 24);

/** Ids drawn on screen in the highlight layers, not only handed to the map. */
const highlightedOnScreen = (page) =>
  page.evaluate(() => {
    const map = globalThis.__uxMaps.at(-1);
    const layers = ["cop-highlight-outline", "cop-highlight-ring"].filter((id) => map.getLayer(id));
    if (!layers.length) return [];
    return [...new Set(map.queryRenderedFeatures({ layers }).map((feature) => feature.properties.id))];
  });

/** Resolves after the page asked for `path` again and had time to show the answer. */
async function nextPoll(page, api, path) {
  const before = api.requestsTo(path).length;
  await expect.poll(() => api.requestsTo(path).length, { timeout: 15_000 }).toBeGreaterThan(before + 1);
}

test("hovering a call highlights it on the map and never touches the selection", async ({ page, open, map }) => {
  await openWithAllLists(page, open);
  await summaryOf(call(page, "call-0")).click();
  await expect(inspectorOf(page)).toContainText("American Robin");
  await expect.poll(() => highlightedOnScreen(page)).toEqual(["call-0"]);
  await summaryOf(call(page, "call-2")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-2"]);
  await expect.poll(() => highlightedOnScreen(page)).toEqual(["call-2"]);
  await expect(inspectorOf(page)).toContainText("American Robin");
  await expect(call(page, "call-0")).toHaveAttribute("open", "");
  await leaveAllRows(page);
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-0"]);
  await expect(inspectorOf(page)).toContainText("American Robin");
});

test("a list scrolled right after a choice does not jump back to the chosen row", async ({ page, open }) => {
  await openWithAllLists(page, open);
  const scrolledTo = await page.evaluate(async () => {
    // A slow screen: the next frame comes only after the list was scrolled.
    const frame = globalThis.requestAnimationFrame;
    const held = [];
    globalThis.requestAnimationFrame = (callback) => held.push(callback);
    const chosen = document.querySelector("#cop-detection-call-0");
    const list = chosen.closest(".workspace-drawer-body");
    chosen.querySelector("summary").click();
    await new Promise((resolve) => setTimeout(resolve, 200));
    const box = list.getBoundingClientRect();
    const row = chosen.querySelector("summary").getBoundingClientRect();
    const isChosenRowInView = row.bottom > box.top && row.top < box.bottom;
    list.scrollTop = list.scrollHeight;
    const byHand = list.scrollTop;
    globalThis.requestAnimationFrame = frame;
    held.forEach((callback) => frame(callback));
    await new Promise((resolve) => frame(() => frame(resolve)));
    return { isChosenRowInView, byHand, later: list.scrollTop };
  });
  expect(scrolledTo.isChosenRowInView).toBe(true);
  expect(scrolledTo.byHand).toBeGreaterThan(100);
  expect(scrolledTo.later).toBe(scrolledTo.byHand);
});

test("leaving a row without a selection clears the highlight; so does losing the row", async ({
  page, open, map, scene,
}) => {
  await openWithAllLists(page, open);
  await summaryOf(call(page, "call-2")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-2"]);
  await leaveAllRows(page);
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual([]);
  // The only track: no other row moves under the pointer when it goes.
  await summaryOf(row(page, "track", "track-goose")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["track-goose"]);
  scene.tracks = [];
  await expect(row(page, "track", "track-goose")).toHaveCount(0);
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual([]);
});

test("tracks and alerts highlight too, a bearing as an open wedge and not as a place", async ({ page, open, map, scene }) => {
  await openWithAllLists(page, open);
  await summaryOf(row(page, "track", "track-goose")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["track-goose"]);
  await row(page, "alert", "alert-open").hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["alert-open"]);
  // Neither a call nor a track: there is no place to show.
  await row(page, "alert", "alert-transcript").hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual([]);

  await summaryOf(call(page, "call-3")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-3"]);
  const jay = scene.detections.find((detection) => detection.id === "call-3");
  const origin = jay.feature_summary.localization_solve_bearing.origin_geo;
  const [wedge] = await map.sourceFeatures(HIGHLIGHT_SOURCE);
  expect(wedge.geometry.type).toBe("LineString");
  // Two sides that meet at the origin; nothing joins their ends, which would read as a distance.
  expect(wedge.geometry.coordinates).toHaveLength(3);
  expect(wedge.geometry.coordinates[1]).toEqual([origin.lon, origin.lat]);
});

test("an open row stays the same row when calls arrive above it or leave", async ({ page, open, scene, api }) => {
  await openWithAllLists(page, open);
  await summaryOf(call(page, "call-2")).click();
  await call(page, "call-2").evaluate((element) => { element.dataset.mark = "same element"; });
  const analyze = call(page, "call-2").getByRole("button", { name: "Open clip" });
  await analyze.focus();
  scene.detections.unshift(detectionLike(scene, "call-0", { id: "call-9", label: "Veery" }));
  await expect(call(page, "call-9")).toBeVisible();
  await expect(openRows(page)).toHaveCount(1);
  await expect(call(page, "call-2")).toHaveAttribute("open", "");
  await expect(call(page, "call-2")).toHaveAttribute("data-mark", "same element");
  await expect(analyze).toBeFocused();
  scene.detections = scene.detections.filter((detection) => detection.id !== "call-0");
  await expect(call(page, "call-0")).toHaveCount(0);
  await nextPoll(page, api, "GET /api/v1/detections");
  await expect(openRows(page)).toHaveAttribute("id", "cop-detection-call-2");
  await expect(call(page, "call-2")).toHaveAttribute("data-mark", "same element");
});

test("a row tells the sound's age, a late report, and which score is which", async ({ page, open, clock }) => {
  await openWithAllLists(page, open);
  const late = summaryOf(call(page, "call-5"));
  await expect(late).toContainText("3 min ago");
  await expect(late).toContainText("Reported 2 min after it was heard");
  const robin = call(page, "call-0");
  await expect(summaryOf(robin)).toContainText("20 s ago");
  await expect(robin).not.toContainText("after it was heard");
  await expect(summaryOf(robin)).toContainText("ID score 95%");
  await expect(robin).not.toContainText("12%");
  await summaryOf(robin).click();
  await expect(inspectorOf(page)).toContainText("Location confidence 12%");
  await expect(inspectorOf(page)).toContainText("40.00016, -87.99972");
  await clock.advance(60_000);
  await expect(summaryOf(robin)).toContainText("1 min ago");
});

test("a call without a species score does not borrow the location's", async ({ page, open, scene }) => {
  scene.detections.find((detection) => detection.id === "call-0").label_confidence = null;
  await openWithAllLists(page, open);
  await expect(summaryOf(call(page, "call-0"))).toContainText("No ID score");
  await expect(summaryOf(call(page, "call-0"))).not.toContainText("%");
});

test("a bearing shows no coordinates and nothing shows a hemisphere letter", async ({ page, open }) => {
  await openWithAllLists(page, open);
  const jay = call(page, "call-3");
  await summaryOf(jay).click();
  await expect(jay).toContainText("Direction only");
  await expect(jay).not.toContainText(/\d\.\d{3}/);
  expect(await jay.evaluate((element) => element.outerHTML)).not.toMatch(/87\.99/);
  const goose = row(page, "track", "track-goose");
  await summaryOf(goose).click();
  await expect(inspectorOf(page)).toContainText("40.00085, -87.99906");
  expect(await page.evaluate(() => document.body.outerHTML)).not.toMatch(/\d°\s*[NE]\b/);
});

test("a call without audio can be reviewed but not played", async ({ page, open }) => {
  await openWithAllLists(page, open);
  const cardinal = call(page, "call-4");
  await summaryOf(cardinal).click();
  await expect(cardinal.getByRole("button", { name: "Open call" })).toBeVisible();
  await expect(cardinal.getByTitle("Play detection audio")).toHaveCount(0);
  await expect(cardinal.getByRole("button", { name: "Download" })).toHaveCount(0);
  await expect(cardinal).toContainText("Clip unavailable");
  await cardinal.getByRole("button", { name: "Open call" }).click();
  await expect(page.getByRole("dialog", { name: "Audio analysis drawer" })).toBeVisible();
});

test("rows work from the keyboard", async ({ page, open, map }) => {
  await openWithAllLists(page, open);
  await summaryOf(call(page, "call-2")).focus();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-2"]);
  await expect(inspectorOf(page)).toHaveCount(0);
  await page.keyboard.press("Enter");
  await expect(inspectorOf(page)).toContainText("Song Sparrow");
  await expect(call(page, "call-2")).toHaveAttribute("open", "");
  const alert = row(page, "alert", "alert-open").getByRole("button", { name: "robin-near-creek" });
  await alert.focus();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["alert-open"]);
  await page.keyboard.press("Enter");
  await expect(row(page, "alert", "alert-open")).toHaveClass(/cop-row-selected/);
  await expect(openRows(page)).toHaveCount(0);
});

test("the open row is the selected item", async ({ page, open }) => {
  await openWithAllLists(page, open);
  await summaryOf(call(page, "call-0")).click();
  await summaryOf(call(page, "call-2")).click();
  await expect(openRows(page)).toHaveCount(1);
  await expect(openRows(page)).toHaveAttribute("id", "cop-detection-call-2");
  await summaryOf(row(page, "track", "track-goose")).click();
  await expect(openRows(page)).toHaveCount(1);
  await expect(openRows(page)).toHaveAttribute("id", "cop-track-track-goose");
  await page.getByTitle("Close inspector").click();
  await expect(openRows(page)).toHaveCount(0);
  await summaryOf(call(page, "call-0")).click();
  await expect(openRows(page)).toHaveCount(1);
  await summaryOf(call(page, "call-0")).click();
  await expect(openRows(page)).toHaveCount(0);
  await expect(inspectorOf(page)).toHaveCount(0);
});

test("the list says which calls it leaves out", async ({ page, open, scene }) => {
  scene.config.detection_min_confidence = 0.55;
  await openWithAllLists(page, open);
  const scope = page.getByRole("note", { name: "What this list shows" });
  // Without opening it: that the list leaves something out, and the limit that hides most.
  const summary = page.locator(".list-scope-note > summary");
  await expect(summary).toBeVisible();
  await expect(summary).toContainText("Only the newest calls, ID score 55% or more");
  await summary.click();
  await expect(scope).toContainText("ID score below 55%");
  await expect(scope).toContainText("reviewed or not");
  // The server's own limit, as it sends it (600 s in the scene).
  await expect(scope).toContainText("none older than 10 min");
});

test("a failed acknowledgement stays readable on its card through polls", async ({ page, open, api, scene }) => {
  api.override("PATCH /api/v1/alerts/:id", { status: 503, json: { detail: "database busy" } });
  await openWithAllLists(page, open);
  const card = row(page, "alert", "alert-open");
  await card.getByRole("button", { name: "Ack" }).click();
  await expect(card.locator(".alert-card-error")).toBeVisible();
  scene.alerts.unshift({ ...structuredClone(scene.alerts[0]), id: "alert-new", timestamp_ns: secondsAgoNs(1) });
  await expect(row(page, "alert", "alert-new")).toBeVisible();
  await nextPoll(page, api, "GET /api/v1/alerts");
  await expect(card.locator(".alert-card-error")).toBeVisible();
});

/** Marks the focused element, so that a rebuilt copy does not pass for it. */
const markFocused = (page) => page.evaluate(() => { document.activeElement.dataset.mark = "had focus"; });
const focusedMark = (page) => page.evaluate(() => document.activeElement.dataset.mark ?? document.activeElement.tagName);
const rowOrder = (page, kind) =>
  page.locator(`[id^="cop-${kind}-"]`).evaluateAll((rows, prefix) => rows.map((row) => row.id.slice(prefix)), `cop-${kind}-`.length);

test("focus stays when the focused row moves, and nothing scrolls", async ({ page, open, scene }) => {
  const [goose] = scene.tracks;
  const tracks = Object.fromEntries(["t1", "t2", "t3"].map((id) => [id, { ...structuredClone(goose), id, label: `Goose ${id}` }]));
  scene.tracks = [tracks.t1, tracks.t2, tracks.t3];
  await open("/cop");

  await summaryOf(row(page, "track", "t2")).click();
  await row(page, "track", "t2").getByRole("button", { name: "Open clip" }).focus();
  await markFocused(page);
  const scrolls = () => page.evaluate(() => [scrollY, ...[...document.querySelectorAll(".workspace-dock-right, .workspace-dock-right *")].map((element) => element.scrollTop)].filter(Boolean));
  const before = await scrolls();
  for (const order of [["t3", "t1", "t2"], ["t2", "t3", "t1"], ["t1", "t2", "t3"]]) {
    scene.tracks = order.map((id) => tracks[id]);
    await expect.poll(() => rowOrder(page, "track")).toEqual(order);
    expect(await focusedMark(page)).toBe("had focus");
  }
  expect(await scrolls()).toEqual(before);

  await summaryOf(call(page, "call-2")).focus();
  await markFocused(page);
  const calls = scene.detections;
  scene.detections = [...calls.filter(({ id }) => id !== "call-2"), calls.find(({ id }) => id === "call-2")];
  await expect.poll(async () => (await rowOrder(page, "detection")).at(-1)).toBe("call-2");
  expect(await focusedMark(page)).toBe("had focus");
  scene.detections = [scene.detections.at(-1), ...scene.detections.slice(0, -1)];
  await expect.poll(async () => (await rowOrder(page, "detection"))[0]).toBe("call-2");
  expect(await focusedMark(page)).toBe("had focus");

  await row(page, "alert", "alert-open").getByRole("button", { name: "Dismiss" }).focus();
  await markFocused(page);
  for (const [id, priority] of [["alert-transcript", "critical"], ["alert-open", "critical"], ["alert-transcript", "normal"]]) {
    scene.alerts.find((alert) => alert.id === id).priority = priority;
    const other = id === "alert-open" ? "alert-transcript" : "alert-open";
    const first = priority === "critical" ? id : other;
    await expect.poll(async () => (await rowOrder(page, "alert"))[0]).toBe(first);
    expect(await focusedMark(page)).toBe("had focus");
  }
});

test("a click beside the lists still takes the focus away", async ({ page, open, api }) => {
  await open("/cop");
  await summaryOf(call(page, "call-2")).focus();
  await page.evaluate(() => document.activeElement.blur());
  await nextPoll(page, api, "GET /api/v1/detections");
  expect(await focusedMark(page)).toBe("BODY");
});

test("a focused row is highlighted again after the mouse passed over another", async ({ page, open, map }) => {
  await open("/cop");
  await summaryOf(call(page, "call-2")).focus();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-2"]);
  await summaryOf(call(page, "call-0")).hover();
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-0"]);
  await leaveAllRows(page);
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual(["call-2"]);
  await page.evaluate(() => document.activeElement.blur());
  await expect.poll(() => map.featureIds(HIGHLIGHT_SOURCE)).toEqual([]);
});

test("the open row leaves the details to the selected item, and room for other rows", async ({ page, open }) => {
  await open("/cop");
  const robin = call(page, "call-0");
  const closedHeight = (await robin.boundingBox()).height;
  await summaryOf(robin).click();
  await expect(inspectorOf(page)).toContainText("40.00016, -87.99972");
  await expect(robin.getByRole("button", { name: "Open clip" })).toBeVisible();
  await expect(robin.getByRole("button", { name: "Find similar" })).toBeVisible();
  for (const repeated of ["40.00016", "Location confidence", "Heard by"]) await expect(robin).not.toContainText(repeated);
  expect((await robin.boundingBox()).height).toBeLessThan(2 * closedHeight);
  // The harness hides scrollbars; on a desktop they take this much of the dock.
  await robin.evaluate((element) => { element.style.marginRight = "12px"; });
  expect((await robin.boundingBox()).height).toBeLessThan(2 * closedHeight);
});
