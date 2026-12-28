// The harness itself: does the built app show the recorded scene, and does the harness notice what it must?
const { describeEachViewport, expect, test } = require("./support/harness");
const { detectionEvent, detectionLike, entityEvent } = require("./support/scene");

const detectionRow = (page, detectionId) => page.locator(`details[id$="${detectionId}"]`);

describeEachViewport("scene", () => {
  test("the live map lists the recorded calls", async ({ page, open, map }) => {
    await open("/cop");
    await expect(page.locator(".cop-workspace")).toBeVisible();
    await expect(detectionRow(page, "call-0")).toContainText("American Robin");
    await expect(detectionRow(page, "call-3")).toContainText("Blue Jay");
    await expect(page.getByLabel("Heard nearby")).toContainText("American Robin");
    await expect.poll(() => map.requestedDetectionIds()).toContain("call-2");
  });

  test("the label history shows the recorded counts", async ({ page, open, scene }) => {
    await open("/analysis/labels");
    const robins = scene.analytics_labels.labels.find((row) => row.label === "American Robin");
    const row = page.getByRole("row").filter({ hasText: "American Robin" });
    await expect(row).toBeVisible();
    await expect(row).toContainText(String(robins.count));
    await expect(page.getByRole("row").filter({ hasText: "Black-crowned Night Heron" })).toBeVisible();
  });
});

test("the page receives live events and the map follows them", async ({ page, open, live, map, scene, clock }) => {
  await open("/cop");
  await expect(detectionRow(page, "call-0")).toBeVisible();
  await expect.poll(() => live.received.some((message) => message.action === "set_filter")).toBe(true);
  const wren = detectionLike(scene, "call-2", { id: "call-wren", label: "House Wren", heardSecondsAgo: 0 });
  // Also in the polled list, or the next poll removes it.
  scene.detections.unshift(wren);
  live.send(detectionEvent(wren));
  await expect(detectionRow(page, "call-wren")).toContainText("House Wren");
  await expect.poll(() => map.requestedDetectionIds()).toContain("call-wren");

  const [robin] = scene.entities.entities;
  scene.entities.entities = [];
  live.send(entityEvent(robin, "expired"));
  await expect(page.getByLabel("Heard nearby")).not.toContainText("American Robin");

  await clock.advance(10 * 60_000);
  await expect(detectionRow(page, "call-wren")).toContainText(/10(\.0)? ?m/);
});

test("answers can be replaced, delayed and restored", async ({ page, open, api, live }) => {
  const restore = api.override("GET /api/v1/analytics/labels", { status: 503, json: { detail: "busy" } });
  await open("/analysis/labels");
  await expect.poll(() => api.requestsTo("GET /api/v1/analytics/labels").length).toBeGreaterThan(0);
  await expect(page.getByText("American Robin")).toHaveCount(0);
  restore();
  api.override("GET /api/v1/analytics/labels", { json: api.scene.analytics_labels, delayMs: 1500 });
  const started = Date.now();
  await page.reload();
  await expect(page.getByRole("row").filter({ hasText: "American Robin" })).toBeVisible();
  expect(Date.now() - started).toBeGreaterThan(1400);
  await live.drop({ refuse: true });
  expect(() => live.send({ type: "rules_updated" })).toThrow(/no open/);
});

test("a review is recorded and kept", async ({ page, open, api, scene }) => {
  // Not the direct address: its scripts are missing until package 1B (R2).
  await open("/cop");
  const row = detectionRow(page, "call-2");
  await row.locator("summary").click();
  await row.getByRole("button", { name: "Open clip" }).click();
  await expect(page.getByLabel("Label", { exact: true })).toHaveValue("Song Sparrow");
  await page.getByLabel("Label", { exact: true }).fill("Swamp Sparrow");
  await page.getByRole("button", { name: "Confirm", exact: true }).click();
  await expect(page.getByText("Review saved")).toBeVisible();
  const [saved] = api.requestsTo("PATCH /api/v1/detections/:id/review");
  expect(saved.params.id).toBe("call-2");
  expect(saved.body).toMatchObject({ review_state: "confirmed", review_label: "Swamp Sparrow" });
  expect(scene.detections.find((call) => call.id === "call-2").review_label).toBe("Swamp Sparrow");
});

test("the static server treats paths as the real one does", async ({ request, baseURL }) => {
  const status = async (path) => (await request.get(baseURL + path)).status();
  const type = async (path) => (await request.get(baseURL + path)).headers()["content-type"];
  expect(await type("/audio/d/call-0")).toContain("text/html");
  expect(await type("/audio-interop.js")).toContain("javascript");
  expect(await status("/audio/d/audio-interop.js")).toBe(404);
  expect(await status("/api/v1/nope")).toBe(404);
  expect(await type("/analysis/labels/St.%20Vincent%20Amazon")).toContain("text/html");
});

test("an address without an answer and a foreign host are reported", async ({ page, open, api }) => {
  await open("/cop");
  await page.evaluate(() => fetch("/api/v1/not-in-the-scene?x=1"));
  expect(api.unanswered).toEqual(["GET /api/v1/not-in-the-scene?x=1"]);
  // Caught in the page: Firefox reports what fails in `evaluate` as an error of the page too.
  expect(await page.evaluate(() => fetch("https://example.com/").then(() => "answered", () => "refused"))).toBe("refused");
  expect(api.outsideRequests).toEqual(["https://example.com/"]);
  // Otherwise the harness fails this test, as it should every other.
  api.unanswered.length = 0;
  api.outsideRequests.length = 0;
});
