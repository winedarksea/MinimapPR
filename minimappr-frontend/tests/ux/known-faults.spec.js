// The reviewer's faults, reproduced. Each test states the right behaviour and calls
// `faultUntil(<package>)` just before the assertion that fails today, so a broken setup still fails
// the test. The package that repairs the fault removes that line; if it forgets, the run fails with
// "Expected to fail, but passed".
const { expect, test } = require("./support/harness");

// UX_SHOW_FAULTS=1 lets them fail openly, to see how each fails today.
const faultUntil = (packageName) =>
  test.fail(process.env.UX_SHOW_FAULTS !== "1", `known fault, repaired by package ${packageName}`);
const detectionRow = (page, detectionId) => page.locator(`details[id$="${detectionId}"]`);
const ribbonValue = (page, label) =>
  page.locator(".workspace-status-ribbon .strip-chip").filter({ hasText: label }).locator(".value");

test("R1: Confirm sends what the open editor shows", async ({ page, open, api }) => {
  // One path level deep: from a deeper address the player's scripts are missing until 1B (R2).
  await open("/analysis");
  await page.getByRole("link", { name: "Labels" }).click();
  await page.getByRole("row").filter({ hasText: "American Robin" }).getByRole("link", { name: /Detail/ }).click();
  await page.getByRole("button", { name: "Analyze" }).first().click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expect(drawer.getByLabel("Label", { exact: true })).toHaveValue("American Robin");
  await drawer.getByRole("link", { name: "Expand" }).click();
  await expect(page).toHaveURL(/\/audio\/d\/call-0$/);
  await expect(page.locator(".audio-page").getByLabel("Label", { exact: true })).toHaveValue("American Robin");

  // The reviewer typed into the drawer, which stays open. A repaired page has one editor left.
  const editor = (await drawer.isVisible()) ? drawer : page;
  await editor.getByLabel("Label", { exact: true }).fill("Song Sparrow");
  await editor.getByLabel("Notes").fill("irregular chirr");
  await editor.getByRole("button", { name: "Confirm", exact: true }).click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/detections/:id/review").length).toBe(1);

  const [review] = api.requestsTo("PATCH /api/v1/detections/:id/review");
  expect(review.params.id).toBe("call-0");
  faultUntil("1A");
  expect(review.body).toMatchObject({
    review_state: "confirmed", review_label: "Song Sparrow", review_notes: "irregular chirr",
  });
});

test("M4: hovering another row keeps the selected item", async ({ page, open }) => {
  await open("/cop");
  await detectionRow(page, "call-0").locator("summary").click();
  const inspector = page.getByLabel("Selected entity inspector");
  await expect(inspector).toHaveCount(1);
  await detectionRow(page, "call-2").locator("summary").hover();
  faultUntil("1C");
  // Long enough for the page to react; a repaired page must still show it afterwards.
  await page.waitForTimeout(500);
  await expect(inspector).toHaveCount(1, { timeout: 1000 });
});

test("M2: a robin heard at Orchard does not hide the robin at Creek", async ({ page, open, map }) => {
  await open("/cop");
  await expect(page.getByLabel("Heard nearby")).toContainText("American Robin");
  await expect.poll(() => map.requestedDetectionIds()).toContain("call-3");
  faultUntil("1E");
  await expect.poll(() => map.requestedDetectionIds(), { timeout: 4000 }).toEqual(["call-0", "call-2", "call-3"]);
});

test("new: calls sent to the map appear on it", async ({ page, open, map }) => {
  // The detection layer drops its data whenever another source is loading, which each poll causes.
  await open("/cop");
  await expect.poll(() => map.requestedDetectionIds()).toContain("call-2");
  faultUntil("1E");
  await expect.poll(() => map.featureIds("detections"), { timeout: 8000 }).toContain("call-2");
});

test("M1: a failed status summary does not turn Ridge online", async ({ page, open, api }) => {
  api.override("GET /api/v1/cop/status", { status: 503, json: { detail: "busy" } });
  await open("/cop");
  await expect(detectionRow(page, "call-0")).toBeVisible();
  await expect(ribbonValue(page, "Online")).not.toHaveText("0");
  faultUntil("1F");
  await expect(ribbonValue(page, "Online")).toHaveText("2", { timeout: 4000 });
});

test("R2: a pasted detection link loads its scripts", async ({ page, open }) => {
  await open("/audio/d/call-0");
  await expect(page.getByLabel("Label", { exact: true })).toHaveValue("American Robin");
  faultUntil("1B");
  expect(await page.evaluate(() => [typeof globalThis.audioInterop, typeof globalThis.mapInterop])).toEqual([
    "object", "object",
  ]);
});
