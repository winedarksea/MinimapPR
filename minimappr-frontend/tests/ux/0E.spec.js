// Shared state: the selection and the feeds, seen from the live map page.
const { expect, test } = require("./support/harness");
const { detectionEvent, detectionLike } = require("./support/scene");

const detectionRow = (page, detectionId) => page.locator(`details[id$="${detectionId}"]`);

test("a selected call stays readable after it leaves the poll", async ({ page, open, scene }) => {
  await open("/cop");
  await detectionRow(page, "call-0").locator("summary").click();
  const inspector = page.getByLabel("Selected entity inspector");
  await expect(inspector).toContainText("American Robin");
  scene.detections = scene.detections.filter((detection) => detection.id !== "call-0");
  await expect(detectionRow(page, "call-0")).toHaveCount(0);
  await expect(inspector).toContainText("no longer in the live feed");
  await expect(inspector).toContainText("American Robin");
});

test("a call reported twice by live events has one row", async ({ page, open, scene, live }) => {
  await open("/cop");
  await expect(detectionRow(page, "call-0")).toBeVisible();
  const again = detectionLike(scene, "call-0", { id: "call-0", label: "Veery" });
  await live.send(detectionEvent(again));
  await expect(detectionRow(page, "call-0").filter({ hasText: "Veery" })).toHaveCount(1, { timeout: 2000 });
  // At once: the next poll replaces the list and would hide a second row.
  expect(await detectionRow(page, "call-0").count()).toBe(1);
});
