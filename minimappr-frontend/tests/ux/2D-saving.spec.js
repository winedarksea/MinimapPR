// Zones: what happens while a request runs or when its answer is lost, and the fields of the forms.
const { expect, test } = require("./support/harness");
const {
  PUT_ZONE, button, centerOf, drag, drawSquare, editor, openZone, openZones, points, serveZones, sides,
  waitForStillMap, zoneRow,
} = require("./support/zones-page");

/** Long enough to try every control meanwhile, shorter than the page's own limit. */
const SLOW_ANSWER_MS = 7_000;

test("nothing changes the draft while a save runs, and its failure is shown", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Slow");
  await waitForStillMap(page);
  api.override(PUT_ZONE, { delayMs: SLOW_ANSWER_MS, status: 500, json: { detail: "disk full" } });
  const before = await centerOf(points(page).nth(0));
  await button(editor(page), "Save zone").click();
  await expect(button(editor(page), "Saving…")).toBeDisabled();

  const size = editor(page).getByLabel("Half-width in metres");
  for (const field of [size, editor(page).getByLabel("Name", { exact: true }), editor(page).getByLabel("Type")]) {
    await expect(field).toBeDisabled();
  }
  // Also when a field gets the text in spite of that.
  await size.evaluate((input) => {
    input.disabled = false;
    input.value = "200";
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.keyboard.press("Escape");
  await drag(page, points(page).nth(0), 40, 40);
  await points(page).nth(1).focus();
  await page.keyboard.press("Delete");
  await page.keyboard.press("ArrowUp");
  await page.mouse.click(980, 850);
  await expect(button(editor(page), "Saving…")).toBeDisabled();
  await expect(button(editor(page), "Cancel")).toBeDisabled();

  await expect(editor(page).getByRole("alert")).toContainText("Not saved: HTTP 500: disk full");
  await expect(points(page)).toHaveCount(4);
  const after = await centerOf(points(page).nth(0));
  expect([after.x - before.x, after.y - before.y].map(Math.round)).toEqual([0, 0]);
  await expect(button(editor(page), "Save zone")).toBeEnabled();
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
});

test("a new zone whose answer was lost is saved by trying again, not twice", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  const answer = api.override(PUT_ZONE, ({ body }) => {
    scene.zones.push({ ...structuredClone(body), created_ns: 5 });
    return { status: 504, json: { detail: "gateway timeout" } };
  });
  await button(editor(page), "Save zone").click();
  await expect(editor(page).getByRole("alert")).toContainText("gateway timeout");
  answer();
  await editor(page).getByLabel("Name", { exact: true }).fill("Barn 2");
  await button(editor(page), "Save zone").click();
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones.map((zone) => zone.name)).toEqual(["Pond", "Road", "Barn 2"]);
  await expect(zoneRow(page, "Barn 2")).toHaveCount(1);
});

test("typing replaces the old name at once, by mouse and by keyboard", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Road");
  for (const begin of [() => button(row, "Rename").click(), () => button(row, "Rename").press("Enter")]) {
    await begin();
    const name = row.getByLabel("New name");
    await expect(name).toBeFocused();
    await page.keyboard.type("Lane");
    await expect(name).toHaveValue("Lane");
    await page.keyboard.press("Escape");
    await expect(name).toHaveCount(0);
  }
});

test("Enter in the name saves a new zone, and Escape in a field keeps the drawing", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  const name = editor(page).getByLabel("Name", { exact: true });
  for (const field of [editor(page).getByLabel("Type"), name, editor(page).getByLabel("Half-width in metres")]) {
    await field.press("Escape");
    await expect(points(page)).toHaveCount(4);
  }
  await expect(name).toHaveValue("Barn");
  await name.press("Enter");
  await expect(editor(page)).toHaveCount(0);
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
  expect(scene.zones.at(-1).name).toBe("Barn");
});

test("a reshape keeps the altitude of the points that stay or move", async ({ page, open, api, scene }) => {
  const pond = scene.zones[0];
  pond.polygon_geo = pond.polygon_geo.map((point, index) => [...point, 210.5 + index]);
  const original = structuredClone(pond.polygon_geo);
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await waitForStillMap(page);
  await drag(page, points(page).nth(1), 30, -30);
  await sides(page).nth(0).click();
  await expect(points(page)).toHaveCount(5);
  await button(editor(page), "Save outline").click();
  await expect(editor(page)).toHaveCount(0);
  const polygon = api.requestsTo(PUT_ZONE)[0].body.polygon_geo;
  expect([polygon[0], polygon[3], polygon[4]]).toEqual([original[0], original[2], original[3]]);
  expect(polygon[1]).toHaveLength(2);
  expect(polygon[2][2]).toBe(original[1][2]);
  expect(polygon[2][0]).not.toBe(original[1][0]);
});

test.describe("phone", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("the name, type and state of a zone can be read in its row", async ({ page, open, api, scene }) => {
    scene.zones[0].name = "Old orchard behind the barn";
    serveZones(api, scene);
    await open("/cop");
    await openZones(page);
    for (const zone of scene.zones) {
      const summary = zoneRow(page, zone.name).locator("summary");
      await summary.scrollIntoViewIfNeeded();
      const cutOff = await summary.evaluate((row) => {
        const edge = row.getBoundingClientRect().right;
        return [...row.querySelectorAll(".row-label, .conf-pill")]
          .filter((part) => part.clientWidth < 20 || part.scrollWidth > part.clientWidth
            || part.getBoundingClientRect().right > edge)
          .map((part) => part.textContent);
      });
      expect(cutOff, zone.name).toEqual([]);
    }
    await page.screenshot({ path: test.info().outputPath("phone-rows.png") });
  });
});
