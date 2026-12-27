// Zones: what the page says and does when nobody knows whether a save was carried out, and when
// closing the page would lose a drawing.
const { expect, test } = require("./support/harness");
const {
  PUT_ZONE, button, drag, drawSquare, editor, loseNextAnswer, openZone, openZones, points, serveZones, waitForStillMap,
  zoneRow, zonesSection,
} = require("./support/zones-page");

const UNKNOWN = "It is not known whether this was saved: HTTP 504: gateway timeout. Save again to make sure.";
const UNKNOWN_BEFORE = "Not saved again, and it is not known whether the earlier attempt was saved";
const problemOf = (page) => editor(page).getByRole("alert").filter({ hasText: /saved/i });
const store = (scene) => ({ params, body }) => {
  scene.zones = [...scene.zones.filter((zone) => zone.id !== params.id), { ...structuredClone(body), created_ns: 5 }];
};

test("a rename without an answer is told as unknown, and the own name is not somebody else's", async ({
  page, open, api, scene,
}) => {
  serveZones(api, scene);
  await open("/cop");
  await button(await openZone(page, "Pond"), "Rename").click();
  const name = zonesSection(page).getByLabel("New name");
  const alert = zonesSection(page).getByRole("alert");
  await name.fill("Lake");
  loseNextAnswer(api, PUT_ZONE, store(scene));
  await name.press("Enter");
  await expect(alert).toHaveText(UNKNOWN);
  // The old name again: it is no longer the stored one, so it has to be sent.
  await name.fill("Pond");
  const undo = api.override(PUT_ZONE, { status: 422, json: { detail: "name too short" } });
  await name.press("Enter");
  await expect(alert).toHaveText(`${UNKNOWN_BEFORE}: HTTP 422: name too short`);
  undo();
  await name.press("Enter");
  await expect(name).toHaveCount(0);
  expect(scene.zones.find((zone) => zone.id === "zone-pond").name).toBe("Pond");
});

test("an outline without an answer is told as unknown, and the own one is not somebody else's", async ({
  page, open, api, scene,
}) => {
  serveZones(api, scene);
  await open("/cop");
  await button(await openZone(page, "Pond"), "Edit outline").click();
  await waitForStillMap(page);
  await drag(page, points(page).nth(1), 30, -30);
  loseNextAnswer(api, PUT_ZONE, store(scene));
  await button(editor(page), "Save outline").click();
  await expect(problemOf(page)).toHaveText(UNKNOWN);
  await drag(page, points(page).nth(1), 20, -20);
  await expect(problemOf(page)).toHaveCount(0);
  await button(editor(page), "Save outline").click();
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones.find((zone) => zone.id === "zone-pond").polygon_geo).toEqual(api.requestsTo(PUT_ZONE)[1].body.polygon_geo);
});

test("a new zone that was stored and then deleted comes back only on purpose", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  loseNextAnswer(api, PUT_ZONE, store(scene));
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toHaveText(UNKNOWN);
  await expect(zoneRow(page, "Barn")).toHaveCount(1);
  scene.zones = scene.zones.filter((zone) => zone.name !== "Barn");
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toContainText("“Barn” was stored, and has been deleted meanwhile");
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
  await button(editor(page), "Create it again").click();
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones.map((zone) => zone.name)).toEqual(["Pond", "Road", "Barn"]);
});

const LIST_ZONES = "GET /api/v1/zones";
const CHANGES = {
  "new zone": async (page) => {
    await drawSquare(page, "Barn");
    return { save: () => button(editor(page), "Save zone").click(), problem: problemOf(page) };
  },
  outline: async (page) => {
    await button(await openZone(page, "Pond"), "Edit outline").click();
    await waitForStillMap(page);
    await drag(page, points(page).nth(1), 30, -30);
    return { save: () => button(editor(page), "Save outline").click(), problem: problemOf(page) };
  },
  name: async (page) => {
    await button(await openZone(page, "Pond"), "Rename").click();
    const name = zonesSection(page).getByLabel("New name");
    await name.fill("Lake");
    return { save: () => name.press("Enter"), problem: zonesSection(page).getByRole("alert") };
  },
};

for (const [what, change] of Object.entries(CHANGES)) {
  test(`${what}: a retry that fails does not deny what the first attempt may have stored`, async ({ page, open, api, scene }) => {
    serveZones(api, scene);
    await open("/cop");
    const { save, problem } = await change(page);
    loseNextAnswer(api, PUT_ZONE, store(scene));
    await save();
    await expect(problem).toHaveText(UNKNOWN);
    const undo = api.override(LIST_ZONES, { status: 503, json: { detail: "down" } });
    await save();
    await expect(problem).toHaveText(`${UNKNOWN_BEFORE}: HTTP 503: down`);
    undo();
    await save();
    await expect.poll(() => api.requestsTo(PUT_ZONE).length).toBe(2);
    await expect(problem).toHaveCount(0);
  });
}

/** Saves with an ID that somebody else's zone has, then with a free one. */
async function saveWithTakenAndFreeId(page, problemWithTakenId) {
  const id = editor(page).getByLabel("ID, by which");
  if (!(await id.isVisible())) await editor(page).locator("summary").click();
  await id.fill("zone-road");
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toContainText(problemWithTakenId);
  await id.fill("free-barn");
  await button(editor(page), "Save zone").click();
}

test("somebody else's zone, met by a taken ID, is never told as the own deleted one", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  loseNextAnswer(api, PUT_ZONE, () => {});
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toHaveText(UNKNOWN);
  await saveWithTakenAndFreeId(page, "The zone “Road” already has the ID zone-road");
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones.map((zone) => [zone.id, zone.name]).slice(1)).toEqual([["zone-road", "Road"], ["free-barn", "Barn"]]);
});

test("after the own zone was deleted, a taken ID does not change which zone that was", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  loseNextAnswer(api, PUT_ZONE, store(scene));
  await button(editor(page), "Save zone").click();
  await expect(zoneRow(page, "Barn")).toHaveCount(1);
  await expect(problemOf(page)).toHaveText(UNKNOWN);
  scene.zones = scene.zones.filter((zone) => zone.name !== "Barn");
  await saveWithTakenAndFreeId(page, "“Barn” was stored, and has been deleted meanwhile");
  await expect(problemOf(page)).toContainText("“Barn” was stored, and has been deleted meanwhile");
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
});

test("Save as another zone that cannot be saved changes nothing", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  await drawSquare(page, "Barn");
  const id = editor(page).getByLabel("ID, by which");
  // The clock of the page stands still, so two ids made from the time would be the same.
  await editor(page).locator("summary").click();
  await id.fill("first-barn");
  loseNextAnswer(api, PUT_ZONE, ({ body }) => store(scene)({ params: { id: body.id }, body: { ...body, name: "Theirs" } }));
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toHaveText(UNKNOWN);
  await button(editor(page), "Save zone").click();
  const another = button(editor(page), "Save as another zone");
  await expect(another).toBeVisible();
  const halfWidth = editor(page).getByLabel("Half-width in metres");
  await halfWidth.fill("");
  await another.click();
  await expect(problemOf(page)).toContainText("Not saved. Half-width: enter a number");
  await expect(another).toBeVisible();
  expect(await id.inputValue()).toBe("first-barn");
  await halfWidth.fill("40");
  // Still not on purpose.
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toContainText("It may be the one you just saved");
  expect(api.requestsTo(PUT_ZONE)).toHaveLength(1);
  // Refused by the server: the first attempt is still not forgotten.
  const undo = api.override(PUT_ZONE, { status: 422, json: { detail: "no" } });
  await another.click();
  await expect(problemOf(page)).toHaveText("Not saved: HTTP 422: no");
  undo();
  await button(editor(page), "Save zone").click();
  await expect(problemOf(page)).toContainText("It may be the one you just saved");
  await another.click();
  await expect(editor(page)).toHaveCount(0);
  expect(scene.zones.map((zone) => zone.name)).toEqual(["Pond", "Road", "Theirs", "Barn"]);
});

/** Whether the browser would ask before it closes the page. */
const wouldAsk = (page) => page.evaluate(() => {
  const event = new Event("beforeunload", { cancelable: true });
  window.dispatchEvent(event);
  return event.defaultPrevented;
});

test("the browser asks before a changed drawing is lost, on every page, and only then", async ({ page, open, api, scene }) => {
  serveZones(api, scene);
  await open("/cop");
  const row = await openZone(page, "Pond");
  await button(row, "Edit outline").click();
  await waitForStillMap(page);
  expect(await wouldAsk(page)).toBe(false);
  await drag(page, points(page).nth(1), 30, -30);
  await expect(button(editor(page), "Remove point 2")).toBeEnabled();
  expect(await wouldAsk(page)).toBe(true);
  await page.locator('a[href^="/settings"]').first().click();
  await expect(editor(page)).toHaveCount(0);
  expect(await wouldAsk(page)).toBe(true);
  await page.locator('a[href="/cop"]').first().click();
  await button(editor(page), "Cancel").click();
  await expect(editor(page)).toHaveCount(0);
  expect(await wouldAsk(page)).toBe(false);
  await button(zonesSection(page), "Add zone").click();
  await expect(editor(page)).toBeVisible();
  expect(await wouldAsk(page)).toBe(false);
  await editor(page).getByLabel("Name", { exact: true }).fill("Barn");
  expect(await wouldAsk(page)).toBe(true);
});

test("the zones section opened while it was empty stays open when the first zone arrives", async ({ page, open, api, scene }) => {
  const zones = scene.zones;
  scene.zones = [];
  serveZones(api, scene);
  await open("/cop");
  await openZones(page);
  scene.zones = zones;
  await expect(zoneRow(page, "Pond")).toHaveCount(1);
  const heading = page.getByRole("heading", { name: /Zones/ }).getByRole("button");
  await expect(heading).toHaveAttribute("aria-expanded", "true");
  await expect(zoneRow(page, "Pond")).toBeVisible();
  await heading.click();
  await expect(heading).toHaveAttribute("aria-expanded", "false");
});
