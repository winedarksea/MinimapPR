// On a phone the item selected before is one line on Alerts and Nodes: what that line says.
const { expect, test } = require("./support/harness");
const { BUSY, PHONE, row, selectedItem, serveFollowingCameras, show, smallTargets } = require("./support/phone-page");
const { zoneRow, openZones } = require("./support/zones-page");

const NARROW = { width: 320, height: 640 };
const PICTURES = process.env.UX_PICTURES;

test.use({ hasTouch: true, isMobile: true, viewport: PHONE });

const fromTheList = (kind, id) => async (page) => {
  await show(page, "Birds & calls");
  await row(page, kind, id).locator("summary").first().tap();
};
const node = (id) => async (page) => {
  await show(page, "Nodes");
  await row(page, "node", id).tap();
};

/** `select` ends on any panel; `on` is one opened for something else. */
const KINDS = [
  { kind: "call", name: "American Robin", on: "Alerts", select: fromTheList("detection", "call-0") },
  { kind: "track", name: /goose/i, on: "Nodes", select: fromTheList("track", "track-goose") },
  {
    kind: "bird", name: "Barred Owl", on: "Alerts",
    prepare: ({ scene }) => { for (const bird of scene.entities.entities) bird.species_top_label = "Barred Owl"; },
    select: async (page) => {
      await show(page, "Birds & calls");
      await page.locator(".heard-nearby-row").first().tap();
    },
  },
  {
    kind: "alert", name: "robin-near-creek", on: "Nodes",
    select: async (page) => {
      await show(page, "Alerts");
      await row(page, "alert", "alert-open").locator(".alert-card-select").tap();
    },
  },
  { kind: "node", name: "creek", on: "Alerts", select: node("creek") },
  {
    kind: "camera", name: "barn-camera", on: "Alerts",
    prepare: ({ api, scene }) => serveFollowingCameras(api, scene, 1, ["barn-camera"]),
    select: node("barn-camera"),
  },
  {
    kind: "zone", name: "Pond", on: "Nodes",
    prepare: ({ scene }) => { scene.zones[0].name = "Pond"; },
    select: async (page) => {
      await openZones(page);
      await zoneRow(page, "Pond").locator("summary").first().tap();
    },
  },
  {
    kind: "not in the lists", name: "This detection is not in the live lists", on: "Nodes",
    prepare: ({ scene }) => { scene.alerts.find((alert) => alert.id === "alert-open").detection_id = "call-of-last-week"; },
    select: async (page) => {
      await show(page, "Alerts");
      await row(page, "alert", "alert-open").locator(".alert-card-select").tap();
      await selectedItem(page).getByRole("button", { name: "Show its call" }).tap();
    },
  },
];

for (const viewport of [PHONE, NARROW]) {
  for (const { kind, name, on, prepare, select } of KINDS) {
    test(`one line names the selected ${kind} at ${viewport.width} px`, async ({ page, open, api, scene }) => {
      await page.setViewportSize(viewport);
      prepare?.({ api, scene });
      await open("/cop");
      await select(page);
      const item = selectedItem(page);
      await expect(item).toContainText(name);
      await show(page, on);
      const details = item.getByRole("button", { name: "Details", exact: true });
      await expect(details).toHaveAttribute("aria-expanded", "false");
      if (PICTURES) await item.screenshot({ path: `${PICTURES}/${viewport.width}-${kind.replaceAll(" ", "-")}.png` });
      const text = item.locator(".selected-item-body").getByText(name).filter({ visible: true });
      await expect(text).toBeVisible();
      const isWhole = (locator) => locator.evaluate((element) => element.scrollWidth <= element.clientWidth);
      if (kind !== "not in the lists") {
        expect(await isWhole(text), "the whole name").toBe(true);
        const label = item.locator(".selected-item-kind");
        expect((await label.boundingBox()).width < 2 || (await isWhole(label)), "its kind, whole or for screen readers only").toBe(true);
      }
      expect((await item.boundingBox()).height).toBeLessThan(56);
      expect(await smallTargets(item.getByRole("button"))).toEqual([]);
      const inset = await text.evaluate((element) => element.getBoundingClientRect().x - element.closest(".selected-item-body").getBoundingClientRect().x);
      expect(inset, "every name begins at the same place").toBe(0);
      await expect(item).toContainText(/Selected \w+/); // For screen readers also where it has no room.
      await details.tap();
      await expect(details).toHaveAttribute("aria-expanded", "true");
      expect((await item.boundingBox()).height).toBeGreaterThan(80);
    });
  }
}

const reasonsForOldData = {
  "its feed stopped answering": ({ api }) => api.override("GET /api/v1/detections", BUSY),
  "it left the list": ({ scene }) => { scene.detections = scene.detections.filter((call) => call.id !== "call-0"); },
};
for (const [reason, happens] of Object.entries(reasonsForOldData)) {
  test(`one line has a mark when ${reason}`, async ({ page, open, api, scene }) => {
    await open("/cop");
    await fromTheList("detection", "call-0")(page);
    await show(page, "Nodes");
    const mark = selectedItem(page).getByRole("img", { name: "Not updating" });
    await expect(selectedItem(page)).toContainText("American Robin");
    await expect(mark).toBeHidden();
    happens({ api, scene });
    await expect(mark).toBeVisible();
    if (PICTURES) await selectedItem(page).screenshot({ path: `${PICTURES}/390-${reason.replaceAll(" ", "-")}.png` });
    await selectedItem(page).getByRole("button", { name: "Details", exact: true }).tap();
    await expect(mark).toBeHidden(); // The whole notice is there now.
    await expect(selectedItem(page).getByRole("note")).toContainText(/updating/);
  });
}
