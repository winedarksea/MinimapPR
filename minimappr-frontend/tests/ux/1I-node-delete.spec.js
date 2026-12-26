// Deleting a node: the confirmation outlives polls, a refusal is shown, links work for any id.
const { expect, test } = require("./support/harness");

const NODES_POLL = "GET /api/v1/nodes";
const ODD_IDS = ["barn/north #2 100%", "p%41q", "odd id%2F?#é"];

async function afterTwoPolls(api) {
  const before = api.requestsTo(NODES_POLL).length;
  await expect.poll(() => api.requestsTo(NODES_POLL).length, { timeout: 15_000 }).toBeGreaterThanOrEqual(before + 3);
}

const PLACES = {
  "node pane": { address: "/cop", container: (page) => page.locator(".node-card", { hasText: "ridge" }), button: /Delete stale node/ },
  "settings page": { address: "/settings/nodes", container: (page) => page.locator("tr", { hasText: "ridge" }), button: /^Delete/ },
};

/** The live map page shows a summary of the nodes until its heading is clicked. */
async function showNodes(page, address) {
  if (address === "/cop") await page.getByRole("region", { name: "Nodes", exact: true }).getByRole("button").first().click();
}

async function askToDelete(page, { address, container, button }) {
  await showNodes(page, address);
  await container(page).getByRole("button", { name: button }).click();
}

for (const [name, place] of Object.entries(PLACES)) {
  test(`${name}: an open delete confirmation survives two polls`, async ({ page, open, api }) => {
    await open(place.address);
    await askToDelete(page, place);
    const confirm = page.getByRole("button", { name: /^Confirm/ });
    await expect(confirm).toBeVisible();
    await afterTwoPolls(api);
    await expect(confirm).toHaveCount(1);
    await expect(confirm).toBeVisible();
    await expect(place.container(page)).toContainText("Delete ridge");
  });

  for (const [status, detail, shown] of [
    [409, "Node is still active; only offline nodes can be deleted.", "Node is still active"],
    [500, "Internal server error", "Internal server error"],
  ]) {
    test(`${name}: a delete refused with ${status} says why and keeps the node`, async ({ page, open, api }) => {
      api.override("DELETE /api/v1/nodes/:id", { status, json: { detail } });
      await open(place.address);
      await askToDelete(page, place);
      await page.getByRole("button", { name: /^Confirm/ }).click();
      await expect(place.container(page)).toContainText(shown);
      await afterTwoPolls(api);
      await expect(place.container(page)).toContainText(shown);
      expect(api.requestsTo("DELETE /api/v1/nodes/:id").map((request) => request.params.id)).toEqual(["ridge"]);
    });
  }
}

test("a deleted node leaves the list", async ({ page, open, api, scene }) => {
  api.override("DELETE /api/v1/nodes/:id", ({ params }) => {
    scene.nodes = scene.nodes.filter((node) => node.id !== params.id);
    return { json: { ok: true, node_id: params.id } };
  });
  await open("/settings/nodes");
  await askToDelete(page, PLACES["settings page"]);
  await page.getByRole("button", { name: /^Confirm/ }).click();
  await expect(PLACES["settings page"].container(page)).toHaveCount(0);
});

for (const [address, ODD_ID] of ["/cop", "/settings/nodes"].flatMap((page) => ODD_IDS.map((id) => [page, id]))) {
  test(`${address}: the settings link works for the id ${ODD_ID}`, async ({ page, open, api, scene }) => {
    scene.nodes[2].id = ODD_ID;
    api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [] } });
    await open(address);
    await showNodes(page, address);
    const container = page.locator(address === "/cop" ? ".node-card" : "tr", { hasText: ODD_ID });
    await container.getByRole("link", { name: "Configure" }).click();
    await expect(page.locator(".node-detail-header h2")).toHaveText(ODD_ID);
    await page.reload();
    await expect(page.locator(".node-detail-header h2")).toHaveText(ODD_ID);
  });
}

test("an address with a broken escape names no node", async ({ page, open, api }) => {
  api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [] } });
  await open("/settings/nodes/creek");
  await expect(page.locator(".node-detail-header h2")).toHaveText("creek");
  const asked = () => api.requests.filter((request) => request.path.startsWith("/api/v1/nodes/%")).length;
  await page.evaluate(() => { history.pushState(null, "", "/settings/nodes/%zz"); dispatchEvent(new PopStateEvent("popstate")); });
  await expect(page.getByRole("alert").filter({ hasText: "names no node" })).toBeVisible();
  expect(asked()).toBe(0);
});
