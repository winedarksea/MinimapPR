// What the Analysis pages count, and which calls the heatmap leaves out (A2).
const { expect, test } = require("./support/harness");

const DAILY = "GET /api/v1/analytics/daily";
const LABELS = "GET /api/v1/analytics/labels";
const LABEL_DETAIL = "GET /api/v1/analytics/labels/:label";
const HEATMAP = "GET /api/v1/analytics/heatmap";
const last = (requests) => requests[requests.length - 1];
/** Loaded at one path level: at a deeper address the map's script is missing until 1B (R2). */
async function openHeatmap(page, open, query) {
  await open(`/analysis?${query}`);
  await page.getByRole("link", { name: "Heatmap", exact: true }).click();
}
const heatmapAnswer = (scene, bins, changes = {}) => ({
  ...scene.analytics_heatmap,
  bins,
  bin_count: bins.length,
  located_calls: bins.reduce((sum, bin) => sum + bin.weight, 0),
  ...changes,
});

test("the basis is corrected by default, sent by every page, shown, and carried along", async ({ page, open, api }) => {
  await open("/analysis");
  const note = page.locator(".count-basis-note");
  await expect(note).toContainText("rejected calls are left out");
  await expect(note).toContainText("Counts are calls, those with a low ID score included, not individual animals or things.");
  await expect(page.locator(".daily-cell").first()).toBeVisible();
  expect(last(api.requestsTo(DAILY)).query.get("basis")).toBe("corrected");

  await page.getByRole("button", { name: "Confirmed only" }).click();
  await expect(note).toContainText("Only calls a person confirmed or corrected.");
  await expect.poll(() => last(api.requestsTo(DAILY)).query.get("basis")).toBe("confirmed");
  await expect(page).toHaveURL(/basis=confirmed/);

  await page.getByRole("link", { name: "Labels", exact: true }).click();
  await expect(page.locator(".analysis-filter-summary")).toContainText("confirmed only");
  expect(last(api.requestsTo(LABELS)).query.get("basis")).toBe("confirmed");
  await page.getByRole("row", { name: /American Robin/ }).getByRole("link", { name: /Detail/ }).click();
  await expect(page.locator(".analysis-filter-summary")).toContainText("confirmed only");
  expect(last(api.requestsTo(LABEL_DETAIL)).query.get("basis")).toBe("confirmed");
  await page.getByRole("link", { name: "Heatmap", exact: true }).click();
  await expect(page.locator(".analysis-filter-summary")).toContainText("confirmed only");
  await expect.poll(() => last(api.requestsTo(HEATMAP))?.query.get("basis")).toBe("confirmed");
  await page.getByRole("link", { name: "Daily", exact: true }).click();
  await page.reload();
  await expect(page.getByRole("button", { name: "Confirmed only" })).toHaveAttribute("aria-pressed", "true");
});

test("daily and labels say how many labels are shown and count the calls of all", async ({ page, open, scene }) => {
  Object.assign(scene.analytics_daily, { label_count: 70, total: 500 });
  await open("/analysis/daily");
  await expect(page.locator(".analysis-count-summary")).toHaveText("500 calls of 70 labels, the 6 most heard shown");
  await page.getByRole("link", { name: "Labels", exact: true }).click();
  const { total, label_count: labelCount } = scene.analytics_labels;
  await expect(page.locator(".analysis-count-summary")).toHaveText(`${total} calls of ${labelCount} labels, all shown`);
});

test("the heatmap draws located calls and counts the others by reason", async ({ page, open, map }) => {
  await openHeatmap(page, open, "window=7d");
  await expect(page.locator(".analysis-count-summary")).toHaveText(
    "9 located calls in 3 places. Not on the map: 1 with a direction only, 10 heard without a position",
  );
  await expect.poll(async () => (await map.sourceFeatures("heatmap")).length).toBe(3);
  await expect(page.locator(".heatmap-map-message")).toHaveCount(0);
});

test("the heatmap of a label asks for that label and names it", async ({ page, open, api }) => {
  await openHeatmap(page, open, "window=7d&label=St.%20Vincent%20%26%20Co%2F100%25");
  await expect(page.locator(".analysis-filter-summary")).toContainText("St. Vincent & Co/100% · Last 7 days");
  await expect.poll(() => last(api.requestsTo(HEATMAP))?.query.get("label")).toBe("St. Vincent & Co/100%");
});

test("a failed heatmap is not an empty map, and an empty one still counts what it leaves out", async ({ page, open, api, scene, map }) => {
  const restore = api.override(HEATMAP, { status: 503, json: { detail: "The database is busy" } });
  await openHeatmap(page, open, "window=7d");
  await expect(page.locator(".daily-error")).toHaveText("The database is busy (HTTP 503)");
  await expect(page.locator(".heatmap-map-message")).toHaveText("The heatmap could not be loaded");
  await expect(page.locator(".heatmap-view")).not.toContainText(/No located|0 located/);

  restore();
  await page.getByRole("button", { name: "30d", exact: true }).click();
  await expect.poll(async () => (await map.sourceFeatures("heatmap")).length).toBe(3);

  // The old points go with a failure: they would stand under the new period.
  api.override(HEATMAP, { status: 503, json: { detail: "The database is busy" } });
  await page.getByRole("button", { name: "24h", exact: true }).click();
  await expect(page.locator(".heatmap-map-message")).toHaveText("The heatmap could not be loaded");
  await expect.poll(async () => (await map.sourceFeatures("heatmap")).length).toBe(0);

  api.override(HEATMAP, { json: heatmapAnswer(scene, []) });
  await page.getByRole("button", { name: "1h", exact: true }).click();
  await expect(page.locator(".heatmap-map-message")).toHaveText("No located calls in this period");
  await expect(page.locator(".analysis-count-summary")).toContainText("10 heard without a position");
});

test("a late heatmap answer does not replace the one for the period chosen after it", async ({ page, open, api, scene, map }) => {
  const bin = (weight) => ({ lat: 40, lon: -88, weight });
  api.override(HEATMAP, ({ query }) => {
    const isYear = query.get("window") === "365d";
    return { json: heatmapAnswer(scene, isYear ? [bin(4444), { ...bin(1), lat: 41 }] : [bin(7)]), delayMs: isYear ? 1500 : 0 };
  });
  await openHeatmap(page, open, "window=365d");
  await page.getByRole("button", { name: "24h", exact: true }).click();
  const summary = page.locator(".analysis-count-summary");
  await expect(summary).toContainText("7 located calls in 1 place.");
  await page.waitForTimeout(2000);
  await expect(summary).toContainText("7 located calls in 1 place.");
  expect(await map.sourceFeatures("heatmap")).toHaveLength(1);
});

/** The heat MapLibre gives a place with `calls` calls, by the weight now on the map. */
const heatOf = (weight, calls) => {
  if (!Array.isArray(weight)) return weight;
  const [operator, ...operands] = weight;
  if (operator === "get") return calls;
  const values = operands.map((operand) => heatOf(operand, calls));
  return { max: Math.max, sqrt: Math.sqrt, "/": (a, b) => a / b }[operator](...values);
};
const heatWeight = (map) => map.paintProperty("heatmap", "heatmap-weight");

test("the heat follows the busiest place of the period shown, and one place keeps its surroundings", async ({
  page, open, api, scene, map,
}) => {
  const place = (weight, lat) => ({ lat, lon: -88, weight });
  api.override(HEATMAP, ({ query }) => ({
    json: heatmapAnswer(scene, query.get("window") === "24h" ? [place(4, 40)] : [place(10_000, 40), place(1, 40.01)]),
  }));
  await openHeatmap(page, open, "window=7d");
  await expect.poll(async () => heatOf(await heatWeight(map), 10_000)).toBe(1);
  const weight = await heatWeight(map);
  expect(heatOf(weight, 100)).toBeLessThan(0.5);
  expect(heatOf(weight, 1)).toBeGreaterThan(0.2);

  await page.getByRole("button", { name: "24h", exact: true }).click();
  await expect(page.locator(".analysis-count-summary")).toContainText("4 located calls in 1 place.");
  await expect.poll(async () => heatOf(await heatWeight(map), 4)).toBe(1);
  await expect.poll(() => map.zoomAtRest()).toBe(17);
});

test("the live heat layer of the map follows its period too", async ({ page, open, api, scene, map }) => {
  const place = (weight) => ({ lat: 40, lon: -88, weight });
  api.override(HEATMAP, ({ query }) => ({ json: heatmapAnswer(scene, [place(query.get("window") === "7d" ? 900 : 4)]) }));
  await open("/cop");
  await page.getByRole("button", { name: "Map layers" }).click();
  await page.getByLabel("Heatmap").check();
  await page.getByRole("button", { name: "24h", exact: true }).click();
  await expect.poll(async () => heatOf(await heatWeight(map), 4)).toBe(1);
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await expect.poll(async () => heatOf(await heatWeight(map), 900)).toBe(1);
  expect(heatOf(await heatWeight(map), 4)).toBeLessThan(0.5);
});
