// Analysis pages: what the address says is what is shown, and the way there and back (A1, A2).
const { expect, test } = require("./support/harness");

const LABEL_DETAIL = "GET /api/v1/analytics/labels/:label";
const HEATMAP = "GET /api/v1/analytics/heatmap";
const CALLS = "GET /api/v1/analytics/detections";
const LABELS = "GET /api/v1/analytics/labels";
const CALL_PAGE = "/audio/d/call-0";
const REQUEST_LIMIT_MS = 10_000;
const topBarLink = (page, name) => page.locator(".topbar-nav").getByRole("link", { name });
const last = (requests) => requests[requests.length - 1];
const focused = (page) => page.locator(":focus");
const notice = (page) => page.getByRole("alert").filter({ hasText: "could not be read" });

for (const [link, address] of [["Analysis", /\/analysis\?tz=/], ["Review", /\/review\?call=/]]) {
  test(`the top bar's ${link} link keeps the page it was clicked on in the history`, async ({ page, open }) => {
    await open(CALL_PAGE);
    await expect(page.getByLabel("Notes")).toBeVisible();
    const before = await page.evaluate(() => history.length);
    await topBarLink(page, link).click();
    await expect(page).toHaveURL(address);
    expect(await page.evaluate(() => history.length)).toBe(before + 1);
    await page.goBack();
    await expect(page).toHaveURL(new RegExp(`${CALL_PAGE}$`));
  });
}

test("filters left through the top bar are one step back", async ({ page, open }) => {
  await open("/analysis/daily?day=2026-06-09&tz=America%2FChicago");
  await expect(page.locator("a.daily-cell").first()).toBeVisible();
  await topBarLink(page, "Analysis").click();
  await expect(page).toHaveURL(/analysis\?tz=America%2FChicago$/);
  await page.goBack();
  await expect(page).toHaveURL(/day=2026-06-09/);
});

test("a name of the rolling 24 hours leads to the period its row counts", async ({ page, open, api, scene }) => {
  // At 12:45 the row starts at 13:00 the day before, so the call at 12:59 is not in it.
  const label = scene.analytics_label_detail.label;
  const heardAt = ["2026-12-01T12:59:00-06:00", "2026-12-01T13:00:00-06:00", "2026-12-02T12:40:00-06:00"].map((instant) => Date.parse(instant));
  const hours = Array.from({ length: 24 }, (_, index) => Date.parse("2026-12-01T13:00:00-06:00") + index * 3_600_000);
  const written = (instant) => `${new Date(instant - 6 * 3_600_000).toISOString().slice(0, 19)}-06:00`;
  const counts = hours.map((hour) => heardAt.filter((heard) => heard >= hour && heard < hour + 3_600_000).length);
  const countBetween = (from, until) => heardAt.filter((heard) => heard >= from && heard < until).length;
  Object.assign(scene.analytics_daily, {
    mode: "rolling", tz: "America/Chicago", today: "2026-12-02", start: written(hours[0]), end: "2026-12-02T13:00:00-06:00",
    bucket_starts: hours.map(written), labels: [label], label_count: 1, counts: [counts], label_totals: [2], bucket_totals: counts, total: 2,
  });
  const now = Date.parse("2026-12-02T12:45:00-06:00");
  const total = (query) =>
    query.get("window") === "24h" ? countBetween(now - 86_400_000, now) : countBetween(Date.parse(query.get("start")), Date.parse(query.get("end")));
  api.override(LABEL_DETAIL, ({ query }) => ({ json: { ...scene.analytics_label_detail, total: total(query) } }));
  api.override(HEATMAP, ({ query }) => ({ json: { ...scene.analytics_heatmap, total: total(query) } }));

  await open("/analysis/daily?tz=America%2FChicago");
  await expect(page.locator(".daily-label-total")).toHaveText("2");
  await page.getByRole("link", { name: label, exact: true }).click();
  await expect(page.locator(".label-detail-total")).toHaveText("2");
  await expect(page.locator(".analysis-filter-summary")).toContainText("2026-12-01 13:00 −06:00 to 2026-12-02 13:00 −06:00");
  await page.goBack();
  await page.getByRole("link", { name: `Heatmap of ${label}` }).click();
  await expect.poll(() => api.requestsTo(HEATMAP).length).toBe(1);
  const { query } = last(api.requestsTo(HEATMAP));
  expect([query.get("window"), query.get("start"), query.get("end")]).toEqual([null, written(hours[0]), "2026-12-02T13:00:00-06:00"]);
});

test("the keyboard goes on at the list's heading, and Back at the count", async ({ page, open }) => {
  await open("/analysis/daily");
  const cell = page.locator("a.daily-cell").nth(2);
  const name = await cell.getAttribute("aria-label");
  await cell.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: name.split(",")[0], exact: true })).toBeFocused();
  await page.goBack();
  await expect(focused(page)).toHaveAttribute("aria-label", name);
  // The label's name has a heading to go to as well.
  await page.locator(".daily-label").first().focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("h2.label-detail-name")).toBeFocused();
  await page.goBack();
  await expect(page.locator(".daily-label").first()).toBeFocused();
});

test("the focus stays where a person has put it", async ({ page, open }) => {
  await open("/analysis/calls?label=American%20Robin");
  await expect(page.locator(".call-list-total")).toContainText("calls");
  await expect(focused(page)).toHaveCount(0);
  await open("/analysis/daily");
  await page.locator("a.daily-cell").first().click();
  await expect(page.locator(".call-list-name")).toBeFocused();
  const daily = page.getByRole("link", { name: "Daily", exact: true });
  await daily.click();
  await expect(page.locator("a.daily-cell").first()).toBeVisible();
  await expect(daily).toBeFocused();
});

for (const [address, parts] of [
  ["/analysis/calls?label=%zz&window=7d", ["label=%zz"]],
  ["/analysis/calls?label=American%20Robin&start=2026-06-10T09%3A00%3A00-05%3A00", ["start=2026-06-10T09%3A00%3A00-05%3A00"]],
  ["/analysis/calls?end=2026-06-10&window=7d", ["end=2026-06-10"]],
  ["/analysis/labels?window=9y&basis=guess&tz=%zz", ["window=9y", "tz=%zz", "basis=guess"]],
  ["/analysis/daily?day=2026-02-30", ["day=2026-02-30"]],
]) {
  test(`${address} says which part could not be read`, async ({ page, open }) => {
    await open(address);
    await expect(notice(page)).toBeVisible();
    for (const part of parts) await expect(notice(page)).toContainText(part);
    await expect(page.locator(".daily-toolbar").first()).toBeVisible();
  });
}

test("a readable address has no such notice, and a new choice ends it", async ({ page, open }) => {
  await open("/analysis/labels?label=&start=&end=&window=7d");
  await expect(page.locator(".label-share-text").first()).toBeVisible();
  await expect(notice(page)).toHaveCount(0);
  await open("/analysis/labels?window=9y");
  await expect(notice(page)).toBeVisible();
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await expect(notice(page)).toHaveCount(0);
});

test("without an answer the page stops waiting and says so", async ({ page, open, api, scene }) => {
  test.setTimeout(REQUEST_LIMIT_MS * 6);
  const undo = [
    api.override(CALLS, () => ({ json: scene.analytics_detections, delayMs: REQUEST_LIMIT_MS * 1.5 })),
    api.override(LABELS, () => ({ json: scene.analytics_labels, delayMs: REQUEST_LIMIT_MS * 1.5 })),
  ];
  for (const address of ["/analysis/calls?label=American%20Robin", "/analysis/labels"]) {
    await open(address);
    await expect(page.getByText("Loading…")).toBeVisible();
    await expect(page.getByRole("alert").filter({ hasText: "no answer within 10 s" })).toBeVisible({ timeout: REQUEST_LIMIT_MS + 3_000 });
    await expect(page.getByText("Loading…")).toHaveCount(0);
  }
  undo.forEach((restore) => restore());
});
