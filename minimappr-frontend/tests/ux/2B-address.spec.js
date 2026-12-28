// Analysis pages: what the address says is what is shown, and the way there and back (A1, A2).
const { expect, test } = require("./support/harness");

const LABEL_DETAIL = "GET /api/v1/analytics/labels/:label";
const HEATMAP = "GET /api/v1/analytics/heatmap";
const CALLS = "GET /api/v1/analytics/detections";
const LABELS = "GET /api/v1/analytics/labels";
const CALL_PAGE = "/audio/d/call-0";
const SLOW_NOTICE_MS = 10_000;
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

const ROBIN = "label=American%20Robin";
for (const [from, address, selector] of [
  ["labels", "/analysis/labels", ".label-count a >> nth=2"],
  ["call list", `/analysis/calls?${ROBIN}`, ".daily-toolbar a[aria-label^='Heatmap of']"],
  ["label history", "/analysis/labels/American%20Robin", ".daily-toolbar a[aria-label^='Heatmap of']"],
  // This one is there only once the history has loaded.
  ["label history, its total", "/analysis/labels/American%20Robin", ".label-detail-total a"],
  ["heatmap", `/analysis/heatmap?${ROBIN}`, ".heatmap-view .daily-toolbar a >> nth=1"],
]) {
  test(`Back returns the keyboard to the followed link: ${from}`, async ({ page, open }) => {
    await open(address);
    await expect(page).toHaveURL(/tz=/);
    const [link, here] = [page.locator(selector), page.url()];
    await link.focus();
    await page.keyboard.press("Enter");
    await expect(page).not.toHaveURL(here);
    await expect(link).toHaveCount(0);
    await page.goBack();
    await expect(page).toHaveURL(here);
    await expect(link).toBeFocused();
  });
}

test("a page opened anew starts at its heading, not at a link followed there before", async ({ page, open }) => {
  await open(`/analysis/calls?${ROBIN}`);
  await page.getByRole("link", { name: "History" }).press("Enter");
  await page.locator(".label-detail-total a").press("Enter");
  await expect(page.locator(".call-list-name")).toBeFocused();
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

/** Timers of 10 s and more run ten times as fast. */
const hurryLongTimers = (page) =>
  page.addInitScript((shortestMs) => {
    const original = window.setTimeout;
    window.setTimeout = (callback, delay, ...rest) => original(callback, delay >= shortestMs ? delay / 10 : delay, ...rest);
  }, SLOW_NOTICE_MS);

test("a slow answer is explained, and without one the page stops waiting", async ({ page, open, api, scene }) => {
  await hurryLongTimers(page);
  const slowly = (json) => () => ({ json, delayMs: 9_000 });
  api.override(CALLS, slowly(scene.analytics_detections));
  api.override(LABELS, slowly(scene.analytics_labels));
  api.override(HEATMAP, slowly(scene.analytics_heatmap));
  for (const address of ["/analysis/calls?label=American%20Robin", "/analysis/labels", "/analysis/heatmap"]) {
    await open(address);
    await expect(page.getByText("A long period can take a while")).toBeVisible();
    await expect(page.getByText("no answer within 60 s")).toBeVisible();
    await expect(page.getByText("Loading…")).toHaveCount(0);
  }
});

// Held until the test is over: with a fixed delay a busy machine may get the answer before it leaves the page.
let endHeldAnswers = () => {};
test.afterEach(() => endHeldAnswers());

test("another choice, or leaving the page, aborts the request that is no longer wanted", async ({ page, open, api, scene }) => {
  const aborted = [];
  page.on("requestfailed", (request) => aborted.push(new URL(request.url())));
  const abortedWindows = (path) => aborted.filter((url) => url.pathname.endsWith(path)).map((url) => url.searchParams.get("window"));
  const testIsOver = new Promise((resolve) => { endHeldAnswers = resolve; });
  const holdFor = (window, json) => async ({ query }) => {
    if (query.get("window") === window) await testIsOver;
    return { json };
  };
  api.override(LABELS, holdFor("365d", scene.analytics_labels));
  await open("/analysis/labels?window=365d");
  await expect(page.getByRole("status").filter({ hasText: "Loading…" })).toBeVisible();
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await expect(page.locator(".label-share-text").first()).toBeVisible();
  await expect.poll(() => abortedWindows("/labels")).toEqual(["365d"]);
  // The page is left while it loads.
  api.override(HEATMAP, holdFor("1h", scene.analytics_heatmap));
  await open("/analysis/heatmap?tz=America%2FChicago");
  await expect(page.getByRole("status").filter({ hasText: "Loading…" })).toBeVisible();
  await topBarLink(page, "Review").click();
  await expect.poll(() => abortedWindows("/heatmap")).toEqual(["1h"]);
  // The next page of a list.
  api.override(CALLS, async ({ query }) => {
    if (query.has("cursor")) await testIsOver;
    return { json: { ...scene.analytics_detections, next_cursor: "1" } };
  });
  await open("/analysis/calls?label=American%20Robin&window=30d");
  await page.getByRole("button", { name: "Show more calls" }).click();
  await expect.poll(() => api.requestsTo(CALLS).length).toBe(2);
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await expect.poll(() => abortedWindows("/detections")).toEqual(["30d"]);
});

test.describe("addresses that lead on to another page", () => {
  test.beforeEach(({ api }) => {
    api.override("GET /api/v1/cameras", { json: [] });
    api.override("GET /api/v1/recordings", { json: [] });
  });

  for (const [address, destination] of [["/", /\/cop$/], ["/audio", /\/audio\/record$/]]) {
    test(`Back leaves ${address} opened directly`, async ({ page, open }) => {
      await open("/settings");
      await open(address);
      await expect(page).toHaveURL(destination);
      await page.goBack();
      await expect(page).toHaveURL(/\/settings$/);
    });
  }

  test("the Recordings link keeps the page it was clicked on in the history", async ({ page, open }) => {
    await open(CALL_PAGE);
    await expect(page.getByLabel("Notes")).toBeVisible();
    await topBarLink(page, "Recordings").click();
    await expect(page).toHaveURL(/\/audio\/record$/);
    await page.goBack();
    await expect(page).toHaveURL(new RegExp(`${CALL_PAGE}$`));
  });
});
