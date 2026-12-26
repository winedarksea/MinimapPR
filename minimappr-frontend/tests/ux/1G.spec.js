// Hours, zones and classifier of the Analysis pages (A1).
const { expect, test } = require("./support/harness");

const LABEL_DETAIL = "GET /api/v1/analytics/labels/:label";
const DAILY = "GET /api/v1/analytics/daily";
const last = (requests) => requests[requests.length - 1];
const filtersOf = (request) => Object.fromEntries(["window", "classifier", "tz"].map((name) => [name, request.query.get(name)]));

/** One label heard once in every hour of `starts`, as the server answers. */
const dailyAnswer = (starts, end, overrides = {}) => ({
  mode: "calendar", tz: "America/Chicago", today: "2026-12-02", hours: starts.length, start: starts[0], end,
  bucket_starts: starts, labels: ["American Robin"], counts: [starts.map(() => 1)], label_totals: [starts.length],
  bucket_totals: starts.map(() => 1), label_count: 1, total: starts.length, basis: "corrected", ...overrides,
});

test("label detail keeps the period, classifier and zone of the list, and says so", async ({ page, open, api }) => {
  await open("/analysis/labels");
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await page.getByRole("button", { name: "birdnet", exact: true }).click();
  const row = page.getByRole("row", { name: /American Robin/ });
  await row.getByRole("link", { name: /Detail/ }).click();

  const summary = page.locator(".analysis-filter-summary");
  await expect(summary).toHaveText("Last 7 days · classifier birdnet · corrected names · time zone America/Chicago");
  await expect(page.getByText("Hour of day")).toBeVisible();
  const asked = { window: "7d", classifier: "birdnet", tz: "America/Chicago" };
  expect(api.requestsTo(LABEL_DETAIL).map(filtersOf)).toEqual([asked]);

  await page.getByRole("button", { name: "24h", exact: true }).click();
  await expect(summary).toHaveText("Last 24 hours · classifier birdnet · corrected names · time zone America/Chicago");
  expect(filtersOf(last(api.requestsTo(LABEL_DETAIL)))).toEqual({ ...asked, window: "24h" });

  await page.reload();
  await expect(summary).toHaveText("Last 24 hours · classifier birdnet · corrected names · time zone America/Chicago");
  await expect(page.getByRole("button", { name: "birdnet" })).toHaveAttribute("aria-pressed", "true");
  expect(filtersOf(last(api.requestsTo(LABEL_DETAIL)))).toEqual({ ...asked, window: "24h" });
});

test("a zone in the address is used, shown and carried on", async ({ page, open, api }) => {
  await open("/analysis/labels?window=7d&tz=Asia%2FTokyo");
  await page.getByRole("row", { name: /American Robin/ }).getByRole("link", { name: /Detail/ }).click();
  await expect(page.locator(".analysis-filter-summary")).toContainText("time zone Asia/Tokyo");
  expect(last(api.requestsTo(LABEL_DETAIL)).query.get("tz")).toBe("Asia/Tokyo");
  await page.getByRole("link", { name: "Daily", exact: true }).click();
  await expect.poll(() => last(api.requestsTo(DAILY))?.query.get("tz")).toBe("Asia/Tokyo");
});

test("an answer for a period no longer chosen is not shown under the new one", async ({ page, open, api, scene }) => {
  api.override(LABEL_DETAIL, ({ query }) => {
    const isYear = query.get("window") === "365d";
    return { json: { ...scene.analytics_label_detail, total: isYear ? 4444 : 7 }, delayMs: isYear ? 1500 : 0 };
  });
  await open("/analysis/labels/American%20Robin?window=365d");
  await page.getByRole("button", { name: "24h", exact: true }).click();
  const total = page.locator(".label-detail-total");
  await expect(total).toHaveText("7");
  await page.waitForTimeout(2000);
  await expect(total).toHaveText("7");
});

for (const label of ["AC/DC", "St. Vincent Amazon", "100% sure", "%41", "Salt & Pepper?", "a+b"]) {
  test(`the link of the label "${label}" opens it, also after a reload`, async ({ page, open, api, scene }) => {
    scene.analytics_labels.labels[0].label = label;
    api.override(LABEL_DETAIL, ({ params }) => ({ json: { ...scene.analytics_label_detail, label: params.label } }));
    await open("/analysis/labels");
    await page.locator("tbody").getByRole("link", { name: /Detail/ }).first().click();
    await expect(page.getByText("Hour of day")).toBeVisible();
    await page.reload();
    await expect(page.getByText("Hour of day")).toBeVisible();
    expect(api.requestsTo(LABEL_DETAIL).map((request) => request.params.label)).toEqual([label, label]);
    await expect(page.locator(".label-detail-name")).toHaveText(label);
  });
}

test("the repeated hour has two headings told apart by offset", async ({ page, open, api }) => {
  const hour = (value) => String(value).padStart(2, "0");
  const starts = [
    "2026-11-01T00:00:00-05:00", "2026-11-01T01:00:00-05:00",
    ...Array.from({ length: 23 }, (_, index) => `2026-11-01T${hour(index + 1)}:00:00-06:00`),
  ];
  api.override(DAILY, { json: dailyAnswer(starts, "2026-11-02T00:00:00-06:00") });
  await open("/analysis/daily?day=2026-11-01");
  await expect(page.locator(".hour-tick")).toHaveCount(25);
  await expect(page.locator(".daily-cell")).toHaveCount(25);
  const headings = await page.locator(".hour-tick").allTextContents();
  expect(headings.slice(0, 4)).toEqual(["00", "01−05:00", "01−06:00", "02"]);
  await expect(page.locator(".daily-window-label")).toHaveText("2026-11-01 · time zone America/Chicago");
  await expect(page.locator(".daily-cell").nth(2)).toHaveAttribute("title", /2026-11-01 01:00 −06:00/);
  const request = last(api.requestsTo(DAILY));
  expect([request.query.get("date"), request.query.get("tz")]).toEqual(["2026-11-01", "America/Chicago"]);
});

test("the spring day has 23 headings and cells", async ({ page, open, api }) => {
  const starts = ["00", "01"].map((hour) => `2026-03-08T${hour}:00:00-06:00`);
  for (let hour = 3; hour < 24; hour += 1) starts.push(`2026-03-08T${String(hour).padStart(2, "0")}:00:00-05:00`);
  api.override(DAILY, { json: dailyAnswer(starts, "2026-03-09T00:00:00-05:00") });
  await open("/analysis/daily?day=2026-03-08");
  await expect(page.locator(".daily-cell")).toHaveCount(23);
  expect(await page.locator(".hour-tick").allTextContents()).toEqual(starts.map((start) => start.slice(11, 13)));
});

test("the day buttons ask for local days and return to the rolling day", async ({ page, open, api }) => {
  await open("/analysis/daily");
  await expect(page.locator(".daily-window-label")).toHaveText(
    "Last 24 hours, 2026-06-09 11:00 to 2026-06-10 11:00 · time zone America/Chicago",
  );
  await expect(page.locator(".hour-tick")).toHaveCount(24);
  const askedDay = () => last(api.requestsTo(DAILY)).query.get("date");
  await page.getByRole("button", { name: /Prev day/ }).click();
  await expect.poll(askedDay).toBe("2026-06-09");
  await page.getByRole("button", { name: /Prev day/ }).click();
  await expect.poll(askedDay).toBe("2026-06-08");
  await page.getByRole("button", { name: /Next day/ }).click();
  await expect.poll(askedDay).toBe("2026-06-09");
  await page.getByRole("button", { name: /Next day/ }).click();
  await expect.poll(askedDay).toBe(null);
  await expect(page.getByRole("button", { name: /Next day/ })).toBeDisabled();
});

test("a refused zone or failed load is an error, not an empty history", async ({ page, open, api }) => {
  const refusal = { status: 400, json: { detail: "Unknown time zone 'Mars/Olympus'" } };
  for (const route of [LABEL_DETAIL, DAILY]) api.override(route, refusal);
  for (const address of ["/analysis/labels/American%20Robin", "/analysis/daily"]) {
    await open(`${address}?tz=Mars%2FOlympus`);
    await expect(page.locator(".daily-error")).toContainText("Unknown time zone 'Mars/Olympus'");
    await expect(page.locator(".app-page")).not.toContainText(/No detections|No data|Loading/);
  }
});

test("recent calls offer Analyze without audio and show when the sound was heard", async ({ page, open, scene }) => {
  const [call] = scene.analytics_label_detail.recent;
  Object.assign(call, { snippet_path: null, timestamp_ns: call.timestamp_ns - 180_000_000_000 });
  scene.analytics_label_detail.recent = [call];
  // One path level deep: from a deeper address the player's scripts are missing until 1B (R2).
  await open("/analysis");
  await page.getByRole("link", { name: "Labels", exact: true }).click();
  await page.getByRole("row", { name: /American Robin/ }).getByRole("link", { name: /Detail/ }).click();
  const row = page.locator(".label-recent-table tbody tr");
  await expect(row).toContainText("3 min ago");
  await expect(row).toContainText("No audio");
  await expect(row.getByTitle("Play detection audio")).toHaveCount(0);
  await row.getByRole("button", { name: "Analyze" }).click();
  await expect(page.locator(".audio-drawer-panel")).toBeVisible();
});
