// Analysis pages: a count opens exactly its calls, and the filters stay (A1, A2).
const { expect, test } = require("./support/harness");

const DAILY = "GET /api/v1/analytics/daily";
const LABELS = "GET /api/v1/analytics/labels";
const LABEL_DETAIL = "GET /api/v1/analytics/labels/:label";
const HEATMAP = "GET /api/v1/analytics/heatmap";
const CALLS = "GET /api/v1/analytics/detections";
const HERON = "Black-crowned Night Heron";
const last = (requests) => requests[requests.length - 1];
const asked = (request, ...names) => Object.fromEntries(names.map((name) => [name, request.query.get(name)]));
const cells = (page) => page.locator("a.daily-cell");
const listRows = (page) => page.locator(".label-recent-table tbody tr");

/** Calls of `label` at the given instants, in the shape of the recorded ones. */
const callsAt = (scene, label, instants) =>
  instants.map((instant, index) => {
    const heardNs = Date.parse(instant) * 1e6;
    const id = `${label}-${index}`;
    return { ...scene.analytics_detections.detections[0], id, event_id: id, label, timestamp_ns: heardNs, toa_ns: heardNs, tor_ns: heardNs };
  });

/** Counts and lists the same calls, as the server does: `[start, end)`, newest first, in pages. */
function serveCalls(api, calls, { bucketStarts, end, tz, mode = "calendar", pageSize = 50 }) {
  const edges = [...bucketStarts, end].map(Date.parse);
  const labels = [...new Set(calls.map((call) => call.label))];
  const heardMs = (call) => call.timestamp_ns / 1e6;
  const countIn = (label, index) =>
    calls.filter((call) => (label === null || call.label === label) && heardMs(call) >= edges[index] && heardMs(call) < edges[index + 1]).length;
  const row = (label) => bucketStarts.map((_, index) => countIn(label, index));
  const sum = (counts) => counts.reduce((total, count) => total + count, 0);
  const counts = labels.map(row);
  api.override(DAILY, {
    json: {
      mode, tz, today: "2026-12-02", hours: bucketStarts.length, start: bucketStarts[0], end, bucket_starts: bucketStarts, labels,
      counts, label_totals: counts.map(sum), bucket_totals: row(null), label_count: labels.length, total: sum(row(null)), basis: "corrected",
    },
  });
  api.override(CALLS, ({ query }) => {
    const [from, until] = [Date.parse(query.get("start")), Date.parse(query.get("end"))];
    if (Number.isNaN(from) || Number.isNaN(until)) return { status: 400, json: { detail: "Invalid start" } };
    const listed = calls
      .filter((call) => call.label === query.get("label") && heardMs(call) >= from && heardMs(call) < until)
      .sort((a, b) => b.timestamp_ns - a.timestamp_ns);
    const offset = Number(query.get("cursor") ?? 0);
    const next = offset + pageSize < listed.length ? String(offset + pageSize) : null;
    return { json: { total: listed.length, detections: listed.slice(offset, offset + pageSize), next_cursor: next } };
  });
}

/** Opens every nonzero cell and compares the list with the count; returns what each list said. */
async function openEveryCell(page) {
  await expect(cells(page).first()).toBeVisible();
  const opened = [];
  for (let index = 0; index < (await cells(page).count()); index += 1) {
    const cell = cells(page).nth(index);
    const count = Number(await cell.textContent());
    const name = await cell.getAttribute("aria-label");
    await cell.click();
    await expect(page.locator(".call-list-total")).toHaveText(new RegExp(`^${count} calls?, all listed$`));
    await expect(listRows(page)).toHaveCount(count);
    opened.push({ name, summary: await page.locator(".analysis-filter-summary").textContent(), rows: await listRows(page).allTextContents() });
    await page.goBack();
    await expect(cells(page).first()).toBeVisible();
  }
  return opened;
}

const hourText = (value) => String(value).padStart(2, "0");

test("each 01:00 cell of 1 November opens its own calls", async ({ page, open, api, scene }) => {
  const bucketStarts = [
    "2026-11-01T00:00:00-05:00", "2026-11-01T01:00:00-05:00",
    ...Array.from({ length: 23 }, (_, index) => `2026-11-01T${hourText(index + 1)}:00:00-06:00`),
  ];
  const calls = callsAt(scene, "American Robin", [
    "2026-11-01T01:00:00-05:00", "2026-11-01T01:59:59-05:00", "2026-11-01T01:30:00-06:00", "2026-11-01T23:59:00-06:00",
  ]);
  serveCalls(api, calls, { bucketStarts, end: "2026-11-02T00:00:00-06:00", tz: "America/Chicago" });
  await open("/analysis/daily?day=2026-11-01");
  const [summer, winter, night] = await openEveryCell(page);
  expect(summer.name).toBe("American Robin, 2026-11-01 01:00 −05:00, 2 calls");
  expect(summer.summary).toContain("2026-11-01 01:00 −05:00 to 2026-11-01 01:00 −06:00");
  expect(summer.rows[0]).toContain("2026-11-01 01:59:59 −05:00");
  expect(winter.name).toBe("American Robin, 2026-11-01 01:00 −06:00, 1 call");
  expect(winter.rows[0]).toContain("2026-11-01 01:30:00 −06:00");
  expect(night.summary).toContain("2026-11-01 23:00 −06:00 to 2026-11-02 00:00 −06:00");
});

test.describe("in a zone with a half-hour offset", () => {
  test.use({ timezoneId: "Asia/Kolkata" });

  test("cells on both sides of midnight name their date and list its calls", async ({ page, open, api, scene }) => {
    const bucketStarts = Array.from({ length: 24 }, (_, index) => `2026-06-${index < 3 ? "09" : "10"}T${hourText((index + 21) % 24)}:00:00+05:30`);
    const calls = callsAt(scene, "Blue Jay", ["2026-06-09T23:59:59+05:30", "2026-06-10T00:00:00+05:30", "2026-06-10T00:29:00+05:30"]);
    serveCalls(api, calls, { bucketStarts, end: "2026-06-10T21:00:00+05:30", tz: "Asia/Kolkata", mode: "rolling" });
    await open("/analysis/daily");
    await expect(page.locator(".daily-date")).toHaveText(["2026-06-09", "2026-06-10"]);
    const [before, after] = await openEveryCell(page);
    expect(before.name).toBe("Blue Jay, 2026-06-09 23:00 +05:30, 1 call");
    expect(before.rows[0]).toContain("2026-06-09 23:59:59 +05:30");
    expect(after.name).toBe("Blue Jay, 2026-06-10 00:00 +05:30, 2 calls");
    expect(after.rows[1]).toContain("2026-06-10 00:00:00 +05:30");
    // Chromium calls it by its older name.
    expect(after.summary).toMatch(/time zone Asia\/(Kolkata|Calcutta)/);
    // The whole row as well.
    await page.getByRole("link", { name: "Blue Jay, whole period, 3 calls" }).click();
    await expect(page.locator(".call-list-total")).toHaveText("3 calls, all listed");
  });
});

test("a long list is read to its end, also after a page that failed", async ({ page, open, api, scene }) => {
  const instants = Array.from({ length: 5 }, (_, index) => `2026-12-01T10:0${index}:00-06:00`);
  const calls = callsAt(scene, "Blue Jay", instants);
  serveCalls(api, calls, { bucketStarts: ["2026-12-01T10:00:00-06:00"], end: "2026-12-01T11:00:00-06:00", tz: "America/Chicago", pageSize: 2 });
  await open("/analysis/daily?day=2026-12-01");
  await cells(page).click();
  const total = page.locator(".call-list-total");
  await expect(total).toHaveText("5 calls, the newest 2 listed");
  const more = page.getByRole("button", { name: "Show more calls" });
  const restore = api.override(CALLS, { status: 503, json: { detail: "The database is busy" } });
  await more.click();
  await expect(page.getByText("The database is busy (HTTP 503)")).toBeVisible();
  await expect(listRows(page)).toHaveCount(2);
  restore();
  await more.click();
  await expect(listRows(page)).toHaveCount(4);
  await more.click();
  await expect(total).toHaveText("5 calls, all listed");
  await expect(listRows(page)).toHaveCount(5);
  await expect(more).toHaveCount(0);
});

test("a list that cannot be continued says so, keeps its calls and starts again", async ({ page, open, api, scene }) => {
  const instants = Array.from({ length: 5 }, (_, index) => `2026-12-01T10:0${index}:00-06:00`);
  const calls = callsAt(scene, "Blue Jay", instants);
  const list = (rows, total) => ({ json: { ...scene.analytics_detections, detections: rows, total, next_cursor: "old" } });
  let first = list(calls.slice(0, 2), 5);
  const refusal = { status: 400, json: { detail: "Too much has changed since this list was begun; start again without the cursor" } };
  api.override(CALLS, ({ query }) => (query.has("cursor") ? refusal : first));
  await open("/analysis/calls?window=7d&label=Blue%20Jay");
  await expect(listRows(page)).toHaveCount(2);
  await page.getByRole("button", { name: "Show more calls" }).click();
  const notice = page.getByText("This list cannot be continued: too much has changed since it was opened.");
  await expect(notice).toBeVisible();
  await expect(listRows(page)).toHaveCount(2);
  await expect(page.locator(".labels-view")).not.toContainText(/No calls|cursor/);

  const again = page.getByRole("button", { name: "Start again with the newest calls" });
  first = { status: 503, json: { detail: "The database is busy" } };
  await again.click();
  await expect(notice).toContainText("The database is busy (HTTP 503)");
  await expect(listRows(page)).toHaveCount(2);
  first = list(calls.slice(0, 3), 9);
  await again.click();
  await expect(listRows(page)).toHaveCount(3);
  await expect(page.locator(".call-list-total")).toHaveText("9 calls, the newest 3 listed");
  await expect(notice).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Show more calls" })).toBeFocused();
});

test("a failed list is not an empty one", async ({ page, open, api }) => {
  api.override(CALLS, { status: 503, json: { detail: "The database is busy" } });
  await open("/analysis/calls?window=7d&label=Blue%20Jay");
  await expect(page.locator(".daily-error").first()).toHaveText("The database is busy (HTTP 503)");
  await expect(page.locator(".labels-view")).not.toContainText(/No calls|0 calls|Loading/);
});

test("period, classifier and basis survive the history, an opened call, Back and reload", async ({ page, open, api }) => {
  await open("/analysis/labels");
  await page.getByRole("button", { name: "7d", exact: true }).click();
  await page.getByRole("button", { name: "birdnet", exact: true }).click();
  await page.getByRole("button", { name: "Model names" }).click();
  const expected = { window: "7d", classifier: "birdnet", basis: "model", tz: "America/Chicago" };
  const text = "Last 7 days · classifier birdnet · model names · time zone America/Chicago";
  const summary = page.locator(".analysis-filter-summary");
  await expect(summary).toHaveText(text);
  const listAddress = page.url();
  for (const [name, value] of Object.entries(expected)) expect(new URL(listAddress).searchParams.get(name)).toBe(value);

  await page.getByRole("link", { name: "American Robin", exact: true }).click();
  await expect(page.getByText("Hour of day")).toBeVisible();
  const historyAddress = page.url();
  expect(asked(last(api.requestsTo(LABEL_DETAIL)), ...Object.keys(expected))).toEqual(expected);

  await listRows(page).first().getByRole("link", { name: "Full page" }).click();
  await expect(page).toHaveURL(/\/audio\/d\//);
  await page.goBack();
  await expect(page).toHaveURL(historyAddress);
  await expect(summary).toHaveText(text);
  await page.reload();
  await expect(summary).toHaveText(text);
  expect(asked(last(api.requestsTo(LABEL_DETAIL)), ...Object.keys(expected))).toEqual(expected);
  await page.goBack();
  await expect(page).toHaveURL(listAddress);
  await expect(summary).toHaveText(text);
});

test("an address without a zone gets the browser's, and Back is not caught by it", async ({ page, open, api }) => {
  await open("/analysis/labels");
  await expect(page).toHaveURL(/\?tz=America%2FChicago$/);
  await expect(page.locator(".label-share-text").first()).toBeVisible();
  expect(api.requestsTo(LABELS)).toHaveLength(1);
  await page.getByRole("link", { name: "Daily", exact: true }).click();
  await expect(page).toHaveURL(/daily\?tz=America%2FChicago$/);
  await page.goBack();
  await expect(page).toHaveURL(/labels\?tz=/);
  await open("/analysis/labels?tz=&window=7d");
  await expect(page).toHaveURL(/labels\?window=7d&tz=America%2FChicago$/);
});

test("empty hours are neither links nor buttons nor in the tab order", async ({ page, open, scene }) => {
  await open("/analysis/daily");
  const counts = scene.analytics_daily.counts.flat();
  const nonzero = counts.filter(Boolean).length;
  await expect(cells(page)).toHaveCount(nonzero);
  await expect(page.locator(".daily-cell.zero")).toHaveCount(counts.length - nonzero);
  const focusable = page.locator(".daily-cell.zero").and(page.locator("a, button, [tabindex], [role]"));
  await expect(focusable).toHaveCount(0);
  await expect(page.locator(".daily-matrix-row").locator("button")).toHaveCount(0);
});

for (const theme of ["dark", "light"]) {
  test(`every count is readable in the ${theme} theme`, async ({ page, open, api, scene }) => {
    const daily = scene.analytics_daily;
    daily.counts[0] = daily.counts[0].map((_, index) => index * 100 + 1);
    await open("/analysis/daily");
    await expect(cells(page).first()).toBeVisible();
    await page.evaluate((name) => document.documentElement.setAttribute("data-theme", name), theme);
    await page.waitForTimeout(300);
    const contrasts = await cells(page).evaluateAll((elements) => {
      const context = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
      const luminance = (color) => {
        context.clearRect(0, 0, 1, 1);
        context.fillStyle = color;
        context.fillRect(0, 0, 1, 1);
        const [r, g, b, a] = context.getImageData(0, 0, 1, 1).data;
        if (a !== 255) throw new Error(`not opaque: ${color}`);
        const linear = [r, g, b].map((value) => value / 255).map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4));
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
      };
      return elements.map((element) => {
        const text = luminance(getComputedStyle(element.querySelector(".cell-count")).color);
        const ground = luminance(getComputedStyle(element).backgroundColor);
        return (Math.max(text, ground) + 0.05) / (Math.min(text, ground) + 0.05);
      });
    });
    expect(contrasts.length).toBeGreaterThan(24);
    expect(Math.min(...contrasts)).toBeGreaterThanOrEqual(4.5);
    // Still a scale: the busiest hour differs from the quietest.
    expect(Math.max(...contrasts) - Math.min(...contrasts)).toBeGreaterThan(1);
  });
}

test("the share is that of all calls", async ({ page, open, scene }) => {
  const [first, second] = scene.analytics_labels.labels;
  const show = (one, two, total) => {
    Object.assign(scene.analytics_labels, { labels: [{ ...first, count: one }, { ...second, count: two }], label_count: 2, total });
  };
  show(60, 40, 100);
  await open("/analysis/labels");
  await expect(page.locator(".label-share-text")).toHaveText(["60%", "40%"]);
  const [bar, track] = [page.locator(".label-share-track .tqi-bar").first(), page.locator(".label-share-track").first()];
  const widthOf = async (locator) => (await locator.boundingBox()).width;
  expect((await widthOf(bar)) / (await widthOf(track))).toBeCloseTo(0.6, 2);
  // Labels that are not listed count as well.
  show(60, 1, 1000);
  await page.reload();
  await expect(page.locator(".label-share-text")).toHaveText(["6%", "<1%"]);
});

for (const [start, rowSelector] of [["daily", ".daily-matrix-row"], ["labels", "tbody tr"]]) {
  test(`from ${start}, a name opens its history and a second link its heatmap, with the filters`, async ({ page, open, api, scene }) => {
    await open(`/analysis/${start}?window=7d&classifier=birdnet&basis=model&tz=America%2FChicago`);
    // Daily shows its own hours, whatever period the other pages have.
    const daily = scene.analytics_daily;
    const isDaily = start === "daily";
    const period = isDaily ? { window: null, start: daily.start, end: daily.end } : { window: "7d", start: null, end: null };
    const periodText = isDaily ? "2026-06-09 11:00 −05:00 to 2026-06-10 11:00 −05:00" : "Last 7 days";
    const kept = { ...period, classifier: "birdnet", basis: "model", tz: "America/Chicago" };
    const row = page.locator(rowSelector).filter({ hasText: "American Robin" });
    await row.getByRole("link", { name: "Heatmap of American Robin" }).click();
    await expect(page.locator(".analysis-filter-summary")).toContainText(`American Robin · ${periodText} · classifier birdnet`);
    await expect.poll(() => api.requestsTo(HEATMAP).length).toBe(1);
    expect(asked(last(api.requestsTo(HEATMAP)), "label", ...Object.keys(kept))).toEqual({ label: "American Robin", ...kept });
    await page.goBack();
    await row.getByRole("link", { name: "American Robin", exact: true }).click();
    await expect(page.locator(".label-detail-name")).toHaveText("American Robin");
    await expect(page.getByText("Hour of day")).toBeVisible();
    expect(asked(last(api.requestsTo(LABEL_DETAIL)), ...Object.keys(kept))).toEqual(kept);
  });
}

test("a chosen day stays chosen in the history, the heatmap and the list", async ({ page, open, api }) => {
  await open("/analysis/daily?day=2026-06-09&tz=America%2FChicago");
  const day = { window: null, start: "2026-06-09", end: "2026-06-10", tz: "America/Chicago" };
  await page.locator(".daily-matrix-row").first().getByRole("link", { name: "American Robin", exact: true }).click();
  await expect(page.locator(".analysis-filter-summary")).toContainText("2026-06-09 · all classifiers");
  await expect.poll(() => api.requestsTo(LABEL_DETAIL).length).toBe(1);
  expect(asked(last(api.requestsTo(LABEL_DETAIL)), ...Object.keys(day))).toEqual(day);
  await page.locator(".label-detail-total a").click();
  await expect.poll(() => api.requestsTo(CALLS).length).toBe(1);
  expect(asked(last(api.requestsTo(CALLS)), ...Object.keys(day))).toEqual(day);
  await page.getByRole("link", { name: "Heatmap of American Robin" }).click();
  await expect.poll(() => api.requestsTo(HEATMAP).length).toBe(1);
  expect(asked(last(api.requestsTo(HEATMAP)), "label", ...Object.keys(day))).toEqual({ label: "American Robin", ...day });
  await page.getByRole("button", { name: "Show all labels" }).click();
  await expect.poll(() => last(api.requestsTo(HEATMAP)).query.get("label")).toBe(null);
});

test("an opened hour ends with its list: the next page has the whole period again", async ({ page, open, api }) => {
  await open("/analysis/calls?window=7d&tz=America%2FChicago&label=American%20Robin&start=2026-06-10T09%3A00%3A00-05%3A00&end=2026-06-10T10%3A00%3A00-05%3A00");
  await expect(page.locator(".analysis-filter-summary")).toContainText("2026-06-10 09:00 −05:00 to 2026-06-10 10:00 −05:00");
  await expect(page.getByRole("button", { name: "7d", exact: true })).toHaveAttribute("aria-pressed", "false");
  // A changed filter keeps the hour.
  await page.getByRole("button", { name: "Confirmed only" }).click();
  await expect.poll(() => last(api.requestsTo(CALLS)).query.get("basis")).toBe("confirmed");
  expect(last(api.requestsTo(CALLS)).query.get("start")).toBe("2026-06-10T09:00:00-05:00");
  await page.getByRole("link", { name: "Labels", exact: true }).click();
  await expect.poll(() => api.requestsTo(LABELS).length).toBe(1);
  expect(asked(last(api.requestsTo(LABELS)), "window", "start", "end", "basis")).toEqual({ window: "7d", start: null, end: null, basis: "confirmed" });
});

test("long names are readable in full", async ({ page, open }) => {
  for (const [address, name] of [["/analysis/daily", ".daily-label"], ["/analysis/labels", "tbody strong"]]) {
    await open(address);
    const heron = page.locator(name).filter({ hasText: HERON });
    await expect(heron).toBeVisible();
    const isWhole = await heron.evaluate((element) => {
      const text = document.createRange();
      text.selectNodeContents(element);
      const [inner, outer] = [text.getBoundingClientRect(), element.parentElement.getBoundingClientRect()];
      return element.scrollWidth <= element.clientWidth + 1 || inner.right <= outer.right + 1;
    });
    expect(isWhole).toBe(true);
    await expect(heron).toHaveCSS("text-overflow", "clip");
    // On one line at this size.
    expect((await heron.boundingBox()).height).toBeLessThan(30);
  }
});

test("the daily counts name their basis and zone, and the columns line up", async ({ page, open }) => {
  await open("/analysis/daily?classifier=birdnet&basis=confirmed");
  await expect(page.locator(".daily-filter-summary")).toHaveText("classifier birdnet · confirmed only");
  await expect(page.locator(".daily-window-label")).toContainText("time zone America/Chicago");
  const left = async (selector) => (await page.locator(selector).first().boundingBox()).x;
  const cellLeft = await left(".daily-cell");
  expect(Math.abs((await left(".hour-tick")) - cellLeft)).toBeLessThan(1);
  expect(Math.abs((await left(".hist-cell")) - cellLeft)).toBeLessThan(1);
});

test("the later choice wins over a slower earlier answer", async ({ page, open, api, scene }) => {
  const answers = { model: [111, 1500], confirmed: [222, 0] };
  api.override(LABELS, ({ query }) => {
    const [total, delayMs] = answers[query.get("basis")] ?? [20, 0];
    return { json: { ...scene.analytics_labels, total }, delayMs };
  });
  api.override(CALLS, ({ query }) => {
    const [total, delayMs] = answers[query.get("basis")] ?? [20, 0];
    return { json: { ...scene.analytics_detections, total, next_cursor: null }, delayMs };
  });
  for (const address of ["/analysis/labels", "/analysis/calls?label=American%20Robin"]) {
    await open(address);
    const total = page.locator(".analysis-count-summary").first();
    await expect(total).toContainText("20 calls");
    await page.getByRole("button", { name: "Model names" }).click();
    await page.getByRole("button", { name: "Confirmed only" }).click();
    await expect(total).toContainText("222 calls");
    await page.waitForTimeout(2000);
    await expect(total).toContainText("222 calls");
  }
});

test("a classifier list that failed says so and keeps the chosen one", async ({ page, open, api }) => {
  api.override("GET /api/v1/analytics/classifiers", { status: 503, json: { detail: "busy" } });
  await open("/analysis/labels?classifier=birdnet");
  await expect(page.locator(".classifier-filter-error")).toContainText("could not be listed: busy (HTTP 503)");
  await expect(page.getByRole("button", { name: "birdnet" })).toHaveAttribute("aria-pressed", "true");
});
