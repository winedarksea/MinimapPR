// What stays readable on the analysis and settings pages: names beside their counts, labels that
// do not touch, plain words for settings.
const { expect, test } = require("./support/harness");

const LONG_NAME = "Black-throated Green Warbler or another small forest bird with an unusually long name";
const DAILY = "GET /api/v1/analytics/daily";
const BAD_ZONE = "Mars/Olympus";
const box = (locator) => locator.evaluate((element) => {
  const { left, right, top, bottom, width } = element.getBoundingClientRect();
  return { left, right, top, bottom, width };
});

/** Names whose box is not wholly inside the visible grid, or which something else covers. */
const hiddenNames = (page) => page.locator(".daily-grid-wrap").evaluate((grid) => {
  const view = grid.getBoundingClientRect();
  const place = grid.scrollLeft;
  return [...grid.querySelectorAll(".daily-label")].filter((name) => {
    name.scrollIntoView({ block: "center", inline: "nearest" });
    grid.scrollLeft = place; // Only up and down: sideways it would fetch the names back.
    const at = name.getBoundingClientRect();
    const [x, y] = [at.left + Math.min(at.width, 20) / 2, at.top + at.height / 2];
    const isInside = at.left >= view.left - 1 && at.right <= Math.min(view.right, innerWidth) + 1;
    return !isInside || !name.contains(document.elementFromPoint(x, y));
  }).map((name) => name.textContent);
});

for (const width of [320, 390, 768, 1024]) {
  for (const fontSize of ["100%", "200%"]) {
    test.describe(`${width} px, font ${fontSize}`, () => {
      test.use({ viewport: { width, height: 844 } });

      test("the names stay beside the counts at every scroll place", async ({ page, open, scene }) => {
        scene.analytics_daily.labels[0] = LONG_NAME;
        await open("/analysis/daily");
        await page.addStyleTag({ content: `html { font-size: ${fontSize} !important; }` });
        const grid = page.locator(".daily-grid-wrap");
        await expect(page.locator(".daily-label").first()).toHaveText(LONG_NAME);
        for (const share of [0, 0.5, 1]) {
          await grid.evaluate((element, share) => {
            element.scrollLeft = share * (element.scrollWidth - element.clientWidth);
          }, share);
          expect(await hiddenNames(page), `scrolled by ${share}`).toEqual([]);
        }
        const names = await box(page.locator(".daily-label-cell").first());
        expect(names.width, "the hours keep some room").toBeLessThan(width / 2);
        // Every row has the same columns.
        const lefts = await page.locator(".daily-grid-row").evaluateAll((rows) =>
          [...new Set(rows.filter((row) => !row.matches(".daily-date-axis"))
            .map((row) => Math.round(row.lastElementChild.getBoundingClientRect().left)))]);
        expect(lefts).toHaveLength(1);
      });
    });
  }
}

test("a focused hour is not behind the names", async ({ page, open }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open("/analysis/daily");
  const grid = page.locator(".daily-grid-wrap");
  await expect.poll(() => grid.evaluate((element) => element.scrollLeft)).toBeGreaterThan(0);
  const cell = page.locator("a.daily-cell").first();
  await cell.focus();
  await cell.evaluate((element) => element.scrollIntoView({ block: "nearest", inline: "nearest" }));
  const names = await box(page.locator(".daily-label-cell").first());
  expect((await box(cell)).left).toBeGreaterThanOrEqual(names.right - 1);
});

test("the hours below the histogram do not touch, and the filters keep off the window's edge", async ({ page, open, scene }) => {
  await open(`/analysis/labels/${encodeURIComponent(scene.analytics_label_detail.label)}`);
  await expect(page.locator(".hist-tick").first()).toBeVisible();
  const touching = await page.locator(".hist-row").evaluateAll((rows) => rows.flatMap((row) => {
    const names = [...row.querySelectorAll(".hist-tick")].filter((name) => getComputedStyle(name).visibility !== "hidden");
    const boxes = names.map((name) => {
      const range = document.createRange();
      range.selectNodeContents(name);
      return range.getBoundingClientRect();
    });
    return names.slice(1).filter((_, index) => boxes[index + 1].left - boxes[index].right < 3).map((name) => name.textContent);
  }));
  expect(touching).toEqual([]);
  const contentLeft = await page.locator(".page-content > *").first().evaluate((element) => element.getBoundingClientRect().left);
  for (const label of await page.locator(".classifier-filter-label").all()) {
    expect((await box(label)).left).toBeGreaterThanOrEqual(contentLeft - 1);
  }
});

test("a zone the server does not know is said on every analysis page", async ({ page, open, api, scene }) => {
  const refusal = { status: 400, json: { detail: `Unknown time zone '${BAD_ZONE}'` } };
  for (const route of [DAILY, "GET /api/v1/analytics/labels", "GET /api/v1/analytics/labels/:label", "GET /api/v1/analytics/heatmap"]) {
    api.override(route, refusal);
  }
  const history = `labels/${encodeURIComponent(scene.analytics_label_detail.label)}`;
  for (const name of ["daily", "labels", history, "heatmap"]) {
    await open(`/analysis/${name}?tz=${encodeURIComponent(BAD_ZONE)}`);
    await expect(page.getByRole("alert").filter({ hasText: "Unknown time zone" }), name).toBeVisible();
  }
  expect(api.requestsTo("GET /api/v1/analytics/labels").at(-1).query.get("tz")).toBe(BAD_ZONE);
});

test("settings pages start at the top left, with their labels in one line", async ({ page, open, api }) => {
  api.override("GET /api/v1/rules", { json: { rules: [], path: "data/rules.json", source: "file" } });
  api.override("GET /api/v1/integrations/hass/status", { json: { enabled: false, connection_state: "disabled" } });
  for (const [name, minimumLabels] of [["overlays", 5], ["integrations", 5], ["rules", 0]]) {
    await open(`/settings/${name}`);
    const root = page.locator(`.${name}-page`);
    await expect(root).toBeVisible();
    await expect.poll(() => root.locator(".settings-field-row > label").count()).toBeGreaterThanOrEqual(minimumLabels);
    const starts = await root.locator(".settings-field-row > label").evaluateAll((labels) => [...new Set(labels.map((label) => {
      const range = document.createRange();
      range.selectNodeContents(label);
      return Math.round(range.getBoundingClientRect().left);
    }))]);
    expect(starts.length, `${name}: ${starts}`).toBeLessThanOrEqual(1);
    const [first, content] = [await box(root.locator("h2").first()), await box(page.locator(".page-content"))];
    expect(first.top - content.top, name).toBeLessThan(100);
  }
});

test("server diagnostics that failed are not still loading", async ({ page, open, api }) => {
  api.override("GET /api/v1/system/diagnostics", { status: 501, json: { detail: "Not here" } });
  await open("/settings/server");
  await expect(page.locator(".daily-error")).toContainText("501");
  await expect(page.getByText("Loading…", { exact: true })).toHaveCount(0);
});

test("the settings say what they are in plain words, with the key beside them", async ({ page, open }) => {
  await open("/settings/config");
  const trigger = page.locator(".config-field", { hasText: "trigger_rms" });
  await expect(trigger.locator("label")).toContainText("Quietest sound that starts a detection");
  const [key, label] = [trigger.locator(".config-key"), trigger.locator("label")];
  const size = (locator) => locator.evaluate((element) => parseFloat(getComputedStyle(element).fontSize));
  expect(await size(key)).toBeLessThan(await size(label));
  const rows = page.locator(".config-field, .retention-field");
  await expect(rows.locator(".config-key")).toHaveCount(await rows.count());
  // Information, not a warning, and no number without a meaning between the sections.
  const notice = page.locator(".config-notice");
  await expect(notice).toContainText("kept after a restart");
  await expect(notice).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
  await expect(page.locator(".subnav")).not.toContainText(/\d/);
});

test("a retention of 99999999 days is refused with its limit; a stored one can be corrected", async ({ page, open, api, scene }) => {
  scene.config.retention_drone_audio_seconds = 99999999 * 86400;
  api.override("PATCH /api/v1/config", ({ body }) => ({ json: { ...Object.assign(scene.config, body), restart_required: [] } }));
  await open("/settings/config");
  const group = page.locator(".config-group", { hasText: "Classifier Services" });
  const days = (key) => group.locator(".retention-field", { hasText: key }).locator("input");
  await days("retention_yamnet_audio_seconds").fill("99999999");
  await group.locator(".btn-save").click();
  await expect(group.getByRole("alert").filter({ hasText: /^Not saved\..*at most 36500/ })).toBeVisible();
  expect(api.requestsTo("PATCH /api/v1/config")).toEqual([]);
  await days("retention_yamnet_audio_seconds").fill("36500");
  await days("retention_drone_audio_seconds").fill("30");
  await group.locator(".btn-save").click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").map((request) => request.body)).toEqual([
    { retention_yamnet_audio_seconds: 36500 * 86400, retention_drone_audio_seconds: 30 * 86400 },
  ]);
});

test("the Add Node button has a plain plus", async ({ page, open }) => {
  await open("/settings/nodes");
  const text = await page.getByRole("button", { name: /Add Node/ }).textContent();
  // The full-width plus is in none of the page's fonts.
  expect(text).not.toMatch(/[^\x20-\x7e]/);
});

test.describe("node table on a phone", () => {
  test.use({ viewport: { width: 320, height: 700 } });

  test("health and both buttons of every node are within the window", async ({ page, open, scene }) => {
    scene.nodes[0].capabilities = ["ptz_camera", "audio_multichannel", "gps", "speech", "ble"];
    // Only a node out of contact can be deleted.
    for (const node of scene.nodes) node.health_status = "offline";
    await open("/settings/nodes");
    const rows = page.locator(".node-table tbody tr");
    await expect(rows).toHaveCount(scene.nodes.length);
    for (const row of await rows.all()) {
      for (const part of [row.locator(".health-chip"), row.getByText("Configure"), row.getByRole("button", { name: /Delete/ })]) {
        await part.scrollIntoViewIfNeeded();
        await expect(part).toBeInViewport({ ratio: 0.99 });
      }
    }
    expect(await page.locator(".node-table-wrap").evaluate((wrap) => wrap.scrollWidth - wrap.clientWidth)).toBeLessThanOrEqual(0);
  });

  test("the settings' buttons are large enough for a finger", async ({ page, open }) => {
    for (const [address, name] of [["config", "Save"], ["nodes", /Add Node/], ["overlays", "Upload overlay"]]) {
      await open(`/settings/${address}`);
      const button = page.getByRole("button", { name }).first();
      await expect(button).toBeVisible();
      expect((await button.boundingBox()).height, address).toBeGreaterThanOrEqual(44);
    }
  });
});

test.describe("a low window with a mouse", () => {
  test.use({ viewport: { width: 844, height: 390 } });

  test("the hours of the daily page can be reached and read", async ({ page, open }) => {
    await open("/analysis/daily");
    const cell = page.locator(".daily-cell:not(.zero)").first();
    await expect(cell).toBeAttached();
    expect((await box(page.locator(".daily-grid-wrap"))).bottom - (await box(page.locator(".daily-grid-wrap"))).top)
      .toBeGreaterThan(150);
    await cell.scrollIntoViewIfNeeded();
    expect(await cell.evaluate((element) => {
      const { left, top, width, height } = element.getBoundingClientRect();
      return element.contains(document.elementFromPoint(left + width / 2, top + height / 2));
    })).toBe(true);
  });
});

for (const width of [320, 390]) {
  test(`the text of a camera's buttons keeps off their edges at ${width} px`, async ({ page, open, api, scene }) => {
    for (const path of ["effector/calibration", "effector/status", "effector/snapshot.jpg", "safety"]) {
      api.override(`GET /api/v1/nodes/:id/${path}`, { status: 503, json: { detail: "Camera off" } });
    }
    await page.setViewportSize({ width, height: 844 });
    Object.assign(scene.nodes[0], { capabilities: ["ptz_camera"], node_type: "point" });
    await open("/settings/nodes/creek");
    await expect(page.getByRole("button", { name: "Save height" })).toBeVisible();
    expect(await page.locator(".page-content button:visible").evaluateAll((buttons) => buttons.filter((button) => {
      const text = document.createRange();
      text.selectNodeContents(button);
      const [inner, outer] = [text.getBoundingClientRect(), button.getBoundingClientRect()];
      const leastMargin = Math.min(inner.left - outer.left, outer.right - inner.right);
      return leastMargin < 5 || outer.right > innerWidth;
    }).map((button) => button.textContent))).toEqual([]);
  });
}

const DIAGNOSTICS = "GET /api/v1/system/diagnostics";
const step = (changes = {}) => ({ is_failing: false, last_error: null, last_error_ns: null, last_success_ns: 1, ...changes });
const cleanup = (page) => page.locator(".cleanup-state");

test("a failing cleanup step is said beside the retention times", async ({ page, open, api }) => {
  api.override(DIAGNOSTICS, { json: { housekeeping: { steps: {
    "row retention": step({ is_failing: true, last_error: "alerts: OSError: disk full" }),
    "transcript retention": step({ last_error: "OSError: long ago" }),
  } } } });
  await open("/settings/config");
  await expect(cleanup(page)).toHaveAttribute("role", "alert");
  await expect(cleanup(page)).toContainText("Some old data is not being deleted");
  await expect(cleanup(page)).toContainText("row retention (alerts: OSError: disk full)");
  await expect(cleanup(page)).not.toContainText("transcript");
});

for (const [name, problem] of [
  ["a broken retention policy", "data/retention_policy.json is not a valid retention policy: line 1"],
  ["an unknown key in the retention policy", "data/retention_policy.json has unknown keys, which are ignored: 'lable' in the match of rule 'k'"],
]) test(`${name} says what is kept back`, async ({ page, open, api }) => {
  api.override(DIAGNOSTICS, { json: { housekeeping: { steps: {
    "retention policy file": step({ is_failing: true, last_error: `CleanupPolicyError: ${problem}` }),
  } } } });
  await open("/settings/config");
  await expect(cleanup(page)).toContainText("retention policy file needs a repair");
  await expect(cleanup(page)).toContainText(problem);
  await expect(cleanup(page)).toContainText("detections with their audio and files, ended tracks, alerts and alert recordings are not deleted");
  await expect(cleanup(page)).toContainText("Your recordings, transcripts with their audio, and camera pictures are still deleted");
  await expect(cleanup(page)).toContainText("New ones are still saved");
  await expect(cleanup(page)).not.toContainText("no new");
});

test("a cleanup that cannot be checked does not look like a healthy one", async ({ page, open, api }) => {
  await open("/settings/config");
  await expect(page.locator(".retention-settings")).toBeVisible();
  await expect.poll(() => api.requestsTo(DIAGNOSTICS).length).toBeGreaterThan(0);
  await expect(cleanup(page)).toHaveCount(0);
  api.override(DIAGNOSTICS, { status: 503, json: { detail: "busy" } });
  await page.reload();
  await expect(cleanup(page)).toContainText("Could not check whether old data is being deleted: HTTP 503: busy");
  api.override(DIAGNOSTICS, { json: { housekeeping: null } });
  await page.reload();
  await expect(cleanup(page)).toContainText("Another server process deletes old data");
});

test("the settings say how long recordings are really kept, and all that a setting does", async ({ page, open, scene }) => {
  Object.assign(scene.config, { object_recording_rendered_retention_days: 60, object_recording_raw_retention_days: 7 });
  await open("/settings/config");
  const note = page.locator(".retention-protection-note");
  await expect(note).toContainText("Recordings are deleted 60 days after they end, and their raw audio after 7 days.");
  await expect(note).toContainText("Calibration recordings are kept until you delete them.");
  await expect(note).not.toContainText("Always kept");
  const label = (key) => page.locator(".config-field", { hasText: key }).locator("label");
  await expect(label("detection_min_confidence")).toContainText(/live lists.*second names.*review queue/);
  await expect(label("trigger_cooldown_seconds")).toContainText(/same kind of detector.*count as one/);
  scene.config.calibration_bundle_retention_days = 1;
  await page.reload();
  await expect(note).toContainText("Calibration recordings are deleted 1 day after they end.");
});
