// The Review page: one call at a time from a queue, and nothing typed is lost.
const { expect, test } = require("./support/harness");
const { detectionLike } = require("./support/scene");

const QUEUE = "GET /api/v1/review/queue";
const LOOKUP = "GET /api/v1/review/queue/calls/:id";
const DETAIL = "GET /api/v1/detections/:id";
const REVIEW = "PATCH /api/v1/detections/:id/review";
const SLOW_ANSWER_MS = 1500;

const queueOf = (page) => page.getByRole("region", { name: "Review queue" });
const panelOf = (page) => page.getByRole("region", { name: "Call under review" });
const rows = (page) => queueOf(page).getByRole("listitem");
const selectedRow = (page) => queueOf(page).locator('[aria-current="true"]');
const button = (root, name) => root.getByRole("button", { name, exact: true });
const labelField = (page) => panelOf(page).getByLabel("Label", { exact: true });
const notesField = (page) => panelOf(page).getByLabel("Notes");
const decisions = ["Confirm", "Correct", "Reject", "Skip"];

/** The call that is open, by the id its header shows. */
const openCall = (page) => panelOf(page).locator(".audio-header code");

async function openReview(page, open, address = "/review") {
  await open(address);
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
}

/** Serves `calls` in pages of `pageSize`, as the server does with a cursor. */
function servePages(api, scene, callsOf, pageSize) {
  api.override(QUEUE, ({ query }) => {
    const calls = callsOf(query);
    const start = Number(query.get("cursor") ?? 0);
    const end = start + pageSize;
    return {
      status: 200,
      json: {
        ...scene.review_queue, total: calls.length, calls: calls.slice(start, end),
        next_cursor: end < calls.length ? String(end) : null,
      },
    };
  });
}

test("the navigation names five places, and the old addresses still open", async ({ page, open, api }) => {
  api.override("GET /api/v1/cameras", { json: [] });
  api.override("GET /api/v1/recordings", { json: [] });
  await open("/cop");
  const links = page.getByRole("navigation", { name: "Primary" }).getByRole("link");
  await expect(links).toHaveCount(5);
  const names = await links.evaluateAll((elements) => elements.map((element) => element.lastChild.textContent.trim()));
  expect(names).toEqual(["Live map", "Review", "Analysis", "Recordings", "Settings"]);
  const topBar = await page.locator(".topbar").evaluate((bar) => bar.scrollWidth <= bar.clientWidth);
  expect(topBar).toBe(true);
  for (const [address, active] of [
    ["/analysis/daily", "Analysis"], ["/analysis/labels", "Analysis"], ["/analysis/heatmap", "Analysis"],
    ["/audio", "Recordings"], ["/audio/d/call-0", "Recordings"], ["/settings/nodes", "Settings"], ["/review", "Review"],
  ]) {
    await open(address);
    await expect(page.getByText("Page not found")).toHaveCount(0);
    await expect(page.locator(".topbar-nav a.active")).toHaveCount(1);
    await expect(page.locator(".topbar-nav a.active")).toContainText(active);
  }
});

test("queue, waveform, spectrogram and all four decisions are in view at 1440 × 900", async ({ page, open }) => {
  await openReview(page, open);
  await expect(panelOf(page).getByText(/Hz$/)).toBeVisible();
  const shown = [
    queueOf(page).getByRole("heading"), rows(page).first(), panelOf(page).locator("#review-waveform"),
    panelOf(page).locator("#review-spectrogram"), ...decisions.map((name) => button(panelOf(page), name)),
  ];
  for (const element of shown) await expect(element).toBeInViewport({ ratio: 1 });
  const queue = await queueOf(page).boundingBox();
  const waveform = await panelOf(page).locator("#review-waveform").boundingBox();
  const confirm = await button(panelOf(page), "Confirm").boundingBox();
  expect(queue.x + queue.width).toBeLessThanOrEqual(waveform.x);
  expect(waveform.x + waveform.width).toBeLessThanOrEqual(confirm.x);
});

test("a long failure text leaves the decisions in view", async ({ page, open, api }) => {
  await openReview(page, open);
  api.override(REVIEW, { status: 503, json: { detail: "busy ".repeat(60) } });
  await notesField(page).fill("x".repeat(300));
  await button(panelOf(page), "Confirm").click();
  await expect(panelOf(page).getByRole("alert")).toContainText("Not saved");
  for (const name of decisions) await expect(button(panelOf(page), name)).toBeInViewport({ ratio: 1 });
});

test("the scope is stated in words and follows the toggles", async ({ page, open, api }) => {
  await openReview(page, open);
  await expect(queueOf(page)).toContainText(
    "Birds and other wildlife, and calls behind an alert, heard in the last 7 days with an ID score of at least 40%",
  );
  await expect(queueOf(page)).toContainText("voices are not listed");
  await expect(queueOf(page)).toContainText("18 calls");
  expect(Object.fromEntries(api.requestsTo(QUEUE)[0].query)).toEqual({ include_uncertain: "false", all_sounds: "false", limit: "50" });
  await queueOf(page).getByLabel("Include uncertain").check();
  await expect(queueOf(page)).toContainText("heard in the last 7 days, including those with an ID score below 40%");
  await queueOf(page).getByLabel("All sounds").check();
  await expect(queueOf(page)).toContainText("All sounds heard in the last 7 days, including those with an ID score below 40%");
  expect(Object.fromEntries(api.requestsTo(QUEUE).at(-1).query)).toEqual({ include_uncertain: "true", all_sounds: "true", limit: "50" });
  await expect(page).toHaveURL(/[?&]uncertain=1&all=1/);
  await page.reload();
  await expect(queueOf(page).getByLabel("Include uncertain")).toBeChecked();
  await expect(queueOf(page).getByLabel("All sounds")).toBeChecked();
});

test("the stated total is the number of calls reached by paging, for every toggle", async ({ page, open, api, scene }) => {
  const all = scene.review_queue.calls;
  servePages(api, scene, (query) => {
    const uncertain = query.get("include_uncertain") === "true";
    const every = query.get("all_sounds") === "true";
    return all.slice(0, 7 + (uncertain ? 5 : 0) + (every ? 6 : 0));
  }, 5);
  await openReview(page, open);
  const toggle = (name) => queueOf(page).getByLabel(name).click();
  for (const [change, total] of [[null, 7], ["Include uncertain", 12], ["All sounds", 18], ["Include uncertain", 13]]) {
    if (change) await toggle(change);
    await expect(queueOf(page).locator(".review-queue-total")).toContainText(`${total} calls`);
    const more = queueOf(page).getByRole("button", { name: /Show more/ });
    await expect(more).toContainText(`5 of ${total}`);
    while (await more.count()) {
      const before = await rows(page).count();
      await more.click();
      await expect.poll(() => rows(page).count()).toBeGreaterThan(before);
    }
    await expect(rows(page)).toHaveCount(total);
    const ids = await rows(page).evaluateAll((elements) => elements.map((element) => element.dataset.callId));
    expect(new Set(ids).size).toBe(total);
  }
});

test("a saved decision opens the next call; the training choice is not sent unasked", async ({ page, open, api }) => {
  await openReview(page, open);
  await expect(openCall(page)).toHaveText("call-0");
  await expect(panelOf(page).getByLabel("Training dataset")).toHaveValue("none");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(selectedRow(page)).toHaveCount(1);
  await expect(rows(page).nth(0)).toContainText("Confirmed");
  await expect(rows(page).nth(1).locator('[aria-current="true"]')).toHaveCount(1);
  await expect(button(panelOf(page), "Reject")).toBeEnabled();
  await button(panelOf(page), "Reject").click();
  await expect(openCall(page)).toHaveText("call-2");
  await labelField(page).fill("Veery");
  await button(panelOf(page), "Correct").click();
  await expect(openCall(page)).toHaveText("call-3");
  await expect(rows(page).nth(2)).toContainText("Corrected to Veery");
  await expect(queueOf(page)).toContainText("3 decided");
  const sent = api.requestsTo(REVIEW);
  expect(sent.map(({ params, body }) => [params.id, body.review_state, body.review_label])).toEqual([
    ["call-0", "confirmed", "American Robin"], ["call-1", "rejected", null], ["call-2", "confirmed", "Veery"],
  ]);
  for (const { body } of sent) {
    expect(body.training_example_kind).toBeUndefined();
    expect(body.promote_to_training).toBe(false);
  }
});

test("a training choice goes with its own call only", async ({ page, open, api }) => {
  await openReview(page, open);
  await panelOf(page).getByLabel("Training dataset").selectOption("positive");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(panelOf(page).getByLabel("Training dataset")).toHaveValue("none");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-2");
  expect(api.requestsTo(REVIEW).map(({ body }) => body.promote_to_training)).toEqual([true, false]);
});

test("with 503 the draft, the focus and the place in the queue stay", async ({ page, open, api }) => {
  await openReview(page, open);
  await rows(page).nth(1).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-1");
  await labelField(page).fill("Veery");
  await notesField(page).fill("falling song");
  const undo = api.override(REVIEW, { status: 503, json: { detail: "busy" } });
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await button(panelOf(page), "Confirm").focus();
  await page.keyboard.press("Enter");
  await expect(panelOf(page).getByRole("alert")).toContainText("Not saved: HTTP 503: busy");
  await expect(openCall(page)).toHaveText("call-1");
  await expect(rows(page).nth(1).locator('[aria-current="true"]')).toHaveCount(1);
  await expect(rows(page).nth(1)).toContainText("Not saved");
  await expect(button(panelOf(page), "Confirm")).toBeFocused();
  await expect(labelField(page)).toHaveValue("Veery");
  await expect(notesField(page)).toHaveValue("falling song");
  undo();
  await page.keyboard.press("Enter");
  await expect(openCall(page)).toHaveText("call-2");
  expect(api.requestsTo(REVIEW).map(({ body }) => body.review_notes)).toEqual(["falling song", "falling song"]);
});

test("with 409 the draft, the focus and the place stay, and the newer review is told", async ({ page, open, api, scene }) => {
  await openReview(page, open);
  await notesField(page).fill("falling song");
  const elsewhere = { review_state: "rejected", review_notes: "from the other room", review_updated_ns: 1781103700000000000 };
  Object.assign(scene.detections.find((call) => call.id === "call-0"), elsewhere);
  await button(panelOf(page), "Confirm").focus();
  await page.keyboard.press("Enter");
  await expect(panelOf(page).getByRole("alert").filter({ hasText: "Not saved" })).toContainText("changed elsewhere");
  await expect(panelOf(page)).toContainText("from the other room");
  await expect(openCall(page)).toHaveText("call-0");
  await expect(rows(page).first()).toContainText("Not saved");
  await expect(rows(page).first().locator('[aria-current="true"]')).toHaveCount(1);
  await expect(button(panelOf(page), "Confirm")).toBeFocused();
  await expect(notesField(page)).toHaveValue("falling song");
  await page.keyboard.press("Enter");
  await page.waitForTimeout(300);
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
  await button(panelOf(page), "Change decision").click();
  await page.keyboard.press("c");
  await expect(openCall(page)).toHaveText("call-1");
  await expect(rows(page).first()).toContainText("Confirmed");
  expect(api.requestsTo(REVIEW)).toHaveLength(2);
});

test("while an answer is slow nothing moves and a second click sends nothing", async ({ page, open, api }) => {
  await openReview(page, open);
  const undo = api.override(REVIEW, ({ body }) => ({
    status: 200, json: { label: "American Robin", ...body, review_updated_ns: 5 }, delayMs: SLOW_ANSWER_MS,
  }));
  await button(panelOf(page), "Confirm").click();
  await button(panelOf(page), "Confirm").click({ force: true });
  await button(panelOf(page), "Reject").click({ force: true });
  await page.keyboard.press("c");
  await expect(rows(page).first()).toContainText("Saving");
  await expect(openCall(page)).toHaveText("call-0");
  await expect(openCall(page)).toHaveText("call-1");
  undo();
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
});

test("a double click decides one call, also when the server is fast", async ({ page, open, api }) => {
  await openReview(page, open);
  await button(panelOf(page), "Confirm").dblclick();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  expect(api.requestsTo(REVIEW).map(({ params }) => params.id)).toEqual(["call-0"]);
});

test("notes typed while the save runs keep the call open", async ({ page, open, api }) => {
  await openReview(page, open);
  api.override(REVIEW, ({ body }) => ({
    status: 200, json: { label: "American Robin", ...body, review_updated_ns: 5 }, delayMs: SLOW_ANSWER_MS,
  }));
  await button(panelOf(page), "Confirm").click();
  await notesField(page).fill("second thought");
  await expect(panelOf(page)).toContainText("Review saved");
  await expect(openCall(page)).toHaveText("call-0");
  await expect(notesField(page)).toHaveValue("second thought");
  await expect(panelOf(page)).toContainText("Unsaved changes");
});

test("a save that fails after moving on is reported, and its draft is still there", async ({ page, open, api }) => {
  await openReview(page, open);
  await notesField(page).fill("only here");
  api.override(REVIEW, { status: 503, json: { detail: "busy" }, delayMs: SLOW_ANSWER_MS });
  await button(panelOf(page), "Confirm").click();
  await rows(page).nth(3).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-3");
  const notice = page.getByRole("alert").filter({ hasText: "American Robin was not saved" });
  await expect(notice).toBeVisible();
  await expect(openCall(page)).toHaveText("call-3");
  await notice.getByRole("button", { name: "Go back to it" }).click();
  await expect(openCall(page)).toHaveText("call-0");
  await expect(notesField(page)).toHaveValue("only here");
  await expect(panelOf(page).getByRole("alert")).toContainText("Not saved");
});

test("leaving the browser page warns while something is not saved", async ({ page, open }) => {
  await openReview(page, open);
  const asked = [];
  page.on("dialog", (dialog) => {
    asked.push(dialog.type());
    return dialog.accept();
  });
  await page.reload();
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  expect(asked).toEqual([]);
  await notesField(page).click(); // The browser asks only after a real click or key.
  await notesField(page).fill("not saved yet");
  await page.reload();
  expect(asked).toEqual(["beforeunload"]);
});

test("Skip sends nothing, and a skipped call can be reached again", async ({ page, open, api, scene }) => {
  scene.review_queue.calls = scene.review_queue.calls.slice(0, 2);
  await openReview(page, open);
  await notesField(page).fill("maybe a tanager");
  await button(panelOf(page), "Skip").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(rows(page).first()).toContainText("Skipped");
  await expect(queueOf(page)).toContainText("1 skipped");
  await button(panelOf(page), "Skip").click();
  await expect(panelOf(page)).toContainText("2 skipped calls are still without a decision");
  await button(panelOf(page), "Go through the skipped calls").click();
  await expect(openCall(page)).toHaveText("call-0");
  await expect(notesField(page)).toHaveValue("maybe a tanager");
  await rows(page).nth(1).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-1");
  await button(queueOf(page), "Refresh").click();
  await expect(rows(page)).toHaveCount(2);
  expect(api.requestsTo(REVIEW)).toEqual([]);
});

test("a call that cannot be loaded can be skipped but not decided", async ({ page, open, api }) => {
  const undo = api.override(DETAIL, ({ params }) => params.id === "call-0" && { status: 500, json: { detail: "locked" } });
  await open("/review");
  await expect(panelOf(page).getByRole("alert")).toContainText("could not be loaded");
  for (const name of ["Confirm", "Correct", "Reject"]) await expect(button(panelOf(page), name)).toBeDisabled();
  await page.keyboard.press("c");
  await button(panelOf(page), "Skip").click();
  await expect(openCall(page)).toHaveText("call-1");
  expect(api.requestsTo(REVIEW)).toEqual([]);
  undo();
});

test("calls that arrive or leave do not change the open one", async ({ page, open, scene, live }) => {
  await openReview(page, open);
  await rows(page).nth(2).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-2");
  await notesField(page).fill("buzz at the end");
  const [first] = scene.review_queue.calls;
  scene.review_queue.calls.unshift({ ...first, id: "call-new", label: "Veery" });
  scene.detections.unshift(detectionLike(scene, "call-0", { id: "call-new", label: "Veery" }));
  scene.review_queue.calls = scene.review_queue.calls.filter((call) => call.id !== "call-2" && call.id !== "call-0");
  scene.detections = scene.detections.filter((call) => call.id !== "call-0");
  await page.waitForTimeout(1500);
  await expect(openCall(page)).toHaveText("call-2");
  await button(queueOf(page), "Refresh").click();
  await expect(rows(page).first()).toContainText("Veery");
  await expect(openCall(page)).toHaveText("call-2");
  await expect(notesField(page)).toHaveValue("buzz at the end");
  await expect(selectedRow(page)).toHaveCount(0);
  await expect(panelOf(page)).toContainText("not in the part of the list shown");
  await queueOf(page).getByLabel("Include uncertain").check();
  await expect(queueOf(page)).toContainText("ID score below 40%");
  await expect(openCall(page)).toHaveText("call-2");
  await expect(notesField(page)).toHaveValue("buzz at the end");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-new");
});

test("a call without a clip can be reviewed", async ({ page, open, api }) => {
  await openReview(page, open);
  await expect(rows(page).nth(4)).toContainText("No clip");
  await rows(page).nth(4).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-4");
  await expect(panelOf(page)).toContainText("No clip available");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-5");
  expect(api.requestsTo(REVIEW)[0].params.id).toBe("call-4");
});

test("Review, View trends and Show on map open the selected call and its label", async ({ page, open }) => {
  const select = async (id) => {
    await open("/cop");
    await page.locator(`#cop-detection-${id} summary`).click();
    return page.getByRole("region", { name: "Selected entity inspector" });
  };
  let selected = await select("call-2");
  await expect(button(selected, "Show on map")).toBeVisible();
  await selected.getByRole("link", { name: "Review", exact: true }).click();
  await expect(page).toHaveURL(/\/review\?call=call-2/);
  await expect(openCall(page)).toHaveText("call-2");
  await expect(rows(page).nth(2).locator('[aria-current="true"]')).toHaveCount(1);
  await page.reload();
  await expect(openCall(page)).toHaveText("call-2");
  selected = await select("call-1");
  await selected.getByRole("link", { name: "View trends" }).click();
  await expect(page).toHaveURL(/\/analysis\/labels\/American%20Robin\?.*window=30d/);
  await expect(page.locator(".label-detail-name")).toHaveText("American Robin");
});

test("a selected bird, track and alert lead to the call and the label they are about", async ({ page, open, scene }) => {
  Object.assign(scene.entities.entities[0], {
    state: "pinpointed", position_geo: { lat: 40.0002, lon: -88.0, alt_m: 0 }, horizontal_uncertainty_m: 5,
  });
  await open("/cop");
  const selected = page.getByRole("region", { name: "Selected entity inspector" });
  const review = selected.getByRole("link", { name: "Review", exact: true });
  const trends = selected.getByRole("link", { name: "View trends" });
  await page.locator(".map-bird-label").first().press("Enter");
  await expect(review).toHaveAttribute("href", /^\/review\?call=call-\d$/);
  await expect(trends).toHaveAttribute("href", /^\/analysis\/labels\/[^/]+\?window=30d/);
  await expect(button(selected, "Show on map")).toBeVisible();
  await page.locator("#cop-alert-alert-open .alert-card-select").click();
  await expect(selected).toContainText("Selected alert");
  await expect(review).toHaveAttribute("href", /^\/review\?call=call-\d$/);
  await page.locator("[id^=cop-track-] summary").first().click();
  await expect(selected).toContainText("Selected track");
  await expect(trends).toBeVisible();
  await expect(button(selected, "Show on map")).toBeVisible();
});

test("a call opened by its address is shown even when the queue leaves it out", async ({ page, open }) => {
  await open("/review?call=past-robin-1");
  await expect(button(panelOf(page), "Change decision")).toBeEnabled();
  await expect(openCall(page)).toHaveText("past-robin-1");
  await expect(panelOf(page)).toContainText("not in the list: it already has a decision");
});

test("a voice is not opened here, and a deleted call says so", async ({ page, open, api, scene }) => {
  api.override(LOOKUP, ({ params }) =>
    params.id === "talk" && { status: 200, json: { scope: scene.review_queue.scope, call: null, not_listed_because: ["voice"] } });
  await open("/review?call=talk");
  await expect(panelOf(page)).toContainText("voices are not reviewed here");
  await expect(panelOf(page).locator("audio")).toHaveCount(0);
  expect(api.requestsTo(DETAIL)).toEqual([]);
  await open("/review?call=gone");
  await expect(panelOf(page)).toContainText("no longer stored");
  await rows(page).first().getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-0");
});

test("every decision works with the keyboard, and typing decides nothing", async ({ page, open, api }) => {
  await openReview(page, open);
  await page.keyboard.press("s");
  await expect(openCall(page)).toHaveText("call-1");
  await expect(panelOf(page)).toBeFocused();
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await page.keyboard.press("c");
  await expect(openCall(page)).toHaveText("call-2");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await page.keyboard.press("r");
  await expect(openCall(page)).toHaveText("call-3");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await page.keyboard.press("e");
  await expect(labelField(page)).toBeFocused();
  await expect(labelField(page)).toHaveValue("Blue Jay");
  await page.keyboard.type("scree screecher");
  await notesField(page).focus();
  await page.keyboard.type("crescers");
  await panelOf(page).getByLabel("Training dataset").focus();
  await page.keyboard.press("s");
  await page.waitForTimeout(300);
  await expect(openCall(page)).toHaveText("call-3");
  expect(api.requestsTo(REVIEW)).toHaveLength(2);
  await notesField(page).focus();
  await page.keyboard.press("Escape");
  await expect(panelOf(page)).toBeFocused();
  await page.keyboard.press("Control+c");
  await page.keyboard.press("e");
  await expect(openCall(page)).toHaveText("call-4");
  expect(api.requestsTo(REVIEW).map(({ params, body }) => [params.id, body.review_state, body.review_label])).toEqual([
    ["call-1", "confirmed", "American Robin"], ["call-2", "rejected", null], ["call-3", "confirmed", "scree screecher"],
  ]);
});

test("a held key decides one call", async ({ page, open, api }) => {
  await openReview(page, open);
  await page.keyboard.down("c");
  await expect(openCall(page)).toHaveText("call-1");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  for (let repeat = 0; repeat < 5; repeat += 1) await page.keyboard.down("c");
  await page.keyboard.up("c");
  await page.waitForTimeout(300);
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
});

test("a failed queue is not an empty one", async ({ page, open, api, scene }) => {
  const undo = api.override(QUEUE, { status: 500, json: { detail: "database is locked" } });
  await open("/review");
  await expect(queueOf(page).getByRole("alert")).toContainText("could not be loaded: HTTP 500: database is locked");
  await expect(page.getByText(/Nothing to review/)).toHaveCount(0);
  await expect(page.getByText(/\b0 calls/)).toHaveCount(0);
  undo();
  scene.review_queue.calls = [];
  await button(queueOf(page), "Try again").click();
  await expect(panelOf(page)).toContainText("Nothing to review");
  await expect(queueOf(page).getByRole("alert")).toHaveCount(0);
});

test("a failed next page is said, keeps the calls shown and continues after a retry", async ({ page, open, api, scene }) => {
  const calls = scene.review_queue.calls.slice(0, 3);
  servePages(api, scene, () => calls, 2);
  await openReview(page, open);
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  const undo = api.override(QUEUE, { status: 503, json: { detail: "busy" } });
  await button(panelOf(page), "Confirm").click();
  await expect(queueOf(page).getByRole("alert")).toContainText("HTTP 503: busy");
  await expect(rows(page)).toHaveCount(2);
  await expect(page.getByText(/Nothing to review|All calls/)).toHaveCount(0);
  undo();
  await button(queueOf(page), "Try again").click();
  await expect(openCall(page)).toHaveText("call-2");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await button(panelOf(page), "Confirm").click();
  await expect(panelOf(page)).toContainText("All calls of this queue have a decision");
});

test("a late answer to other toggles is dropped", async ({ page, open, api, scene }) => {
  await openReview(page, open);
  api.override(QUEUE, ({ query }) => {
    const isSlow = query.get("include_uncertain") === "true";
    return {
      status: 200, delayMs: isSlow ? SLOW_ANSWER_MS : 0,
      json: { ...scene.review_queue, total: isSlow ? 1 : 2, calls: scene.review_queue.calls.slice(0, isSlow ? 1 : 2) },
    };
  });
  await queueOf(page).getByLabel("Include uncertain").check();
  await queueOf(page).getByLabel("Include uncertain").uncheck();
  await expect(rows(page)).toHaveCount(2);
  await page.waitForTimeout(SLOW_ANSWER_MS + 300);
  await expect(rows(page)).toHaveCount(2);
});
