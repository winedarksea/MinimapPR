// The Review page when the server is silent, another person was faster, or a clip is missing.
const { expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");

const LOOKUP = "GET /api/v1/review/queue/calls/:id";
const DETAIL = "GET /api/v1/detections/:id";
const REVIEW = "PATCH /api/v1/detections/:id/review";
/** Longer than the page waits for the answer to a save. */
const SAVE_GIVEN_UP_WITHIN_MS = 25000;
const LATER_NS = 1781103700000000000;

const queueOf = (page) => page.getByRole("region", { name: "Review queue" });
const panelOf = (page) => page.getByRole("region", { name: "Call under review" });
const rows = (page) => queueOf(page).getByRole("listitem");
const button = (root, name) => root.getByRole("button", { name, exact: true });
const notesField = (page) => panelOf(page).getByLabel("Notes");
const trainingField = (page) => panelOf(page).getByLabel("Training dataset");
const openCall = (page) => panelOf(page).locator(".audio-header code");

async function openReview(page, open, address = "/review") {
  await open(address);
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
}

function decideElsewhere(scene, id, review_state) {
  findDetection(scene, id).forEach((call) => Object.assign(call, { review_state, review_updated_ns: LATER_NS }));
}

/** The request arrives, `onArrival` happens, and no answer ever comes. */
const neverAnswer = (onArrival = () => {}) => (request) => {
  onArrival(request);
  return new Promise(() => {});
};

test("without a clip only “Do not include” can be chosen, and Confirm works", async ({ page, open, api }) => {
  await openReview(page, open);
  await rows(page).nth(4).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-4");
  await expect(panelOf(page)).toContainText("This call has no clip, so it cannot be a training example.");
  for (const value of ["positive", "negative"]) {
    await expect(trainingField(page).locator(`option[value="${value}"]`)).toHaveJSProperty("disabled", true);
  }
  await expect(trainingField(page).locator('option[value="none"]')).toHaveJSProperty("disabled", false);
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-5");
  await expect(trainingField(page).locator('option[value="positive"]')).toHaveJSProperty("disabled", false);
  expect(api.requestsTo(REVIEW).map(({ body }) => body.promote_to_training)).toEqual([false]);
});

test("a training mark from before asks for “Do not include” when there is no clip", async ({ page, open, api, scene }) => {
  findDetection(scene, "call-4").forEach((call) => Object.assign(call, { training_example_kind: "positive" }));
  await open("/review?call=call-4");
  await expect(panelOf(page)).toContainText("Choose “Do not include” to confirm it.");
  await expect(button(panelOf(page), "Confirm")).toBeDisabled();
  await expect(button(panelOf(page), "Correct")).toBeDisabled();
  await expect(button(panelOf(page), "Reject")).toBeEnabled();
  await page.keyboard.press("c");
  expect(api.requestsTo(REVIEW)).toEqual([]);
  await trainingField(page).selectOption("none");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-5");
});

test("a clip that was cleaned up since cannot become a training example", async ({ page, open, api }) => {
  api.override("GET /api/v1/detections/:id/audio", { status: 404, json: { detail: "Snippet has expired" } });
  await openReview(page, open);
  await expect(panelOf(page)).toContainText("This call has no clip, so it cannot be a training example.");
  await expect(trainingField(page).locator('option[value="positive"]')).toHaveJSProperty("disabled", true);
});

test("a draft survives leaving Review, and the browser asks before it is lost", async ({ page, open }) => {
  await openReview(page, open);
  await notesField(page).click();
  await notesField(page).fill("falling song");
  const goTo = (name) => page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name }).click();
  await goTo("Live map");
  await expect(page).toHaveURL(/\/cop/);
  await goTo("Review");
  await expect(notesField(page)).toHaveValue("falling song");
  await goTo("Live map");
  await expect(page).toHaveURL(/\/cop/);
  const asked = [];
  page.on("dialog", (dialog) => {
    asked.push(dialog.type());
    return dialog.accept();
  });
  await page.reload();
  expect(asked).toEqual(["beforeunload"]);
});

test("a save without an answer ends as unknown, and Check finds it stored", async ({ page, open, api, scene }) => {
  test.setTimeout(90000);
  await openReview(page, open);
  await notesField(page).fill("falling song");
  api.override(REVIEW, neverAnswer(({ body }) => findDetection(scene, "call-0").forEach((call) => Object.assign(call, {
    review_state: body.review_state, review_label: body.review_label, review_notes: body.review_notes,
    review_label_category: body.review_label_category, review_updated_ns: LATER_NS,
  }))));
  await button(panelOf(page), "Confirm").click();
  await expect(panelOf(page)).toContainText("Saving…");
  const alert = panelOf(page).getByRole("alert");
  await expect(alert).toContainText("Not known if saved: no answer within 20 s", { timeout: SAVE_GIVEN_UP_WITHIN_MS });
  await expect(panelOf(page)).not.toContainText("Saving…");
  await expect(rows(page).first()).toContainText("Not known if saved");
  await expect(openCall(page)).toHaveText("call-0");
  await expect(notesField(page)).toHaveValue("falling song");
  await button(alert, "Check").click();
  await expect(panelOf(page)).toContainText("Stored: confirmed as American Robin");
  await expect(alert).toHaveCount(0);
  await expect(rows(page).first()).toContainText("Confirmed");
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
  await button(panelOf(page), "Next call").click();
  await expect(openCall(page)).toHaveText("call-1");
});

test("a save without an answer that was not stored is sent again only when asked", async ({ page, open, api }) => {
  test.setTimeout(90000);
  await openReview(page, open);
  await notesField(page).fill("falling song");
  const undo = api.override(REVIEW, neverAnswer());
  await button(panelOf(page), "Confirm").click();
  await rows(page).nth(3).getByRole("button").click();
  await expect(openCall(page)).toHaveText("call-3");
  const notice = page.getByRole("alert").filter({ hasText: "not known whether the review of American Robin was saved" });
  await expect(notice).toBeVisible({ timeout: SAVE_GIVEN_UP_WITHIN_MS });
  await button(notice, "Go back to it").click();
  // Opening it loads the record again, which is the check.
  await expect(panelOf(page).getByRole("alert")).toContainText("Not saved: the server does not have this review");
  await expect(notesField(page)).toHaveValue("falling song");
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
  undo();
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(rows(page).first()).toContainText("Confirmed");
  expect(api.requestsTo(REVIEW)).toHaveLength(2);
});

test("calls decided elsewhere since the list was loaded are passed over, and that is said", async ({ page, open, api, scene }) => {
  await openReview(page, open);
  decideElsewhere(scene, "call-1", "rejected");
  decideElsewhere(scene, "call-2", "confirmed");
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-3");
  await expect(panelOf(page).getByRole("status").filter({ hasText: "Passed over" })).toHaveText(
    "Passed over, already decided meanwhile: American Robin (rejected), Song Sparrow (confirmed).",
  );
  await expect(rows(page).nth(1)).toContainText("Rejected");
  await expect(rows(page).nth(2)).toContainText("Confirmed");
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
  await button(panelOf(page), "Skip").click();
  await expect(openCall(page)).toHaveText("call-4");
  await expect(panelOf(page)).not.toContainText("Passed over");
  expect(api.requestsTo(REVIEW).map(({ params }) => params.id)).toEqual(["call-0"]);
});

test("a slow record is waited for before a call decided elsewhere could be confirmed", async ({ page, open, api, scene }) => {
  await openReview(page, open);
  decideElsewhere(scene, "call-1", "rejected");
  api.override(DETAIL, ({ params }) =>
    params.id === "call-1" && { status: 200, json: findDetection(scene, "call-1")[0], delayMs: 1500 });
  await button(panelOf(page), "Confirm").click();
  await expect(openCall(page)).toHaveText("call-1");
  await page.waitForTimeout(700);
  await expect(button(panelOf(page), "Confirm")).toBeDisabled();
  await page.keyboard.press("c");
  await expect(openCall(page)).toHaveText("call-2");
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
});

test("a decided call that a person opens is shown with its decision and a way on", async ({ page, open, scene }) => {
  await openReview(page, open);
  decideElsewhere(scene, "call-2", "rejected");
  await rows(page).nth(2).getByRole("button").click();
  await expect(panelOf(page)).toContainText("This call has a decision: rejected.");
  await expect(openCall(page)).toHaveText("call-2");
  await button(panelOf(page), "Next call").focus();
  await page.keyboard.press("Enter");
  await expect(openCall(page)).toHaveText("call-3");
  await expect(panelOf(page)).toBeFocused();
});

test("a call ahead of the server's clock is not called old", async ({ page, open, api, scene }) => {
  const call = scene.review_queue.calls[0];
  api.override(LOOKUP, { status: 200, json: { scope: scene.review_queue.scope, call, not_listed_because: ["ahead_of_clock"] } });
  scene.review_queue.calls = scene.review_queue.calls.slice(1);
  await openReview(page, open, "/review?call=call-0");
  await expect(panelOf(page)).toContainText("not in the list: its time is ahead of the server's clock");
});

test("a voice has no link to its trends", async ({ page, open, scene }) => {
  const name = (id, changes) => findDetection(scene, id).forEach((call) => Object.assign(call, changes));
  name("call-1", { label: "Choir", label_category: "unknown" });
  name("call-2", { review_label: "Speech", review_label_category: "human" });
  await open("/cop");
  const selected = page.getByRole("region", { name: "Selected entity inspector" });
  const trends = selected.getByRole("link", { name: "View trends" });
  const select = (id) => page.locator(`#cop-detection-${id} summary`).click();
  await select("call-3");
  await expect(trends).toBeVisible();
  for (const [id, label] of [["call-1", "Choir"], ["call-2", "Song Sparrow"]]) {
    await select(id);
    await expect(selected).toContainText(label);
    await expect(button(selected, "Show on map")).toBeVisible();
    await expect(trends).toHaveCount(0);
  }
});
