// A decision that is stored is changed only on purpose, and a refused one leaves nothing behind.
const { expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");

const REVIEW = "PATCH /api/v1/detections/:id/review";
const SAVE_GIVEN_UP_WITHIN_MS = 25000;
const LATER_NS = 1781103700000000000;
const DECISION_KEYS = ["c", "e", "r"];

const queueOf = (page) => page.getByRole("region", { name: "Review queue" });
const panelOf = (page) => page.getByRole("region", { name: "Call under review" });
const rows = (page) => queueOf(page).getByRole("listitem");
const button = (root, name) => root.getByRole("button", { name, exact: true });
const notesField = (page) => panelOf(page).getByLabel("Notes");
const openCall = (page) => panelOf(page).locator(".audio-header code");
const goTo = (page, name) => page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name }).click();

async function openReview(page, open, address = "/review") {
  await open(address);
  await expect(button(panelOf(page), "Confirm")).toBeEnabled();
}

function storeElsewhere(scene, id, changes) {
  findDetection(scene, id).forEach((call) => Object.assign(call, { review_updated_ns: LATER_NS, ...changes }));
}

/** Whether the browser would ask before it closes the page. */
const wouldAsk = (page) => page.evaluate(() => {
  const event = new Event("beforeunload", { cancelable: true });
  window.dispatchEvent(event);
  return event.defaultPrevented;
});

async function expectLocked(page, root, api) {
  await expect(root).toContainText("This call has a decision: rejected.");
  await expect(button(root, "Change decision")).toBeEnabled();
  const before = api.requestsTo(REVIEW).length;
  for (const name of ["Confirm", "Correct", "Reject", "Save unconfirmed"]) {
    await expect(button(root, name)).toHaveAttribute("aria-disabled", "true");
    await button(root, name).click({ force: true });
  }
  await page.waitForTimeout(300);
  expect(api.requestsTo(REVIEW)).toHaveLength(before);
}

test("Check that finds another decision tells of it, and one key does not replace it", async ({ page, open, api, scene }) => {
  test.setTimeout(90000);
  await openReview(page, open);
  const undo = api.override(REVIEW, () => new Promise(() => {}));
  await button(panelOf(page), "Confirm").click();
  const alert = panelOf(page).getByRole("alert");
  await expect(alert).toContainText("Not known if saved", { timeout: SAVE_GIVEN_UP_WITHIN_MS });
  undo();
  storeElsewhere(scene, "call-0", { review_state: "rejected" });
  await button(alert, "Check").click();
  await expect(alert).toContainText("Not saved: the review was changed elsewhere");
  await expect(panelOf(page)).not.toContainText("does not have this review");
  await page.keyboard.press("c");
  await expectLocked(page, panelOf(page), api);
  expect(findDetection(scene, "call-0")[0].review_state).toBe("rejected");
});

test("a decided call that a person opens is changed only after “Change decision”", async ({ page, open, api, scene }) => {
  await openReview(page, open);
  storeElsewhere(scene, "call-2", { review_state: "rejected" });
  await rows(page).nth(2).getByRole("button").click();
  await expectLocked(page, panelOf(page), api);
  for (const key of DECISION_KEYS) await page.keyboard.press(key);
  await page.waitForTimeout(300);
  await expect(openCall(page)).toHaveText("call-2");
  expect(api.requestsTo(REVIEW)).toEqual([]);
  await button(panelOf(page), "Change decision").focus();
  await page.keyboard.press("Enter");
  await expect(button(panelOf(page), "Change decision")).toHaveCount(0);
  await page.keyboard.press("c");
  await expect(openCall(page)).toHaveText("call-3");
  expect(api.requestsTo(REVIEW).map(({ params, body }) => [params.id, body.review_state])).toEqual([["call-2", "confirmed"]]);
});

test("the same rule holds for a call opened by its address, on its own page and in the drawer", async ({ page, open, api, scene }) => {
  storeElsewhere(scene, "call-0", { review_state: "rejected" });
  await open("/review?call=call-0");
  await expectLocked(page, panelOf(page), api);
  await page.keyboard.press("c");
  await button(panelOf(page), "Next call").focus();
  await page.keyboard.press("Enter");
  await expect(openCall(page)).toHaveText("call-1");
  await expect(panelOf(page)).toBeFocused();
  await open("/audio/d/call-0");
  await expectLocked(page, page.locator(".detection-review-card"), api);
  await open("/analysis/labels/American%20Robin");
  await page.getByRole("button", { name: "Analyze" }).first().click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expectLocked(page, drawer, api);
  expect(api.requestsTo(REVIEW)).toEqual([]);
  await button(drawer, "Change decision").click();
  await button(drawer, "Confirm").click();
  await expect(drawer).toContainText("Stored: confirmed as American Robin");
});

test("a decision that changes again after “Change decision” is locked again", async ({ page, open, api, scene }) => {
  storeElsewhere(scene, "call-0", { review_state: "rejected" });
  await open("/review?call=call-0");
  await button(panelOf(page), "Change decision").click();
  storeElsewhere(scene, "call-0", { review_state: "rejected", review_notes: "sure", review_updated_ns: LATER_NS + 1e9 });
  await page.keyboard.press("c");
  await expect(panelOf(page).getByRole("alert")).toContainText("changed elsewhere");
  await expectLocked(page, panelOf(page), api);
});

test("a refused decision with nothing typed is gone after moving on", async ({ page, open, scene }) => {
  await openReview(page, open);
  storeElsewhere(scene, "call-0", { review_state: "rejected" });
  await page.keyboard.press("c");
  await expect(panelOf(page).getByRole("alert")).toContainText("Not saved: the review was changed elsewhere");
  await expect(panelOf(page).getByRole("alert")).not.toContainText("What you entered");
  await button(panelOf(page), "Next call").click();
  await expect(openCall(page)).toHaveText("call-1");
  await expect(panelOf(page).getByRole("alert")).toHaveCount(0);
  await expect(rows(page).first()).toContainText("Rejected");
  await goTo(page, "Live map");
  await expect(page).toHaveURL(/\/cop/);
  expect(await wouldAsk(page)).toBe(false);
});

test("notes typed for a refused decision stay named until they are discarded", async ({ page, open, scene, api }) => {
  await openReview(page, open);
  await notesField(page).fill("falling song");
  storeElsewhere(scene, "call-0", { review_state: "rejected" });
  await button(panelOf(page), "Confirm").click();
  await expect(panelOf(page).getByRole("alert")).toContainText("What you entered is kept");
  await button(panelOf(page), "Next call").click();
  await expect(openCall(page)).toHaveText("call-1");
  const banner = panelOf(page).getByRole("alert").filter({ hasText: "The review of American Robin was not saved" });
  await expect(banner).toBeVisible();
  // The queue no longer lists the call when the page is opened again.
  await goTo(page, "Live map");
  await expect(page).toHaveURL(/\/cop/);
  expect(await wouldAsk(page)).toBe(true);
  await goTo(page, "Review");
  await expect(banner).toBeVisible();
  await button(banner, "Go back to it").click();
  await expect(notesField(page)).toHaveValue("falling song");
  await button(panelOf(page), "Next call").click();
  await button(banner, "Discard").click();
  await expect(banner).toHaveCount(0);
  await expect(panelOf(page)).toBeFocused();
  expect(await wouldAsk(page)).toBe(false);
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
});

test("a save that lands after Check is noticed when the queue is loaded again", async ({ page, open, api, scene }) => {
  test.setTimeout(90000);
  await openReview(page, open);
  let sent;
  api.override(REVIEW, ({ body }) => {
    sent = body;
    return new Promise(() => {});
  });
  await button(panelOf(page), "Confirm").click();
  const alert = panelOf(page).getByRole("alert");
  await expect(alert).toContainText("Not known if saved", { timeout: SAVE_GIVEN_UP_WITHIN_MS });
  await button(alert, "Check").click();
  await expect(alert).toContainText("the server does not have this review");
  await button(panelOf(page), "Skip").click();
  await expect(alert).toContainText("The review of American Robin was not saved");
  const { expected_review_updated_ns: _expected, ...stored } = sent;
  storeElsewhere(scene, "call-0", stored);
  await button(queueOf(page), "Refresh").click();
  await expect(alert).toHaveCount(0);
  expect(await wouldAsk(page)).toBe(false);
});
