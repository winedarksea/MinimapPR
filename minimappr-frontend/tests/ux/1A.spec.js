// One review draft per detection: what the form shows is what is sent, whatever page shows it.
const { expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");

const DETAIL = "GET /api/v1/detections/:id";
const REVIEW = "PATCH /api/v1/detections/:id/review";
const LABELS = "GET /api/v1/labels";
const SLOW_ANSWER_MS = 3000;

const drawerOf = (page) => page.getByRole("dialog", { name: "Audio analysis drawer" });
const labelField = (root) => root.getByLabel("Label", { exact: true });
const button = (root, name) => root.getByRole("button", { name, exact: true });
const reviewForms = (page) => page.locator(".detection-review-card");

async function openRobinCalls(open) {
  await open("/analysis/labels/American%20Robin");
}

/** The page of call-0 from a pasted link, with nothing loaded before. */
async function openCallPage(open) {
  await open("/audio/d/call-0");
}

/** Another client saves a review of call-0. */
function reviewElsewhere(scene, changes) {
  for (const call of findDetection(scene, "call-0")) {
    Object.assign(call, { review_state: "confirmed", review_updated_ns: scene.clock.now_ns, ...changes });
  }
}

/** `position` 0 is call-0, 1 is call-1; both are robins. */
async function analyze(page, position = 0) {
  await page.getByRole("button", { name: "Open clip" }).nth(position).click();
  return drawerOf(page);
}

async function repeatedElementIds(page) {
  return page.evaluate(() => {
    const ids = [...document.querySelectorAll("[id]")].map((element) => element.id);
    return ids.filter((id, index) => ids.indexOf(id) !== index);
  });
}

/** Tabs forward until `target` has the focus, as a person without a mouse does. */
async function tabTo(page, target) {
  for (let presses = 0; presses < 80; presses += 1) {
    if (await target.evaluate((element) => element === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  throw new Error("Tab never reached the element");
}

test("a correction begun in the drawer is finished on the page and sent once", async ({ page, open, api }) => {
  await openRobinCalls(open);
  const drawer = await analyze(page);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  await labelField(drawer).fill("Song Sparrow");
  await drawer.getByRole("link", { name: "Full page" }).click();
  await expect(page).toHaveURL(/\/audio\/d\/call-0\?tz=America%2FChicago$/);

  await expect(drawer).toHaveCount(0);
  await expect(reviewForms(page)).toHaveCount(1);
  expect(await repeatedElementIds(page)).toEqual([]);
  await expect(labelField(page)).toHaveValue("Song Sparrow");
  await page.getByLabel("Category").fill("sparrow");
  await page.getByLabel("Notes").fill("irregular chirr");
  await button(page, "Confirm").click();

  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow (sparrow)");
  const requests = api.requestsTo(REVIEW);
  expect(requests).toHaveLength(1);
  expect(requests[0].params.id).toBe("call-0");
  expect(requests[0].body).toEqual({
    review_state: "confirmed", review_label: "Song Sparrow", review_label_category: "sparrow",
    review_notes: "irregular chirr", promote_to_training: false, expected_review_updated_ns: null,
  });
});

test("the same with the keyboard only", async ({ page, open, api }) => {
  await openRobinCalls(open);
  await page.getByRole("button", { name: "Open clip" }).first().focus();
  await page.keyboard.press("Enter");
  const drawer = drawerOf(page);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  await expect(drawer).toBeFocused();
  await tabTo(page, labelField(drawer));
  await page.keyboard.press("Control+A");
  await page.keyboard.type("Song Sparrow");
  await page.keyboard.press("Enter");
  await page.keyboard.press("Shift+Tab");
  await drawer.getByRole("link", { name: "Full page" }).focus();
  await page.keyboard.press("Enter");
  await expect(drawer).toHaveCount(0);
  await tabTo(page, page.getByLabel("Category"));
  await page.keyboard.press("Control+A");
  await page.keyboard.type("sparrow");
  await tabTo(page, page.getByLabel("Notes"));
  await page.keyboard.type("irregular chirr");
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
  await tabTo(page, button(page, "Confirm"));
  await page.keyboard.press("Enter");
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow (sparrow)");
  expect(api.requestsTo(REVIEW).map((request) => request.body)).toMatchObject([
    { review_state: "confirmed", review_label: "Song Sparrow", review_label_category: "sparrow", review_notes: "irregular chirr" },
  ]);
});

test("browser Back also leaves one form", async ({ page, open }) => {
  await openCallPage(open);
  await expect(labelField(page)).toHaveValue("American Robin");
  await page.getByRole("link", { name: "Analysis" }).first().click();
  await page.getByRole("link", { name: "Labels" }).click();
  await page.getByRole("row").filter({ hasText: "American Robin" }).getByRole("link", { name: /Detail/ }).click();
  const drawer = await analyze(page);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  // Labels, its call list and Analysis lie between, and the open drawer has an entry of its own.
  await page.evaluate(() => history.go(-4));
  await expect(page).toHaveURL(/\/audio\/d\/call-0\?tz=America%2FChicago$/);
  await expect(reviewForms(page)).toHaveCount(1);
  await expect(drawer).toHaveCount(0);
});

test("a DOM value changed without an input event is not sent", async ({ page, open, api }) => {
  await openCallPage(open);
  await labelField(page).fill("Song Sparrow");
  await labelField(page).evaluate((input) => { input.value = "Planted"; });
  await page.getByLabel("Notes").evaluate((input) => { input.value = "planted"; });
  await button(page, "Confirm").click();
  await expect.poll(() => api.requestsTo(REVIEW).length).toBe(1);
  expect(api.requestsTo(REVIEW)[0].body).toMatchObject({ review_label: "Song Sparrow", review_notes: null });
});

test("nothing can be sent before the detection has loaded", async ({ page, open, api, scene }) => {
  Object.assign(scene.detections[0], { review_state: "confirmed", review_label: "Veery", review_notes: "saved earlier" });
  api.override(DETAIL, () => ({ status: 200, json: scene.detections[0], delayMs: SLOW_ANSWER_MS }));
  await openCallPage(open);
  for (const name of ["Confirm", "Correct", "Reject", "Save unconfirmed"]) {
    await expect(button(page, name)).toBeDisabled();
    await button(page, name).click({ force: true });
    await button(page, name).evaluate((element) => element.focus());
    await page.keyboard.press("Enter");
  }
  await expect(page.getByLabel("Notes")).toBeDisabled();
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
  await expect(page.getByLabel("Notes")).toHaveValue("saved earlier", { timeout: SLOW_ANSWER_MS * 2 });
  await expect(labelField(page)).toHaveValue("Veery");
  await button(page, "Change decision").click();
  await expect(button(page, "Confirm")).toBeEnabled();
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
});

test("closing the drawer while it loads leaves the page working", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  const undo = api.override(DETAIL, () => ({ status: 200, json: scene.detections[0], delayMs: 700 }));
  await button(await analyze(page), "Close").click();
  await page.waitForTimeout(1200); // The late answer finds no form.
  undo();
  await expect(labelField(await analyze(page, 1))).toHaveValue("American Robin");
});

test("a failed load says so, sends nothing and can be repeated", async ({ page, open, api }) => {
  const undo = api.override(DETAIL, { status: 500, json: { detail: "database is locked" } });
  await openCallPage(open);
  await expect(reviewForms(page).getByRole("alert")).toContainText("could not be loaded");
  await expect(reviewForms(page).getByRole("alert")).toContainText("500");
  for (const name of ["Confirm", "Correct", "Reject"]) await expect(button(page, name)).toBeDisabled();
  undo();
  await button(page, "Try again").click();
  await expect(labelField(page)).toHaveValue("American Robin");
  await expect(button(page, "Confirm")).toBeEnabled();
  await expect(reviewForms(page).getByRole("alert")).toHaveCount(0);
});

test("a failed save keeps draft and focus, and the second try sends the same", async ({ page, open, api }) => {
  await openCallPage(open);
  await labelField(page).fill("Song Sparrow");
  await page.getByLabel("Category").fill("sparrow");
  await page.getByLabel("Notes").fill("irregular chirr");
  const undo = api.override(REVIEW, { status: 503, json: { detail: "busy" }, delayMs: 400 });
  await button(page, "Confirm").focus();
  await page.keyboard.press("Enter");
  await page.keyboard.press("Enter"); // While the first is on its way.
  await expect(reviewForms(page).getByRole("alert")).toContainText("Not saved");
  await expect(reviewForms(page).getByRole("alert")).toContainText("503");
  await expect(button(page, "Confirm")).toBeFocused();
  await expect(labelField(page)).toHaveValue("Song Sparrow");
  await expect(page.getByLabel("Category")).toHaveValue("sparrow");
  await expect(page.getByLabel("Notes")).toHaveValue("irregular chirr");
  undo();
  await page.keyboard.press("Enter");
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow (sparrow)");
  await expect(reviewForms(page).getByRole("alert")).toHaveCount(0);
  const [first, second, ...others] = api.requestsTo(REVIEW);
  expect(others).toEqual([]);
  expect(second.body).toEqual(first.body);
});

test("reopening shows the server's answer", async ({ page, open, api, scene }) => {
  api.override(REVIEW, ({ body }) => {
    const [call] = scene.analytics_label_detail.recent;
    // The server trims and may normalise; its answer is what is stored.
    const stored = { ...body, review_label: "Song Sparrow (stored)", review_notes: "trimmed", review_updated_ns: 5 };
    scene.detections.concat(call).filter((item) => item.id === "call-0").forEach((item) => Object.assign(item, stored));
    return { status: 200, json: call };
  });
  await openRobinCalls(open);
  let drawer = await analyze(page);
  await labelField(drawer).fill("Song Sparrow");
  await drawer.getByLabel("Notes").fill("  trimmed ");
  await button(drawer, "Confirm").click();
  await expect(labelField(drawer)).toHaveValue("Song Sparrow (stored)");
  await button(drawer, "Close").click();
  drawer = await analyze(page);
  await expect(labelField(drawer)).toHaveValue("Song Sparrow (stored)");
  await expect(drawer.getByLabel("Notes")).toHaveValue("trimmed");
});

test("an answer to an older load does not undo a save", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  const before = structuredClone(scene.detections.find((call) => call.id === "call-0"));
  const undo = api.override(DETAIL, () => ({ status: 200, json: before, delayMs: SLOW_ANSWER_MS }));
  await button(await analyze(page), "Close").click();
  undo();
  const drawer = await analyze(page);
  await labelField(drawer).fill("Song Sparrow");
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow");
  await page.waitForTimeout(SLOW_ANSWER_MS + 500); // The older answer has arrived.
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow");
  await expect(labelField(drawer)).toHaveValue("Song Sparrow");
});

test("two detections keep their own drafts and save to their own ids", async ({ page, open, api }) => {
  await openRobinCalls(open);
  let drawer = await analyze(page, 0);
  await labelField(drawer).fill("Song Sparrow");
  await button(drawer, "Close").click();
  drawer = await analyze(page, 1);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  await labelField(drawer).fill("Veery");
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Veery");
  await button(drawer, "Close").click();
  drawer = await analyze(page, 0);
  await expect(labelField(drawer)).toHaveValue("Song Sparrow");
  await expect(reviewForms(page)).toContainText("Unsaved changes");
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow");
  expect(api.requestsTo(REVIEW).map(({ params, body }) => [params.id, body.review_label])).toEqual([
    ["call-1", "Veery"], ["call-0", "Song Sparrow"],
  ]);
});

test("Reject with a negative example says what is stored and sends it", async ({ page, open, api }) => {
  await openCallPage(open);
  await page.getByLabel("Training dataset").selectOption("negative");
  await expect(reviewForms(page)).toContainText("Only Confirm copies this clip into the training dataset");
  await button(page, "Reject").click();
  await expect(reviewForms(page)).toContainText("Stored: rejected, marked as a negative example. No training clip");
  // The server refuses `promote_to_training` here, and clears the mark when that is sent as false.
  expect(api.requestsTo(REVIEW)[0].body).toEqual({
    review_state: "rejected", review_label: null, review_label_category: null,
    review_notes: null, training_example_kind: "negative", expected_review_updated_ns: null,
  });
  await expect(page.getByLabel("Training dataset")).toHaveValue("negative");
});

test("after Reject the typed label is still what Confirm sends", async ({ page, open, api }) => {
  await openCallPage(open);
  await labelField(page).fill("Song Sparrow");
  await button(page, "Reject").click();
  await expect(reviewForms(page)).toContainText("Stored: rejected");
  await expect(labelField(page)).toHaveValue("Song Sparrow");
  await expect(reviewForms(page)).toContainText("The label “Song Sparrow” is not part of the rejection");
  await expect(reviewForms(page)).not.toContainText("Unsaved changes");
  await button(page, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Song Sparrow");
  expect(api.requestsTo(REVIEW)[1].body.review_label).toBe("Song Sparrow");
});

test("Correct asks for a label first, and an empty label cannot be confirmed", async ({ page, open, api }) => {
  await openCallPage(open);
  await expect(labelField(page)).toHaveValue("American Robin");
  await button(page, "Correct").click();
  await expect(labelField(page)).toBeFocused();
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
  await page.keyboard.press("Control+A");
  await page.keyboard.press("Delete");
  await expect(button(page, "Confirm")).toBeDisabled();
  await page.keyboard.type("Veery");
  await button(page, "Correct").click();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as Veery");
  expect(api.requestsTo(REVIEW)).toHaveLength(1);
});

test("the known label is shown however late the labels arrive", async ({ page, open, api, scene }) => {
  api.override(LABELS, () => ({ status: 200, json: scene.known_labels, delayMs: 800 }));
  await openCallPage(open);
  await expect(labelField(page)).toHaveValue("American Robin");
  await expect(page.getByLabel("Known label")).toHaveValue("American Robin");
  await page.getByLabel("Known label").selectOption("Blue Jay");
  await expect(labelField(page)).toHaveValue("Blue Jay");
});

test("a failed list of known labels is said, and typing still works", async ({ page, open, api }) => {
  const undo = api.override(LABELS, { status: 500, json: { detail: "broken" } });
  await openCallPage(open);
  await expect(reviewForms(page)).toContainText("Known labels could not be loaded");
  await labelField(page).fill("Veery");
  await expect(button(page, "Confirm")).toBeEnabled();
  undo();
  await button(page, "Load labels again").click();
  await expect(page.getByLabel("Known label").locator("option", { hasText: "Blue Jay" })).toHaveCount(1);
  await expect(reviewForms(page)).not.toContainText("Known labels could not be loaded");
});

test("reopening waits for the server before anything can be sent", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  let drawer = await analyze(page);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  await button(drawer, "Close").click();
  reviewElsewhere(scene, { review_label: "Veery", review_notes: "written on the phone" });
  const undo = api.override(DETAIL, () => ({ status: 200, json: findDetection(scene, "call-0")[0], delayMs: SLOW_ANSWER_MS }));
  drawer = await analyze(page);
  for (const name of ["Confirm", "Correct", "Reject", "Save unconfirmed"]) {
    await expect(button(drawer, name)).toBeDisabled();
    await button(drawer, name).click({ force: true });
  }
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
  await expect(button(drawer, "Change decision")).toBeEnabled({ timeout: SLOW_ANSWER_MS * 2 });
  await expect(drawer.getByLabel("Notes")).toHaveValue("written on the phone");
  await button(drawer, "Confirm").click({ force: true });
  await expect(reviewForms(page)).toContainText("This call has a decision: confirmed.");
  expect(api.requestsTo(REVIEW)).toHaveLength(0);
  await button(drawer, "Change decision").click();
  await button(drawer, "Confirm").click();
  await expect.poll(() => api.requestsTo(REVIEW).length).toBe(1);
  expect(api.requestsTo(REVIEW)[0].body).toMatchObject({ review_label: "Veery", review_notes: "written on the phone" });
  undo();
});

test("a change made elsewhere joins an unsaved draft, and a clash is said", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  let drawer = await analyze(page);
  await labelField(drawer).fill("Song Sparrow");
  await button(drawer, "Close").click();
  reviewElsewhere(scene, {
    review_label: "Lawn mower", review_label_category: "machinery", review_notes: "written on the phone",
  });
  drawer = await analyze(page);
  await expect(drawer.getByLabel("Notes")).toHaveValue("written on the phone");
  await expect(labelField(drawer)).toHaveValue("Song Sparrow");
  // Label and category describe one thing: never "Song Sparrow (machinery)".
  await expect(drawer.getByLabel("Category")).toHaveValue("wildlife");
  await expect(reviewForms(page).getByRole("alert")).toContainText(
    "Label was also changed elsewhere, to “Lawn mower (machinery)”",
  );
  await button(drawer, "Change decision").click();
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Review saved");
  await expect(reviewForms(page).getByRole("alert")).toHaveCount(0);
  expect(api.requestsTo(REVIEW)[0].body).toMatchObject({
    review_label: "Song Sparrow", review_label_category: "wildlife", review_notes: "written on the phone",
  });
});

test("an older failed load does not block the loaded form", async ({ page, open, api }) => {
  await openRobinCalls(open);
  const undo = api.override(DETAIL, { status: 500, json: { detail: "slow failure" }, delayMs: 2000 });
  await button(await analyze(page), "Close").click();
  undo();
  const drawer = await analyze(page);
  await expect(labelField(drawer)).toHaveValue("American Robin");
  await page.waitForTimeout(2500); // The older answer has arrived.
  await expect(button(drawer, "Confirm")).toBeEnabled();
  await expect(reviewForms(page).getByRole("alert")).toHaveCount(0);
});

test("notes are limited, and a refusal does not repeat the input", async ({ page, open, api }) => {
  await openCallPage(open);
  await expect(page.getByLabel("Notes")).toHaveAttribute("maxlength", "4000");
  await page.getByLabel("Notes").fill("x".repeat(4000));
  await expect(reviewForms(page)).toContainText("Notes can have at most 4000 characters");
  api.override(REVIEW, ({ body }) => ({
    status: 422,
    json: { detail: [{ loc: ["body", "review_notes"], msg: "String is too long", input: body.review_notes }] },
  }));
  await button(page, "Confirm").click();
  await expect(reviewForms(page).getByRole("alert")).toHaveText(
    "Not saved: HTTP 422: review_notes: String is too long. What you entered is kept; try again.",
  );
});

test("a save from an open form does not overwrite a newer review", async ({ page, open, api, scene }) => {
  await openCallPage(open);
  await page.getByLabel("Category").fill("sparrow");
  reviewElsewhere(scene, { review_label: "Veery", review_label_category: "thrush", review_notes: "written while open" });
  await button(page, "Confirm").click();
  const alerts = reviewForms(page).getByRole("alert");
  await expect(alerts.first()).toContainText("Not saved: the review was changed elsewhere");
  await expect(alerts.last()).toContainText("Label was also changed elsewhere, to “Veery (thrush)”");
  await expect(labelField(page)).toHaveValue("American Robin");
  await expect(page.getByLabel("Category")).toHaveValue("sparrow");
  await expect(page.getByLabel("Notes")).toHaveValue("written while open");
  expect(findDetection(scene, "call-0")[0].review_label).toBe("Veery");

  await button(page, "Change decision").click();
  await button(page, "Confirm").click(); // Now knowingly.
  await expect(reviewForms(page)).toContainText("Stored: confirmed as American Robin (sparrow)");
  await expect(alerts).toHaveCount(0);
  expect(api.requestsTo(REVIEW)[1].body.review_notes).toBe("written while open");
});

/** The server stores the next review of call-0, but its answer is lost on the way. */
function loseNextAnswer(api, scene) {
  return api.override(REVIEW, ({ body }) => {
    const { expected_review_updated_ns: _expected, ...stored } = body;
    reviewElsewhere(scene, { ...stored, review_notes: body.review_notes.trim() });
    return { status: 502, body: "<html></html>", contentType: "text/html" };
  });
}

test("a save with a lost answer is found saved on reopening", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  let drawer = await analyze(page);
  await drawer.getByLabel("Notes").fill("mine ");
  loseNextAnswer(api, scene);
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Not saved: HTTP 502");
  await button(drawer, "Close").click();
  drawer = await analyze(page);
  await expect(button(drawer, "Change decision")).toBeEnabled();
  await expect(reviewForms(page)).toContainText("Stored: confirmed as American Robin (wildlife).");
  await expect(reviewForms(page)).not.toContainText(/Unsaved|Not saved|elsewhere/);
});

test("saving again after a lost answer meets only the own save", async ({ page, open, api, scene }) => {
  await openRobinCalls(open);
  const drawer = await analyze(page);
  await drawer.getByLabel("Notes").fill("mine");
  const undo = loseNextAnswer(api, scene);
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Not saved: HTTP 502");
  undo();
  await drawer.getByLabel("Notes").fill("mine and more");
  await button(drawer, "Confirm").click();
  await expect(reviewForms(page)).toContainText("Review saved");
  await expect(reviewForms(page)).not.toContainText("elsewhere");
  expect(findDetection(scene, "call-0")[0].review_notes).toBe("mine and more");
});
