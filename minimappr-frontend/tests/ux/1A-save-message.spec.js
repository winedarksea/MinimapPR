// What became of a save: said where the person pressed, without moving what is under the finger.
const { expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");

const REVIEW = "PATCH /api/v1/detections/:id/review";
const LATER_NS = 1781103700000000000;
const SAVE_GIVEN_UP_WITHIN_MS = 25000;
const SIZES = [[390, 844], [390, 640], [844, 390], [768, 1024], [1280, 600], [1440, 900]];

const actionBar = (page) => page.getByRole("group", { name: "Decision" });
const button = (root, name) => root.getByRole("button", { name, exact: true });
const messageOf = (page) => page.locator(".review-save-message");

const PLACES = {
  "/review": (page, open) => open("/review?call=call-0"),
  "the page of a call": (page, open) => open("/audio/d/call-0"),
  "the drawer": async (page, open) => {
    await open("/analysis/labels/American%20Robin");
    await page.getByRole("button", { name: "Open clip" }).first().click();
  },
};

const FAILURES = {
  "refused by a newer review": ({ scene }) => {
    findDetection(scene, "call-0").forEach((call) => Object.assign(call, {
      review_state: "rejected", review_notes: "written elsewhere", review_updated_ns: LATER_NS,
    }));
    return "Not saved: the review was changed elsewhere";
  },
  "failed": ({ api }) => {
    api.override(REVIEW, () => ({ status: 503, json: { detail: "The database is busy" } }));
    return "Not saved: HTTP 503";
  },
};

/** The parts of the element that something else covers, or that lie outside the window. */
const hiddenPoints = (locator) => locator.evaluate((element) => {
  const { left, top, right, bottom, width, height } = element.getBoundingClientRect();
  const points = [[left + width / 2, top + 4], [left + width / 2, top + height / 2], [left + width / 2, bottom - 4], [left + 8, top + height / 2], [right - 8, top + height / 2]];
  return points.filter(([x, y]) => !element.contains(document.elementFromPoint(x, y))).map((point) => point.map(Math.round));
});

async function expectSeenWithoutMoving(page, text, pressed, before) {
  const alert = page.locator(".detection-review-card").getByRole("alert").filter({ hasText: text });
  await expect(alert).toBeVisible({ timeout: SAVE_GIVEN_UP_WITHIN_MS });
  await expect.poll(() => hiddenPoints(alert), "the message is in view").toEqual([]);
  await page.waitForTimeout(200);
  const after = await pressed.boundingBox();
  expect([after.x, after.y].map(Math.round), "the button stays under the finger").toEqual([before.x, before.y].map(Math.round));
  expect(await hiddenPoints(pressed), "the button is not covered").toEqual([]);
}

for (const [width, height] of SIZES) {
  test.describe(`${width}x${height}`, () => {
    test.use({ viewport: { width, height }, hasTouch: width < 1000 });
    for (const [place, reach] of Object.entries(PLACES)) {
      for (const [failure, arrange] of Object.entries(FAILURES)) {
        test(`${place}: a save that is ${failure}`, async ({ page, open, api, scene }) => {
          await reach(page, open);
          const reject = button(actionBar(page), "Reject");
          await expect(reject).toBeEnabled();
          await page.locator('.audio-meta:not(.detection-review-card)').getByText("Metadata").waitFor({ state: "attached" });
          const text = arrange({ api, scene });
          // At the lower edge, where a message below the buttons would not be seen.
          await reject.evaluate((element) => element.scrollIntoView({ block: "end" }));
          await page.waitForTimeout(300);
          const before = await reject.boundingBox();
          await page.mouse.click(before.x + before.width / 2, before.y + before.height / 2);
          await expectSeenWithoutMoving(page, text, reject, before);
        });
      }
    }
  });
}

test("a key pressed while the buttons are out of view still tells what became of it", async ({ page, open, api }) => {
  await page.setViewportSize({ width: 390, height: 540 });
  await PLACES["/review"](page, open);
  await expect(button(actionBar(page), "Confirm")).toBeEnabled();
  const text = FAILURES.failed({ api });
  await expect(actionBar(page)).not.toBeInViewport();
  await page.keyboard.press("c");
  const alert = messageOf(page).getByRole("alert");
  await expect(alert).toContainText(text);
  await expect.poll(() => hiddenPoints(alert)).toEqual([]);
});

test("the message can be closed; the form still says that nothing was saved", async ({ page, open, api }) => {
  await PLACES["the page of a call"](page, open);
  await expect(button(actionBar(page), "Confirm")).toBeEnabled();
  const text = FAILURES.failed({ api });
  await button(actionBar(page), "Confirm").click();
  await expect(messageOf(page)).toContainText(text);
  await button(messageOf(page), "Close message").click();
  await expect(messageOf(page)).toHaveCount(0);
  await expect(actionBar(page)).toBeFocused();
  await expect(page.locator(".detection-review-card")).toContainText(text);
  await button(actionBar(page), "Confirm").click();
  await expect(messageOf(page), "the next failure is told again").toContainText(text);
});

const yOf = async (locator) => Math.round((await locator.boundingBox()).y);
const storeRejection = (scene, updated_ns) => findDetection(scene, "call-0").forEach((call) => Object.assign(call, {
  review_state: "rejected", review_notes: `written at ${updated_ns}`, review_updated_ns: updated_ns,
}));

for (const [width, height] of [[1440, 900], [1280, 600], [390, 844]]) {
  for (const [place, reach] of Object.entries(PLACES)) {
    test(`${width}x${height}, ${place}: from the press to the closed message and a second try no button moves`, async ({ page, open, api, scene }) => {
      await page.setViewportSize({ width, height });
      storeRejection(scene, LATER_NS);
      await reach(page, open);
      await button(page, "Change decision").click();
      const undo = api.override(REVIEW, () => ({ status: 503, json: { detail: "The database is busy" } }));
      const reject = button(actionBar(page), "Reject");
      await expect(reject).toBeEnabled();
      await reject.evaluate((element) => element.scrollIntoView({ block: "end" }));
      await page.waitForTimeout(300);
      const before = await yOf(reject);
      const press = async () => {
        const box = await reject.boundingBox();
        await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
        await expect(messageOf(page)).toBeVisible();
        await page.waitForTimeout(200);
      };
      await press();
      expect(await yOf(reject), "after a failure").toBe(before);
      await button(messageOf(page), "Close message").click();
      await expect(messageOf(page)).toHaveCount(0);
      expect(await yOf(reject), "after closing").toBe(before);
      undo();
      storeRejection(scene, LATER_NS + 1e9);
      await press();
      await expect(messageOf(page)).toContainText("changed elsewhere");
      expect(await yOf(reject), "after a newer decision").toBe(before);
      await button(messageOf(page), "Close message").click();
      // The buttons are locked now, so what unlocks them may take their place in view.
      await expect.poll(() => hiddenPoints(button(page, "Change decision")), "“Change decision” is in view").toEqual([]);
      await button(page, "Change decision").click();
      await expect(button(page, "Change decision")).toHaveCount(0);
      await button(actionBar(page), "Confirm").click();
      await expect.poll(() => findDetection(scene, "call-0")[0].review_state).toBe("confirmed");
    });
  }
}

test("on a phone the message goes with the sticky buttons when the page is scrolled", async ({ page, open, api }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await PLACES["/review"](page, open);
  await expect(button(actionBar(page), "Confirm")).toBeEnabled();
  const text = FAILURES.failed({ api });
  const reviewPage = page.locator(".review-page");
  await reviewPage.evaluate((element) => element.scrollTo(0, element.scrollHeight));
  await page.keyboard.press("c");
  const alert = messageOf(page).getByRole("alert");
  await expect(alert).toContainText(text);
  let sticky = 0;
  for (let step = 0; step < 12; step += 1) {
    await reviewPage.evaluate((element) => element.scrollBy(0, -100));
    await page.waitForTimeout(60);
    if ((await hiddenPoints(button(actionBar(page), "Confirm"))).length > 0) continue;
    sticky += 1;
    expect(await hiddenPoints(alert), `step ${step}`).toEqual([]);
  }
  expect(sticky).toBeGreaterThan(5);
});

test("Escape closes the message alone, and the focus stays", async ({ page, open, api }) => {
  await PLACES["the drawer"](page, open);
  const confirm = button(actionBar(page), "Confirm");
  await expect(confirm).toBeEnabled();
  FAILURES.failed({ api });
  await confirm.focus();
  await page.keyboard.press("Enter");
  await expect(messageOf(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(messageOf(page)).toHaveCount(0);
  await expect(confirm).toBeFocused();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await expect(drawer).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(drawer).toHaveCount(0);
});

for (const [place, reach] of Object.entries(PLACES)) {
  test(`${place}: going back with Shift+Tab, what has the focus is never under the message`, async ({ page, open, api }) => {
    await page.setViewportSize({ width: 1280, height: 600 });
    await reach(page, open);
    const confirm = button(actionBar(page), "Confirm");
    await expect(confirm).toBeEnabled();
    FAILURES.failed({ api });
    await confirm.evaluate((element) => element.scrollIntoView({ block: "end" }));
    await confirm.focus();
    await page.keyboard.press("Enter");
    await expect(messageOf(page)).toBeVisible();
    await page.keyboard.press("Shift+Tab");
    await expect(button(messageOf(page), "Close message")).toBeFocused();
    for (let step = 0; step < 4; step += 1) {
      await page.keyboard.press("Shift+Tab");
      expect(await hiddenPoints(page.locator(":focus")), `step ${step}`).toEqual([]);
    }
  });
}

test("after the window is turned, the notice above the buttons is not cut off", async ({ page, open, api, scene }) => {
  await page.setViewportSize({ width: 844, height: 390 });
  storeRejection(scene, LATER_NS);
  await PLACES["/review"](page, open);
  await button(page, "Change decision").click();
  FAILURES.failed({ api });
  await button(actionBar(page), "Reject").click();
  await button(messageOf(page), "Close message").click();
  await page.setViewportSize({ width: 390, height: 844 });
  const gap = () => page.evaluate(() => {
    const [notice, bar] = [".detection-review-notices > *", ".detection-review-decision"]
      .map((selector) => document.querySelector(selector).getBoundingClientRect());
    const card = document.querySelector(".detection-review-notices").getBoundingClientRect();
    return Math.min(card.bottom - notice.bottom, bar.height);
  });
  await expect(page.locator(".detection-review-notices")).toContainText("This call has a decision: rejected.");
  await expect.poll(gap).toBeGreaterThanOrEqual(0);
  // Without the room of the other width.
  expect(await gap()).toBeLessThanOrEqual(1);
});

test("a clash that is gone leaves the unchanged notice of the decision above the buttons", async ({ page, open, api, scene }) => {
  await PLACES["/review"](page, open);
  const notes = page.getByRole("region", { name: "Call under review" }).getByLabel("Notes");
  await expect(button(actionBar(page), "Confirm")).toBeEnabled();
  await notes.fill("mine");
  storeRejection(scene, LATER_NS);
  await button(actionBar(page), "Confirm").click();
  await expect(messageOf(page)).toContainText("Notes was also changed elsewhere");
  // Opened again, both are told above the buttons from the start.
  await button(messageOf(page), "Next call").click();
  await page.getByRole("button", { name: "Go back to it" }).click();
  const above = page.locator(".detection-review-notices");
  await expect(above).toContainText("Notes was also changed elsewhere");
  await button(page, "Change decision").click();
  FAILURES.failed({ api });
  const reject = button(actionBar(page), "Reject");
  await reject.click();
  await button(messageOf(page), "Close message").click();
  const before = await yOf(reject);
  await notes.fill(`written at ${LATER_NS}`);
  await expect(above).not.toContainText("Notes was also changed elsewhere");
  await expect(above).toContainText("This call has a decision: rejected.");
  await expect(page.locator(".detection-review-below")).not.toContainText("This call has a decision");
  expect(await yOf(reject)).toBe(before);
});
