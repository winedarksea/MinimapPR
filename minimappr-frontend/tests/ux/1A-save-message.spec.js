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
