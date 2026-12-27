// The audio drawer lies over the page: what closes it, and where one is then.
const { expect, test } = require("./support/harness");
const { panelButton, showPanel, switcher } = require("./support/live-map-panels");
const { PHONE, analyze, row, show } = require("./support/phone-page");

test.use({ hasTouch: true, isMobile: true, viewport: PHONE });

test("Back closes the audio drawer and stays on the page", async ({ page, open }) => {
  test.slow();
  await open("/analysis/daily");
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: /Live/ }).tap();
  const drawer = await analyze(page);
  await page.goBack();
  await expect(drawer).toHaveCount(0);
  await expect(panelButton(page, "Birds & calls")).toHaveAttribute("aria-current", "true");
  // Closed by its own button, it leaves nothing behind in the history.
  await analyze(page);
  await drawer.getByRole("button", { name: /close/i }).first().tap();
  await expect(drawer).toHaveCount(0);
  await page.waitForTimeout(500);
  await page.goBack();
  await expect(page).toHaveURL(/\/analysis\/daily/);
});

test("after Expand one Back returns to the live map", async ({ page, open }) => {
  test.slow();
  await open("/cop");
  const drawer = await analyze(page);
  await drawer.getByRole("link", { name: "Full page" }).tap();
  await expect(page).not.toHaveURL(/\/cop/);
  await page.goBack();
  await expect(page).toHaveURL(/\/cop/);
  await expect(switcher(page)).toBeVisible();
});

const waysToClose = {
  Escape: (page) => page.keyboard.press("Escape"),
  Close: (page, drawer) => drawer.getByRole("button", { name: "Close", exact: true }).click(),
  "browser Back": (page) => page.goBack(),
};
for (const viewport of [PHONE, { width: 1440, height: 900 }]) {
  for (const [way, close] of Object.entries(waysToClose)) {
    test(`${way} returns the focus to the button that opened the drawer at ${viewport.width} px`, async ({ page, open }) => {
      await page.setViewportSize(viewport);
      await open("/cop");
      await showPanel(page, "Birds & calls");
      const call = row(page, "detection", "call-0");
      await call.locator("summary").first().click();
      const opener = call.getByRole("button", { name: "Open clip" });
      const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
      await opener.click();
      await expect(drawer).toBeFocused();
      await close(page, drawer);
      await expect(drawer).toHaveCount(0);
      await expect(opener).toBeFocused();

      await opener.click();
      await expect(drawer).toBeFocused();
      await call.evaluate((element) => { element.open = false; }); // The button is not there any more.
      await close(page, drawer);
      await expect(call.locator("summary").first()).toBeFocused();
    });
  }
}

test("the panel chosen over the open drawer keeps the focus", async ({ page, open }) => {
  await open("/cop");
  const drawer = await analyze(page);
  await show(page, "Alerts");
  await expect(drawer).toHaveCount(0);
  await expect(panelButton(page, "Alerts")).toBeFocused();
});
