// What browsers draw in their own way when the styles leave it open.
const { expect, test } = require("./support/harness");

const token = (page, name) => page.evaluate((property) => {
  const probe = document.body.appendChild(document.createElement("i"));
  probe.style.color = `var(${property})`;
  const { color } = getComputedStyle(probe);
  probe.remove();
  return color;
}, name);

for (const theme of ["dark", "light"]) {
  test(`links have the colour of the theme, not of the browser · ${theme}`, async ({ page, open }) => {
    await page.addInitScript((name) => localStorage.setItem("mmp.theme", name), theme);
    await open("/analysis/labels");
    const link = page.getByRole("link", { name: "American Robin", exact: true });
    await expect(link).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await expect(link).toHaveCSS("color", await token(page, "--md-sys-color-primary"));
  });
}

test("a scrollbar is drawn in the colours of the theme", async ({ page, open, browserName }) => {
  test.skip(browserName !== "firefox", "Chromium takes ::-webkit-scrollbar, which a computed style does not show");
  await open("/review");
  const queue = page.getByRole("button", { name: /American Robin/ }).first();
  await expect(queue).toBeVisible();
  await expect(queue).toHaveCSS("scrollbar-color", `${await token(page, "--md-sys-color-outline-variant")} rgba(0, 0, 0, 0)`);
});
