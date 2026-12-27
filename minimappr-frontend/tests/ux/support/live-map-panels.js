// On a phone one panel of the live map shows at a time; a wider window shows them all.
const { expect } = require("@playwright/test");

const switcher = (page) => page.getByRole("navigation", { name: "Live map panels" });
/** `name`: "Map", "Birds & calls", "Alerts" (which goes on with their number) or "Nodes". */
const panelButton = (page, name) => switcher(page).getByRole("button", { name: new RegExp(`^${name}`) });

/** Brings the panel into view, where that is needed. */
async function showPanel(page, name) {
  await expect(page.locator(".panel-switcher")).toBeAttached();
  if (!(await switcher(page).isVisible())) return;
  await panelButton(page, name).click();
  await expect(panelButton(page, name)).toHaveAttribute("aria-current", "true");
}

module.exports = { panelButton, showPanel, switcher };
