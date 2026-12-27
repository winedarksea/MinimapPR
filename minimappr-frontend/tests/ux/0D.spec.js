// Package 0D: a failed rule action in the alert list, and reloading a page whose name has a dot.
const { test, expect } = require("./support/harness");

const failedAlert = (page) => page.locator("article.alert-card", { hasText: "Point camera at Canada Goose" });

test("a failed action is open, is named as failed, and can be dismissed", async ({ page, open, api }) => {
  await open("/cop");
  await expect(failedAlert(page)).toBeVisible();
  await expect(failedAlert(page).getByText("action failed", { exact: true })).toHaveClass(/danger/);
  await expect(page.locator("article.alert-card")).toHaveCount(3);
  await expect(page.getByRole("region", { name: "Alerts", exact: true }).getByText("3 open", { exact: true })).toBeVisible();
  await expect(page.getByText(/escalate/i)).toHaveCount(0);

  await page.getByRole("button", { name: "Action failed", exact: true }).click();
  await expect(page.locator("article.alert-card")).toHaveCount(1);
  await failedAlert(page).getByRole("button", { name: "Dismiss", exact: true }).click();
  await expect(page.locator("article.alert-card")).toHaveCount(0);
  const [change] = api.requestsTo("PATCH /api/v1/alerts/:id");
  expect([change.params.id, change.query.get("status")]).toEqual(["alert-failed", "dismissed"]);
});

test("a label page with a dot in the name survives a reload", async ({ page, open, api, scene }) => {
  const detail = { ...scene.analytics_label_detail, label: "St. Vincent Amazon" };
  api.override("GET /api/v1/analytics/labels/:label", { json: detail });
  await open("/analysis/labels/St.%20Vincent%20Amazon");
  // Reloading while the bundle still compiles aborts it, which is an error of this test only.
  await expect(page.getByText("St. Vincent Amazon").first()).toBeVisible();
  await page.reload();
  await expect(page.getByText("St. Vincent Amazon").first()).toBeVisible();
});
