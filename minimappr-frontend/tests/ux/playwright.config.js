const { defineConfig } = require("@playwright/test");

const BROWSER = process.env.UX_BROWSER || "chromium";
if (!["chromium", "firefox"].includes(BROWSER)) throw new Error(`UX_BROWSER is chromium or firefox, not ${BROWSER}`);

module.exports = defineConfig({
  testDir: __dirname,
  // Both browsers can run at once.
  outputDir: `../../test-results/ux${BROWSER === "chromium" ? "" : `-${BROWSER}`}`,
  timeout: 90_000,
  // Generous: several suites and builds share the machine.
  expect: { timeout: 25_000 },
  // Software WebGL is heavy; more pages at once only make each other time out.
  workers: 2,
  reporter: "line",
  use: { browserName: BROWSER, screenshot: "only-on-failure", trace: "retain-on-failure" },
});
