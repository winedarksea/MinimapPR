const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: __dirname,
  outputDir: "../../test-results/ux",
  timeout: 45_000,
  expect: { timeout: 10_000 },
  // Software WebGL is heavy; more pages at once only make each other time out.
  workers: 2,
  reporter: "line",
  use: { screenshot: "only-on-failure", trace: "retain-on-failure" },
});
