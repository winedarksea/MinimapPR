// The Field page in Firefox: the model loads although Firefox asks the person
// about persistent storage and gets no answer, and a session opens. Same
// prerequisites as field-pwa.spec.js, and `npx playwright install firefox`.

const { test, expect, firefox } = require("@playwright/test");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");
const {
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  hostSession,
  typeCodeAndJoin,
  waitForModelLoaded,
} = require("./field/field-page-steps.cjs");

const MODEL_INPUT_SAMPLES = 96_000;

test.setTimeout(300_000);

let stack;
let browser;

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  stack = await startLocalFieldStack();
  browser = await firefox.launch();
});

test.afterAll(async () => {
  if (browser) await browser.close();
  if (stack) stack.stop();
});

test("Firefox: the model loads and runs with the storage question unanswered", async () => {
  const context = await browser.newContext();
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  const report = await waitForModelLoaded(page);
  expect(report.storagePersisted).toBeNull();
  const answer = await page.evaluate((count) => window.mmpFieldBirdnet.classify(new Float32Array(count), 1), MODEL_INPUT_SAMPLES);
  expect(answer.top).toHaveLength(1);
  // The second visit takes the model from the cache.
  await page.reload();
  expect((await waitForModelLoaded(page)).modelFromCache).toBe(true);
  await context.close();
});

test("Firefox: two pages share a session", async () => {
  const context = await browser.newContext();
  const hostPage = await context.newPage();
  const joinerPage = await context.newPage();
  for (const page of [hostPage, joinerPage]) await page.goto(`${stack.pageOrigin}/`);
  await typeCodeAndJoin(joinerPage, await hostSession(hostPage));
  const soon = { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS };
  await expect(joinerPage.getByTestId("group-coverage")).toContainText("with the host only", soon);
  await expect(hostPage.getByTestId("group-coverage")).toContainText("You get the sounds it identifies, and it gets yours", soon);
  await context.close();
});
