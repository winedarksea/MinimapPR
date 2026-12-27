// What the Field page looks like and says to somebody outdoors: the system's
// light or dark colours with readable contrast, how old the newest call is,
// and technical text in Diagnostics only. Same prerequisites as
// field-pwa.spec.js.

const { test, expect } = require("@playwright/test");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");
const {
  CLASSIFICATION_TIMEOUT_MILLISECONDS,
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  answerEveryWindowWith,
  fakeMicrophoneOptions,
  hostSession,
  labelName,
  openDiagnostics,
  openLoadedPage,
  startMicrophone,
  stopMicrophone,
  typeCodeAndJoin,
} = require("./field/field-page-steps.cjs");
const { textBelowContrast } = require("./field/text-contrast.cjs");

const PHONE_VIEWPORT = { width: 390, height: 844 };
const REPORTED_CLASS_INDEX = 100;
const MINIMUM_TEXT_CONTRAST = 4.5;
const LIGHT_BACKGROUND_MINIMUM_CHANNEL = 200;

test.setTimeout(300_000);
test.use(fakeMicrophoneOptions("field-appearance-fake-capture.wav"));

let stack;

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  stack = await startLocalFieldStack();
});

test.afterAll(() => {
  if (stack) stack.stop();
});

const backgroundChannels = (page) =>
  page.evaluate(() => getComputedStyle(document.body).backgroundColor.match(/\d+/g).slice(0, 3).map(Number));

for (const colorScheme of ["light", "dark"]) {
  test(`a phone set to ${colorScheme} gets a ${colorScheme} page with readable text in every state`, async ({ context }) => {
    const page = await openLoadedPage(context, stack.pageOrigin);
    await page.setViewportSize(PHONE_VIEWPORT);
    await page.emulateMedia({ colorScheme });
    const isLight = (channels) => channels.every((channel) => channel >= LIGHT_BACKGROUND_MINIMUM_CHANNEL);
    await expect.poll(async () => isLight(await backgroundChannels(page))).toBe(colorScheme === "light");
    const picture = (name) => page.screenshot({ path: test.info().outputPath(`${name}-${colorScheme}.png`), fullPage: true });
    const expectReadable = async () => expect(await textBelowContrast(page, MINIMUM_TEXT_CONTRAST)).toEqual([]);
    await expectReadable();
    await picture("solo");

    await answerEveryWindowWith(page, REPORTED_CLASS_INDEX, 0.6);
    await startMicrophone(page);
    const callName = await labelName(page, REPORTED_CLASS_INDEX);
    await expect(page.getByTestId("newest-result")).toContainText(callName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
    await picture("heard");
    await stopMicrophone(page);
    await startMicrophone(page);
    await expect(page.getByTestId("previous-results")).toBeVisible();
    await typeCodeAndJoin(page, "nonsense");
    await expect(page.getByTestId("session-failure")).toBeVisible();
    await openDiagnostics(page);
    await expectReadable();
    await picture("previous-failure-diagnostics");
  });
}

test("the newest call says how long ago it was heard, and the age moves on", async ({ context }) => {
  const page = await openLoadedPage(context, stack.pageOrigin);
  await answerEveryWindowWith(page, REPORTED_CLASS_INDEX, 0.6);
  await startMicrophone(page);
  const age = page.getByTestId("newest-age");
  await expect(age).toHaveText(/^Heard (just now|\d+ s ago)$/, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await stopMicrophone(page);
  const seconds = async () => Number((await age.textContent()).match(/\d+/)?.[0] ?? 0);
  const atStop = await seconds();
  await expect.poll(seconds, { timeout: 15_000 }).toBeGreaterThan(atStop + 1);
  // A screen reader hears the call once, not its age every second.
  await expect(age).toHaveAttribute("aria-live", "off");
});

test("technical text and the connection test are in Diagnostics, not in the way", async ({ context }) => {
  const page = await openLoadedPage(context, stack.pageOrigin);
  const diagnostics = page.getByTestId("field-diagnostics");
  const main = page.locator("main");
  const expectNothingTechnical = () => expect(main).not.toContainText(/\d+ Hz|\bpeers?\b/i, { useInnerText: true });

  await startMicrophone(page);
  await expect(diagnostics.getByTestId("capture-status")).toContainText("Capturing at");
  await expect(diagnostics.getByTestId("relay-peer-count")).toHaveText("0");
  await expectNothingTechnical();
  await expect(page.getByTestId("send-heartbeat")).toHaveCount(0);

  const joinCode = await hostSession(page);
  await expect(page.getByTestId("group-coverage")).toContainText("Nobody has joined");
  await expectNothingTechnical();
  await expect(diagnostics.getByTestId("send-heartbeat")).toBeHidden();
  await openDiagnostics(page);
  await expect(diagnostics.getByTestId("send-heartbeat")).toBeEnabled();

  const joinerPage = await openLoadedPage(context, stack.pageOrigin);
  await typeCodeAndJoin(joinerPage, joinCode);
  await expect(diagnostics.getByTestId("relay-peer-count")).toHaveText("1", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("group-coverage")).toContainText("1 phone has joined");
});

test("a microphone that does not start says so where the button is", async ({ context }) => {
  await context.addInitScript(() => {
    const openMicrophone = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (window.microphoneAllowed) return openMicrophone(constraints);
      throw new DOMException("Permission denied", "NotAllowedError");
    };
  });
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await page.getByTestId("mic-toggle").click();
  const failure = page.getByTestId("microphone-failure");
  await expect(failure).toBeVisible();
  await expect(failure).toContainText("Permission denied");
  await expect(page.getByTestId("mic-toggle")).toBeEnabled();
  await page.evaluate(() => {
    window.microphoneAllowed = true;
  });
  await page.getByTestId("mic-toggle").click();
  await expect(failure).toHaveCount(0);
});
