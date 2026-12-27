// Steps and limits shared by the Chromium checks of the Field page.

const path = require("node:path");
const { expect } = require("@playwright/test");
const { buildFakeCaptureFixture } = require("./build-fake-capture-fixture.cjs");

const RESULTS_DIRECTORY = path.resolve(__dirname, "../../test-results");
const MODEL_LOAD_TIMEOUT_MILLISECONDS = 120_000;
const CLASSIFICATION_TIMEOUT_MILLISECONDS = 90_000;
const RELAY_STEP_TIMEOUT_MILLISECONDS = 30_000;
const CAPTURE_START_TIMEOUT_MILLISECONDS = 15_000;
// Cold `wrangler dev` runs worker-build first (minutes on a busy machine).
const STACK_STARTUP_TIMEOUT_MILLISECONDS = 600_000;

function fakeMicrophoneOptions(fixtureFileName) {
  const capturePath = buildFakeCaptureFixture(path.join(RESULTS_DIRECTORY, fixtureFileName));
  return {
    permissions: ["microphone"],
    launchOptions: {
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        `--use-file-for-fake-audio-capture=${capturePath}`,
        "--autoplay-policy=no-user-gesture-required",
      ],
    },
  };
}

async function waitForModelLoaded(page) {
  await expect(page.getByTestId("birdnet-status")).toContainText("Loaded", { timeout: MODEL_LOAD_TIMEOUT_MILLISECONDS });
  return page.evaluate(() => window.mmpFieldDiagnostics.birdnetLoad);
}

async function openLoadedPage(context, pageOrigin) {
  const page = await context.newPage();
  await page.goto(`${pageOrigin}/`);
  await waitForModelLoaded(page);
  return page;
}

// Replaces only the classifier's answer, so the scores are exact.
async function answerEveryWindowWith(page, classIndex, score) {
  await page.evaluate(
    ([index, value]) => {
      window.mmpFieldBirdnet.classify = async () => ({
        inferenceMilliseconds: 1,
        top: [{ classIndex: index, score: value, ...window.mmpFieldBirdnet.labelFor(index), taxonGroup: "Aves" }],
      });
    },
    [classIndex, score],
  );
}

const labelName = (page, classIndex) => page.evaluate((index) => window.mmpFieldBirdnet.labelFor(index).commonName, classIndex);

async function startMicrophone(page) {
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toContainText("Capturing at", { timeout: CAPTURE_START_TIMEOUT_MILLISECONDS });
}

async function stopMicrophone(page) {
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toHaveText("Microphone off");
}

async function hostSession(page) {
  await page.getByTestId("host-session").click();
  await expect(page.getByTestId("join-code")).toHaveText(/^[A-Z0-9]{4}-\d{6}$/, { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("relay-status")).toContainText("Connected as peer 1", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  return page.getByTestId("join-code").textContent();
}

async function typeCodeAndJoin(page, code) {
  await page.getByTestId("join-code-input").fill(code);
  await page.getByTestId("join-session").click();
}

async function openDiagnostics(page) {
  const diagnostics = page.getByTestId("field-diagnostics");
  if (!(await diagnostics.evaluate((details) => details.open))) await diagnostics.locator("summary").click();
}

async function sendHeartbeat(page) {
  await openDiagnostics(page);
  await page.getByTestId("send-heartbeat").click();
}

const withWrongSecret = (joinCode) =>
  joinCode.replace(/\d{6}$/, (secret) => String((Number(secret) + 1) % 1_000_000).padStart(6, "0"));

module.exports = {
  CLASSIFICATION_TIMEOUT_MILLISECONDS,
  MODEL_LOAD_TIMEOUT_MILLISECONDS,
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  RESULTS_DIRECTORY,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  answerEveryWindowWith,
  fakeMicrophoneOptions,
  hostSession,
  labelName,
  openDiagnostics,
  openLoadedPage,
  sendHeartbeat,
  startMicrophone,
  stopMicrophone,
  typeCodeAndJoin,
  waitForModelLoaded,
  withWrongSecret,
};
