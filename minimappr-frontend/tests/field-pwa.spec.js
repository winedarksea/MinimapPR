// Field PWA browser checks (W4-pwa), desktop Chromium via Playwright:
//   - offline after first load (service worker shell + cached model),
//   - mic capture from Chrome's fake device fed by a fixture WAV,
//   - Stage-1 (minimappr-core in wasm) triggers on the bird,
//   - BirdNET V3 FP16 (ONNX Runtime Web) labels it,
//   - two tabs join one relay session by code and exchange sealed messages
//     through a local `wrangler dev` relay,
//   - what is listed as a call, runs, received calls, and failed joins (F3).
// Prerequisites: `npm ci` here and in ../field-relay-worker,
// `python scripts/fetch_birdnet_v3.py` at the repo root,
// `trunk build --release --config Trunk.field.toml`.
// Run: npx playwright test tests/field-pwa.spec.js --reporter=line

const { test, expect } = require("@playwright/test");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { buildFakeCaptureFixture } = require("./field/build-fake-capture-fixture.cjs");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");

const RESULTS_DIRECTORY = path.resolve(__dirname, "../test-results");
const FAKE_CAPTURE_PATH = buildFakeCaptureFixture(path.join(RESULTS_DIRECTORY, "field-fake-capture.wav"));
const MEASUREMENTS_PATH = path.join(RESULTS_DIRECTORY, "field-pwa-measurements.json");
const MODEL_LOAD_TIMEOUT_MILLISECONDS = 120_000;
const CLASSIFICATION_TIMEOUT_MILLISECONDS = 90_000;
const RELAY_STEP_TIMEOUT_MILLISECONDS = 30_000;
const EXPECTED_FIXTURE_SPECIES = "American Robin";
const KILOBYTES_PER_MEGABYTE = 1024;
// Cold `wrangler dev` runs worker-build first (minutes on a busy machine).
const STACK_STARTUP_TIMEOUT_MILLISECONDS = 600_000;

test.setTimeout(300_000);
test.use({
  permissions: ["microphone"],
  launchOptions: {
    args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      `--use-file-for-fake-audio-capture=${FAKE_CAPTURE_PATH}`,
      "--autoplay-policy=no-user-gesture-required",
    ],
  },
});

let stack;
const measurements = {};

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  stack = await startLocalFieldStack();
});

test.afterAll(async () => {
  if (stack) stack.stop();
  fs.mkdirSync(RESULTS_DIRECTORY, { recursive: true });
  fs.writeFileSync(MEASUREMENTS_PATH, JSON.stringify(measurements, null, 2));
  console.log(`field PWA measurements: ${JSON.stringify(measurements, null, 2)}`);
});

async function waitForModelLoaded(page) {
  await expect(page.getByTestId("birdnet-status")).toContainText("Loaded", { timeout: MODEL_LOAD_TIMEOUT_MILLISECONDS });
  return page.evaluate(() => window.mmpFieldDiagnostics.birdnetLoad);
}

// Resident memory of every renderer process (macOS/Linux `ps`).
async function rendererResidentMegabytes(browser) {
  const session = await browser.newBrowserCDPSession();
  const { processInfo } = await session.send("SystemInfo.getProcessInfo");
  await session.detach();
  return processInfo
    .filter((process) => process.type === "renderer")
    .map((process) => {
      try {
        const kilobytes = Number(execFileSync("ps", ["-o", "rss=", "-p", String(process.id)], { encoding: "utf8" }).trim());
        return Math.round(kilobytes / KILOBYTES_PER_MEGABYTE);
      } catch (_exited) {
        return null;
      }
    })
    .filter((megabytes) => megabytes !== null);
}

test("app shell and model load offline after one online load", async ({ page, context }) => {
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  await page.goto(`${stack.pageOrigin}/`);
  await expect(page.getByRole("heading", { name: "MinimapPR Field" })).toBeVisible();
  const firstLoad = await waitForModelLoaded(page);
  measurements.firstLoad = firstLoad;
  await page.evaluate(() => navigator.serviceWorker.ready.then(() => true));
  const wasmBytes = await page.evaluate(() =>
    performance
      .getEntriesByType("resource")
      .filter((entry) => entry.name.endsWith("_bg.wasm"))
      .map((entry) => ({ name: entry.name.split("/").pop(), decodedBodySize: entry.decodedBodySize })),
  );
  measurements.appWasm = wasmBytes;

  await context.setOffline(true);
  await page.reload();
  await expect(page.getByRole("heading", { name: "MinimapPR Field" })).toBeVisible();
  const offlineLoad = await waitForModelLoaded(page);
  measurements.offlineLoad = offlineLoad;
  expect(offlineLoad.modelFromCache).toBe(true);
  expect(await page.evaluate(() => navigator.serviceWorker.controller !== null)).toBe(true);
  await context.setOffline(false);
  expect(pageErrors).toEqual([]);
});

test("fake mic -> Stage-1 trigger -> BirdNET labels the fixture bird", async ({ page, browser }) => {
  await page.goto(`${stack.pageOrigin}/`);
  await waitForModelLoaded(page);
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toContainText("Capturing at", { timeout: 15_000 });
  measurements.captureSettings = await page.evaluate(() => window.mmpFieldDiagnostics.captureSettings);

  await expect
    .poll(async () => Number(await page.getByTestId("stage1-trigger-count").textContent()), {
      timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS,
    })
    .toBeGreaterThan(0);
  measurements.stage1 = await page.evaluate(() => window.mmpFieldDiagnostics.stage1);

  await expect(page.getByTestId("latest-label")).toContainText(EXPECTED_FIXTURE_SPECIES, {
    timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS,
  });
  measurements.classification = await page.evaluate(() => window.mmpFieldDiagnostics.lastClassification);
  await expect(page.getByTestId("detection-feed")).toContainText(EXPECTED_FIXTURE_SPECIES);
  measurements.captureGaps = await page.evaluate(() => window.mmpFieldDiagnostics.captureGaps || { count: 0 });
  measurements.jsHeapUsedMegabytes = await page.evaluate(() =>
    performance.memory ? Math.round(performance.memory.usedJSHeapSize / (1024 * 1024)) : null,
  );
  measurements.rendererResidentMegabytes = await rendererResidentMegabytes(browser);
});

test("two tabs join one relay session by code and exchange sealed messages", async ({ context }) => {
  const hostPage = await context.newPage();
  const joinerPage = await context.newPage();
  await hostPage.goto(`${stack.pageOrigin}/`);
  await joinerPage.goto(`${stack.pageOrigin}/`);

  await hostPage.getByTestId("host-session").click();
  await expect(hostPage.getByTestId("join-code")).toHaveText(/^[A-Z0-9]{4}-\d{6}$/, { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(hostPage.getByTestId("relay-status")).toContainText("Connected as peer 1", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  const joinCode = await hostPage.getByTestId("join-code").textContent();

  await joinerPage.getByTestId("join-code-input").fill(joinCode);
  await joinerPage.getByTestId("join-session").click();
  await expect(joinerPage.getByTestId("session-key-state")).toHaveText("installed", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(hostPage.getByTestId("relay-log")).toContainText("joined by code", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });

  await joinerPage.getByTestId("send-heartbeat").click();
  await expect(hostPage.getByTestId("relay-log")).toContainText(/sealed from \d+: Heartbeat/, {
    timeout: RELAY_STEP_TIMEOUT_MILLISECONDS,
  });
  await hostPage.getByTestId("send-heartbeat").click();
  await expect(joinerPage.getByTestId("relay-log")).toContainText("sealed from 1: Heartbeat", {
    timeout: RELAY_STEP_TIMEOUT_MILLISECONDS,
  });
  await expect(hostPage.getByTestId("connection-badge")).toHaveText("Relay online");

  // A wrong secret must fail the PAKE without the relay learning the code.
  const wrongCodePage = await context.newPage();
  await wrongCodePage.goto(`${stack.pageOrigin}/`);
  const wrongSecret = joinCode.replace(/\d{6}$/, (secret) => String((Number(secret) + 1) % 1_000_000).padStart(6, "0"));
  await wrongCodePage.getByTestId("join-code-input").fill(wrongSecret);
  await wrongCodePage.getByTestId("join-session").click();
  await expect(wrongCodePage.getByTestId("relay-log")).toContainText("join failed", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(wrongCodePage.getByTestId("session-key-state")).toHaveText("none");
  measurements.relay = {
    hostSealedReceived: Number(await hostPage.getByTestId("sealed-received-count").textContent()),
    joinerSealedReceived: Number(await joinerPage.getByTestId("sealed-received-count").textContent()),
  };
});

// --- Results, runs and failures (F3). The classifier's answer is replaced so
// the scores are exact; capture, Stage-1, the label table and the relay are real.

const REPORTED_CLASS_INDEX = 100;
const RAW_GUESS_CLASS_INDEX = 200;
const SESSION_ENTRY_FAILURE_TIMEOUT_MILLISECONDS = 60_000;
const PHONE_VIEWPORT = { width: 390, height: 844 };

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

async function openLoadedPage(context) {
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await waitForModelLoaded(page);
  return page;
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

async function expectFailedJoin(page, reason) {
  const failure = page.getByTestId("session-failure");
  await expect(failure).toContainText(reason, { timeout: SESSION_ENTRY_FAILURE_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("retry-session")).toBeVisible();
  await expect(page.getByTestId("leave-session")).toBeVisible();
  await expect(page.getByTestId("session-key-state")).toHaveText("none");
  await expect(page.getByTestId("connection-badge")).toHaveText("Join failed");
}

const pageTop = async (locator) => (await locator.boundingBox()).y;

test("a 0.10 guess stays in Diagnostics; a 0.60 call leads the results with source and capture time", async ({ context }) => {
  const page = await openLoadedPage(context);
  await page.setViewportSize(PHONE_VIEWPORT);
  const guessName = await labelName(page, RAW_GUESS_CLASS_INDEX);
  const callName = await labelName(page, REPORTED_CLASS_INDEX);
  await answerEveryWindowWith(page, RAW_GUESS_CLASS_INDEX, 0.1);
  const startedAt = Date.now();
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("latest-label")).toContainText(guessName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("field-diagnostics").getByTestId("latest-label")).toHaveCount(1);
  await expect(page.getByTestId("field-results")).not.toContainText(guessName);

  await answerEveryWindowWith(page, REPORTED_CLASS_INDEX, 0.6);
  await expect(page.getByTestId("detection-feed")).toContainText(callName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("newest-result")).toContainText(callName);
  await expect(page.getByTestId("newest-result")).toContainText("ID score 60%");
  await expect(page.getByTestId("detection-feed")).toContainText("heard by this phone");
  const heardAt = Date.parse(await page.getByTestId("detection-feed").locator("time").first().getAttribute("datetime"));
  expect(heardAt).toBeGreaterThan(startedAt);
  expect(heardAt).toBeLessThan(Date.now());
  await expect(page.getByTestId("field-results")).not.toContainText(guessName);

  const resultsTop = await pageTop(page.getByTestId("field-results"));
  expect(resultsTop).toBeLessThan(await pageTop(page.getByTestId("field-diagnostics")));
  expect(resultsTop).toBeLessThan(PHONE_VIEWPORT.height);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(PHONE_VIEWPORT.width);
});

test("Stop then Start marks earlier results previous and starts a fresh newest result", async ({ context }) => {
  const page = await openLoadedPage(context);
  const callName = await labelName(page, REPORTED_CLASS_INDEX);
  await answerEveryWindowWith(page, REPORTED_CLASS_INDEX, 0.6);
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("newest-result")).toContainText(callName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await answerEveryWindowWith(page, RAW_GUESS_CLASS_INDEX, 0.1);
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toHaveText("Microphone off");
  await expect(page.getByTestId("newest-result")).toContainText("stopped");
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toContainText("Capturing at", { timeout: 15_000 });
  await expect(page.getByTestId("previous-results")).toContainText(callName);
  await expect(page.getByTestId("previous-results")).toContainText("previous");
  await expect(page.getByTestId("newest-result")).not.toContainText(callName);
  await expect(page.getByTestId("detection-feed")).not.toContainText(callName);
});

test("an answer that arrives after Stop and Start belongs to the previous run", async ({ context }) => {
  const page = await openLoadedPage(context);
  const callName = await labelName(page, REPORTED_CLASS_INDEX);
  await page.evaluate((index) => {
    window.mmpFieldBirdnet.classify = () =>
      new Promise((resolve) => {
        window.finishHeldInference = () =>
          resolve({ inferenceMilliseconds: 1, top: [{ classIndex: index, score: 0.6, ...window.mmpFieldBirdnet.labelFor(index), taxonGroup: "Aves" }] });
      });
  }, REPORTED_CLASS_INDEX);
  await page.getByTestId("mic-toggle").click();
  await page.waitForFunction(() => window.finishHeldInference, null, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toHaveText("Microphone off");
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toContainText("Capturing at", { timeout: 15_000 });
  await page.evaluate(() => window.finishHeldInference());
  await expect(page.getByTestId("previous-results")).toContainText(callName);
  await expect(page.getByTestId("newest-result")).not.toContainText(callName);
  await expect(page.getByTestId("latest-label")).not.toContainText(callName);
});

test("a peer's call is listed as received; malformed ones are only logged", async ({ context }) => {
  const hostPage = await openLoadedPage(context);
  const joinerPage = await openLoadedPage(context);
  const callName = await labelName(hostPage, REPORTED_CLASS_INDEX);
  const joinCode = await hostSession(hostPage);
  await expect(hostPage.getByTestId("group-coverage")).toContainText("0 peers");
  await typeCodeAndJoin(joinerPage, joinCode);
  await expect(joinerPage.getByTestId("session-key-state")).toHaveText("installed", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(hostPage.getByTestId("group-coverage")).toContainText("1 peer");
  await expect(joinerPage.getByTestId("group-coverage")).toContainText("the host only");

  await answerEveryWindowWith(joinerPage, REPORTED_CLASS_INDEX, 7.5);
  await joinerPage.getByTestId("mic-toggle").click();
  await expect(hostPage.getByTestId("relay-log")).toContainText("not shown", { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(hostPage.getByTestId("detection-feed").locator("li")).toHaveCount(0);

  await answerEveryWindowWith(joinerPage, REPORTED_CLASS_INDEX, 0.6);
  const received = hostPage.getByTestId("detection-feed").locator("li").first();
  await expect(received).toContainText(callName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(received).toContainText(/received from peer \d+/);
  await expect(received.locator("time")).toHaveText(/\d{2}:\d{2}:\d{2}/);
  await expect(hostPage.getByTestId("newest-result")).not.toContainText(callName);

  // Codes and keys stay out of the log and the diagnostics object.
  const [lookup, secret] = joinCode.split("-");
  for (const page of [hostPage, joinerPage]) {
    const exposed =
      (await page.getByTestId("relay-log").textContent()) + (await page.evaluate(() => JSON.stringify(window.mmpFieldDiagnostics)));
    expect(exposed).not.toContain(lookup);
    expect(exposed).not.toContain(secret);
  }
  await joinerPage.getByTestId("leave-session").click();
  await expect(joinerPage.getByTestId("connection-badge")).toHaveText("Solo");
  await expect(hostPage.getByTestId("group-coverage")).toContainText("0 peers", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
});

test("a refused code fails visibly; Retry with the corrected code joins; Leave returns to solo", async ({ context }) => {
  const hostPage = await openLoadedPage(context);
  const joinerPage = await openLoadedPage(context);
  const joinCode = await hostSession(hostPage);
  const wrongCode = joinCode.replace(/\d{6}$/, (secret) => String((Number(secret) + 1) % 1_000_000).padStart(6, "0"));
  await typeCodeAndJoin(joinerPage, wrongCode);
  await expectFailedJoin(joinerPage, "refused");
  await expect(joinerPage.getByTestId("join-code-input")).toHaveValue(wrongCode);
  await joinerPage.getByTestId("retry-session").click();
  await expectFailedJoin(joinerPage, "refused");

  await joinerPage.getByTestId("join-code-input").fill(joinCode);
  await joinerPage.getByTestId("retry-session").click();
  await expect(joinerPage.getByTestId("session-key-state")).toHaveText("installed", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(joinerPage.getByTestId("connection-badge")).toHaveText("Relay online");
  await expect(joinerPage.getByTestId("session-failure")).toHaveCount(0);

  await joinerPage.getByTestId("leave-session").click();
  await expect(joinerPage.getByTestId("connection-badge")).toHaveText("Solo");
  await expect(joinerPage.getByTestId("session-key-state")).toHaveText("none");
});

test("malformed code, relay down and a silent relay each end in a failed join", async ({ browser }) => {
  // Without a service worker, so request interception sees every request.
  const context = await browser.newContext({ serviceWorkers: "block" });
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await typeCodeAndJoin(page, "nonsense");
  await expectFailedJoin(page, "not a join code");
  await page.getByTestId("leave-session").click();
  await expect(page.getByTestId("connection-badge")).toHaveText("Solo");

  await typeCodeAndJoin(page, "ZZZZ-000000");
  await expectFailedJoin(page, "does not know this code");

  await page.route("**/v1/join", (route) => route.abort());
  await page.getByTestId("retry-session").click();
  await expectFailedJoin(page, "cannot be reached");

  await page.unroute("**/v1/join");
  await page.route("**/v1/join", () => {});
  await page.getByTestId("retry-session").click();
  await expect(page.getByTestId("connection-badge")).toHaveText("Joining");
  await expectFailedJoin(page, "did not answer");
  await context.close();
});

test("a join whose host is gone never says joined and times out", async ({ context }) => {
  const hostPage = await openLoadedPage(context);
  const joinCode = await hostSession(hostPage);
  await hostPage.close();
  const joinerPage = await context.newPage();
  await joinerPage.goto(`${stack.pageOrigin}/`);
  await typeCodeAndJoin(joinerPage, joinCode);
  await expect(joinerPage.getByTestId("relay-status")).toContainText("Waiting for the host", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(joinerPage.getByTestId("connection-badge")).toHaveText("Joining");
  await expect(joinerPage.getByTestId("relay-role")).not.toContainText(/joined/i);
  await expectFailedJoin(joinerPage, "host");
});

test("a missing model and a failing inference stay visible outside Diagnostics", async ({ browser }) => {
  const context = await browser.newContext({ serviceWorkers: "block", permissions: ["microphone"] });
  const page = await context.newPage();
  await page.route("**/*.onnx", (route) => route.fulfill({ status: 404, body: "gone" }));
  await page.goto(`${stack.pageOrigin}/`);
  const problem = page.getByTestId("identification-problem");
  await expect(problem).toContainText("Model unavailable", { timeout: MODEL_LOAD_TIMEOUT_MILLISECONDS });
  await expect(problem).toBeVisible();
  await expect(page.getByTestId("field-diagnostics").getByTestId("identification-problem")).toHaveCount(0);
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByTestId("capture-status")).toContainText("Capturing at", { timeout: 15_000 });
  await expect(problem).toBeVisible();

  await page.unroute("**/*.onnx");
  await page.getByTestId("retry-model").click();
  await waitForModelLoaded(page);
  await expect(problem).toHaveCount(0);

  await page.evaluate(() => {
    window.mmpFieldBirdnet.classify = async () => {
      throw new Error("out of memory");
    };
  });
  await expect(problem).toContainText("Inference failed", { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(problem).toBeVisible();
  await answerEveryWindowWith(page, RAW_GUESS_CLASS_INDEX, 0.1);
  await expect(problem).toHaveCount(0, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await context.close();
});
