// Field page checks for what happens after something went wrong: a model that
// still does not load, a failed inference across runs, a used-up join code,
// and relay secrets in the browser console. Same prerequisites as
// field-pwa.spec.js.

const { test, expect } = require("@playwright/test");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");
const {
  CLASSIFICATION_TIMEOUT_MILLISECONDS,
  MODEL_LOAD_TIMEOUT_MILLISECONDS,
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  fakeMicrophoneOptions,
  hostSession,
  openLoadedPage,
  startMicrophone,
  stopMicrophone,
  typeCodeAndJoin,
  waitForModelLoaded,
  withWrongSecret,
} = require("./field/field-page-steps.cjs");

const WRONG_CODES_BEFORE_A_CODE_IS_USED_UP = 5;
// Above MODEL_LOAD_IS_SLOW_AFTER_MILLISECONDS plus one check of it.
const SLOW_LOAD_NOTICE_TIMEOUT_MILLISECONDS = 60_000;
// `minimappr_relay_wire::relay_frame`: version, then kind.
const RELAY_FRAME_KIND_OFFSET = 1;
const RELAY_FRAME_KIND_SEALED = 1;
// Longer than PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS.
const ANNOUNCEMENTS_SETTLE_MILLISECONDS = 7_000;
const REFUSED_ROLE_TOKEN = "feedfacefeedfacefeedfacefeedface";

test.setTimeout(300_000);
test.use(fakeMicrophoneOptions("field-recovery-fake-capture.wav"));

let stack;

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  stack = await startLocalFieldStack();
});

test.afterAll(() => {
  if (stack) stack.stop();
});

test("the missing-model banner stays while the model loads again, and goes only on success", async ({ browser }) => {
  // Without a service worker, so request interception sees every request.
  const context = await browser.newContext({ serviceWorkers: "block" });
  const page = await context.newPage();
  await page.route("**/*.onnx", (route) => route.fulfill({ status: 404, body: "gone" }));
  await page.goto(`${stack.pageOrigin}/`);
  const problem = page.getByTestId("identification-problem");
  await expect(problem).toContainText("Model unavailable", { timeout: MODEL_LOAD_TIMEOUT_MILLISECONDS });

  let answerHeldRequest;
  await page.unroute("**/*.onnx");
  await page.route("**/*.onnx", (route) => {
    answerHeldRequest = (answer) => answer(route);
  });
  await page.getByTestId("retry-model").click();
  await expect.poll(() => Boolean(answerHeldRequest)).toBe(true);
  await expect(problem).toContainText("Model unavailable");
  await expect(page.getByTestId("retry-model")).toBeDisabled();
  await answerHeldRequest((route) => route.fulfill({ status: 404, body: "gone" }));
  await expect(page.getByTestId("retry-model")).toBeEnabled();
  await expect(problem).toContainText("Model unavailable");

  await page.unroute("**/*.onnx");
  await page.getByTestId("retry-model").click();
  await waitForModelLoaded(page);
  await expect(problem).toHaveCount(0);
  await context.close();
});

test("a load that takes unusually long says so, and what it is still doing", async ({ browser }) => {
  const context = await browser.newContext({ serviceWorkers: "block" });
  const page = await context.newPage();
  let releaseHeldModel;
  await page.route("**/*.onnx", (route) => {
    releaseHeldModel = () => route.continue();
  });
  await page.goto(`${stack.pageOrigin}/`);
  const notice = page.getByTestId("slow-model-load");
  await expect.poll(() => Boolean(releaseHeldModel)).toBe(true);
  await expect(notice).toHaveCount(0);
  await expect(notice).toContainText("still downloading", { timeout: SLOW_LOAD_NOTICE_TIMEOUT_MILLISECONDS });
  await expect(notice).toContainText("cannot identify sounds");
  await releaseHeldModel();
  await waitForModelLoaded(page);
  await expect(notice).toHaveCount(0);
  await context.close();
});

test("a failed inference belongs to its own listening run", async ({ context }) => {
  const page = await openLoadedPage(context, stack.pageOrigin);
  const problem = page.getByTestId("identification-problem");
  const holdEveryWindow = () =>
    page.evaluate(() => {
      window.failHeldInference = null;
      window.mmpFieldBirdnet.classify = () =>
        new Promise((_resolve, reject) => {
          window.failHeldInference = () => reject(new Error("out of memory"));
        });
    });
  const failHeldInference = async () => {
    await page.waitForFunction(() => window.failHeldInference, null, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
    await page.evaluate(() => window.failHeldInference());
  };

  await holdEveryWindow();
  await startMicrophone(page);
  await failHeldInference();
  await expect(problem).toContainText("Inference failed");
  await stopMicrophone(page);
  await expect(problem).toHaveCount(0);

  await holdEveryWindow();
  await startMicrophone(page);
  await expect(problem).toHaveCount(0);
  await page.waitForFunction(() => window.failHeldInference, null, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await stopMicrophone(page);
  await startMicrophone(page);
  await failHeldInference();
  // The classifier takes the new run's window only after the old one ended.
  await page.evaluate(() => {
    window.failHeldInference = null;
  });
  await page.waitForFunction(() => window.failHeldInference, null, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(problem).toHaveCount(0);
});

test("a join code used up by wrong tries is withdrawn, and a new one works", async ({ context }) => {
  const hostPage = await openLoadedPage(context, stack.pageOrigin);
  const joinerPage = await openLoadedPage(context, stack.pageOrigin);
  const usedUpCode = await hostSession(hostPage);
  for (let attempt = 1; attempt <= WRONG_CODES_BEFORE_A_CODE_IS_USED_UP; attempt += 1) {
    await expect(hostPage.getByTestId("join-code")).toHaveText(usedUpCode);
    await typeCodeAndJoin(joinerPage, withWrongSecret(usedUpCode));
    await expect(joinerPage.getByTestId("session-failure")).toContainText("refused", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
    await joinerPage.getByTestId("leave-session").click();
  }
  await expect(hostPage.getByTestId("join-code-used-up")).toContainText("no longer works");
  await expect(hostPage.getByTestId("join-code")).toHaveText("");
  await expect(hostPage.getByTestId("connection-badge")).toHaveText("Relay online");

  await hostPage.getByTestId("new-join-code").click();
  await expect(hostPage.getByTestId("join-code")).toHaveText(/^[A-Z0-9]{4}-\d{6}$/, { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  await expect(hostPage.getByTestId("join-code-used-up")).toHaveCount(0);
  const newCode = await hostPage.getByTestId("join-code").textContent();
  expect(newCode).not.toBe(usedUpCode);

  await typeCodeAndJoin(joinerPage, usedUpCode);
  await expect(joinerPage.getByTestId("session-failure")).toContainText("does not know this code", {
    timeout: RELAY_STEP_TIMEOUT_MILLISECONDS,
  });
  await joinerPage.getByTestId("join-code-input").fill(newCode);
  await joinerPage.getByTestId("retry-session").click();
  await expect(joinerPage.getByTestId("session-key-state")).toHaveText("installed", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
});

test("relay tokens stay out of the console and out of the address, also after a reconnect", async ({ browser }) => {
  const context = await browser.newContext({ serviceWorkers: "block" });
  await context.addInitScript(() => {
    window.openedSockets = [];
    const BrowserWebSocket = window.WebSocket;
    window.WebSocket = class extends BrowserWebSocket {
      constructor(...parameters) {
        super(...parameters);
        window.openedSockets.push(this);
      }
    };
  });
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await hostSession(page);
  await page.evaluate(() => window.openedSockets[0].close());
  await expect.poll(() => page.evaluate(() => window.openedSockets.length), { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS }).toBe(2);
  // The relay takes peer 1 back only with the resume token.
  await expect(page.getByTestId("connection-badge")).toHaveText("Relay online", { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS });
  const addresses = await page.evaluate(() => window.openedSockets.map((socket) => socket.url));
  for (const address of addresses) expect([...new URL(address).searchParams.keys()]).toEqual(["peer"]);
  await page.getByTestId("leave-session").click();

  // A refused token makes the browser itself print the address.
  const consoleLines = [];
  page.on("console", (message) => consoleLines.push(message.text()));
  await page.route("**/v1/sessions", async (route) => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: { ...(await answer.json()), host_token: REFUSED_ROLE_TOKEN } });
  });
  await page.getByTestId("host-session").click();
  await expect.poll(() => consoleLines.join("\n"), { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS }).toContain("WebSocket connection to");
  expect(consoleLines.join("\n")).not.toContain(REFUSED_ROLE_TOKEN);
  await context.close();
});

// The two pages tell each other what they are, once each: here the host's
// word is lost, and the joiner must not go on taking it for the phone app.
test("a joiner learns that its host is this page although the host's first message was lost", async ({ context }) => {
  const host = await context.newPage();
  await host.goto(`${stack.pageOrigin}/`);
  const joiner = await context.newPage();
  let sealedMessagesLost = 0;
  let sealedMessagesPassed = 0;
  await joiner.routeWebSocket(/\/v1\//, (socket) => {
    const relay = socket.connectToServer();
    relay.onMessage((message) => {
      const isSealed = typeof message !== "string" && message[RELAY_FRAME_KIND_OFFSET] === RELAY_FRAME_KIND_SEALED;
      if (isSealed && sealedMessagesLost === 0) {
        sealedMessagesLost += 1;
        return;
      }
      if (isSealed) sealedMessagesPassed += 1;
      socket.send(message);
    });
  });
  await joiner.goto(`${stack.pageOrigin}/`);
  await typeCodeAndJoin(joiner, await hostSession(host));
  await expect.poll(() => sealedMessagesLost, { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS }).toBe(1);
  await expect(joiner.getByTestId("group-coverage")).toContainText("You share identified sounds with the host", {
    timeout: RELAY_STEP_TIMEOUT_MILLISECONDS,
  });
  // They have said it; neither goes on answering the other.
  await joiner.waitForTimeout(ANNOUNCEMENTS_SETTLE_MILLISECONDS);
  expect(sealedMessagesPassed).toBe(1);
});
