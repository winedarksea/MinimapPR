// What the Field page tells the person holding the phone: other phones by a
// short name, "sounds" (the model reports more than birds), and problems of
// the session or the microphone where they are seen. Same prerequisites as
// field-pwa.spec.js.

const { test, expect } = require("@playwright/test");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");
const {
  CLASSIFICATION_TIMEOUT_MILLISECONDS,
  MODEL_LOAD_TIMEOUT_MILLISECONDS,
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  answerEveryWindowWith,
  fakeMicrophoneOptions,
  hostSession,
  labelName,
  openLoadedPage,
  sendHeartbeat,
  startMicrophone,
  stopMicrophone,
  typeCodeAndJoin,
  waitForModelLoaded,
  withWrongSecret,
} = require("./field/field-page-steps.cjs");

const REPORTED_CLASS_INDEX = 100;
const WRONG_CODES_BEFORE_A_CODE_IS_USED_UP = 5;
const ONE_HOUR_MILLISECONDS = 3_600_000;
// Above MICROPHONE_START_TIMEOUT_MILLISECONDS.
const MICROPHONE_GIVES_UP_MILLISECONDS = 45_000;
// Above RELAY_REFUSES_A_SOUND_WITHIN_MILLISECONDS.
const SOUND_PASSED_TIMEOUT_MILLISECONDS = 20_000;
const ONE_MINUTE_MILLISECONDS = 60_000;
// Time for the page to look at its clocks again.
const CLOCK_SETTLE_MILLISECONDS = 2_000;
// `minimappr_relay_wire::relay_frame`: version, then kind.
const RELAY_FRAME_KIND_OFFSET = 1;
const RELAY_FRAME_KIND_SEALED = 1;
const soon = { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS };

test.setTimeout(300_000);
test.use(fakeMicrophoneOptions("field-wording-fake-capture.wav"));

let stack;

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  stack = await startLocalFieldStack();
});

test.afterAll(() => {
  if (stack) stack.stop();
});

// Diagnostics is closed, so its text does not count.
async function expectPlainWords(page) {
  const main = page.locator("main");
  await expect(main).not.toContainText(/\bpeers?\b|\bcalls?\b|\bbirds?\b/i, { useInnerText: true });
  await expect(main).not.toContainText(/\d{7,}/, { useInnerText: true });
}

async function joinedPages(context) {
  const hostPage = await openLoadedPage(context, stack.pageOrigin);
  const joinerPage = await openLoadedPage(context, stack.pageOrigin);
  const joinCode = await hostSession(hostPage);
  await typeCodeAndJoin(joinerPage, joinCode);
  await expect(hostPage.getByTestId("group-coverage")).toContainText("1 phone has joined", soon);
  await expect(joinerPage.getByTestId("group-coverage")).toContainText("with the host only", soon);
  return { hostPage, joinerPage };
}

test("a received sound names the phone and its age, also on a host that does not listen", async ({ context }) => {
  const { hostPage, joinerPage } = await joinedPages(context);
  await expectPlainWords(hostPage);
  await expectPlainWords(joinerPage);
  const soundName = await labelName(hostPage, REPORTED_CLASS_INDEX);
  await answerEveryWindowWith(joinerPage, REPORTED_CLASS_INDEX, 0.6);
  await startMicrophone(joinerPage);
  const received = hostPage.getByTestId("detection-feed").locator("li").first();
  await expect(received).toContainText(soundName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await stopMicrophone(joinerPage);
  await expect(received).toContainText("received from phone 1");
  await expect(received).toContainText(/just now|\d+ s ago/);
  const newest = hostPage.getByTestId("newest-result");
  await expect(newest).toContainText("This phone is not listening");
  await expect(newest).toContainText("from other phones");
  await expectPlainWords(hostPage);
  await expectPlainWords(joinerPage);

  await answerEveryWindowWith(hostPage, REPORTED_CLASS_INDEX, 0.1);
  await startMicrophone(hostPage);
  await expectPlainWords(hostPage);
  // The rows from before Start are marked previous; a new one comes in now.
  await expect(newest).toContainText("No sound identified since Start");
  await startMicrophone(joinerPage);
  await expect(received).toContainText(soundName, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await expect(newest).toContainText("This phone has identified no sound since Start");
  await expect(newest).toContainText("from other phones");
});

test("a missing model speaks of phones and sounds", async ({ browser }) => {
  const context = await browser.newContext({ serviceWorkers: "block" });
  const page = await context.newPage();
  await page.route("**/*.onnx", (route) => route.fulfill({ status: 404, body: "gone" }));
  await page.goto(`${stack.pageOrigin}/`);
  await expect(page.getByTestId("identification-problem")).toContainText("Model unavailable", { timeout: MODEL_LOAD_TIMEOUT_MILLISECONDS });
  await expect(page.getByTestId("identification-problem")).toContainText("other phones");
  // The file name in the error is the model's own.
  const text = (await page.locator("main").innerText()).replace(/\S*\/models\/\S*/g, "");
  expect(text).not.toMatch(/\bpeers?\b|\bcalls?\b|\bbirds?\b/i);
  await context.close();
});

test("a clock set back after a sound is said plainly", async ({ context }) => {
  const page = await openLoadedPage(context, stack.pageOrigin);
  await answerEveryWindowWith(page, REPORTED_CLASS_INDEX, 0.6);
  await startMicrophone(page);
  const age = page.getByTestId("newest-age");
  await expect(age).toHaveText(/^Heard (just now|\d+ s ago)$/, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await stopMicrophone(page);
  await page.evaluate((offset) => {
    const browserNow = Date.now.bind(Date);
    Date.now = () => browserNow() - offset;
  }, ONE_HOUR_MILLISECONDS);
  await expect(age).toContainText("clock was set back", soon);
  await expect(age).not.toContainText("ahead");
});

test("a lost relay is explained at the top, and so is a sound the others did not get", async ({ context }) => {
  const { hostPage, joinerPage } = await joinedPages(context);
  const notice = joinerPage.getByTestId("session-notice");
  await expect(notice).toHaveCount(0);
  await hostPage.close();
  await expect(joinerPage.getByTestId("group-coverage")).toContainText("host is not connected", soon);
  await answerEveryWindowWith(joinerPage, REPORTED_CLASS_INDEX, 0.6);
  await startMicrophone(joinerPage);
  await expect(notice).toContainText("did not reach the other phones", { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  await stopMicrophone(joinerPage);

  await joinerPage.getByTestId("leave-session").click();
  await expect(notice).toHaveCount(0);
});

test("a relay that drops the connection is named next to the badge", async ({ browser }) => {
  const context = await browser.newContext({ serviceWorkers: "block" });
  await context.addInitScript(() => {
    const BrowserWebSocket = window.WebSocket;
    window.openedSockets = [];
    window.WebSocket = class extends BrowserWebSocket {
      constructor(address, protocols) {
        super(window.relayIsDown ? "ws://127.0.0.1:9/" : address, protocols);
        window.openedSockets.push(this);
      }
    };
  });
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await hostSession(page);
  await expect(page.getByTestId("session-notice")).toHaveCount(0);
  await page.evaluate(() => {
    window.relayIsDown = true;
    window.openedSockets[0].close();
  });
  const notice = page.getByTestId("session-notice");
  await expect(notice).toContainText("connection to the relay is lost", soon);
  const top = async (locator) => (await locator.boundingBox()).y;
  expect(await top(notice)).toBeLessThan(await top(page.getByTestId("mic-toggle")));
  await page.evaluate(() => {
    window.relayIsDown = false;
  });
  await expect(notice).toHaveCount(0, { timeout: 60_000 });
  await context.close();
});

test("a used-up join code is said at the top", async ({ context }) => {
  const hostPage = await openLoadedPage(context, stack.pageOrigin);
  const joinerPage = await openLoadedPage(context, stack.pageOrigin);
  const wrongCode = withWrongSecret(await hostSession(hostPage));
  for (let attempt = 1; attempt <= WRONG_CODES_BEFORE_A_CODE_IS_USED_UP; attempt += 1) {
    await typeCodeAndJoin(joinerPage, wrongCode);
    await expect(joinerPage.getByTestId("session-failure")).toContainText("refused", soon);
    await joinerPage.getByTestId("leave-session").click();
  }
  await expect(hostPage.getByTestId("session-notice")).toContainText("join code no longer works", soon);
  await hostPage.getByTestId("new-join-code").click();
  await expect(hostPage.getByTestId("session-notice")).toHaveCount(0, soon);
});

test("a microphone that never opens ends in a message, and the button works again", async ({ context }) => {
  await context.addInitScript(() => {
    const openMicrophone = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (constraints) => {
      if (window.microphoneAnswers) return openMicrophone(constraints);
      return new Promise((resolve) => {
        window.answerLate = async () => {
          window.lateStream = await openMicrophone(constraints);
          resolve(window.lateStream);
        };
      });
    };
  });
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  await page.getByTestId("mic-toggle").click();
  await expect(page.getByText("Starting the microphone")).toBeVisible();
  const failure = page.getByTestId("microphone-failure");
  await expect(failure).toContainText("did not open the microphone", { timeout: MICROPHONE_GIVES_UP_MILLISECONDS });
  await expect(failure).toContainText("permission");
  await expect(page.getByText("Starting the microphone")).toHaveCount(0);

  // An answer that comes after that must not leave the microphone open.
  await page.evaluate(() => window.answerLate());
  await expect.poll(() => page.evaluate(() => window.lateStream.getTracks().every((track) => track.readyState === "ended"))).toBe(true);
  await page.evaluate(() => {
    window.microphoneAnswers = true;
  });
  await startMicrophone(page);
  await expect(failure).toHaveCount(0);
});

// The relay's notice does not say which frame it dropped, only for whom.
test("a dropped heartbeat raises no alarm, a dropped sound does until later sounds pass", async ({ browser }) => {
  const context = await browser.newContext({ permissions: ["microphone"], serviceWorkers: "block" });
  const hostPage = await context.newPage();
  let refuseSealedFrames = true;
  let refusedCount = 0;
  await hostPage.routeWebSocket(/\/v1\//, (socket) => {
    const relay = socket.connectToServer();
    socket.onMessage((message) => {
      const isSealed = typeof message !== "string" && message[RELAY_FRAME_KIND_OFFSET] === RELAY_FRAME_KIND_SEALED;
      if (!isSealed || !refuseSealedFrames) {
        relay.send(message);
        return;
      }
      refusedCount += 1;
      const recipient = message.readUInt32LE(6);
      socket.send(JSON.stringify({ notice: "frame_rejected", reason: "recipient_not_connected", recipient_peer_id: recipient }));
    });
  });
  await hostPage.goto(`${stack.pageOrigin}/`);
  await waitForModelLoaded(hostPage);
  await hostSession(hostPage);
  const notice = hostPage.getByTestId("session-notice");
  await sendHeartbeat(hostPage);
  await expect(hostPage.getByTestId("relay-log")).toContainText("relay rejected a frame", soon);
  expect(refusedCount).toBe(1);
  await expect(notice).toHaveCount(0);

  await answerEveryWindowWith(hostPage, REPORTED_CLASS_INDEX, 0.6);
  await startMicrophone(hostPage);
  await expect(notice).toContainText("did not pass on everything", { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS });
  refuseSealedFrames = false;
  await expect(notice).toHaveCount(0, { timeout: CLASSIFICATION_TIMEOUT_MILLISECONDS + SOUND_PASSED_TIMEOUT_MILLISECONDS });
  await context.close();
});

// Tests move the page's two clocks; a phone's time of day may be wrong from
// the start, and `performance.now` may stand still while it sleeps.
async function pageWithMovableClocks(browser, timeOfDayErrorMilliseconds) {
  const context = await browser.newContext({ serviceWorkers: "block" });
  await context.addInitScript((error) => {
    window.clockShift = { timeOfDay: error, pageClock: 0 };
    const timeOfDay = Date.now.bind(Date);
    const pageClock = performance.now.bind(performance);
    Date.now = () => timeOfDay() + window.clockShift.timeOfDay;
    performance.now = () => pageClock() + window.clockShift.pageClock;
  }, timeOfDayErrorMilliseconds);
  const page = await context.newPage();
  await page.goto(`${stack.pageOrigin}/`);
  const pass = (minutes, { asleep }) =>
    page.evaluate(
      ([milliseconds, isAsleep]) => {
        window.clockShift.timeOfDay += milliseconds;
        if (!isAsleep) window.clockShift.pageClock += milliseconds;
      },
      [minutes * ONE_MINUTE_MILLISECONDS, asleep],
    );
  return { context, page, pass };
}

for (const [clock, minutesOff] of [["right", 0], ["14 minutes ahead", 14], ["an hour behind", -60]]) {
  test(`a join code runs out after its 15 minutes on a phone whose clock is ${clock}, and a new one takes its place`, async ({ browser }) => {
    const { context, page, pass } = await pageWithMovableClocks(browser, minutesOff * ONE_MINUTE_MILLISECONDS);
    const firstCode = await hostSession(page);
    const notice = page.getByTestId("session-notice");
    await pass(4, { asleep: false });
    await pass(9, { asleep: true });
    await page.waitForTimeout(CLOCK_SETTLE_MILLISECONDS);
    await expect(page.getByTestId("join-code")).toHaveText(firstCode);
    await expect(notice).toHaveCount(0);

    await pass(3, { asleep: true });
    await expect(notice).toContainText("join code has run out", soon);
    await expect(page.getByTestId("join-code")).toHaveText("");
    await expect(page.getByTestId("connection-badge")).toHaveText("Relay online");
    await page.getByTestId("new-join-code").click();
    await expect(page.getByTestId("join-code")).toHaveText(/^[A-Z0-9]{4}-\d{6}$/, soon);
    await expect(page.getByTestId("join-code")).not.toHaveText(firstCode);
    await page.waitForTimeout(CLOCK_SETTLE_MILLISECONDS);
    await expect(notice).toHaveCount(0);
    await context.close();
  });
}
