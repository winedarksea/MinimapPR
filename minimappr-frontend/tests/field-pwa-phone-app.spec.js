// The Field page in a session with the phone app, both ways round. The two do
// not exchange calls yet, and the page must say so. Same prerequisites as
// field-pwa.spec.js, and cargo.

const { test, expect } = require("@playwright/test");
const { startLocalFieldStack } = require("./field/local-field-stack.cjs");
const { buildPhoneAppStandIn, startPhoneApp } = require("./field/phone-app-stand-in.cjs");
const {
  RELAY_STEP_TIMEOUT_MILLISECONDS,
  STACK_STARTUP_TIMEOUT_MILLISECONDS,
  hostSession,
  openDiagnostics,
  sendHeartbeat,
  typeCodeAndJoin,
} = require("./field/field-page-steps.cjs");

const BROWSER_HOST_PEER_ID = 1;
// Long enough for the app to have joined a host that answers it.
const PHONE_APP_JOIN_MILLISECONDS = 5_000;
const soon = { timeout: RELAY_STEP_TIMEOUT_MILLISECONDS };

test.setTimeout(120_000);

let stack;
let phone;

test.beforeAll(async () => {
  test.setTimeout(STACK_STARTUP_TIMEOUT_MILLISECONDS);
  buildPhoneAppStandIn();
  stack = await startLocalFieldStack();
});

test.afterEach(() => {
  if (phone) phone.stop();
});

test.afterAll(() => {
  if (stack) stack.stop();
});

test("the page joins a session hosted by the phone app, whose peer id is its own", async ({ page }) => {
  phone = startPhoneApp(stack.relayOrigin, ["host"]);
  const [, code] = await phone.line(/JOIN_CODE (\S+)/, RELAY_STEP_TIMEOUT_MILLISECONDS);
  const [, hostPeerId] = await phone.line(/PEER_ID (\d+)/, RELAY_STEP_TIMEOUT_MILLISECONDS);
  expect(Number(hostPeerId)).not.toBe(BROWSER_HOST_PEER_ID);

  await page.goto(`${stack.pageOrigin}/`);
  await typeCodeAndJoin(page, code);
  await expect(page.getByTestId("session-key-state")).toHaveText("installed", soon);
  await phone.line(/ADMITTED \d+/, RELAY_STEP_TIMEOUT_MILLISECONDS);
  await expect(page.getByTestId("connection-badge")).toHaveText("Relay online");
  await expect(page.getByTestId("group-coverage")).toContainText("does not share identified sounds with the phone app");
  await expect(page.getByTestId("group-coverage")).toContainText("The host uses the phone app", soon);
  // And the app knows that a browser joined, so it does not wait for it.
  const [, browserPeerId] = await phone.line(/BROWSER (\d+)/, RELAY_STEP_TIMEOUT_MILLISECONDS);
  expect(Number(browserPeerId)).not.toBe(Number(hostPeerId));
  await sendHeartbeat(page);
  await expect(page.getByTestId("relay-log")).toContainText("sent sealed Heartbeat");

  phone.stop();
  await expect(page.getByTestId("group-coverage")).toContainText("host is not connected", soon);
});

test("a phone app that joins this page's session is not said to exchange calls", async ({ page }) => {
  await page.goto(`${stack.pageOrigin}/`);
  const code = await hostSession(page);
  phone = startPhoneApp(stack.relayOrigin, ["join", code]);
  await phone.line(/LINK_READY true/, RELAY_STEP_TIMEOUT_MILLISECONDS);
  const coverage = page.getByTestId("group-coverage");
  await expect(coverage).toContainText("1 phone has joined with the phone app", soon);
  await expect(coverage).toContainText("does not share identified sounds with the phone app");
  await expect(coverage).not.toContainText("You get");
  await openDiagnostics(page);
  await expect(page.getByTestId("relay-peer-count")).toHaveText("0");
  await page.waitForTimeout(PHONE_APP_JOIN_MILLISECONDS);
  await expect(page.getByTestId("relay-log")).not.toContainText("unknown kind");
  // The host's page has no answer for the app, so the app has to give up by itself.
  expect(phone.output()).not.toContain("JOINED_SESSION");
});
