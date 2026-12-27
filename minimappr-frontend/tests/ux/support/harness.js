// `test` with the MinimapPR page, its data and its clock under the test's control. See the "UX
// harness" section of docs/ux_review_progress.md.
const path = require("node:path");
const { test: base, expect } = require("@playwright/test");
const { ApiDouble, answerBody } = require("./api-double");
const { actLikeAPersonsFirefox, hasSoundDevice } = require("./firefox");
const { LiveSocketDouble } = require("./live-socket");
const { MapProbe, installMapProbe } = require("./map-probe");
const { SCENE_NOW_MS, loadScene } = require("./scene");
const { startStaticServer } = require("./static-server");

const BUNDLE_DIRECTORY = path.resolve(
  process.env.UX_BUNDLE_DIR || path.join(__dirname, "..", "..", "..", "dist-check"),
);
const VIEWPORTS = {
  phone: { width: 390, height: 844 },
  tablet: { width: 768, height: 1024 },
  laptop: { width: 1440, height: 900 },
  desktop: { width: 1920, height: 1080 },
};
// Both draw WebGL in software: there is no graphics card behind them.
const LAUNCH_OPTIONS = {
  chromium: { args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  firefox: { firefoxUserPrefs: { "webgl.force-enabled": true } },
};
// The interop asks for these by design and draws a plain background without them.
const TILE_HOST = /(^|\.)tile\.openstreetmap\.org$/;

const test = base.extend({
  bundleServer: [
    async ({}, use) => {
      const server = await startStaticServer({ bundleDirectory: BUNDLE_DIRECTORY });
      await use(server);
      await server.close();
    },
    { scope: "worker" },
  ],
  baseURL: async ({ bundleServer }, use) => use(bundleServer.url),
  viewport: VIEWPORTS.laptop,
  timezoneId: "America/Chicago",
  locale: "en-US",
  launchOptions: [
    async ({ browserName }, use) => use(LAUNCH_OPTIONS[browserName]),
    { scope: "worker" },
  ],
  page: async ({ page, browserName, isMobile }, use) => {
    if (browserName === "firefox") actLikeAPersonsFirefox(page, { isMobile });
    await use(page);
  },
  soundDevice: [
    async ({ browser, browserName }, use) => use(browserName !== "firefox" || (await hasSoundDevice(browser))),
    { scope: "worker" },
  ],
  /** Raw touch events (a drag, a wide fingertip): `finger.send("Input.dispatchTouchEvent", …)`. */
  finger: async ({ page, context, browserName }, use, testInfo) => {
    testInfo.skip(browserName !== "chromium", "Playwright can send raw touch events only to Chromium");
    await use(await context.newCDPSession(page));
  },
  /** Ask for it in a test that needs a clip to sound. */
  sound: async ({ soundDevice }, use, testInfo) => {
    testInfo.skip(!soundDevice, "Firefox has no sound device here; run it through with_null_sound");
    await use();
  },

  scene: async ({}, use) => use(loadScene()),
  live: async ({}, use) => use(new LiveSocketDouble()),
  map: async ({ page }, use) => use(new MapProbe(page)),

  api: async ({ context, scene, live, bundleServer }, use, testInfo) => {
    const api = new ApiDouble(scene);
    await context.addInitScript(installMapProbe);
    await context.route("**/*", async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.origin !== bundleServer.url) {
        if (!TILE_HOST.test(url.hostname)) api.outsideRequests.push(request.url());
        return route.abort("blockedbyclient");
      }
      if (!url.pathname.startsWith("/api/") && !url.pathname.startsWith("/ws/")) return route.continue();
      const answer = await api.answer({
        method: request.method(), url: request.url(), bodyText: request.postData(),
      });
      // The page may have gone away during a delayed answer.
      return route
        .fulfill({
          status: answer.status ?? 200,
          contentType: answer.contentType ?? "application/json",
          body: answerBody(answer),
        })
        .catch(() => {});
    });
    await context.routeWebSocket(/.*/, (socket) => {
      const url = new URL(socket.url());
      if (url.host === new URL(bundleServer.url).host && url.pathname === "/ws/live") return live.accept(socket);
      api.unanswered.push(`WS ${socket.url()}`);
      return socket.close();
    });
    await use(api);
    // A known-fault test (`test.fail`) must still turn red here: its fault never excuses a request
    // the harness did not expect.
    if (api.unanswered.length || api.outsideRequests.length) testInfo.expectedStatus = "passed";
    expect(api.unanswered, "requests without an answer; add one with api.override()").toEqual([]);
    expect(api.outsideRequests, "requests to other hosts").toEqual([]);
  },

  /** `clock.set(ms)` / `clock.advance(ms)` move what the page takes for "now"; timers keep running. */
  clock: async ({ page }, use) => {
    let nowMs = SCENE_NOW_MS;
    const set = async (value) => {
      nowMs = value;
      await page.clock.setFixedTime(nowMs);
    };
    await set(nowMs);
    await use({ set, advance: (milliseconds) => set(nowMs + milliseconds), nowMs: () => nowMs });
  },

  /** Opens an address of the app with the scene in place. Uncaught page errors fail the test. */
  open: async ({ page, api, clock }, use) => {
    const pageErrors = [];
    page.on("pageerror", (error) => pageErrors.push(error.message));
    await use((address) => page.goto(address, { waitUntil: "domcontentloaded" }));
    expect(pageErrors, "uncaught errors in the page").toEqual([]);
  },
});

/** Runs `body(viewport)` in a describe block for each of the four checked sizes. */
function describeEachViewport(title, body) {
  for (const [name, viewport] of Object.entries(VIEWPORTS)) {
    test.describe(`${title} · ${name} ${viewport.width}px`, () => {
      test.use({ viewport });
      body({ name, ...viewport });
    });
  }
}

module.exports = { VIEWPORTS, describeEachViewport, expect, test };
