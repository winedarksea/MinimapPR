const { test, expect } = require("@playwright/test");

const baseUrl = process.env.MINIMAPPR_FRONTEND_URL || "http://127.0.0.1:18080";

test.use({
  launchOptions: {
    args: ["--use-gl=swiftshader"],
  },
});

test("COP workspace renders full-bleed map chrome", async ({ page }) => {
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));

  await page.goto(`${baseUrl}/cop`, { waitUntil: "domcontentloaded" });

  await expect(page.locator(".cop-workspace")).toBeVisible();
  await expect(page.locator("#mmp-map")).toBeVisible();
  await expect(page.locator("#mmp-map canvas").first()).toBeVisible();
  await expect(page.locator(".workspace-dock-left")).toBeVisible();
  await expect(page.locator(".workspace-dock-right")).toBeVisible();
  await expect(page.locator(".workspace-status-ribbon")).toBeVisible();
  await expect(page.getByRole("button", { name: "Map layers" })).toBeVisible();
  await page.getByRole("button", { name: "Map layers" }).click();
  await expect(page.locator(".workspace-map-controls")).toBeVisible();
  await expect(page.locator(".system-strip")).toHaveCount(0);

  const expectedLayerIds = [
    "nodes",
    "tracks",
    "detections",
    "omni",
    "zones",
    "overlays",
    "acoustic",
  ];
  for (const layerId of expectedLayerIds) {
    await expect(page.locator(`[data-layer-id="${layerId}"]`)).toBeVisible();
  }

  const primaryNavigation = page.getByRole("navigation", { name: "Primary" });
  for (let routeCycle = 0; routeCycle < 2; routeCycle += 1) {
    await primaryNavigation.getByRole("link", { name: "Analysis" }).click();
    await expect(page).toHaveURL(/\/analysis(\?|$)/);
    await expect(page.locator(".subnav")).toBeVisible();
    await expect(page.locator("#mmp-map-parking-lot > [data-mmp-original-map-id]")).toHaveCount(1);

    await primaryNavigation.getByRole("link", { name: "Live map" }).click();
    await expect(page).toHaveURL(/\/cop$/);
    await expect(page.locator("#mmp-map")).toBeVisible();
    await expect(page.locator("#mmp-map canvas")).toHaveCount(1);
    await expect(page.locator("#mmp-map canvas").first()).toBeVisible();
    await expect(page.locator("#mmp-map-parking-lot > [data-mmp-original-map-id]")).toHaveCount(0);
  }

  expect(pageErrors).toEqual([]);
});

test("Nodes settings opens node table and add-node wizard", async ({ page }) => {
  await page.goto(`${baseUrl}/settings/nodes`, { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Nodes" })).toBeVisible();
  // Either the node table or the empty state renders depending on seeded data.
  await expect(page.locator(".nodes-page")).toBeVisible();
  await page.getByRole("button", { name: /Add Node/ }).click();
  await expect(page.locator(".node-wizard")).toBeVisible();
  await expect(page.getByRole("button", { name: "Audio / Sensor" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Camera / PTZ" })).toBeVisible();
  // Scan & Pair is a disabled placeholder card.
  await expect(page.locator(".node-wizard-card.is-disabled")).toHaveAttribute(
    "aria-disabled",
    "true",
  );
});

test("transcript review displays the complete persisted text", async ({ page }) => {
  const fullTranscript = "This is the complete transcript, including the words that do not fit in the COP preview.";
  await page.route("**/api/v1/transcripts/txt-review-ui", async (route) => {
    await route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        id: "txt-review-ui",
        node_id: "node-a",
        sensor_id: "node-a:ch0",
        start_ns: 1700000000000000000,
        end_ns: 1700000005000000000,
        text: fullTranscript,
        model: "moonshine",
        trigger_confidence: 0.92,
        detection_id: null,
        created_ns: 1700000006000000000,
      }),
    });
  });

  await page.goto(`${baseUrl}/audio/t/txt-review-ui`, { waitUntil: "domcontentloaded" });

  await expect(page.locator(".transcript-review-card")).toBeVisible();
  await expect(page.locator(".transcript-review-text")).toHaveText(fullTranscript);
  const audioSections = page.getByRole("navigation", { name: "Audio sections" });
  await expect(audioSections.getByRole("link", { name: "Clip analysis" })).toHaveClass(/active/);
});

test("camera live view keeps refreshing, saves stills, and stops when closed", async ({ page }) => {
  const pixel = Buffer.from(
    "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7",
    "base64",
  );
  let frameRequests = 0;
  await page.route("**/api/v1/nodes/cam-ui", (route) =>
    route.fulfill({
      json: {
        id: "cam-ui",
        node_type: "point",
        health: "online",
        capabilities: ["ptz_camera"],
        ptz_status: { state: "error", armed: false, failure_reason: "timeout" },
      },
    }),
  );
  await page.route("**/api/v1/nodes/cam-ui/safety", (route) => route.fulfill({ json: {} }));
  await page.route("**/api/v1/nodes/cam-ui/effector/snapshot.jpg*", async (route) => {
    frameRequests += 1;
    await new Promise((resolve) => setTimeout(resolve, 150));
    return route.fulfill({ contentType: "image/gif", body: pixel });
  });
  await page.route("**/api/v1/nodes/cam-ui/effector/snapshot", (route) =>
    route.fulfill({ json: { status: "COMPLETED", result_refs: ["artifact-ui-1"] } }),
  );

  const moves = [];
  const stops = [];
  const centers = [];
  const record = (list, reply) => (route) => {
    list.push(route.request().postDataJSON());
    return route.fulfill(reply);
  };
  const completed = { json: { status: "COMPLETED", result_refs: [] } };
  await page.route("**/api/v1/nodes/cam-ui/effector/status", (route) =>
    route.fulfill({ json: { capabilities: { extra: { manual_controls: true } } } }),
  );
  await page.route("**/api/v1/nodes/cam-ui/effector/move", record(moves, completed));
  await page.route("**/api/v1/nodes/cam-ui/effector/stop", record(stops, completed));
  await page.route(
    "**/api/v1/nodes/cam-ui/effector/center",
    record(centers, { status: 409, json: { status: "REJECTED", failure_class: "interlock:disarmed" } }),
  );

  await page.goto(`${baseUrl}/settings/nodes/cam-ui`, { waitUntil: "domcontentloaded" });
  const liveView = page.locator(".effector-live-view-frame");
  const frontFrame = page.locator(".effector-live-view-img.is-front");
  await expect(liveView).toBeVisible();
  await expect(page.getByText("error (timeout)")).toBeVisible();
  await expect.poll(() => frameRequests).toBeGreaterThan(3);
  // The visible frame must never be the one still loading, or the view flickers.
  for (let sample = 0; sample < 20; sample += 1) {
    expect(await frontFrame.evaluate((image) => image.naturalWidth)).toBeGreaterThan(0);
    await page.waitForTimeout(40);
  }

  // Holding renews one press; letting go ends that same press.
  await page.getByRole("button", { name: "Turn left" }).hover();
  await page.mouse.down();
  await expect.poll(() => moves.length).toBeGreaterThan(2);
  await page.mouse.up();
  await expect.poll(() => stops.length).toBeGreaterThan(0);
  const movesAfterRelease = moves.length;
  await page.waitForTimeout(700);
  expect(moves.length).toBe(movesAfterRelease);
  expect(new Set(moves.map((move) => move.hold_id)).size).toBe(1);
  expect(moves[0]).toMatchObject({ direction: "Left", speed: "normal" });
  expect(stops[0].hold_id).toBe(moves[0].hold_id);

  // The button used before still has the focus and loses it now: that must not end this hold.
  const stopsBeforeRight = stops.length;
  await page.getByRole("button", { name: "Turn right" }).hover();
  await page.mouse.down();
  await expect.poll(() => moves.filter((move) => move.direction === "Right").length).toBeGreaterThan(2);
  expect(stops.length).toBe(stopsBeforeRight);
  await page.mouse.up();
  await expect.poll(() => stops.length).toBeGreaterThan(stopsBeforeRight);

  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect.poll(() => stops.at(-1).hold_id).toBe(null);

  const frame = await liveView.boundingBox();
  await page.mouse.click(frame.x + frame.width / 2, frame.y + frame.height / 2);
  await expect.poll(() => centers.length).toBe(1);
  expect(centers[0].x).toBeCloseTo(0.5, 1);
  expect(centers[0].y).toBeCloseTo(0.5, 1);
  await expect(page.getByText("The camera is disarmed. Arm it first.")).toBeVisible();

  await page.getByRole("button", { name: "Capture still" }).click();
  await expect(page.getByText("Saved (artifact artifact-ui-1)")).toBeVisible();

  await page.getByRole("link", { name: "Analysis" }).click();
  await expect(liveView).toHaveCount(0);
  await page.waitForTimeout(300);
  const requestsAfterClosing = frameRequests;
  await page.waitForTimeout(1500);
  expect(frameRequests).toBe(requestsAfterClosing);
});
