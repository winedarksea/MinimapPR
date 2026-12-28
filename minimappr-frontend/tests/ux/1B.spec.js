// The evidence of one call, whatever address leads to it: scripts, clip, scores, model and person.
const fs = require("node:fs");
const path = require("node:path");
const { expect, test } = require("./support/harness");
const { chirpWav, findDetection } = require("./support/scene");

const DETAIL = "GET /api/v1/detections/:id";
const AUDIO = "GET /api/v1/detections/:id/audio";
const BUNDLE_DIRECTORY = path.resolve(process.env.UX_BUNDLE_DIR || path.join(__dirname, "..", "..", "dist-check"));

const metadata = (page) => page.getByLabel("Detection metadata");
const clip = (page) => page.getByLabel("Clip", { exact: true });
const scoreRows = (page) => metadata(page).getByRole("list", { name: "Classifier scores" }).getByRole("listitem");
/** The value beside a name in the metadata list. */
const fact = (page, name) =>
  metadata(page).locator("dt").filter({ hasText: new RegExp(`^${name}$`) }).locator("xpath=following-sibling::dd[1]");

/** The canvas holds more than one colour: something was drawn over the background. */
const colourCount = (canvas) =>
  canvas.evaluate((element) => {
    const { data } = element.getContext("2d").getImageData(0, 0, element.width, element.height);
    return new Set(new Uint32Array(data.buffer)).size;
  });

async function expectDrawnClip(page) {
  await expect(page.getByText("1.00s · ", { exact: false })).toBeVisible();
  expect(await colourCount(page.locator("canvas[id$=waveform]"))).toBeGreaterThan(1);
  expect(await colourCount(page.locator("canvas[id$=spectrogram]"))).toBeGreaterThan(1);
}

function recordAssetFailures(page) {
  const failures = [];
  page.on("response", (answer) => {
    if (answer.status() >= 400 && !answer.url().includes("/api/")) failures.push(answer.url());
  });
  return failures;
}

test("the built page names every asset from the root", () => {
  const html = fs.readFileSync(path.join(BUNDLE_DIRECTORY, "index.html"), "utf8");
  const addresses = [...html.matchAll(/\b(?:src|href)=["']?([^"'\s>]+)/g)].map((match) => match[1]);
  expect(addresses).toContain("/audio-interop.js");
  expect(addresses).toContain("/maplibre/maplibre-gl.js");
  expect(addresses.filter((address) => !address.startsWith("/"))).toEqual([]);
  expect(addresses.filter((address) => !fs.existsSync(path.join(BUNDLE_DIRECTORY, address)))).toEqual([]);
});

for (const address of ["/audio/d/call-0", "/analysis/labels/American%20Robin", "/audio/t/transcript-7"]) {
  test(`pasted ${address} loads every script from the root`, async ({ page, open, api }) => {
    api.override("GET /api/v1/transcripts/:id", { status: 404, json: { detail: "Transcript not found" } });
    const failures = recordAssetFailures(page);
    const requested = [];
    page.on("request", (request) => requested.push(new URL(request.url()).pathname));
    await open(address);
    await expect(page.locator(".app-page").first()).toBeVisible();
    expect(await page.evaluate(() => [typeof window.audioInterop, typeof window.mapInterop, typeof window.maplibregl]))
      .toEqual(["object", "object", "object"]);
    expect(requested).toEqual(expect.arrayContaining([
      "/audio-interop.js", "/maplibre-interop.js", "/maplibre/maplibre-gl.js", "/maplibre/maplibre-gl.css",
    ]));
    expect(failures).toEqual([]);
  });
}

test("the waveform is drawn after a pasted link, a reload and an in-app visit", async ({ page, open }) => {
  await open("/audio/d/call-0");
  await expectDrawnClip(page);
  await page.reload();
  await expectDrawnClip(page);
  await open("/cop");
  const row = page.locator('details[id$="call-0"]');
  await row.locator("summary").click();
  await row.getByRole("button", { name: "Open clip" }).click();
  await expectDrawnClip(page);
});

test("the play button follows the player", async ({ page, open, sound }) => {
  await open("/audio/d/call-0");
  await expectDrawnClip(page);
  const play = page.getByTitle("Play / Pause audio");
  await play.click();
  await expect(play).toHaveText("⏸");
  await expect(play).toHaveText("▶"); // The clip lasts one second.
});

/** As the server sends it: `audio_path` is null when no clip was kept, which is its default. */
function overrideTranscript(api, clock, audioPath) {
  const startNs = (clock.nowMs() - 60_000) * 1e6;
  api.override("GET /api/v1/transcripts/:id", { status: 200, json: {
    id: "transcript-7", node_id: "creek", start_ns: startNs, end_ns: startNs + 1e9, text: "hello there",
    created_ns: startNs, audio_path: audioPath,
  } });
}

test("a transcript without a kept clip says so and asks for none", async ({ page, open, api, clock }) => {
  overrideTranscript(api, clock, null);
  await open("/audio/t/transcript-7");
  await expect(page.getByText("hello there")).toBeVisible();
  await expect(page.getByText("No clip was kept for this transcript")).toBeVisible();
  await expect(page.getByTitle("Play / Pause audio")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Download WAV" })).toHaveCount(0);
  expect(api.requestsTo("GET /api/v1/transcripts/:id/audio")).toEqual([]);
});

test("a pasted transcript draws its audio", async ({ page, open, api, clock }) => {
  overrideTranscript(api, clock, "speech/transcript-7.wav");
  api.override("GET /api/v1/transcripts/:id/audio", { status: 200, body: chirpWav(), contentType: "audio/wav" });
  await open("/audio/t/transcript-7");
  await expect(page.getByText("hello there")).toBeVisible();
  await expectDrawnClip(page);
});

test("a pasted heatmap address creates a map", async ({ page, open }) => {
  await open("/analysis/heatmap");
  await expect(page.locator(".maplibregl-canvas")).toBeVisible();
  await expect.poll(() => page.evaluate(() => globalThis.__uxMaps.length)).toBeGreaterThan(0);
});

test("the detail shows the node and every score with its classifier", async ({ page, open }) => {
  await open("/audio/d/call-0");
  await expect(fact(page, "Node")).toHaveText("creek");
  await expect(scoreRows(page)).toHaveCount(3);
  await expect(scoreRows(page).nth(0)).toContainText(/American Robin.*95%.*birdnet/);
  await expect(scoreRows(page).nth(1)).toContainText(/Wood Thrush.*31%.*birdnet/);
  await expect(scoreRows(page).nth(2)).toContainText(/Veery.*8%.*birdnet/);
  await expect(metadata(page)).not.toContainText("No additional hits");
  const barWidth = async (position) => (await scoreRows(page).nth(position).locator(".tqi-bar").boundingBox()).width;
  expect((await barWidth(1)) / (await barWidth(0))).toBeCloseTo(0.31 / 0.95, 1);
});

test("scores of several classifiers keep their own names", async ({ page, open, scene }) => {
  Object.assign(scene.detections[0], {
    classifier_scores: { Bird: 0.7, "birdnet:American Robin": 0.95, "yamnet_stage:ambient": 0.004 },
    feature_summary: { winner_member: "birdnet", ensemble: [{ member_id: "yamnet" }, { member_id: "birdnet" }] },
  });
  await open("/audio/d/call-0");
  await expect(scoreRows(page).nth(0)).toContainText(/American Robin.*95%.*birdnet/);
  await expect(scoreRows(page).nth(1)).toContainText(/Bird.*70%.*yamnet/);
  await expect(scoreRows(page).nth(2)).toContainText(/ambient.*<1%.*yamnet_stage/);
});

test("known empty, missing and interrupted scores read differently", async ({ page, open, scene }) => {
  const [call] = scene.detections;
  call.classifier_scores = {};
  await open("/audio/d/call-0");
  await expect(metadata(page)).toContainText("No additional hits");
  delete call.classifier_scores;
  call.source_node_id = null;
  await page.reload();
  await expect(metadata(page)).toContainText("Classifier scores were not recorded");
  await expect(metadata(page)).not.toContainText("No additional hits");
  await expect(fact(page, "Node")).toHaveText("Not recorded");
  Object.assign(call, { classifier_scores: {}, feature_summary: { reason: "classification_timeout" } });
  await page.reload();
  await expect(metadata(page)).toContainText("did not finish");
  await expect(metadata(page)).not.toContainText("No additional hits");
});

for (const stage of ["point_network_clip", "onset_attribution"]) {
  test(`scores withheld by ${stage} are shown as not attributed`, async ({ page, open, scene }) => {
    Object.assign(scene.detections[0], {
      label: "unknown", label_confidence: 0, classifier_scores: {},
      feature_summary: {
        winner_member: "birdnet", ensemble: [{ member_id: "yamnet" }, { member_id: "birdnet" }],
        [stage]: { unattributed_scores: { "birdnet:American Robin": 0.91, Bird: 0.6 } },
      },
    });
    await open("/audio/d/call-0");
    await expect(metadata(page)).toContainText("could not be attributed to this call");
    await expect(metadata(page)).not.toContainText("No additional hits");
    const rows = metadata(page).getByRole("list", { name: "Scores not attributed to this call" }).getByRole("listitem");
    await expect(rows).toHaveCount(2);
    await expect(rows.nth(0)).toContainText(/American Robin.*91%.*birdnet/);
    await expect(rows.nth(1)).toContainText(/Bird.*60%.*yamnet/);
  });
}

test("a call without audio opens, can be reviewed and asks for no clip", async ({ page, open, api }) => {
  await open("/cop");
  const row = page.locator('details[id$="call-4"]');
  await row.locator("summary").click();
  await row.getByRole("button", { name: "Open call" }).click();
  await expect(clip(page)).toContainText("No clip available");
  await page.goto("/audio/d/call-4");
  await expect(clip(page)).toContainText("No clip available");
  await expect(fact(page, "Model label")).toContainText("Northern Cardinal");
  await expect(page.getByTitle("Play / Pause audio")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Download WAV" })).toHaveCount(0);
  await expect(page.locator("audio[src*='call-4'], canvas[id$=waveform]")).toHaveCount(0);
  await page.getByRole("button", { name: "Confirm", exact: true }).click();
  await expect(fact(page, "Decision")).toContainText("Confirmed as Northern Cardinal");
  expect(api.requestsTo(AUDIO)).toEqual([]);
});

for (const [status, detail, shown] of [
  [404, "Snippet file no longer exists", "Clip unavailable: Snippet file no longer exists."],
  [500, "disk error", "The clip could not be loaded: HTTP 500: disk error."],
]) {
  test(`a clip answered with ${status} is a load error and can be tried again`, async ({ page, open, api }) => {
    const undo = api.override(AUDIO, { status, json: { detail } });
    await open("/audio/d/call-0");
    await expect(clip(page).getByRole("alert")).toContainText(shown);
    await expect(page.getByText("No clip available")).toHaveCount(0);
    await expect(page.getByRole("link", { name: "Download WAV" })).toHaveCount(0);
    await expect(page.getByTitle("Play / Pause audio")).toHaveCount(0);
    await expect(fact(page, "Model label")).toContainText("American Robin");
    undo();
    await clip(page).getByRole("button", { name: "Try again" }).click();
    await expectDrawnClip(page);
    await expect(clip(page).getByRole("alert")).toHaveCount(0);
    await expect(page.getByRole("link", { name: "Download WAV" })).toBeVisible();
  });
}

test("an unreadable clip is a load error too", async ({ page, open, api }) => {
  api.override(AUDIO, { status: 200, body: "not a sound", contentType: "audio/wav" });
  await open("/audio/d/call-0");
  await expect(clip(page).getByRole("alert")).toContainText("could not be loaded");
});

test("missing player scripts are reported, not thrown", async ({ page, open }) => {
  await page.route("**/audio-interop.js", (route) => route.fulfill({ status: 404, body: "" }));
  await open("/audio/d/call-0");
  await expect(clip(page).getByRole("alert")).toContainText("scripts");
});

test("a failed record does not stay on loading and asks for no clip", async ({ page, open, api }) => {
  const undo = api.override(DETAIL, { status: 500, json: { detail: "database is locked" } });
  await open("/audio/d/call-0");
  await expect(metadata(page).getByText(/could not be loaded.*500/)).toBeVisible();
  await expect(metadata(page)).not.toContainText("Loading");
  await expect(clip(page)).not.toContainText("No clip available");
  expect(api.requestsTo(AUDIO)).toEqual([]);
  undo();
  await page.locator(".detection-review-card").getByRole("button", { name: "Try again" }).click();
  await expect(fact(page, "Node")).toHaveText("creek");
  await expectDrawnClip(page);
});

test("an id with reserved characters reaches the server whole", async ({ page, open, api, scene }) => {
  const id = "a/b?c%d#e";
  Object.assign(scene.detections[0], { id, event_id: id });
  await open("/cop");
  const row = page.locator("details", { has: page.locator("summary", { hasText: /American Robin.*ID score 95%/s }) });
  await row.locator("summary").click();
  await row.getByRole("button", { name: "Open clip" }).click();
  await expect(fact(page, "Node")).toHaveText("creek");
  expect(api.requestsTo(DETAIL).map((request) => request.params.id)).toEqual([id]);
});

test("the model's label and the person's decision stand side by side", async ({ page, open, scene }) => {
  for (const call of findDetection(scene, "call-0")) {
    Object.assign(call, { review_state: "confirmed", review_label: "Song Sparrow", review_updated_ns: 5 });
  }
  await open("/audio/d/call-0");
  await expect(fact(page, "Model label")).toHaveText(/^American Robin\s+ID score 95%$/);
  await expect(fact(page, "Decision")).toHaveText("Corrected to Song Sparrow");
  await page.getByRole("button", { name: "Change decision", exact: true }).click();
  await page.getByRole("button", { name: "Reject", exact: true }).click();
  await expect(fact(page, "Decision")).toContainText("Rejected");
  await expect(fact(page, "Model label")).toContainText("American Robin");
});

test("similar calls show when they were heard, not when they were reported", async ({ page, open, api, scene }) => {
  const late = scene.detections.find((call) => call.id === "call-5");
  api.override("GET /api/v1/detections/:id/similar", { status: 200, json: [{ detection: late, similarity: 0.87 }] });
  await open("/cop");
  const row = page.locator('details[id$="call-0"]');
  await row.locator("summary").click();
  await row.getByRole("button", { name: "Find similar" }).click();
  await expect(row.locator(".similar-detection-row")).toContainText("3 min ago");
});
