// Package 2C: one sound at a time, named, with Stop, and in words when there is none.
const { expect, test } = require("./support/harness");
const { detectionLike, loadScene } = require("./support/scene");

const row = (page, kind, id) => page.locator(`#cop-${kind}-${id}`);
const player = (page) => page.getByRole("region", { name: "Player" });
const play = (locator) => locator.getByTitle("Play detection audio");
const DETECTION_AUDIO = "GET /api/v1/detections/:id/audio";
const SAMPLE_RATE_HZ = 8000;

/** Long enough to be still playing when the test looks. */
function longWav(seconds = 60) {
  const dataBytes = seconds * SAMPLE_RATE_HZ * 2;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write("WAVEfmt ", 8);
  [[16, 16, 4], [20, 1, 2], [22, 1, 2], [24, SAMPLE_RATE_HZ, 4], [28, SAMPLE_RATE_HZ * 2, 4], [32, 2, 2], [34, 16, 2]].forEach(
    ([offset, value, size]) => wav.writeUIntLE(value, offset, size));
  wav.write("data", 36);
  wav.writeUInt32LE(dataBytes, 40);
  return wav;
}
const LONG_CLIP = { body: longWav(), contentType: "audio/wav" };

/** Addresses of all audio elements that sound now. */
const sounding = (page) =>
  page.evaluate(() => [...document.querySelectorAll("audio")].filter((audio) => !audio.paused).map((audio) => new URL(audio.currentSrc).pathname));
const clipOf = (id) => `/api/v1/detections/${id}/audio`;

async function openRow(page, kind, id) {
  await row(page, kind, id).locator("summary").first().click();
  return row(page, kind, id);
}

test("a second clip stops the first; the player names it and stops it", async ({ page, open, api, sound }) => {
  api.override(DETECTION_AUDIO, LONG_CLIP);
  await open("/cop");
  const alert = row(page, "alert", "alert-open");
  await expect(row(page, "detection", "call-2")).toBeAttached();
  await alert.getByRole("button", { name: /^Play American Robin/ }).click();
  await expect(player(page)).toContainText("Playing: American Robin");
  await expect.poll(() => sounding(page)).toEqual([clipOf("call-0")]);
  await play(await openRow(page, "detection", "call-2")).click();
  await expect(player(page)).toContainText("Playing: Song Sparrow");
  await expect.poll(() => sounding(page)).toEqual([clipOf("call-2")]);
  await player(page).getByRole("button", { name: "Stop" }).click();
  await expect.poll(() => sounding(page)).toEqual([]);
  await expect(player(page)).toHaveCount(0);
});

test("the review view and the shared player never sound together", async ({ page, open, api, sound }) => {
  api.override(DETECTION_AUDIO, LONG_CLIP);
  await open("/cop");
  const call = await openRow(page, "detection", "call-2");
  await play(call).click();
  await expect.poll(() => sounding(page)).toEqual([clipOf("call-2")]);
  await row(page, "alert", "alert-open").getByRole("button", { name: "Open clip" }).click();
  const drawer = page.getByRole("dialog", { name: "Audio analysis drawer" });
  await drawer.getByRole("button", { name: "Play this clip" }).click();
  await expect.poll(() => sounding(page)).toEqual([clipOf("call-0")]);
  await expect(player(page)).toHaveCount(0);
  // Its own controls, to seek in the clip.
  await expect(drawer.locator("audio[controls]")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect.poll(() => sounding(page)).toEqual([]);
});

test("it goes on through polls and list changes, and stops when the page is left", async ({ page, open, api, scene, sound }) => {
  api.override(DETECTION_AUDIO, LONG_CLIP);
  await open("/cop");
  await play(await openRow(page, "detection", "call-2")).click();
  await expect.poll(() => sounding(page)).toEqual([clipOf("call-2")]);
  scene.detections = scene.detections.filter((call) => (call.id ?? call.event_id) !== "call-2");
  scene.detections.unshift(detectionLike(scene, "call-0", { id: "call-new" }));
  await expect(row(page, "detection", "call-new")).toBeAttached();
  await expect(row(page, "detection", "call-2")).toHaveCount(0);
  expect(await sounding(page)).toEqual([clipOf("call-2")]);
  await expect(player(page)).toContainText("Playing: Song Sparrow");
  await page.getByRole("link", { name: "Settings" }).first().click();
  await expect.poll(() => sounding(page)).toEqual([]);
  await expect(player(page)).toHaveCount(0);
});

test("a missing clip, a server fault and a lost connection read differently", async ({ page, open, api }) => {
  await open("/cop");
  const call = await openRow(page, "detection", "call-2");
  const undoMissing = api.override(DETECTION_AUDIO, { status: 404, json: { detail: "Snippet file no longer exists" } });
  await play(call).click();
  await expect(player(page)).toContainText("Clip unavailable: Snippet file no longer exists");
  await expect(player(page)).toContainText("Song Sparrow");
  undoMissing();
  const undoFault = api.override(DETECTION_AUDIO, { status: 500, json: { detail: "disk error" } });
  await play(call).click();
  await expect(player(page)).toContainText("The clip could not be loaded: HTTP 500: disk error");
  undoFault();
  await page.route("**/detections/*/audio", (route) => route.abort("connectionrefused"));
  await play(call).click();
  await expect(player(page)).toContainText("The clip could not be loaded: no connection to the server");
  await expect(player(page)).not.toContainText("Clip unavailable");
  await player(page).getByRole("button", { name: "Close" }).click();
  await expect(player(page)).toHaveCount(0);
});

test("alerts say why their clip is unavailable; every sound control has a name", async ({ page, open, api, scene, sound }) => {
  const like = (id, changes) => ({ ...structuredClone(loadScene().alerts[0]), id, ...changes });
  scene.alerts.push(
    like("alert-kept", { audio_source: "evidence", payload: { evidence: { label: "coyote", label_confidence: 0.8 } } }),
    like("alert-speech", { audio_source: "none", audio_unavailable_reason: "speech_audio_not_kept" }),
  );
  api.override("GET /api/v1/alerts/:id/audio", LONG_CLIP);
  await open("/cop");
  await expect(row(page, "alert", "alert-speech")).toContainText("Clip unavailable: speech audio is not kept");
  await row(page, "alert", "alert-kept").getByRole("button", { name: /^Play coyote/ }).click();
  await expect(player(page)).toContainText("Playing: coyote");
  await expect.poll(() => sounding(page)).toEqual(["/api/v1/alerts/alert-kept/audio"]);
  const call = await openRow(page, "detection", "call-2");
  await expect(page.locator(".selected-item").getByRole("link", { name: "Full page" })).toBeVisible();
  await expect(call.getByRole("button", { name: /^Play Song Sparrow/ })).toBeVisible();
});
