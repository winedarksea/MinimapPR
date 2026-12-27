"use strict";
// Run: node --test tests/test-request-guard.js
const assert = require("node:assert/strict");
const { test } = require("node:test");
const { createRequestGuard, READ_LIMIT_MS } = require("../request-guard.js");

const settle = () => new Promise((resolve) => setImmediate(resolve));
const STOP = "/api/v1/nodes/cam-1/effector/stop";

/** Requests that stay open until the test answers them. */
function hungServer(countLoadingPictures) {
  const sent = [];
  const sendRequest = (input, init = {}) => new Promise((resolve, reject) => {
    const request = { url: String(input.url ?? input), init, isOpen: true };
    request.answer = (value) => { request.isOpen = false; resolve(value); };
    if (init.signal?.aborted) {
      request.isOpen = false;
      reject(init.signal.reason);
    }
    init.signal?.addEventListener("abort", () => { request.isOpen = false; reject(init.signal.reason); });
    sent.push(request);
  });
  const guard = createRequestGuard(sendRequest, () => "http://minimap.test/cop", countLoadingPictures);
  return { guard, sent, open: () => sent.filter((request) => request.isOpen) };
}

const isRead = (request) => request.url.includes("read");

test("a Stop puts the newest reads aside; they are asked again as soon as there is room, and answer", async () => {
  const { guard, sent, open } = hungServer();
  const reads = [0, 1, 2, 3, 4, 5].map((i) => guard.fetch(`/api/v1/read-${i}`));
  await settle();
  guard.setStopping(true);
  guard.fetch(STOP, { method: "POST" });
  await settle();
  assert.deepEqual(sent.filter((request) => !request.isOpen).map((request) => request.url.slice(-1)), ["4", "5"]);
  assert.equal(open().filter(isRead).length, 5, "until the next Stop one uses the spare connection");
  assert.equal(sent.find((request) => request.url === STOP).init.priority, "high");
  guard.fetch("/api/v1/read-new");
  open()[0].answer("first");
  await settle();
  assert.equal(open().at(-1).url, "/api/v1/read-4", "before the one that came later");
  guard.setStopping(false);
  await settle();
  assert.equal(open().filter(isRead).length, 6, "no limit any more");
  open().forEach((request) => request.answer("later"));
  assert.deepEqual(await Promise.all(reads), ["first", "later", "later", "later", "later", "later"]);
});

test("reads leave room for the Stop of each camera, the writes and the pictures", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let pictures = 0;
  const { guard, open } = hungServer(() => pictures);
  const openReadCount = () => open().filter(isRead).length;
  guard.setStopping(true);
  for (let i = 0; i < 6; i += 1) guard.fetch(`/api/v1/read-${i}`);
  guard.fetch(STOP, { method: "POST" });
  await settle();
  assert.equal(openReadCount(), 5);
  for (const [writes, reads] of [[1, 4], [2, 3]]) {
    guard.fetch("/api/v1/alerts/a/actions", { method: "POST" });
    await settle();
    assert.equal(openReadCount(), reads, `with ${writes} writes`);
  }
  guard.fetch(STOP.replace("cam-1", "cam-2"), { method: "POST" });
  await settle();
  assert.equal(openReadCount(), 2, "two writes, two Stops, two reads: six connections");
  pictures = 1;
  guard.fetch(STOP, { method: "POST" });
  await settle();
  assert.equal(openReadCount(), 1);
});

test("two Stops of each of two cameras and two writes get all six connections", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, open } = hungServer();
  guard.setStopping(true);
  for (let i = 0; i < 2; i += 1) guard.fetch("/api/v1/alerts/a/actions", { method: "POST" });
  guard.fetch("/api/v1/read-0");
  for (const camera of ["cam-1", "cam-2", "cam-1", "cam-2"]) {
    await settle();
    guard.fetch(STOP.replace("cam-1", camera), { method: "POST" });
    // At once: the read may be sent again after it, and waits in the browser.
    assert.ok(open().length <= 6, `${open().length} open`);
  }
});

test("a repeated Stop puts no read aside while the server answers others", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent, open } = hungServer();
  const stop = () => guard.fetch(STOP, { method: "POST" });
  guard.setStopping(true);
  stop();
  for (let i = 0; i < 7; i += 1) guard.fetch(`/api/v1/read-${i}`);
  await settle();
  open().find(isRead).answer("data");
  await settle();
  stop();
  await settle();
  assert.equal(open().filter(isRead).length, 5);
  assert.equal(sent.filter((request) => request.init.signal?.aborted).length, 0);
  open().find((request) => request.url === STOP).isOpen = false;
  stop();
  await settle();
  assert.ok(open().filter(isRead).length < 5, "nothing was answered since the last Stop");
});

test("a Stop frees the spare connection too, unless the last one was answered", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent, open } = hungServer();
  const openWhenSent = [];
  const stop = async () => {
    guard.fetch(STOP, { method: "POST" }).catch(() => {});
    openWhenSent.push(open().filter(isRead).length);
    await settle();
  };
  guard.setStopping(true);
  await stop();
  for (let i = 0; i < 5; i += 1) guard.fetch(`/api/v1/read-${i}`);
  await settle();
  await stop();
  guard.fetch("/api/v1/read-more");
  await settle();
  sent.filter((request) => request.url === STOP).forEach((request) => request.answer("refused"));
  await settle();
  await stop();
  assert.deepEqual(openWhenSent, [0, 4, 5]);
});

/** Each read takes `answerMs`; Stop is refused each second. Ten feeds ask again 3 s after an answer. */
async function slowServerWhileStopping(t, answerMs, secondsToRun) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent, open } = hungServer();
  let finished = 0, nowMs = 0;
  const feed = async (name) => {
    for (;;) {
      await guard.fetch(name);
      finished += 1;
      await new Promise((resolve) => setTimeout(resolve, 3_000));
    }
  };
  guard.setStopping(true);
  for (let i = 0; i < 10; i += 1) feed(`/api/v1/read-${i}`);
  await settle();
  const dueMs = new Map();
  for (; nowMs < secondsToRun * 1_000; nowMs += 100) {
    if (nowMs % 1_000 === 0) guard.fetch(STOP, { method: "POST" }).catch(() => {});
    for (const request of open()) {
      if (!isRead(request)) request.answer("refused");
      else if (!dueMs.has(request)) dueMs.set(request, nowMs + answerMs);
      else if (dueMs.get(request) <= nowMs) request.answer("data");
    }
    t.mock.timers.tick(100);
    await settle();
  }
  return { finished, sentCount: sent.filter(isRead).length };
}

for (const answerMs of [100, 2_500, 5_000, 15_000]) {
  test(`while a Stop is refused, a server that needs ${answerMs} ms answers every read it gets`, async (t) => {
    const { finished, sentCount } = await slowServerWhileStopping(t, answerMs, 40);
    assert.ok(sentCount - finished <= 6, `${finished} of ${sentCount} finished`);
    assert.ok(finished >= 4 * Math.floor(40_000 / (answerMs + 3_300)), `only ${finished} finished`);
  });
}

test("a read is put aside once at most, whatever else waits and however often Stop is sent", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent, open } = hungServer();
  for (let i = 0; i < 5; i += 1) guard.fetch(`/api/v1/read-${i}`);
  await settle();
  for (let press = 0; press < 5; press += 1) {
    guard.setStopping(true);
    guard.fetch(STOP, { method: "POST" }).catch(() => {});
    guard.fetch("/api/v1/read-more");
    await settle();
    t.mock.timers.tick(10_000);
    open().find((request) => request.url === STOP).answer("refused");
    await settle();
  }
  open()[0].answer("data");
  await settle();
  const timesSent = (i) => sent.filter((request) => request.url.endsWith(`read-${i}`)).length;
  assert.ok([0, 1, 2, 3, 4].every((i) => timesSent(i) <= 2), `sent ${[0, 1, 2, 3, 4].map(timesSent)} times`);
});

test("a read that its caller has already given up is not sent and does not wait", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent } = hungServer();
  guard.setStopping(true);
  for (let i = 0; i < 5; i += 1) guard.fetch(`/api/v1/read-${i}`);
  let outcome = "waiting";
  guard.fetch("/api/v1/nodes", { signal: AbortSignal.abort() }).catch((error) => { outcome = error.name; });
  await settle();
  assert.equal(outcome, "AbortError");
  assert.equal(sent.some((request) => request.url.endsWith("nodes")), false);
});

test("a write is never cut off by a Stop, nor is another server's request", async (t) => {
  // Or the limits of the requests left open would keep the test running.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, open } = hungServer();
  guard.fetch("/api/v1/alerts/a/actions", { method: "POST" });
  guard.fetch("https://tiles.test/1/2/3.png");
  guard.setStopping(true);
  await settle();
  assert.equal(open().length, 2);
});

test("a caller that gives up does so while waiting and while running", async (t) => {
  // Or the limits of the requests left open would keep the test running.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, open } = hungServer();
  guard.setStopping(true);
  const running = new AbortController(), waiting = new AbortController();
  const first = guard.fetch("/api/v1/nodes", { signal: running.signal });
  const second = guard.fetch("/api/v1/alerts", { signal: waiting.signal });
  waiting.abort();
  await assert.rejects(second, { name: "AbortError" });
  running.abort();
  await assert.rejects(first, { name: "AbortError" });
  assert.equal(open().length, 0);
  guard.fetch("/api/v1/tracks");
  await settle();
  assert.equal(open().length, 1, "their place is free again");
});

test("a read without an answer ends by itself", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, open } = hungServer();
  const read = guard.fetch("/api/v1/heatmap");
  await settle();
  t.mock.timers.tick(READ_LIMIT_MS);
  await assert.rejects(read, { name: "TimeoutError" });
  assert.equal(open().length, 0);
});
