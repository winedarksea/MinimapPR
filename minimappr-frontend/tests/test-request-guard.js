"use strict";
// Run: node --test tests/test-request-guard.js
const assert = require("node:assert/strict");
const { test } = require("node:test");
const { createRequestGuard, READ_LIMIT_MS, READ_TURN_MS } = require("../request-guard.js");

const settle = () => new Promise((resolve) => setImmediate(resolve));
const STOP = "/api/v1/nodes/cam-1/effector/stop";

/** Requests that stay open until the test answers them. */
function hungServer() {
  const sent = [];
  const sendRequest = (input, init = {}) => new Promise((resolve, reject) => {
    const request = { url: String(input.url ?? input), init, isOpen: true };
    request.answer = (value) => { request.isOpen = false; resolve(value); };
    init.signal?.addEventListener("abort", () => { request.isOpen = false; reject(init.signal.reason); });
    sent.push(request);
  });
  const guard = createRequestGuard(sendRequest, () => "http://minimap.test/cop");
  return { guard, sent, open: () => sent.filter((request) => request.isOpen) };
}

test("a Stop makes reads give up their connections; they go on a few at a time and still answer", async () => {
  const { guard, sent, open } = hungServer();
  const reads = ["/api/v1/nodes", "/api/v1/alerts", "/api/v1/tracks", "/api/v1/zones"].map((url) => guard.fetch(url));
  await settle();
  assert.equal(open().length, 4);
  guard.setStopping(true);
  guard.fetch(STOP, { method: "POST" });
  await settle();
  assert.equal(open().length, 4, "the Stop and three reads");
  assert.equal(sent.find((request) => request.url === STOP).init.priority, "high");
  open().find((request) => request.url !== STOP).answer("first");
  await settle();
  assert.equal(open().length, 4, "the next read took its place");
  guard.setStopping(false);
  open().filter((request) => request.url !== STOP).forEach((request) => request.answer("later"));
  assert.deepEqual((await Promise.all(reads)).sort(), ["first", "later", "later", "later"]);
});

test("reads leave room for two Stops, a picture and the writes", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, open } = hungServer();
  const openReads = () => open().filter((request) => request.url.includes("read"));
  guard.setStopping(true);
  for (let i = 0; i < 6; i += 1) guard.fetch(`/api/v1/read-${i}`);
  await settle();
  assert.equal(openReads().length, 3);
  for (const [writes, reads] of [[1, 2], [2, 1], [3, 1]]) {
    guard.fetch("/api/v1/alerts/a/actions", { method: "POST" });
    await settle();
    assert.equal(openReads().length, reads, `with ${writes} writes`);
  }
});

test("a read that hangs lets the waiting ones pass, and is asked again", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent, open } = hungServer();
  guard.setStopping(true);
  for (let i = 0; i < 2; i += 1) guard.fetch("/api/v1/alerts/a/actions", { method: "POST" }); // One place is left.
  const hung = guard.fetch("/api/v1/hung");
  await settle();
  t.mock.timers.tick(READ_TURN_MS);
  await settle();
  assert.equal(sent.filter((request) => request.url.endsWith("hung")).length, 1, "nobody waits for its place");
  const quick = guard.fetch("/api/v1/quick");
  await settle();
  open().find((request) => request.url.endsWith("quick")).answer("data");
  assert.equal(await quick, "data");
  await settle();
  open().find((request) => request.url.endsWith("hung")).answer("late data");
  assert.equal(await hung, "late data");
});

test("a read that its caller has already given up is not sent and does not wait", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guard, sent } = hungServer();
  guard.setStopping(true);
  for (let i = 0; i < 4; i += 1) guard.fetch(`/api/v1/read-${i}`);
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
