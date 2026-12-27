/**
 * Every request of the page goes through here, so that a camera's Stop never waits behind others.
 *
 * A browser has about six connections to one server. Requests that hang can take them all, and
 * then Stop waits in the browser. So each request has a limit, and while a camera is being stopped
 * reads (GET) give up their connections and go on a few at a time; their callers only see a delay.
 * Writes are never cut off for a Stop: nobody could say whether they were carried out.
 */
(function (root) {
  "use strict";

  /** Until the answer begins. Callers with a shorter limit (60 s at most) abort by themselves. */
  const READ_LIMIT_MS = 90_000;
  /** Longer than a camera action can take, and enough for a large upload. */
  const WRITE_LIMIT_MS = 300_000;
  const CONNECTIONS = 6;
  /** Two cameras can be stopped at a time, and a picture or a sound can be loading. */
  const CONNECTIONS_KEPT_FREE_OF_READS = 3;
  /**
   * While a camera is being stopped, a read without an answer after this makes room for one that
   * waits, and is asked again later. Callers wait 10 s: one slow answer must not fail the others.
   */
  const READ_TURN_MS = 2_000;
  const STOP_PATH = /^\/api\/v1\/nodes\/[^/]+\/effector\/stop$/;

  function createRequestGuard(sendRequest, pageAddress) {
    let isStopping = false;
    const openReads = new Set();
    const waitingReads = [];
    let openWriteCount = 0;

    const placesForReads = () =>
      isStopping ? Math.max(1, CONNECTIONS - CONNECTIONS_KEPT_FREE_OF_READS - openWriteCount) : Infinity;
    const mayBegin = () => openReads.size < placesForReads();

    function beginWaitingReads() {
      while (waitingReads.length && mayBegin()) waitingReads.shift().begin();
    }

    function giveWay(read) {
      read.gaveWay = true;
      read.controller.abort();
    }

    /** The place of a read that gives way is free, and taken, once its request has ended. */
    function makeRoom() {
      const staying = [...openReads].filter((read) => !read.gaveWay);
      while (staying.length > placesForReads()) giveWay(staying.pop());
      if (!waitingReads.length || openReads.size > staying.length || mayBegin()) return;
      const slowRead = staying.find((read) => read.hadItsTurn);
      if (slowRead) giveWay(slowRead);
    }

    function waitForTurn(read, callerSignal) {
      if (mayBegin()) {
        openReads.add(read);
        return Promise.resolve();
      }
      return new Promise((resolve, reject) => {
        const waiting = { begin: () => { openReads.add(read); resolve(); } };
        waitingReads.push(waiting);
        makeRoom();
        callerSignal?.addEventListener("abort", () => {
          const place = waitingReads.indexOf(waiting);
          if (place < 0) return;
          waitingReads.splice(place, 1);
          reject(callerSignal.reason);
        }, { once: true });
      });
    }

    async function sendWithin(limitMs, input, init, callerSignal, controller) {
      if (callerSignal?.aborted) throw callerSignal.reason;
      // Kept after the answer has begun: the caller can also give up on the rest of it.
      callerSignal?.addEventListener("abort", () => controller.abort(callerSignal.reason), { once: true });
      const limit = setTimeout(
        () => controller.abort(new DOMException(`no answer within ${limitMs / 1000} s`, "TimeoutError")), limitMs);
      try {
        return await sendRequest(input, { ...init, signal: controller.signal });
      } finally {
        clearTimeout(limit);
      }
    }

    async function sendRead(input, init, callerSignal) {
      for (;;) {
        if (callerSignal?.aborted) throw callerSignal.reason;
        const read = { controller: new AbortController(), gaveWay: false, hadItsTurn: false };
        await waitForTurn(read, callerSignal);
        const turn = setTimeout(() => { read.hadItsTurn = true; makeRoom(); }, READ_TURN_MS);
        try {
          return await sendWithin(READ_LIMIT_MS, input, init, callerSignal, read.controller);
        } catch (error) {
          if (!read.gaveWay || callerSignal?.aborted) throw error;
        } finally {
          clearTimeout(turn);
          openReads.delete(read);
          beginWaitingReads();
          makeRoom();
        }
      }
    }

    async function sendWrite(input, init, callerSignal) {
      openWriteCount += 1;
      makeRoom();
      try {
        return await sendWithin(WRITE_LIMIT_MS, input, init, callerSignal, new AbortController());
      } finally {
        openWriteCount -= 1;
        beginWaitingReads();
      }
    }

    function guardedFetch(input, init) {
      const isRequest = typeof Request !== "undefined" && input instanceof Request;
      const address = new URL(isRequest ? input.url : String(input), pageAddress());
      if (address.origin !== new URL(pageAddress()).origin) return sendRequest(input, init);
      if (STOP_PATH.test(address.pathname)) return sendRequest(input, { ...init, priority: "high" });
      const method = (init?.method ?? (isRequest ? input.method : "GET")).toUpperCase();
      const callerSignal = init?.signal ?? (isRequest ? input.signal : undefined);
      if (method === "GET") return sendRead(input, init, callerSignal);
      return sendWrite(input, init, callerSignal);
    }

    /** True with each press of Stop, false when no camera is being stopped any more. */
    function setStopping(stopping) {
      isStopping = stopping;
      if (stopping) {
        openReads.forEach(giveWay);
      } else {
        beginWaitingReads();
      }
    }

    return { fetch: guardedFetch, setStopping };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { createRequestGuard, READ_LIMIT_MS, READ_TURN_MS };
    return;
  }
  const browserFetch = root.fetch.bind(root);
  root.requestGuard = createRequestGuard(browserFetch, () => root.location.href);
  root.fetch = root.requestGuard.fetch;
})(globalThis);
