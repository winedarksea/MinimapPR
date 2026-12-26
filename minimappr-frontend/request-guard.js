/**
 * Every request of the page goes through here, so that a camera's Stop never waits behind others.
 *
 * A browser has about six connections to one server. Requests that hang can take them all, and
 * then Stop waits in the browser. So each request has a limit, and while a camera is being stopped
 * reads (GET) give up their connections and go on one at a time; their callers only see a delay.
 * Writes are never cut off for a Stop: nobody could say whether they were carried out.
 */
(function (root) {
  "use strict";

  /** Until the answer begins. Callers with a shorter limit (60 s at most) abort by themselves. */
  const READ_LIMIT_MS = 90_000;
  /** Longer than a camera action can take, and enough for a large upload. */
  const WRITE_LIMIT_MS = 300_000;
  /** Two cameras, each with an action and a Stop, leave two connections; one is for a picture or sound. */
  const READS_AT_A_TIME_WHILE_STOPPING = 1;
  const STOP_PATH = /^\/api\/v1\/nodes\/[^/]+\/effector\/stop$/;

  function createRequestGuard(sendRequest, pageAddress) {
    let isStopping = false;
    const openReads = new Set();
    const waitingReads = [];

    const mayBegin = () => !isStopping || openReads.size < READS_AT_A_TIME_WHILE_STOPPING;

    function beginWaitingReads() {
      while (waitingReads.length && mayBegin()) waitingReads.shift().begin();
    }

    function waitForTurn(read, callerSignal) {
      if (mayBegin()) {
        openReads.add(read);
        return Promise.resolve();
      }
      return new Promise((resolve, reject) => {
        const waiting = { begin: () => { openReads.add(read); resolve(); } };
        waitingReads.push(waiting);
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
        const read = { controller: new AbortController(), gaveWay: false };
        await waitForTurn(read, callerSignal);
        try {
          return await sendWithin(READ_LIMIT_MS, input, init, callerSignal, read.controller);
        } catch (error) {
          if (!read.gaveWay || callerSignal?.aborted) throw error;
        } finally {
          openReads.delete(read);
          beginWaitingReads();
        }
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
      return sendWithin(WRITE_LIMIT_MS, input, init, callerSignal, new AbortController());
    }

    /** True with each press of Stop, false when no camera is being stopped any more. */
    function setStopping(stopping) {
      isStopping = stopping;
      if (stopping) {
        for (const read of openReads) {
          read.gaveWay = true;
          read.controller.abort();
        }
      } else {
        beginWaitingReads();
      }
    }

    return { fetch: guardedFetch, setStopping };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { createRequestGuard, READ_LIMIT_MS };
    return;
  }
  const browserFetch = root.fetch.bind(root);
  root.requestGuard = createRequestGuard(browserFetch, () => root.location.href);
  root.fetch = root.requestGuard.fetch;
})(globalThis);
