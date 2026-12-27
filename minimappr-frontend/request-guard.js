/**
 * Every request of the page goes through here, so that a camera's Stop never waits behind others.
 *
 * A browser has about six connections to one server. Requests that hang can take them all, and
 * then Stop waits in the browser. So each request has a limit, and while a camera is being stopped
 * no more reads (GET) are open than leave a connection for Stop. The newest ones above that are put
 * aside and asked again, each once at most: a slow server must still get to answer every read.
 * Writes are never cut off for a Stop: nobody could say whether they were carried out.
 */
(function (root) {
  "use strict";

  /** Until the answer begins. Callers with a shorter limit (60 s at most) abort by themselves. */
  const READ_LIMIT_MS = 90_000;
  /** Longer than a camera action can take, and enough for a large upload. */
  const WRITE_LIMIT_MS = 300_000;
  const CONNECTIONS = 6;
  /**
   * For what cannot be seen here, such as a sound or the rest of a long answer. Reads can use it
   * between two Stops; it is freed when a Stop is sent, unless the last one was answered.
   */
  const SPARE_CONNECTIONS = 1;
  /** One read that hangs must not hold up the others, so the spare one goes before the second. */
  const READS_BEFORE_SPARE = 2;
  const STOP_PATH = /^\/api\/v1\/nodes\/[^/]+\/effector\/stop$/;

  function createRequestGuard(sendRequest, pageAddress, countLoadingPictures = () => 0) {
    let isStopping = false;
    /** By the address of their Stop: how many are open, and whether the last was answered, if only with an error. */
    const stoppedCameras = new Map();
    /** The oldest first. */
    const openReads = new Set();
    const waitingReads = [];
    let openWriteCount = 0;
    /**
     * Whether nothing was answered between two Stops. If something was, connections come free all
     * the time, and a repeated Stop gets the next one; else one must be kept for it.
     */
    let isServerSilent = false;
    let wasAnyAnswered = false;

    function freeConnections() {
      const kept = [...stoppedCameras.values()].map(({ openCount }) => (isServerSilent ? Math.max(1, openCount) : 1));
      const forStops = kept.reduce((sum, count) => sum + count, 0);
      return CONNECTIONS - Math.max(1, forStops) - openWriteCount - countLoadingPictures();
    }
    const placesForReads = () => (isStopping ? Math.max(1, freeConnections()) : Infinity);
    function placesBesidesSpare() {
      const places = placesForReads();
      return places > READS_BEFORE_SPARE ? places - SPARE_CONNECTIONS : places;
    }
    /** Those that were put aside stay so few that no Stop has to do it again. */
    function mayBegin(read) {
      if (openReads.size >= placesForReads()) return false;
      return !read.wasPutAside || [...openReads].filter((open) => open.wasPutAside).length < placesBesidesSpare();
    }

    function beginWaitingReads() {
      for (;;) {
        const next = waitingReads.findIndex(({ read }) => mayBegin(read));
        if (next < 0) return;
        waitingReads.splice(next, 1)[0].begin();
      }
    }

    function noteAnswer() {
      wasAnyAnswered = true;
      isServerSilent = false;
    }

    /** The place of a read that is put aside is free once its request has ended. */
    function keepReads(count) {
      const staying = [...openReads].filter((read) => !read.controller.signal.aborted).reverse();
      const inOrder = [...staying.filter((read) => !read.wasPutAside), ...staying.filter((read) => read.wasPutAside)];
      for (const read of inOrder.slice(0, Math.max(0, staying.length - count))) {
        read.wasPutAside = true;
        read.isPutAside = true;
        read.controller.abort();
      }
    }

    function waitForTurn(read, callerSignal) {
      if (mayBegin(read)) {
        openReads.add(read);
        return Promise.resolve();
      }
      return new Promise((resolve, reject) => {
        const waiting = { read, begin: () => { openReads.add(read); resolve(); } };
        if (read.wasPutAside) waitingReads.unshift(waiting);
        else waitingReads.push(waiting);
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
      const read = { controller: null, isPutAside: false, wasPutAside: false };
      for (;;) {
        if (callerSignal?.aborted) throw callerSignal.reason;
        read.controller = new AbortController();
        read.isPutAside = false;
        await waitForTurn(read, callerSignal);
        try {
          const answer = await sendWithin(READ_LIMIT_MS, input, init, callerSignal, read.controller);
          noteAnswer();
          return answer;
        } catch (error) {
          if (!read.isPutAside || callerSignal?.aborted) throw error;
        } finally {
          openReads.delete(read);
          beginWaitingReads();
        }
      }
    }

    async function sendWrite(input, init, callerSignal) {
      openWriteCount += 1;
      keepReads(placesForReads());
      try {
        return await sendWithin(WRITE_LIMIT_MS, input, init, callerSignal, new AbortController());
      } finally {
        openWriteCount -= 1;
        beginWaitingReads();
      }
    }

    async function sendStop(address, input, init) {
      const camera = stoppedCameras.get(address) ?? { openCount: 0, isLastAnswered: false };
      stoppedCameras.set(address, camera);
      // One that is still open has its connection.
      const isSpareNeeded = !camera.isLastAnswered && camera.openCount === 0;
      camera.openCount += 1;
      isServerSilent = camera.openCount > 1 && !wasAnyAnswered;
      wasAnyAnswered = false;
      camera.isLastAnswered = false;
      // Not even the last read stays if Stop has no other connection.
      keepReads(Math.max(0, Math.min(freeConnections(), isSpareNeeded ? placesBesidesSpare() : Infinity)));
      try {
        const answer = await sendRequest(input, { ...init, priority: "high" });
        camera.isLastAnswered = true;
        noteAnswer();
        return answer;
      } finally {
        camera.openCount -= 1;
        beginWaitingReads();
      }
    }

    function guardedFetch(input, init) {
      const isRequest = typeof Request !== "undefined" && input instanceof Request;
      const address = new URL(isRequest ? input.url : String(input), pageAddress());
      if (address.origin !== new URL(pageAddress()).origin) return sendRequest(input, init);
      if (STOP_PATH.test(address.pathname)) return sendStop(address.pathname, input, init);
      const method = (init?.method ?? (isRequest ? input.method : "GET")).toUpperCase();
      const callerSignal = init?.signal ?? (isRequest ? input.signal : undefined);
      if (method === "GET") return sendRead(input, init, callerSignal);
      return sendWrite(input, init, callerSignal);
    }

    /** True with each press of Stop, false when no camera is being stopped any more. */
    function setStopping(stopping) {
      isStopping = stopping;
      if (stopping) {
        keepReads(placesBesidesSpare());
      } else {
        stoppedCameras.clear();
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
  const countLoadingPictures = () => [...root.document.images]
    .filter((image) => !image.complete && image.src.startsWith(`${root.location.origin}/api/`)).length;
  root.requestGuard = createRequestGuard(browserFetch, () => root.location.href, countLoadingPictures);
  root.fetch = root.requestGuard.fetch;
})(globalThis);
