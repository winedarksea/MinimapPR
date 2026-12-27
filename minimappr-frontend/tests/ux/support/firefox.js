// Where Playwright's Firefox is not what a person's Firefox is. Nothing here changes the page.

/** A reload as by the user. Playwright's own skips `beforeunload` in Firefox and adds an entry to the history. */
async function reloadFromPage(page, { waitUntil = "load", timeout } = {}) {
  const loaded = page.waitForEvent(waitUntil, { timeout });
  await page.evaluate(() => location.reload());
  await loaded;
}

/** Repairs `page` for the harness. */
function actLikeAPersonsFirefox(page, { isMobile }) {
  page.reload = (options) => reloadFromPage(page, options);
  if (!isMobile) return;
  // With `isMobile` a page without a viewport tag stays 980 px wide, and Playwright waits forever for the size it asked for.
  const setViewportSize = page.setViewportSize.bind(page);
  page.setViewportSize = async (size) => {
    if (page.url() === "about:blank") await page.setContent('<meta name="viewport" content="width=device-width">');
    return setViewportSize(size);
  };
}

const SILENCE = (() => {
  const wav = Buffer.alloc(44 + 1600);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + 1600, 4);
  wav.write("WAVEfmt ", 8);
  [[16, 16, 4], [20, 1, 2], [22, 1, 2], [24, 8000, 4], [28, 16000, 4], [32, 2, 2], [34, 16, 2]].forEach(
    ([offset, value, size]) => wav.writeUIntLE(value, offset, size));
  wav.write("data", 36);
  wav.writeUInt32LE(1600, 40);
  return `data:audio/wav;base64,${wav.toString("base64")}`;
})();

/** Without a sound device Firefox reports an error for every clip; Chromium plays into nothing. */
async function hasSoundDevice(browser) {
  const page = await browser.newPage();
  try {
    await page.setContent(`<button>play</button><audio src="${SILENCE}"></audio>`);
    await page.evaluate(() => {
      const audio = document.querySelector("audio");
      globalThis.outcome = new Promise((resolve) => {
        audio.addEventListener("ended", () => resolve(!audio.error));
        audio.addEventListener("error", () => resolve(false));
      });
      document.querySelector("button").onclick = () => audio.play().catch(() => {});
    });
    await page.click("button");
    return await page.evaluate(() => globalThis.outcome);
  } finally {
    await page.close();
  }
}

module.exports = { actLikeAPersonsFirefox, hasSoundDevice };
