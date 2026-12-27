// The review form and the buttons: readable in both themes, of one family, with messages in view.
const { VIEWPORTS, expect, test } = require("./support/harness");
const { findDetection } = require("./support/scene");

const REVIEW = "PATCH /api/v1/detections/:id/review";
const LOWEST_CONTRAST = 4.5; // WCAG AA for text of this size
const TOUCH_PX = 44;
const THEMES = ["dark", "light"];

/** Every way a button is coloured, on the page background. */
const BUTTON_ROLES = [
  "btn-sm", "btn-sm btn-primary", "btn-primary", "btn-save", "btn-sm btn-sm--primary", "btn-sm btn-danger",
  "btn-sm btn-sm--danger", "btn-sm btn-ack", "btn-sm active", "btn-sm btn-sm--active", "btn-sm classifier-chip active",
  "btn-sm ptz-stop-button", "btn-record btn-record--start", "btn-record btn-record--stop",
];
/** The large one of the Record page is higher on purpose. */
const isFamilySize = (role) => !role.includes("btn-record");

const useTheme = (page, theme) => page.addInitScript((name) => localStorage.setItem("mmp.theme", name), theme);
const actionBar = (page) => page.getByRole("group", { name: "Decision" });
const button = (root, name) => root.getByRole("button", { name, exact: true });

/** Contrast of an element's text with what is painted behind it, translucent layers included. */
function textContrast(element) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 1;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const layers = [];
  for (let box = element; box; box = box.parentElement) layers.unshift(getComputedStyle(box).backgroundColor);
  const paint = (colors) => {
    context.clearRect(0, 0, 1, 1);
    for (const color of colors) {
      context.fillStyle = color;
      context.fillRect(0, 0, 1, 1);
    }
    return [...context.getImageData(0, 0, 1, 1).data].slice(0, 3);
  };
  const luminance = (rgb) => {
    const [red, green, blue] = rgb
      .map((value) => value / 255)
      .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4));
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
  };
  const pair = [luminance(paint(layers)), luminance(paint([...layers, getComputedStyle(element).color]))];
  return (Math.max(...pair) + 0.05) / (Math.min(...pair) + 0.05);
}

/** What the harness has no answer for; the pages show their buttons without it. */
function refuseOtherPages(api) {
  for (const name of ["cameras", "recordings", "rules"]) {
    api.override(`GET /api/v1/${name}`, { status: 503, json: { detail: "Not part of this test" } });
  }
}

/** One button of each role, over the page. */
async function showEveryRole(page) {
  await page.evaluate((roles) => {
    // Colours that fade in would be measured half way.
    document.head.insertAdjacentHTML("beforeend", "<style>* { transition: none !important; animation: none !important }</style>");
    const board = document.createElement("div");
    board.id = "roles";
    board.style.cssText =
      "position:fixed;inset:0;z-index:5000;display:flex;flex-wrap:wrap;gap:12px;align-items:center;" +
      "align-content:start;padding:12px;background:var(--md-sys-color-surface)";
    for (const role of roles) {
      const button = document.createElement("button");
      button.className = role;
      button.textContent = role;
      board.append(button);
    }
    document.body.append(board);
  }, BUTTON_ROLES);
  return page.locator("#roles button");
}

for (const theme of THEMES) {
  test(`every kind of button can be read, also under the pointer · ${theme}`, async ({ page, open }) => {
    await useTheme(page, theme);
    await open("/review");
    await expect(actionBar(page)).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    const buttons = await showEveryRole(page);
    const unreadable = [];
    for (const [index, role] of BUTTON_ROLES.entries()) {
      for (const state of ["at rest", "under the pointer"]) {
        if (state === "at rest") await page.mouse.move(0, 890);
        else await buttons.nth(index).hover();
        const contrast = await buttons.nth(index).evaluate(textContrast);
        if (contrast < LOWEST_CONTRAST) unreadable.push(`${role} ${state}: ${contrast.toFixed(1)}`);
      }
    }
    expect(unreadable).toEqual([]);
  });

  test(`the buttons of the pages can be read · ${theme}`, async ({ page, open, api }) => {
    refuseOtherPages(api);
    await useTheme(page, theme);
    for (const [address, ready] of [
      ["/review", ".detection-review-actions"], ["/analysis/labels/American%20Robin", ".label-recent-table .btn-sm"],
      ["/audio/record", ".btn-record"], ["/settings/nodes", ".node-table"], ["/settings/rules", ".rules-page .btn-primary"],
    ]) {
      await open(address);
      await expect(page.locator(ready).first()).toBeVisible();
      const family = page.locator(":is(.btn-sm, .btn-primary, .btn-save, .btn-record):visible:not(:disabled)");
      await expect(family.first()).toBeVisible();
      const contrasts = await family.evaluateAll(
        (found, source) => {
          const measure = new Function(`return (${source})`)();
          return found.map((element) => [element.textContent, measure(element)]);
        },
        textContrast.toString(),
      );
      expect(contrasts.length).toBeGreaterThan(0);
      expect(contrasts.filter(([, contrast]) => contrast < LOWEST_CONTRAST), address).toEqual([]);
    }
  });
}

test("the buttons are of one family: font, height, shape and focus ring", async ({ page, open }) => {
  await open("/review");
  await expect(actionBar(page)).toBeVisible();
  const buttons = await showEveryRole(page);
  const looks = [];
  for (const [index, role] of BUTTON_ROLES.entries()) {
    // The focus as the keyboard gives it.
    await page.keyboard.press("Shift");
    await buttons.nth(index).focus();
    looks.push(await buttons.nth(index).evaluate((element, name) => {
      const { fontFamily, fontWeight, borderRadius, outlineColor, outlineStyle, outlineWidth, fontSize } = getComputedStyle(element);
      return {
        role: name, height: element.getBoundingClientRect().height, fontSize,
        shared: [fontFamily.split(",")[0], fontWeight, borderRadius, outlineColor, outlineStyle, outlineWidth].join(" "),
      };
    }, role));
  }
  expect(looks[0].shared).toMatch(/^"?Inter/);
  expect(looks[0].shared).toMatch(/solid 2px$/);
  expect(looks.filter((look) => look.shared !== looks[0].shared)).toEqual([]);
  const sized = looks.filter((look) => isFamilySize(look.role));
  expect(sized.filter((look) => look.height !== sized[0].height || look.fontSize !== sized[0].fontSize)).toEqual([]);
});

test("plain controls use the font of the page", async ({ page, open, api }) => {
  refuseOtherPages(api);
  for (const address of ["/review", "/settings/config", "/settings/nodes", "/audio/record", "/analysis/daily", "/cop"]) {
    await open(address);
    await expect(page.locator("button:visible").nth(3)).toBeVisible();
    const strangers = await page.locator(":is(button, input, select, textarea):visible").evaluateAll((controls) =>
      controls
        // The map library's own buttons have signs only.
        .filter((control) => !control.closest(".maplibregl-ctrl"))
        .filter((control) => !/Inter|monospace|Material Symbols/.test(getComputedStyle(control).fontFamily))
        .map((control) => control.outerHTML.slice(0, 120)));
    expect(strangers, address).toEqual([]);
  }
});

test("the fields of the review form look like those of the settings", async ({ page, open }) => {
  const lookOf = (field) => field.evaluate((element) => {
    const { backgroundColor, borderColor, borderRadius, color, fontSize, fontWeight } = getComputedStyle(element);
    return { backgroundColor, borderColor, borderRadius, color, fontSize, fontWeight };
  });
  await open("/settings/config");
  const settingsLook = await lookOf(page.locator(".config-field input[type=text], .config-field input[type=number]").first());
  await open("/review");
  const fields = page.locator(".detection-review-grid :is(input, select, textarea)");
  await expect(fields.first()).toBeEnabled();
  expect(await fields.count()).toBe(5);
  for (const field of await fields.all()) {
    expect(await lookOf(field)).toEqual(settingsLook);
    expect((await field.boundingBox()).height).toBeGreaterThanOrEqual(32);
  }
});

test.describe("on a phone", () => {
  test.use({ viewport: VIEWPORTS.phone, hasTouch: true });

  test("a save that failed says so beside the buttons, without scrolling", async ({ page, open, api }) => {
    api.override(REVIEW, () => ({ status: 503, json: { detail: "The database is busy" } }));
    await open("/review");
    await expect(button(actionBar(page), "Confirm")).toBeEnabled();
    for (const field of await page.locator(".detection-review-grid :is(input, select, textarea)").all()) {
      expect((await field.boundingBox()).height).toBeGreaterThanOrEqual(TOUCH_PX);
    }
    await button(actionBar(page), "Confirm").tap();
    const message = page.getByRole("alert").filter({ hasText: "Not saved" });
    await expect(message).toBeInViewport({ ratio: 1 });
    const isCovered = await message.evaluate((element) => {
      const { left, top, width, height } = element.getBoundingClientRect();
      return !element.contains(document.elementFromPoint(left + width / 2, top + height / 2));
    });
    expect(isCovered).toBe(false);
    await expect(button(actionBar(page), "Confirm")).toBeInViewport({ ratio: 1 });
    // Right above the buttons, which stay where they were.
    const [messageBox, buttonBox] = [await message.boundingBox(), await button(actionBar(page), "Confirm").boundingBox()];
    expect(buttonBox.y - (messageBox.y + messageBox.height)).toBeLessThan(24);
    expect(buttonBox.y).toBeGreaterThan(messageBox.y);
  });

  test("the page of a call fits the width, with all its ways on", async ({ page, open }) => {
    await open("/audio/d/call-0");
    await expect(page.getByRole("link", { name: "Show on map" })).toBeInViewport({ ratio: 1 });
    const content = page.locator(".page-content");
    expect(await content.evaluate((element) => element.scrollWidth - element.clientWidth)).toBeLessThanOrEqual(0);
  });
});

test("a failed save on a large screen leaves the buttons where they are", async ({ page, open, api }) => {
  api.override(REVIEW, () => ({ status: 503, json: { detail: "The database is busy" } }));
  await open("/review");
  const confirm = button(actionBar(page), "Confirm");
  await expect(confirm).toBeEnabled();
  const before = await confirm.boundingBox();
  await confirm.click();
  await expect(page.getByRole("alert").filter({ hasText: "Not saved" })).toBeInViewport({ ratio: 1 });
  expect((await confirm.boundingBox()).y).toBe(before.y);
});

test("times are local and name their zone, with UTC in the tooltip", async ({ page, open }) => {
  await open("/review");
  const heard = page.locator(".audio-meta time").first();
  await expect(heard).toHaveText("2026-06-10 09:59:40 −05:00");
  await expect(heard).toHaveAttribute("title", "2026-06-10 14:59:40 UTC");
  await expect(heard).toHaveAttribute("datetime", "2026-06-10T14:59:40.000Z");
  await expect(page.locator(".topbar-clock")).toHaveText(/^\s*10:00:00 −05:00\s*15:00:00 UTC\s*$/);
  await open("/analysis/labels/American%20Robin");
  await expect(page.locator(".label-recent-table time").first()).toHaveAttribute("title", "2026-06-10 14:59:40 UTC");
});

test("a call is opened with “Open clip”, and its heading names the sound and the time", async ({ page, open }) => {
  await open("/analysis/labels/American%20Robin");
  const row = page.locator(".label-recent-table tbody tr").first();
  const controls = row.getByRole("cell").last().locator(":is(button, a):visible");
  await expect(controls).toHaveText(["▶", "Download", "Open clip", "Full page"]);
  const boxes = await controls.evaluateAll((found) => found.map((element) => element.getBoundingClientRect().toJSON()));
  for (let index = 1; index < boxes.length; index += 1) {
    expect(boxes[index].left - boxes[index - 1].right).toBeGreaterThanOrEqual(4);
  }
  await button(row, "Open clip").click();
  const heading = page.getByRole("dialog", { name: "Audio analysis drawer" }).getByRole("heading", { level: 2 });
  await expect(heading).toHaveText(/American Robin\s*2026-06-10 09:59:40 −05:00/);
  await expect(heading).not.toContainText("call-0");
});

const MAP_PLACES = [["call-2", "Song Sparrow", true], ["call-3", "Blue Jay", true], ["call-1", "American Robin", false]];
for (const [id, name, isOffered] of MAP_PLACES) {
  test(`from Review to the map: ${id}, ${name}`, async ({ page, open, map, scene }) => {
    // Older than what the live lists hold.
    const [stored] = findDetection(scene, id);
    scene.analytics_label_detail.recent.push(stored);
    await open(`/review?call=${id}`);
    await expect(button(actionBar(page), "Confirm")).toBeEnabled();
    const link = page.getByRole("link", { name: "Show on map" });
    if (!isOffered) return expect(link).toHaveCount(0);
    scene.detections = scene.detections.filter((call) => call.id !== id);
    await link.click();
    await expect(page).toHaveURL(/\/cop$/);
    await expect.poll(() => map.featureIds("cop-highlight")).toEqual([id]);
    await expect(page.getByLabel("Selected entity inspector")).toContainText(name);
    const place = id === "call-3" ? stored.feature_summary.localization_solve_bearing.origin_geo : stored.position_geo;
    await expect.poll(() => page.evaluate(({ lat, lon }) => {
      const center = globalThis.__uxMaps.at(-1).getCenter();
      return Math.abs(center.lat - lat) + Math.abs(center.lng - lon);
    }, place)).toBeLessThan(1e-4);
  });
}
