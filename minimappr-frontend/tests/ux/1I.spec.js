// Settings forms: only a readable number is ever sent, a blank is never 0, and typing survives
// polls, live events and refusals. Inputs are found by their visible label or key, not by their type.
const { expect, test } = require("./support/harness");
const { SCENE_NOW_NS } = require("./support/scene");

const NS_PER_SECOND = 1e9;
const CAMERA_PASSWORD = "Tr0ub4dor-cam";

const OVERLAY = {
  id: "plan", name: "Site plan", kind: "image", content_url: "/api/v1/overlays/plan/content", mime: "image/png",
  bounds: [], opacity: 0.8, storey: null, enabled: true, created_ns: 1, metadata: {},
};
const RULE = {
  id: "drones", enabled: true, scope: "detection",
  when: {
    label_categories: ["drone"], labels: [], min_confidence: 0.6, min_candidate_score: null, zone_ids: [],
    track_statuses: [], source_types: [], transcript_contains: [], reporting_modalities: [],
  },
  actions: [{ type: "alert", destination: "cop", priority: "normal", payload: {} }], cooldown_seconds: 30,
};
const PIPELINE_NODE = {
  node_id: "creek", audio_status: "recent", sample_rate_hz: 16000, stages: [], frame_gaps: 0, zero_padded_degraded: 0,
  mics: [{ label: "CH0", gain_db: 3, hp_hz: 120, lp_hz: 8000, smoothing: "off", rms_recent: [] }], audio_override: null,
};

const field = (scope, row, label) => scope.locator(row, { hasText: label }).locator("input").first();
const configGroup = (page, title) => page.locator(".config-group", { hasText: title });

/** Everything the settings pages ask for beyond the scene, and answers to their saves. */
test.beforeEach(async ({ api, scene }) => {
  scene.overlays = [structuredClone(OVERLAY)];
  let rules = [structuredClone(RULE)];
  let safety = { require_arm_for_action: false, min_action_interval_seconds: 5, no_go_zone_ids: ["zone-yard"] };
  const rulesAnswer = () => ({ json: { rules, path: "data/rules.json", source: "file" } });
  api.override("GET /api/v1/rules", rulesAnswer);
  api.override("PUT /api/v1/rules", ({ body }) => { rules = body.rules; return rulesAnswer(); });
  api.override("GET /api/v1/pipeline/nodes", { json: { active_pipeline: "python", nodes: [PIPELINE_NODE] } });
  api.override("PATCH /api/v1/pipeline/nodes/:id/audio", { json: { ok: true } });
  api.override("GET /api/v1/nodes/:id/safety", () => ({ json: safety }));
  api.override("PATCH /api/v1/nodes/:id/safety", ({ body }) => { safety = { ...safety, ...body }; return { json: safety }; });
  api.override("GET /api/v1/nodes/:id/effector/calibration", { status: 404, json: { detail: "No camera" } });
  api.override("GET /api/v1/nodes/:id/effector/status", { json: { state: "ready", armed: false } });
  api.override("GET /api/v1/nodes/:id/effector/snapshot.jpg", { status: 503, json: { detail: "No picture" } });
  api.override("GET /api/v1/integrations/hass/status", { json: { enabled: false, connection_state: "disabled" } });
  api.override("GET /api/v1/system/diagnostics", {
    json: { now_ns: SCENE_NOW_NS, uptime_ns: 1000 * NS_PER_SECOND },
  });
  api.override("PATCH /api/v1/nodes/:id", ({ params, body }) => {
    const node = scene.nodes.find((candidate) => candidate.id === params.id);
    Object.assign(node, body.overrides);
    Object.assign(node.overrides, body.overrides);
    if (body.capability_config) node.capability_config = body.capability_config;
    return { json: node };
  });
  api.override("PATCH /api/v1/overlays/:id", ({ body }) => ({ json: Object.assign(scene.overlays[0], body) }));
  api.override("PATCH /api/v1/config", ({ body }) => {
    for (const [key, value] of Object.entries(body)) {
      if (key.startsWith("hass_")) scene.config.hass[key.slice("hass_".length)] = value;
      else scene.config[key] = value;
    }
    return { json: { ...scene.config, restart_required: [] } };
  });
});

const FORMS = {
  "config panel": {
    address: "/settings/config",
    input: (page) => field(configGroup(page, "Audio & Trigger"), ".config-field", "audio_highpass_hz"),
    save: (page) => configGroup(page, "Audio & Trigger").locator(".btn-save"),
    route: "PATCH /api/v1/config", sent: (body) => body.audio_highpass_hz, exact: ["0", "41.80"],
  },
  "node position": {
    address: "/settings/nodes/creek",
    input: (page) => page.locator(".node-field-block", { hasText: "Position (x" }).locator(".node-xyz input").first(),
    save: (page) => page.getByRole("button", { name: "Pin position" }),
    route: "PATCH /api/v1/nodes/:id", sent: (body) => body.overrides.position_m[0], exact: ["0", "-0.5", "41.80"],
  },
  "node orientation": {
    address: "/settings/nodes/creek",
    input: (page) => page.locator(".node-field-block", { hasText: "Orientation (yaw" }).locator(".node-xyz input").first(),
    save: (page) => page.getByRole("button", { name: "Pin orientation" }),
    route: "PATCH /api/v1/nodes/:id", sent: (body) => body.overrides.orientation.yaw_deg, exact: ["0", "-0.5", "41.80"],
  },
  "audio pipeline": {
    address: "/settings/nodes/creek",
    input: (page) => page.locator(".mic-shared-row input").first(),
    save: (page) => page.locator(".pipeline-save-row").getByRole("button", { name: "Save" }),
    route: "PATCH /api/v1/pipeline/nodes/:id/audio", sent: (body) => body.hp_hz, exact: ["0", "41.80"],
  },
  "audio pipeline gain": {
    address: "/settings/nodes/creek",
    input: (page) => page.locator(".mic-table-row", { hasText: "CH0" }).locator("input"),
    save: (page) => page.locator(".pipeline-save-row").getByRole("button", { name: "Save" }),
    route: "PATCH /api/v1/pipeline/nodes/:id/audio", sent: (body) => body.mic_gains_db[0], exact: ["0", "-0.5", "41.80"],
  },
  "camera wizard": {
    address: "/settings/nodes", prepare: fillCameraWizard,
    input: (page) => field(page, ".node-branch label", "Latitude"),
    save: (page) => page.getByRole("button", { name: "Register Camera" }),
    route: "POST /api/v1/nodes", sent: (body) => body.position_geo.lat, exact: ["0", "-0.5", "41.80"],
  },
  overlays: {
    address: "/settings/overlays",
    input: (page) => field(page.locator(".overlay-card"), ".settings-field-row", "Opacity"),
    save: (page) => page.getByRole("button", { name: "Save geometry" }),
    route: "PATCH /api/v1/overlays/:id", sent: (body) => body.opacity, exact: ["0", "0.250"],
  },
  "rule cooldown": {
    address: "/settings/rules",
    input: (page) => field(page.locator(".rule-card"), ".settings-field-row", "Cooldown"),
    save: (page) => page.getByRole("button", { name: "Save rules" }),
    route: "PUT /api/v1/rules", sent: (body) => body.rules[0].cooldown_seconds, exact: ["0", "41.80"],
  },
  "rule minimum confidence": {
    address: "/settings/rules", blankIsNull: true,
    input: (page) => field(page.locator(".rule-card"), ".settings-field-row", /Min(imum)? confidence/i),
    save: (page) => page.getByRole("button", { name: "Save rules" }),
    route: "PUT /api/v1/rules", sent: (body) => body.rules[0].when.min_confidence, exact: ["0", "0.250"],
  },
  "Home Assistant": {
    address: "/settings/integrations",
    input: (page) => field(page, ".settings-field-row", "Publish interval"),
    save: (page) => page.locator(".integration-card").getByRole("button", { name: /^Save/ }).first(),
    route: "PATCH /api/v1/config", sent: (body) => body.hass_publish_interval_seconds, exact: ["41.80"],
  },
  safety: {
    address: "/settings/nodes/creek", blankIsNull: true, prepare: async (page, { scene }) => makeCamera(scene),
    prepareBeforeOpen: true,
    input: (page) => field(page, ".node-inline-field", "Min action interval"),
    save: (page) => page.getByRole("button", { name: "Save safety" }),
    route: "PATCH /api/v1/nodes/:id/safety", sent: (body) => body.min_action_interval_seconds, exact: ["0", "41.80"],
  },
  "camera height": {
    address: "/settings/nodes/creek", prepare: async (page, { scene }) => makeCamera(scene), prepareBeforeOpen: true,
    input: (page) => field(page, ".node-inline-field", "Camera height above ground"),
    save: (page) => page.getByRole("button", { name: "Save height" }),
    route: "PATCH /api/v1/nodes/:id", sent: (body) => body.capability_config.ptz_camera.height_above_ground_m,
    exact: ["0", "41.80"],
  },
};

function makeCamera(scene) {
  Object.assign(scene.nodes[0], { capabilities: ["ptz_camera"], node_type: "point" });
}

async function fillCameraWizard(page) {
  await page.getByRole("button", { name: /Add Node/ }).click();
  await page.locator(".node-wizard-card", { hasText: /camera/i }).click();
  const values = {
    "Camera ID": "cam-north", "Host / IP": "192.0.2.7", Password: CAMERA_PASSWORD, Latitude: "40", Longitude: "-88",
    "altitude above sea level": "220", "height above ground": "2.5",
  };
  for (const [label, value] of Object.entries(values)) await field(page, ".node-branch label", label).fill(value);
}

async function openForm(page, open, scene, form) {
  if (form.prepareBeforeOpen) await form.prepare(page, { scene });
  await open(form.address);
  if (form.prepare && !form.prepareBeforeOpen) await form.prepare(page, { scene });
  await expect(form.input(page)).toBeVisible();
}

/**
 * Typed, not filled: a browser drops letters typed into a number input, which is the fault.
 * The field keeps the focus: an error that appears on leaving it must not move Save away from the click.
 */
async function type(input, text) {
  await input.fill("");
  await input.pressSequentially(text);
}

const isLater = async (page) => page.waitForTimeout(300);

for (const [name, form] of Object.entries(FORMS)) {
  const unreadable = form.blankIsNull ? ["abc", "1e999", "-"] : ["", "abc", "1e999", "-"];

  test(`${name}: an unreadable number is not sent and is explained`, async ({ page, open, api, scene }) => {
    await openForm(page, open, scene, form);
    for (const text of unreadable) {
      await type(form.input(page), text);
      await form.save(page).click();
      await isLater(page);
      expect(api.requestsTo(form.route).map((request) => request.body), `after typing "${text}"`).toEqual([]);
      await expect(form.input(page)).toHaveValue(text);
      await expect(form.input(page)).toHaveAttribute("aria-invalid", "true");
      await expect(page.locator(".number-field-error")).toBeVisible();
      await expect(page.getByRole("alert").filter({ hasText: /^Not saved\./ })).toBeVisible();
    }
  });

  test(`${name}: a valid number is sent as typed`, async ({ page, open, api, scene }) => {
    if (form.route === "POST /api/v1/nodes") {
      // Refused, so that the form stays for the next number.
      api.override(form.route, { status: 409, json: { detail: "Node exists" } });
    }
    await openForm(page, open, scene, form);
    for (const [index, text] of form.exact.entries()) {
      await type(form.input(page), text);
      await form.save(page).click();
      await expect.poll(() => api.requestsTo(form.route).length).toBe(index + 1);
      expect(form.sent(api.requestsTo(form.route)[index].body)).toBe(Number(text));
      await expect(form.save(page)).not.toHaveText(/ing…|ing\.\.\./);
    }
  });

  if (form.blankIsNull) {
    test(`${name}: a blank is sent as "not set"`, async ({ page, open, api, scene }) => {
      await openForm(page, open, scene, form);
      await type(form.input(page), "");
      await form.save(page).click();
      await expect.poll(() => api.requestsTo(form.route).length).toBe(1);
      expect(form.sent(api.requestsTo(form.route)[0].body)).toBeNull();
    });
  }

  test(`${name}: a refusal keeps the draft and shows the reason`, async ({ page, open, api, scene }) => {
    api.override(form.route, {
      status: 422, json: { detail: [{ type: "value_error", loc: ["body", "field"], msg: "Out of the allowed range" }] },
    });
    await openForm(page, open, scene, form);
    const typed = form.exact.at(-1);
    await type(form.input(page), typed);
    await form.save(page).click();
    await expect(page.getByRole("alert").filter({ hasText: "Out of the allowed range" })).toBeVisible();
    await expect(form.input(page)).toHaveValue(typed);
  });
}

test("a node without a position shows blanks, and they cannot be pinned", async ({ page, open, api, scene }) => {
  Object.assign(scene.nodes[0], { position_m: null, reported_position_m: null, position_geo: null });
  const form = FORMS["node position"];
  await open(form.address);
  await expect(form.input(page)).toHaveValue("");
  await form.save(page).click();
  await isLater(page);
  expect(api.requestsTo(form.route)).toEqual([]);
});

test("the safety form is not offered while its stored values are unknown", async ({ page, open, api, scene }) => {
  makeCamera(scene);
  api.override("GET /api/v1/nodes/:id/safety", { status: 500, json: { detail: "broken" } });
  await open("/settings/nodes/creek");
  await expect(page.getByText("Could not load the safety settings")).toBeVisible();
  await expect(page.getByRole("button", { name: "Save safety" })).toHaveCount(0);
});

test("saving the safety interval keeps the no-go zones", async ({ page, open, api, scene }) => {
  makeCamera(scene);
  const form = FORMS.safety;
  await open(form.address);
  await type(form.input(page), "8");
  await form.save(page).click();
  await expect.poll(() => api.requestsTo(form.route).length).toBe(1);
  expect(api.requestsTo(form.route)[0].body.no_go_zone_ids).toEqual(["zone-yard"]);
});

test("camera calibration takes only readable coordinates", async ({ page, open, api, scene }) => {
  makeCamera(scene);
  const state = { supported: true, camera_position_m: [0, 0, 2], calibration: null, recorded_tag_ids: [7] };
  api.override("GET /api/v1/nodes/:id/effector/calibration", { json: state });
  for (const step of ["pointed-at", "fit"]) {
    api.override(`POST /api/v1/nodes/:id/effector/calibration/${step}`, { json: { status: "COMPLETED", ...state } });
  }
  const POINT = "POST /api/v1/nodes/:id/effector/calibration/pointed-at";
  const FIT = "POST /api/v1/nodes/:id/effector/calibration/fit";
  await open("/settings/nodes/creek");
  const point = page.locator(".ptz-calibration-row", { hasText: "looking at this point" });
  const tag = page.locator(".ptz-calibration-row", { hasText: "Tag 7" });
  const usePoint = point.getByRole("button");
  const calibrate = page.getByRole("button", { name: "Calibrate", exact: true });
  await type(point.locator("input").nth(1), "-0.5");
  await tag.locator("input").nth(1).fill("2");
  await tag.locator("input").nth(2).fill("1");
  for (const text of ["", "abc", "1e999", "-"]) {
    await type(point.locator("input").first(), text);
    await usePoint.click();
    await type(tag.locator("input").first(), text);
    await calibrate.click();
    await isLater(page);
    expect([...api.requestsTo(POINT), ...api.requestsTo(FIT)], `after typing "${text}"`).toEqual([]);
    await expect(point.locator("input").first()).toHaveValue(text);
  }
  await type(point.locator("input").first(), "41.80");
  await usePoint.click();
  await expect.poll(() => api.requestsTo(POINT).length).toBe(1);
  expect(api.requestsTo(POINT)[0].body).toEqual({ point: [41.8, -0.5] });
  await type(tag.locator("input").first(), "0");
  await calibrate.click();
  await expect.poll(() => api.requestsTo(FIT).length).toBe(1);
  expect(api.requestsTo(FIT)[0].body.tags).toEqual([{ tag_id: 7, position_m: [0, 2, 1] }]);
});

test("one saved config group leaves the draft of another", async ({ page, open, api, live, scene }) => {
  await open("/settings/config");
  const highpass = field(configGroup(page, "Audio & Trigger"), ".config-field", "audio_highpass_hz");
  const bandMin = field(configGroup(page, "Localization"), ".config-field", "localization_band_min_hz");
  await type(highpass, "75");
  await type(bandMin, "333");
  await configGroup(page, "Audio & Trigger").locator(".btn-save").click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(1);
  expect(api.requestsTo("PATCH /api/v1/config")[0].body).toEqual({ audio_highpass_hz: 75 });
  await expect(highpass).toHaveValue("75");
  await expect(bandMin).toHaveValue("333");

  // Someone else saves.
  scene.config = { ...scene.config, audio_lowpass_hz: 7000, localization_band_min_hz: 80 };
  live.send({ type: "config_updated", config: scene.config, server_time_ns: SCENE_NOW_NS });
  await isLater(page);
  await expect(bandMin).toHaveValue("333");
});

test("polls and the save of another block leave a node's drafts", async ({ page, open, api }) => {
  await open("/settings/nodes/creek");
  const highpass = FORMS["audio pipeline"].input(page);
  const yaw = FORMS["node orientation"].input(page);
  await type(highpass, "77");
  await type(yaw, "12.5");
  await type(FORMS["node position"].input(page), "3");
  await FORMS["node position"].save(page).click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/nodes/:id").length).toBe(1);
  const polls = api.requestsTo("GET /api/v1/pipeline/nodes").length;
  await expect.poll(() => api.requestsTo("GET /api/v1/pipeline/nodes").length, { timeout: 20_000 })
    .toBeGreaterThanOrEqual(polls + 2);
  await expect(highpass).toHaveValue("77");
  await expect(yaw).toHaveValue("12.5");
  await expect(FORMS["node position"].input(page)).toHaveValue("3");
});

test("restart required stays until the server has restarted", async ({ page, open, api, scene }) => {
  let uptimeSeconds = 1000;
  api.override("GET /api/v1/system/diagnostics", () => ({
    json: { now_ns: SCENE_NOW_NS, uptime_ns: uptimeSeconds * NS_PER_SECOND },
  }));
  api.override("PATCH /api/v1/config", ({ body }) => {
    Object.assign(scene.config, body);
    return { json: { ...scene.config, restart_required: "fusion_worker_count" in body ? ["fusion_worker_count"] : [] } };
  });
  await open("/settings/config");
  const notice = page.getByText(/restart required/i);
  await type(field(configGroup(page, "Tracking & Fusion"), ".config-field", "fusion_worker_count"), "3");
  await configGroup(page, "Tracking & Fusion").locator(".btn-save").click();
  await expect(notice).toContainText("fusion_worker_count");

  await type(field(configGroup(page, "Audio & Trigger"), ".config-field", "audio_highpass_hz"), "75");
  await configGroup(page, "Audio & Trigger").locator(".btn-save").click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(2);
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  await expect(notice).toBeVisible();
  await page.reload();
  await expect(notice).toBeVisible();
  const checks = api.requestsTo("GET /api/v1/system/diagnostics").length;
  await expect.poll(() => api.requestsTo("GET /api/v1/system/diagnostics").length, { timeout: 15_000 })
    .toBeGreaterThan(checks + 1);
  await expect(notice).toBeVisible();

  uptimeSeconds = 2;
  await expect(notice).toHaveCount(0, { timeout: 15_000 });
  await page.reload();
  await expect(page.locator(".rules-page")).toBeVisible();
  await expect(notice).toHaveCount(0);
});

test("a refusal that repeats the camera password is not shown with it", async ({ page, open, api, scene }) => {
  const logged = [];
  page.on("console", (message) => logged.push(message.text()));
  api.override("POST /api/v1/nodes", { status: 400, json: { detail: `Login failed for admin:${CAMERA_PASSWORD}` } });
  const form = FORMS["camera wizard"];
  await openForm(page, open, scene, form);
  await form.save(page).click();
  await expect(page.getByRole("alert").filter({ hasText: "The server refused this" })).toBeVisible();
  await expect(page.locator("body")).not.toContainText(CAMERA_PASSWORD);
  expect(logged.join("\n")).not.toContain(CAMERA_PASSWORD);
});

test("a typed broker password is sent as typed; an untouched one is not sent", async ({ page, open, api, scene }) => {
  scene.config.hass.mqtt_password = "***";
  await open("/settings/integrations");
  const save = FORMS["Home Assistant"].save(page);
  await type(FORMS["Home Assistant"].input(page), "9");
  await save.click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(1);
  expect(api.requestsTo("PATCH /api/v1/config")[0].body).toEqual({ hass_publish_interval_seconds: 9 });
  api.override("PATCH /api/v1/config", { status: 422, json: { detail: ["mqtt_password: 'pa ss ' is too weak"] } });
  await field(page, ".settings-field-row", "MQTT password").fill("pa ss ");
  await save.click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(2);
  expect(api.requestsTo("PATCH /api/v1/config")[1].body).toEqual({ hass_mqtt_password: "pa ss " });
  await expect(page.getByRole("alert").filter({ hasText: "Not saved." })).toBeVisible();
  await expect(page.locator("body")).not.toContainText("pa ss ");
});

test("more fusion workers than the server takes are not sent", async ({ page, open, api }) => {
  await open("/settings/config");
  const group = configGroup(page, "Tracking & Fusion");
  await type(field(group, ".config-field", "fusion_worker_count"), "5000000000");
  await group.locator(".btn-save").click();
  await expect(group.getByRole("alert").filter({ hasText: /^Not saved\. Sounds processed at the same time/ })).toBeVisible();
  await page.goto("/settings/integrations");
  await type(field(page, ".settings-field-row", "Detection off delay"), "5000000000");
  await FORMS["Home Assistant"].save(page).click();
  await expect(page.getByRole("alert").filter({ hasText: /^Not saved\. Detection off delay/ })).toBeVisible();
  expect(api.requestsTo("PATCH /api/v1/config")).toEqual([]);
});

test("a stored number beyond the limits can be corrected on its page", async ({ page, open, api, scene }) => {
  scene.config.fusion_worker_count = 5000000000;
  scene.config.hass.detection_off_delay_seconds = 5000000000;
  await open("/settings/config");
  const group = configGroup(page, "Tracking & Fusion");
  const workers = field(group, ".config-field", "fusion_worker_count");
  await expect(workers).toHaveValue("5000000000");
  await type(workers, "2");
  await group.locator(".btn-save").click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(1);
  expect(api.requestsTo("PATCH /api/v1/config")[0].body).toEqual({ fusion_worker_count: 2 });
  await page.goto("/settings/integrations");
  await expect(field(page, ".settings-field-row", "Detection off delay")).toHaveValue("5000000000");
});

test("a save whose answer cannot be read is not called unsaved", async ({ page, open, api }) => {
  api.override("PATCH /api/v1/config", { json: { trigger_rms: "loud" } });
  await open("/settings/config");
  const form = FORMS["config panel"];
  await type(form.input(page), "75");
  await form.save(page).click();
  await expect(page.getByRole("alert").filter({ hasText: "Saved, but" })).toBeVisible();
  await expect(page.getByText("Not saved")).toHaveCount(0);
});

for (const [where, key] of [["end", "End"], ["start", "Home"]]) {
  test(`typing at the ${where} of a stored password replaces its mask`, async ({ page, open, api, scene }) => {
    scene.config.hass.mqtt_password = "***";
    await open("/settings/integrations");
    const password = field(page, ".settings-field-row", "MQTT password");
    await password.focus();
    await password.press(key);
    await password.pressSequentially("zz");
    await expect(password).toHaveValue("zz");
    await FORMS["Home Assistant"].save(page).click();
    await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(1);
    expect(api.requestsTo("PATCH /api/v1/config")[0].body).toEqual({ hass_mqtt_password: "zz" });
  });
}

test("one backspace empties a stored password", async ({ page, open, api, scene }) => {
  scene.config.hass.mqtt_password = "***";
  await open("/settings/integrations");
  const password = field(page, ".settings-field-row", "MQTT password");
  await password.focus();
  await password.press("End");
  await password.press("Backspace");
  await expect(password).toHaveValue("");
  await FORMS["Home Assistant"].save(page).click();
  await expect.poll(() => api.requestsTo("PATCH /api/v1/config").length).toBe(1);
  expect(api.requestsTo("PATCH /api/v1/config")[0].body).toEqual({ hass_mqtt_password: "" });
});

test("rules that failed to load are not shown as none and cannot be saved", async ({ page, open, api }) => {
  api.override("GET /api/v1/rules", { status: 500, json: { detail: "rules file is unreadable" } });
  await open("/settings/rules");
  await expect(page.getByRole("alert").filter({ hasText: "rules file is unreadable" })).toBeVisible();
  await expect(page.getByText("No rules configured")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Save rules" })).toBeDisabled();
});

test("overlays that failed to load are not shown as none", async ({ page, open, api }) => {
  api.override("GET /api/v1/overlays", { status: 500, json: { detail: "disk error" } });
  await open("/settings/overlays");
  await expect(page.getByRole("alert").filter({ hasText: "disk error" })).toBeVisible();
  await expect(page.getByText("No overlays imported yet")).toHaveCount(0);
});

test("a rule's lists take commas and a broken payload is not saved", async ({ page, open, api }) => {
  await open("/settings/rules");
  const card = page.locator(".rule-card");
  await card.getByLabel("Zone IDs").pressSequentially("yard, pond");
  await expect(card.getByLabel("Zone IDs")).toHaveValue("yard, pond");
  await card.getByLabel("Payload JSON").fill("{");
  await page.getByRole("button", { name: "Save rules" }).click();
  await expect(page.locator(".rules-toolbar").getByRole("alert")).toContainText("payload is not valid JSON");
  expect(api.requestsTo("PUT /api/v1/rules")).toEqual([]);
  await card.getByLabel("Payload JSON").fill("{}");
  await page.getByRole("button", { name: "Save rules" }).click();
  await expect.poll(() => api.requestsTo("PUT /api/v1/rules").length).toBe(1);
  expect(api.requestsTo("PUT /api/v1/rules")[0].body.rules[0].when.zone_ids).toEqual(["yard", "pond"]);
});
