// Answers /api requests from the scene, records them, and lets a test replace any answer.
// It knows no endpoint silently: an address without an answer is reported and fails the test.
const { chirpWav, findDetection, SCENE_NOW_NS } = require("./scene");

const json = (value, status = 200) => ({ status, json: value });
const notFound = (detail) => json({ detail }, 404);

function compilePath(pattern) {
  const names = [];
  const source = pattern
    .split("/")
    .map((part) => {
      if (!part.startsWith(":")) return part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      names.push(part.slice(1));
      return "([^/]+)";
    })
    .join("/");
  const expression = new RegExp(`^${source}$`);
  return (path) => {
    const match = expression.exec(path);
    return match && Object.fromEntries(names.map((name, index) => [name, decodeURIComponent(match[index + 1])]));
  };
}

function reviewDetection(scene, { params, body }) {
  const copies = findDetection(scene, params.id);
  if (!copies.length) return notFound("Detection not found");
  const label = body.review_label ?? null;
  const reviewed = {
    review_state: body.review_state ?? copies[0].review_state,
    review_label: label,
    review_label_id: label && `lbl-${label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`,
    review_label_category: label && (body.review_label_category ?? copies[0].label_category),
    review_notes: body.review_notes ?? null,
    // Later than the stored one, in steps a JavaScript number can hold.
    review_updated_ns: Math.max(SCENE_NOW_NS, (copies[0].review_updated_ns ?? 0) + 1e9),
    promote_to_training: body.promote_to_training ?? false,
    // As the server: without a promotion the kind is kept as a mark.
    training_example_kind: body.training_example_kind ?? (body.promote_to_training ? "positive" : null),
  };
  if (reviewed.review_state === "rejected" && label) {
    return json({ detail: "Rejected detections cannot carry a review label" }, 400);
  }
  if (reviewed.promote_to_training && reviewed.review_state !== "confirmed") {
    return json({ detail: "Training promotion requires confirmed review state" }, 400);
  }
  // As the server: refused when the form was opened with an older review, unless nothing would change.
  const isOutdated = "expected_review_updated_ns" in body
    && body.expected_review_updated_ns !== (copies[0].review_updated_ns ?? null);
  const wouldChange = Object.keys(reviewed)
    .some((name) => !["review_updated_ns", "review_label_id"].includes(name) && reviewed[name] !== copies[0][name]);
  if (isOutdated && wouldChange) {
    return json({ detail: { code: "review_changed_elsewhere", message: "changed", detection: copies[0] } }, 409);
  }
  copies.forEach((detection) => Object.assign(detection, reviewed));
  return json(copies[0]);
}

/** As the server: the asked statuses, newest first, then the limit. */
function listAlerts(scene, { query }) {
  const statuses = query.getAll("status");
  const asked = scene.alerts.filter((alert) => !statuses.length || statuses.includes(alert.status));
  return json(asked.sort((a, b) => b.timestamp_ns - a.timestamp_ns).slice(0, Number(query.get("limit") ?? 100)));
}

function updateAlert(scene, { params, query }) {
  const alert = scene.alerts.find((candidate) => candidate.id === params.id);
  if (!alert) return notFound("Alert not found");
  alert.status = query.get("status");
  return json({ ok: true, alert_id: alert.id, status: alert.status });
}

function labelDetail(scene, { params }) {
  // Only this label was recorded; an invented history for another would test nothing.
  return params.label === scene.analytics_label_detail.label ? json(scene.analytics_label_detail) : null;
}

const isDecided = (scene, id) => (findDetection(scene, id)[0]?.review_state ?? "unreviewed") !== "unreviewed";

/** One page with the recorded calls that have no decision yet. The toggles are only echoed. */
function listReviewQueue(scene, { query }) {
  const calls = scene.review_queue.calls.filter((call) => !isDecided(scene, call.id));
  const toggles = { include_uncertain: query.get("include_uncertain") === "true", all_sounds: query.get("all_sounds") === "true" };
  return json({ ...scene.review_queue, scope: { ...scene.review_queue.scope, ...toggles }, calls, total: calls.length });
}

function reviewQueueCall(scene, { params }) {
  const [detection] = findDetection(scene, params.id);
  if (!detection) return notFound("Detection not found");
  const { id, label, label_category, label_confidence, timestamp_ns, source_node_id, review_updated_ns } = detection;
  const listed = scene.review_queue.calls.find((call) => call.id === id);
  return json({
    scope: scene.review_queue.scope,
    call: listed ?? {
      id, label, label_category, label_confidence, timestamp_ns, source_node_id, review_updated_ns,
      has_clip: Boolean(detection.snippet_path), is_alert_linked: false,
    },
    not_listed_because: isDecided(scene, id) ? ["decided"] : [],
  });
}

const byId = (list, id, name) => {
  const found = list.find((candidate) => candidate.id === id);
  return found ? json(found) : notFound(`${name} not found`);
};

const SCENE_ROUTES = {
  "GET /api/v1/nodes": (scene) => json(scene.nodes),
  "GET /api/v1/nodes/omni-detection-summary": (scene) => json(scene.omni_detection_summary),
  "GET /api/v1/nodes/:id": (scene, { params }) => byId(scene.nodes, params.id, "Node"),
  "GET /api/v1/tracks": (scene) => json(scene.tracks),
  "GET /api/v1/detections": (scene) => json(scene.detections),
  "GET /api/v1/detections/:id": (scene, { params }) => {
    const [detection] = findDetection(scene, params.id);
    return detection ? json(detection) : notFound("Detection not found");
  },
  "GET /api/v1/detections/:id/audio": (scene, { params }) =>
    findDetection(scene, params.id)[0]?.snippet_path
      ? { status: 200, body: chirpWav(), contentType: "audio/wav" }
      : notFound("No audio for this detection"),
  "GET /api/v1/detections/:id/similar": () => notFound("Detection has no stored embedding"),
  "PATCH /api/v1/detections/:id/review": reviewDetection,
  "GET /api/v1/labels": (scene) => json(scene.known_labels),
  "GET /api/v1/alerts": listAlerts,
  "PATCH /api/v1/alerts/:id": updateAlert,
  "GET /api/v1/cop/status": (scene) => json(scene.cop_status),
  "GET /api/v1/fusion/status": (scene) => json(scene.fusion_status),
  "GET /api/v1/config": (scene) => json(scene.config),
  "GET /api/v1/system/diagnostics": () => json({ housekeeping: { last_cycle_seconds: 0.1, steps: {} } }),
  "GET /api/v1/zones": (scene) => json(scene.zones),
  "GET /api/v1/zones/occupancy": (scene) => json(scene.zone_occupancy),
  "GET /api/v1/overlays": (scene) => json(scene.overlays),
  "GET /api/v1/entities": (scene) => json(scene.entities),
  "GET /api/v1/transcripts": (scene) => json(scene.transcripts),
  "GET /api/v1/analytics/classifiers": (scene) => json(scene.analytics_classifiers),
  "GET /api/v1/analytics/daily": (scene) => json(scene.analytics_daily),
  "GET /api/v1/analytics/labels": (scene) => json(scene.analytics_labels),
  "GET /api/v1/analytics/labels/:label": labelDetail,
  "GET /api/v1/analytics/heatmap": (scene) => json(scene.analytics_heatmap),
  "GET /api/v1/analytics/detections": (scene) => json(scene.analytics_detections),
  "GET /api/v1/review/queue": listReviewQueue,
  "GET /api/v1/review/queue/calls/:id": reviewQueueCall,
};

function parseRoute([key, answer]) {
  const [method, pattern] = key.split(" ");
  return { key, method, matchPath: compilePath(pattern), answer };
}

/** JSON bodies are parsed; anything else (such as a multipart upload) is recorded as text. */
function parseBody(bodyText) {
  if (!bodyText) return null;
  try {
    return JSON.parse(bodyText);
  } catch {
    return bodyText;
  }
}

class ApiDouble {
  constructor(scene) {
    this.scene = scene;
    this.requests = [];
    this.unanswered = [];
    this.outsideRequests = [];
    this.sceneRoutes = Object.entries(SCENE_ROUTES).map(parseRoute);
    this.overrides = [];
  }

  /**
   * Replaces the answer of e.g. `"GET /api/v1/cop/status"` (`:name` matches one path part).
   * `answer`: `{status, json | body + contentType, delayMs}`, or a function of the request that
   * returns one (`null` falls through to the scene). The newest override wins. Returns its undo.
   */
  override(key, answer) {
    const route = parseRoute([key, answer]);
    this.overrides.unshift(route);
    return () => {
      this.overrides = this.overrides.filter((candidate) => candidate !== route);
    };
  }

  /** Every recorded request of one route, oldest first: `{method, path, query, params, body}`. */
  requestsTo(key) {
    const { method, matchPath } = parseRoute([key, null]);
    return this.requests.filter((request) => request.method === method && matchPath(request.path));
  }

  async answer({ method, url, bodyText }) {
    const { pathname, searchParams } = new URL(url);
    const request = { method, path: pathname, query: searchParams, body: parseBody(bodyText) };
    this.requests.push(request);
    for (const route of [...this.overrides, ...this.sceneRoutes]) {
      const params = route.method === method && route.matchPath(pathname);
      if (!params) continue;
      const routed = Object.assign(request, { params });
      const isOverride = this.overrides.includes(route);
      const answer =
        typeof route.answer !== "function"
          ? route.answer
          : await (isOverride ? route.answer(routed) : route.answer(this.scene, routed));
      if (!answer) continue;
      if (answer.delayMs) await new Promise((resolve) => setTimeout(resolve, answer.delayMs));
      return answer;
    }
    this.unanswered.push(`${method} ${pathname}${new URL(url).search}`);
    return json({ detail: "UX harness: no answer for this address" }, 501);
  }
}

function answerBody(answer) {
  return answer.body !== undefined ? answer.body : JSON.stringify(answer.json ?? null);
}

module.exports = { ApiDouble, answerBody };
