const assert = require("node:assert/strict");
const test = require("node:test");

globalThis.maplibregl = {
  addProtocol() {},
};

require("../map-bird-labels.js");
require("../maplibre-interop.js");

test("covariance ellipse produces a closed polygon", () => {
  const coordinates = globalThis.mapInterop._test.covarianceEllipseCoordinates(
    44.987,
    -93.258,
    [[25, 0], [0, 9]],
  );
  assert.ok(Array.isArray(coordinates));
  assert.equal(coordinates.length, 73);
  assert.ok(Math.abs(coordinates[0][0] - coordinates[coordinates.length - 1][0]) < 1e-12);
  assert.ok(Math.abs(coordinates[0][1] - coordinates[coordinates.length - 1][1]) < 1e-12);
});

test("covariance ellipse preserves an anisotropic covariance shape", () => {
  const centerLat = 44.987;
  const centerLon = -93.258;
  const coordinates = globalThis.mapInterop._test.covarianceEllipseCoordinates(
    centerLat,
    centerLon,
    [[100, 0], [0, 4]],
  );
  const eastRadiusDegrees = Math.abs(coordinates[0][0] - centerLon);
  const northPoint = coordinates[18];
  const northRadiusDegrees = Math.abs(northPoint[1] - centerLat);

  // The expected axes are 10 m east/west and 2 m north/south.  Longitude
  // degrees are shorter at this latitude, so compare after the conversion.
  const eastRadiusM = eastRadiusDegrees * 111_320 * Math.cos(centerLat * Math.PI / 180);
  const northRadiusM = northRadiusDegrees * 111_320;
  assert.ok(Math.abs(eastRadiusM - 10) < 0.01);
  assert.ok(Math.abs(northRadiusM - 2) < 0.01);
});

test("invalid covariance is ignored", () => {
  assert.equal(
    globalThis.mapInterop._test.covarianceEllipseCoordinates(44.987, -93.258, null),
    null,
  );
});

test("css color fallback is returned without a DOM", () => {
  const color = globalThis.mapInterop._test.readCssColor("--missing", "#abc123");
  assert.equal(color, "#abc123");
});

test("zone lat/lon input is converted to closed maplibre coordinates", () => {
  const coordinates = globalThis.mapInterop._test.latLngsToClosedCoordinates([
    [45.0, -93.0],
    [45.0, -92.99],
    [45.01, -92.99],
  ]);
  assert.deepEqual(coordinates[0], [-93.0, 45.0]);
  assert.deepEqual(coordinates[coordinates.length - 1], coordinates[0]);
});

test("closed maplibre coordinates convert back to open lat/lon vertices", () => {
  const latlngs = globalThis.mapInterop._test.coordinatesToLatLngs([
    [-93.0, 45.0],
    [-92.99, 45.0],
    [-92.99, 45.01],
    [-93.0, 45.0],
  ]);
  assert.deepEqual(latlngs, [
    [45.0, -93.0],
    [45.0, -92.99],
    [45.01, -92.99],
  ]);
});

test("basemap theme paint changes brightness budget", () => {
  const dark = globalThis.mapInterop._test.basemapPaintForTheme("dark");
  const light = globalThis.mapInterop._test.basemapPaintForTheme("light");
  assert.ok(dark["raster-brightness-max"] < light["raster-brightness-max"]);
  assert.ok(dark["raster-brightness-min"] < light["raster-brightness-min"]);
});

test("existing map is reused only for the same live container element", () => {
  const container = { id: "mmp-map", isConnected: true };
  const existingMap = {
    getContainer() {
      return container;
    },
  };

  assert.equal(
    globalThis.mapInterop._test.canReuseExistingMap(existingMap, container, "mmp-map"),
    true,
  );
});

test("same map id with a replaced container forces map recreation", () => {
  const oldContainer = { id: "mmp-map", isConnected: false };
  const newContainer = { id: "mmp-map", isConnected: true };
  const existingMap = {
    getContainer() {
      return oldContainer;
    },
  };

  assert.equal(
    globalThis.mapInterop._test.canReuseExistingMap(existingMap, newContainer, "mmp-map"),
    false,
  );
});

test("parked map can be reattached to a replacement live container", () => {
  const parkedContainer = { id: "mmp-map-parked", isConnected: true };
  const replacementContainer = { id: "mmp-map", isConnected: true };
  const existingMap = {
    getContainer() {
      return parkedContainer;
    },
  };

  assert.equal(
    globalThis.mapInterop._test.canReattachParkedMap(
      existingMap,
      replacementContainer,
      "mmp-map",
      parkedContainer,
      "mmp-map",
    ),
    true,
  );
});

test("parked map is not reattached to the wrong container id", () => {
  const parkedContainer = { id: "mmp-map-parked", isConnected: true };
  const replacementContainer = { id: "other-map", isConnected: true };
  const existingMap = {
    getContainer() {
      return parkedContainer;
    },
  };

  assert.equal(
    globalThis.mapInterop._test.canReattachParkedMap(
      existingMap,
      replacementContainer,
      "mmp-map",
      parkedContainer,
      "mmp-map",
    ),
    false,
  );
});

function stubMap() {
  const sources = {};
  const layers = {};
  return {
    styleLoaded: false,
    // As on a live map: some source is always loading its data.
    isStyleLoaded() { return false; },
    getSource(id) { return sources[id]; },
    addSource(id, spec) {
      sources[id] = { data: spec.data, setData(data) { this.data = data; } };
    },
    getLayer(id) { return id === "osm" ? this.styleLoaded : layers[id]; },
    addLayer(spec) { layers[spec.id] = spec; },
    removeLayer(id) { delete layers[id]; },
    removeSource(id) { delete sources[id]; },
  };
}

test("generic layer upserts while the style loads coalesce and keep the latest data", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const interop = globalThis.mapInterop;
  const map = stubMap();
  interop._test.useMapForTest(map);
  const spec = JSON.stringify({ type: "geojson", layer: { type: "circle", paint: {} } });
  const first = { type: "FeatureCollection", features: [{ id: 1 }] };
  const second = { type: "FeatureCollection", features: [{ id: 2 }] };
  interop.ensureLayer("entity-a", spec);
  interop.setLayerData("entity-a", JSON.stringify(first));
  interop.ensureLayer("entity-a", spec);
  interop.setLayerData("entity-a", JSON.stringify(second));
  interop.ensureLayer("entity-b", spec);
  interop.removeLayer("entity-b");
  t.mock.timers.tick(500);
  assert.equal(map.getSource("entity-a"), undefined); // still loading: nothing added yet
  map.styleLoaded = true;
  t.mock.timers.tick(500);
  assert.deepEqual(map.getSource("entity-a").data, second); // latest wins, not reset to empty
  assert.ok(map.getLayer("entity-a"));
  assert.equal(map.getSource("entity-b"), undefined); // removal cancelled the queued add
  interop.ensureLayer("entity-a", spec); // an existing source keeps its data
  assert.deepEqual(map.getSource("entity-a").data, second);
  interop._test.useMapForTest(null);
});

test("the highlight reaches the map while other sources are loading", () => {
  const interop = globalThis.mapInterop;
  const map = stubMap(); // isStyleLoaded() stays false
  const moved = [];
  map.moveLayer = (id) => moved.push(id);
  map.setPaintProperty = () => {};
  const highlight = { type: "FeatureCollection", features: [{ id: "call-0" }] };
  interop._test.useMapForTest(map);
  interop.setCopHighlight(JSON.stringify(highlight)); // no style yet: kept for "style.load"
  map.addSource("cop-highlight", { data: null });
  interop._test.showCopHighlight();
  assert.deepEqual(map.getSource("cop-highlight").data, highlight);
  assert.equal(moved.length, 2);
  interop.setCopHighlight(JSON.stringify({ type: "FeatureCollection", features: [] }));
  assert.deepEqual(map.getSource("cop-highlight").data.features, []);
  interop._test.useMapForTest(null);
});

test("calls and birds reach their sources while other data is loading", () => {
  const interop = globalThis.mapInterop;
  const map = stubMap();
  interop._test.useMapForTest(map);
  const point = (id) => ({ type: "Feature", properties: { id }, geometry: { type: "Point", coordinates: [0, 0] } });
  const wedge = {
    type: "Feature", properties: { id: "call-3", distance_unknown: true },
    geometry: { type: "Polygon", coordinates: [[[0, 0], [1, 2], [2, 1], [0, 0]]] },
  };
  const collection = (...features) => JSON.stringify({ type: "FeatureCollection", features });
  interop.setDetectionLayerData(collection(point("call-0"), wedge)); // no map style yet: kept
  ["detections", "detection-directions", "bird-entity-areas", "bird-entity-points", "cop-uncertainty"].forEach((id) =>
    map.addSource(id, { data: null }));
  map.styleLoaded = true;
  interop._test.showCallsAndBirds();
  const idsIn = (id) => map.getSource(id).data.features.map((feature) => feature.properties.id);
  assert.deepEqual(idsIn("detections"), ["call-0"]);
  // An unknown distance leaves the far side of the wedge open.
  assert.deepEqual(map.getSource("detection-directions").data.features[1].geometry.coordinates, [[1, 2], [0, 0], [2, 1]]);
  interop.setBirdEntities(JSON.stringify({ areas: [], points: [point("bird-1")], labels: [] }));
  assert.deepEqual(idsIn("bird-entity-points"), ["bird-1"]);
  interop.setDetectionLayerData(collection());
  assert.deepEqual(idsIn("detections"), []);
  assert.deepEqual(idsIn("detection-directions"), []);
  interop._test.useMapForTest(null);
});

test("a layer can be removed while other data is loading", () => {
  const interop = globalThis.mapInterop;
  const map = stubMap();
  map.styleLoaded = true;
  interop._test.useMapForTest(map);
  interop.ensureLayer("acoustic-map", JSON.stringify({ type: "geojson", layer: { type: "circle", paint: {} } }));
  assert.ok(map.getLayer("acoustic-map"));
  interop.removeLayer("acoustic-map");
  assert.equal(map.getLayer("acoustic-map"), undefined);
  assert.equal(map.getSource("acoustic-map"), undefined);
  interop._test.useMapForTest(null);
});

const trackColors = {
  track: "#track",
  trackCoasting: "#coasting",
  trackDropped: "#dropped",
  trackCategory: { aerial: "#aerial", vehicle: "#vehicle" },
};

test("track style uses the category colour for an active track", () => {
  const style = globalThis.mapInterop._test.trackMarkerStyle("active", "aerial", false, trackColors);
  assert.deepEqual(style, { color: "#aerial", opacity: 1.0, provisional: false });
});

test("track status colour outranks category and unknown category keeps default", () => {
  const { trackMarkerStyle } = globalThis.mapInterop._test;
  assert.equal(trackMarkerStyle("coasting", "aerial", false, trackColors).color, "#coasting");
  assert.equal(trackMarkerStyle("active", "", false, trackColors).color, "#track");
  assert.equal(trackMarkerStyle("active", "unheard_of", false, trackColors).color, "#track");
});

test("provisional track is dimmed", () => {
  const style = globalThis.mapInterop._test.trackMarkerStyle("active", "aerial", true, trackColors);
  assert.equal(style.provisional, true);
  assert.ok(style.opacity < 1.0 && style.opacity > 0.0);
});
