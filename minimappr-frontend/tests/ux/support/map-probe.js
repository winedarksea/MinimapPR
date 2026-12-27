// Reads what the page gave MapLibre. The interop keeps its map private, so the constructor is
// wrapped before the page's scripts run; pixels would not tell which records are drawn.
function installMapProbe() {
  const maps = [];
  let wrappedLibrary;
  Object.defineProperty(globalThis, "maplibregl", {
    configurable: true,
    get: () => wrappedLibrary,
    set: (library) => {
      const RecordedMap = new Proxy(library.Map, {
        construct(target, constructorArguments, newTarget) {
          const map = Reflect.construct(target, constructorArguments, newTarget);
          maps.push(map);
          return map;
        },
      });
      wrappedLibrary = { ...library, Map: RecordedMap };
    },
  });
  globalThis.__uxMaps = maps;

  // What the app asks the interop to draw, whether or not the map manages to.
  let interop;
  let detectionsToDraw = [];
  Object.defineProperty(globalThis, "mapInterop", {
    configurable: true,
    get: () => interop,
    set: (value) => {
      const { setDetectionLayerData, clearDetectionLayer } = value;
      interop = Object.assign(value, {
        setDetectionLayerData(data) {
          detectionsToDraw = (typeof data === "string" ? JSON.parse(data) : data).features;
          return setDetectionLayerData.call(value, data);
        },
        clearDetectionLayer() {
          detectionsToDraw = [];
          return clearDetectionLayer.call(value);
        },
      });
    },
  });
  globalThis.__uxDetectionsToDraw = () => detectionsToDraw;
}

const featureId = (feature) => feature.properties?.id ?? feature.id;

/** Firefox tells of a loaded document before the app has made its map. */
const waitForMap = (page) => page.waitForFunction(() => globalThis.__uxMaps?.length > 0, null, { timeout: 25_000 });

class MapProbe {
  constructor(page) {
    this.page = page;
  }

  /** Ids of the raw calls the app last sent to be drawn. Use this to test which calls are chosen. */
  async requestedDetectionIds() {
    const features = await this.page.evaluate(() => globalThis.__uxDetectionsToDraw());
    return features.map(featureId).sort();
  }

  /** GeoJSON features of a source ("detections", "bird-entity-points", "heatmap" …); [] when it is not on the map. */
  async sourceFeatures(sourceId) {
    await waitForMap(this.page);
    return this.page.evaluate(async (id) => {
      const map = globalThis.__uxMaps.at(-1);
      const source = map.getSource(id);
      if (!source) return [];
      const data = await source.getData();
      return data.type === "FeatureCollection" ? data.features : [data];
    }, sourceId);
  }

  /** Ids that are really in a source of the map. */
  async featureIds(sourceId) {
    const features = await this.sourceFeatures(sourceId);
    return features.map(featureId).sort();
  }

  /** Ids of all sources on the map, to find the name of a layer's source. */
  async sourceIds() {
    await waitForMap(this.page);
    return this.page.evaluate(() => Object.keys(globalThis.__uxMaps.at(-1).getStyle().sources));
  }

  /** What the map holds for a paint property of a layer; null without a map or the layer. */
  paintProperty(layerId, property) {
    return this.page.evaluate(([layer, name]) => {
      const map = globalThis.__uxMaps.at(-1);
      return map?.getLayer(layer) ? map.getPaintProperty(layer, name) : null;
    }, [layerId, property]);
  }

  /** The zoom once the map has come to rest; null while it moves. */
  zoomAtRest() {
    return this.page.evaluate(() => {
      const map = globalThis.__uxMaps.at(-1);
      return map && !map.isMoving() ? map.getZoom() : null;
    });
  }

  mapCount() {
    return this.page.evaluate(() => globalThis.__uxMaps.length);
  }
}

module.exports = { MapProbe, installMapProbe, waitForMap };
