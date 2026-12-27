// MapLibre operations exposed to WASM via globalThis.mapInterop.
(function () {
  "use strict";

  const MAP_CONTAINER_ID = "mmp-map";
  let _map = null;
  let _containerId = null;
  let _selectionCallback = null;
  let _contextMenuCallback = null;
  let _resizeObserver = null;
  let _parkedContainer = null;
  let _parkedContainerOriginalId = null;
  let _parkedReattachObserver = null;
  // Set while the heatmap page has the map (`map-heatmap-page.js`).
  let _heatmapPage = null;
  let _liveMapHasNoCamera = false;
  // From the first movement by a person or to something on: then it stays where it is left, also over other pages.
  let _liveMapHasItsPlace = false;
  let _markerStackSequence = 0;
  let _highlightedCopItem = null;
  let _copHighlightData = { type: "FeatureCollection", features: [] };
  let _activeTheme = "dark";
  let _zoneDraft = null;
  let _isPickingMapPoint = false;
  let _zoneDraftData = { type: "FeatureCollection", features: [] };

  const _markers = {};
  const _vectors = {};
  const _zones = {};
  const _zoneClickHandlers = {};
  const _heardOnlyChips = {};
  const _heatmapSources = {};
  const _imageOverlays = {};
  // Latest data for generic geojson layers whose source is not on the map yet.
  const _pendingLayerData = {};
  // Adds asked for before the style has loaded. Coalesced: one pending upsert per
  // layer (latest wins) and one shared timer, so repeated calls never stack timer
  // chains that replay stale/empty data out of order, and removeLayer() cancels a
  // queued upsert instead of it resurrecting the layer.
  const STYLE_RETRY_DELAY_MS = 100;
  const _pendingUpsertsByLayerId = {};
  let _pendingUpsertTimer = null;
  const _trackRemoveTimers = {};
  const _trackStyleById = {};
  const DETECTION_SOURCE_ID = "detections";
  const DETECTION_DIRECTION_SOURCE_ID = "detection-directions";
  const BIRD_AREA_SOURCE_ID = "bird-entity-areas";
  const BIRD_POINT_SOURCE_ID = "bird-entity-points";
  const COP_UNCERTAINTY_SOURCE_ID = "cop-uncertainty";
  // The lowest of the call and bird layers; everything added later goes below it.
  const COP_UNCERTAINTY_LAYER_ID = "cop-uncertainty-area";
  // What a click can select, by the source of the feature.
  const COP_KIND_BY_SOURCE_ID = {
    [DETECTION_SOURCE_ID]: "detection",
    [DETECTION_DIRECTION_SOURCE_ID]: "detection",
    [BIRD_AREA_SOURCE_ID]: "bird",
    [BIRD_POINT_SOURCE_ID]: "bird",
  };
  const DETECTION_RING_RADIUS_PX = 7;
  const BIRD_RING_RADIUS_PX = 11;
  const BIRD_PULSE_RING_RADIUS_PX = 16;
  const DIRECTION_EDGE_DASHARRAY = [3, 2];
  const HEARD_ONLY_CHIP_OFFSET_PX = 22;
  // The heat of a place with a single call, where the busiest place has 1.
  const HEATMAP_LEAST_WEIGHT = 0.25;
  // Bounds of a single place have no size; without a limit the view ends at the deepest zoom.
  const FIT_BOUNDS_MAX_ZOOM = 17;
  const ZONE_DRAFT_SOURCE_ID = "zone-draft";
  // A shorter side has no "+": it would cover the two points.
  const ZONE_SIDE_MIN_LENGTH_PX = 72;
  const ZONE_FIT_MARGIN_PX = 56;
  const ZONE_FIT_MAX_ZOOM = 20;
  const ZONE_POINT_KEY_STEP_PX = 8;
  const ZONE_POINT_KEY_STEPS_PX = {
    ArrowLeft: [-ZONE_POINT_KEY_STEP_PX, 0], ArrowRight: [ZONE_POINT_KEY_STEP_PX, 0],
    ArrowUp: [0, -ZONE_POINT_KEY_STEP_PX], ArrowDown: [0, ZONE_POINT_KEY_STEP_PX],
  };
  const COP_HIGHLIGHT_SOURCE_ID = "cop-highlight";
  const COP_HIGHLIGHT_OUTLINE_LAYER_ID = "cop-highlight-outline";
  const COP_HIGHLIGHT_RING_LAYER_ID = "cop-highlight-ring";
  // Just outside a track or node marker (34 to 40 px wide).
  const COP_HIGHLIGHT_RING_RADIUS_PX = 24;

  const TILE_CACHE_NAME = "mmpr-osm-tiles-v2";
  const OSM_URLS = [
    "https://a.tile.openstreetmap.org/{z}/{x}/{y}.png",
    "https://b.tile.openstreetmap.org/{z}/{x}/{y}.png",
    "https://c.tile.openstreetmap.org/{z}/{x}/{y}.png",
  ];
  const DROPPED_TRACK_LINGER_MS = 30_000;
  // Provisional tracks (published before the label is trusted) read as
  // tentative: hollow dashed outline at reduced opacity.
  const PROVISIONAL_TRACK_OPACITY_FACTOR = 0.6;
  const PROVISIONAL_TRACK_STROKE_DASHARRAY = "3 2.4";
  const PROVISIONAL_VELOCITY_LINE_DASHARRAY = [2, 2];
  const MAX_DISPLAY_UNCERTAINTY_RADIUS_M = 500;
  const MARKER_STACK_STEP = 8;
  const MARKER_SELECTED_Z_INDEX_OFFSET = 1_000_000;
  // Above everything else on the map while an outline is drawn.
  const ZONE_SIDE_Z_INDEX = 3_000_000;
  const ZONE_POINT_Z_INDEX = 3_000_001;

  function readCssColor(name, fallback) {
    if (typeof document === "undefined") return fallback;
    const root = document.documentElement;
    if (!root || !globalThis.getComputedStyle) return fallback;
    const value = globalThis.getComputedStyle(root).getPropertyValue(name).trim();
    return value || fallback;
  }

  function palette() {
    return {
      node: readCssColor("--mmp-sys-color-map-node", "#58a6ff"),
      effector: readCssColor("--mmp-sys-color-map-effector", "#f0883e"),
      track: readCssColor("--mmp-sys-color-map-track", "#5fd6c4"),
      trackCoasting: readCssColor("--mmp-sys-color-map-track-coasting", "#d29922"),
      trackDropped: readCssColor("--mmp-sys-color-map-track-dropped", "#6e7681"),
      trackCategory: {
        aerial: readCssColor("--mmp-sys-color-map-track-aerial", "#ff6b9a"),
        vehicle: readCssColor("--mmp-sys-color-map-track-vehicle", "#f2cc60"),
        wildlife: readCssColor("--mmp-sys-color-map-track-wildlife", "#7ee787"),
        human: readCssColor("--mmp-sys-color-map-track-human", "#79c0ff"),
        security: readCssColor("--mmp-sys-color-map-track-security", "#f85149"),
      },
      detection: readCssColor("--mmp-sys-color-map-detection", "#f78166"),
      bearing: readCssColor("--mmp-sys-color-map-bearing", "#9ca3af"),
      omni: readCssColor("--mmp-sys-color-map-omni", "#c084fc"),
      highlight: readCssColor("--md-sys-color-primary", "#58a6ff"),
      warn: readCssColor("--mmp-sys-color-warn", "#d29922"),
      danger: readCssColor("--mmp-sys-color-danger", "#f85149"),
      surface: readCssColor("--md-sys-color-surface-container-low", "#161b22"),
      outline: readCssColor("--md-sys-color-outline-variant", "#30363d"),
    };
  }

  function ensureMap() {
    return _map && !_map._removed ? _map : null;
  }

  function mapContainer() {
    return document.getElementById(MAP_CONTAINER_ID) || document.getElementById("leaflet-map");
  }

  function fallbackTileDataUrl(tileSize) {
    const size = tileSize || 256;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "";
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    for (let i = 1; i < 4; i += 1) {
      const p = i * (size / 4);
      ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
    }
    ctx.fillStyle = "rgba(226, 232, 240, 0.9)";
    ctx.font = "600 14px ui-monospace, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Basemap unavailable", size / 2, size / 2 - 4);
    ctx.fillStyle = "rgba(148, 163, 184, 0.95)";
    ctx.font = "12px ui-monospace, Menlo, monospace";
    ctx.fillText("markers still live", size / 2, size / 2 + 16);
    return canvas.toDataURL("image/png");
  }

  function osmTileUrl(z, x, y) {
    const template = OSM_URLS[Math.abs(x + y) % OSM_URLS.length];
    return template.replace("{z}", z).replace("{x}", x).replace("{y}", y);
  }

  async function tileProtocolLoader(params, abortController) {
    const match = String(params.url || "").match(/mmpr-tiles:\/\/osm\/(\d+)\/(\d+)\/(\d+)\.png/);
    if (!match) {
      throw new Error("invalid mmpr tile url");
    }
    const [, z, x, y] = match;
    const url = osmTileUrl(z, x, y);
    try {
      if (globalThis.caches) {
        const cache = await caches.open(TILE_CACHE_NAME);
        const cached = await cache.match(url);
        if (cached) {
          return { data: await cached.arrayBuffer() };
        }
        const response = await fetch(url, { mode: "cors", signal: abortController?.signal });
        if (response.ok) {
          await cache.put(url, response.clone());
          return { data: await response.arrayBuffer() };
        }
      } else {
        const response = await fetch(url, { mode: "cors", signal: abortController?.signal });
        if (response.ok) {
          return { data: await response.arrayBuffer() };
        }
      }
    } catch (_) {
      // Fall through to generated offline tile.
    }
    const fallback = await fetch(fallbackTileDataUrl(256));
    return { data: await fallback.arrayBuffer() };
  }

  function installProtocol() {
    if (!globalThis.maplibregl || installProtocol.done) return;
    try {
      globalThis.maplibregl.addProtocol("mmpr-tiles", tileProtocolLoader);
      installProtocol.done = true;
    } catch (_) {
      installProtocol.done = true;
    }
  }

  function baseStyle() {
    const paint = basemapPaintForTheme(_activeTheme);
    return {
      version: 8,
      sources: {
        osm: {
          type: "raster",
          tiles: ["mmpr-tiles://osm/{z}/{x}/{y}.png"],
          tileSize: 256,
          attribution: "© OpenStreetMap contributors",
        },
        ...callAndBirdSources(),
        [ZONE_DRAFT_SOURCE_ID]: { type: "geojson", data: _zoneDraftData },
        [COP_HIGHLIGHT_SOURCE_ID]: { type: "geojson", data: _copHighlightData },
      },
      layers: [{
        id: "osm",
        type: "raster",
        source: "osm",
        paint,
      }, ...callAndBirdLayers(), ...zoneDraftLayers(), ...copHighlightLayers()],
    };
  }

  function basemapPaintForTheme(theme) {
    if (theme === "light") {
      return {
        "raster-saturation": -0.55,
        "raster-contrast": 0.08,
        "raster-brightness-min": 0.82,
        "raster-brightness-max": 1.0,
      };
    }
    return {
      "raster-saturation": -0.75,
      "raster-contrast": 0.22,
      "raster-brightness-min": 0.08,
      "raster-brightness-max": 0.72,
    };
  }

  // True from the moment the style itself has loaded: from then on sources and layers
  // can be added and removed. Not isStyleLoaded(): that is false whenever any source
  // loads data, which on a live map is most of the time.
  function styleTakesChanges(map) {
    return Boolean(map.getLayer("osm"));
  }

  function applyBasemapTheme() {
    const map = ensureMap();
    if (!map || !styleTakesChanges(map)) return;
    const paint = basemapPaintForTheme(_activeTheme);
    Object.keys(paint).forEach(function (property) {
      try { map.setPaintProperty("osm", property, paint[property]); } catch (_) {}
    });
  }

  function elementIsLiveInDocument(element) {
    if (!element) return false;
    if (typeof element.isConnected === "boolean") return element.isConnected;
    if (typeof document === "undefined") return false;
    return !!(document.documentElement && document.documentElement.contains(element));
  }

  function canReuseExistingMap(existingMap, currentContainer, previousContainerId) {
    if (!existingMap || existingMap._removed || !currentContainer) return false;
    if (previousContainerId !== currentContainer.id) return false;
    if (!elementIsLiveInDocument(currentContainer)) return false;
    if (typeof existingMap.getContainer !== "function") return false;
    return existingMap.getContainer() === currentContainer;
  }

  function canReattachParkedMap(existingMap, currentContainer, previousContainerId, parkedContainer, parkedContainerOriginalId) {
    if (!existingMap || existingMap._removed || !currentContainer || !parkedContainer) return false;
    if (previousContainerId !== currentContainer.id) return false;
    if (parkedContainerOriginalId !== currentContainer.id) return false;
    if (!elementIsLiveInDocument(currentContainer)) return false;
    if (typeof existingMap.getContainer !== "function") return false;
    return existingMap.getContainer() === parkedContainer;
  }

  function disconnectResizeObserver() {
    if (_resizeObserver) {
      try { _resizeObserver.disconnect(); } catch (_) {}
      _resizeObserver = null;
    }
  }

  function disconnectParkedReattachObserver() {
    if (_parkedReattachObserver) {
      try { _parkedReattachObserver.disconnect(); } catch (_) {}
      _parkedReattachObserver = null;
    }
  }

  function observeMapContainer(container) {
    if (!container || typeof ResizeObserver === "undefined") return;
    disconnectResizeObserver();
    _resizeObserver = new ResizeObserver(function () {
      if (!_map) return;
      _map.resize();
    });
    _resizeObserver.observe(container);
  }

  function mapParkingLot() {
    if (typeof document === "undefined" || !document.body) return null;
    let lot = document.getElementById("mmp-map-parking-lot");
    if (!lot) {
      lot = document.createElement("div");
      lot.id = "mmp-map-parking-lot";
      lot.setAttribute("aria-hidden", "true");
      lot.style.position = "fixed";
      lot.style.left = "-100000px";
      lot.style.top = "-100000px";
      lot.style.width = "1px";
      lot.style.height = "1px";
      lot.style.overflow = "hidden";
      lot.style.pointerEvents = "none";
      document.body.appendChild(lot);
    }
    return lot;
  }

  function parkContainer(container, lot) {
    _parkedContainerOriginalId = container.id;
    container.dataset.mmpOriginalMapId = container.id;
    container.id = container.id + "-parked";
    container.style.width = "1px";
    container.style.height = "1px";
    lot.appendChild(container);
    _parkedContainer = container;
    try { _map.resize(); } catch (_) {}
    watchForMapPlaceholder();
  }

  function parkExistingMap(clearCallbacks) {
    if (_parkedContainer) {
      if (clearCallbacks) {
        _selectionCallback = null;
        _contextMenuCallback = null;
      }
      return;
    }
    disconnectResizeObserver();

    const map = ensureMap();
    const container = map && typeof map.getContainer === "function" ? map.getContainer() : null;
    const lot = mapParkingLot();
    if (map && container && lot) {
      parkContainer(container, lot);
    } else {
      disposeExistingMap(clearCallbacks);
      return;
    }

    if (clearCallbacks) {
      _selectionCallback = null;
      _contextMenuCallback = null;
    }
  }

  function reattachParkedMap(currentContainer) {
    if (!_parkedContainer || !_parkedContainerOriginalId) return null;
    disconnectParkedReattachObserver();
    const container = _parkedContainer;
    container.id = _parkedContainerOriginalId;
    delete container.dataset.mmpOriginalMapId;
    container.style.width = "";
    container.style.height = "";
    if (currentContainer.parentNode) {
      currentContainer.parentNode.replaceChild(container, currentContainer);
    }
    _parkedContainer = null;
    _parkedContainerOriginalId = null;
    observeMapContainer(container);
    return container;
  }

  function refreshAttachedMap(container) {
    const map = ensureMap();
    if (!map || !container) return;
    map.resize();
    ensureBasemapStyle();
    try { map.triggerRepaint(); } catch (_) {}
    setTimeout(function () {
      if (_map && elementIsLiveInDocument(container)) {
        _map.resize();
        try { _map.triggerRepaint(); } catch (_) {}
      }
    }, 100);
  }

  function tryReattachParkedMap() {
    const container = mapContainer();
    // The heatmap page takes the map itself, without the live map's markers.
    if (container?.dataset?.mapPage === "heatmap") return false;
    if (!canReattachParkedMap(_map, container, _containerId, _parkedContainer, _parkedContainerOriginalId)) {
      return false;
    }
    refreshAttachedMap(reattachParkedMap(container));
    return true;
  }

  function watchForMapPlaceholder() {
    if (tryReattachParkedMap()) return;
    if (typeof MutationObserver === "undefined" || typeof document === "undefined" || !document.body) return;
    disconnectParkedReattachObserver();
    _parkedReattachObserver = new MutationObserver(function () {
      if (tryReattachParkedMap()) disconnectParkedReattachObserver();
    });
    _parkedReattachObserver.observe(document.body, { childList: true, subtree: true });
  }

  function ensureBasemapStyle() {
    const map = ensureMap();
    if (!map || typeof map.getStyle !== "function") return;
    try {
      if (!map.getSource("osm") || !map.getLayer("osm")) {
        map.setStyle(baseStyle());
        map.once("load", applyBasemapTheme);
      } else {
        applyBasemapTheme();
      }
    } catch (_) {}
  }

  function disposeExistingMap(clearCallbacks) {
    disconnectResizeObserver();
    if (_map) {
      try { _map.remove(); } catch (_) {}
    }
    if (_parkedContainer) {
      try { _parkedContainer.remove(); } catch (_) {}
    }
    disconnectParkedReattachObserver();
    _map = null;
    _containerId = null;
    _parkedContainer = null;
    _parkedContainerOriginalId = null;
    if (clearCallbacks) {
      _selectionCallback = null;
      _contextMenuCallback = null;
    }
  }

  function disposeCopMap() {
    parkExistingMap(true);
  }

  // Either page may be built before the other is taken down, so both ways lead through here.
  function closeHeatmapPage() {
    if (!_heatmapPage) return;
    clearHeatmap();
    _liveMapHasNoCamera = !_heatmapPage.end();
    _heatmapPage = null;
    parkExistingMap(false);
  }

  function initHeatmapPage(lat, lon, zoom) {
    const map = ensureMap();
    const camera = map && !_liveMapHasNoCamera ? { center: map.getCenter(), zoom: map.getZoom() } : null;
    placeMap(lat, lon, zoom);
    if (ensureMap()) _heatmapPage = globalThis.mapHeatmapPage.show(_map, camera);
  }

  function init(lat, lon, zoom) {
    closeHeatmapPage();
    if (_liveMapHasItsPlace && ensureMap()) {
      const center = _map.getCenter();
      placeMap(center.lat, center.lng, _map.getZoom());
      return;
    }
    placeMap(lat, lon, zoom);
    if (_liveMapHasNoCamera && ensureMap()) _map.jumpTo({ center: [lon, lat], zoom });
    _liveMapHasNoCamera = false;
  }

  function placeMap(lat, lon, zoom) {
    installProtocol();
    if (!globalThis.maplibregl) return;
    // The page that had the map took it along when it went: from the parking lot it comes back.
    if (ensureMap() && !elementIsLiveInDocument(_map.getContainer())) parkExistingMap(false);
    const container = mapContainer();
    if (!container) {
      if (!ensureMap()) startMapInParkingLot(lat, lon, zoom);
      return;
    }
    if (canReuseExistingMap(_map, container, _containerId)) {
      _map.jumpTo({ center: [lon, lat], zoom });
      refreshAttachedMap(container);
      return;
    }
    if (canReattachParkedMap(_map, container, _containerId, _parkedContainer, _parkedContainerOriginalId)) {
      const reattachedContainer = reattachParkedMap(container);
      _map.jumpTo({ center: [lon, lat], zoom });
      refreshAttachedMap(reattachedContainer);
      return;
    }
    disposeExistingMap(false);
    _containerId = container.id;
    createMap(container, lat, lon, zoom);
    observeMapContainer(container);
  }

  // A page opened from another one is built before it is in the document. All that is put on the
  // map meanwhile needs a map, so it starts in the parking lot and moves to its place from there.
  function startMapInParkingLot(lat, lon, zoom) {
    const lot = mapParkingLot();
    if (!lot) return;
    disposeExistingMap(false);
    const container = document.createElement("div");
    container.id = MAP_CONTAINER_ID;
    createMap(container, lat, lon, zoom);
    _containerId = MAP_CONTAINER_ID;
    parkContainer(container, lot);
  }

  function createMap(container, lat, lon, zoom) {
    _map = new maplibregl.Map({
      container,
      style: baseStyle(),
      center: [lon, lat],
      zoom,
      attributionControl: false,
    });
    _map.addControl(new maplibregl.NavigationControl({ visualizePitch: false }), "bottom-right");
    _map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-left");
    _map.on("load", applyBasemapTheme);
    _map.on("style.load", showCallsAndBirds);
    _map.on("style.load", showCopHighlight);
    _map.on("style.load", showZoneDraftOnMap);
    installCallAndBirdPointerHandlers(_map);
    _map.on("contextmenu", openMapPointMenu);
    _map.on("resize", aimAgainAtPanGoal);
    // Only a person's movement has an event of the page behind it.
    _map.on("movestart", function (event) {
      if (event.originalEvent) keepPlaceOfLiveMap();
    });
    // MapLibre does not pass the event of a wheel on to "movestart".
    _map.on("wheel", keepPlaceOfLiveMap);
    showMapPointPicking();
  }

  function keepPlaceOfLiveMap() {
    if (!_heatmapPage) _liveMapHasItsPlace = true;
  }

  function openMapPointMenu(event) {
    if (_contextMenuCallback && !_zoneDraft) {
      _contextMenuCallback(event.lngLat.lat, event.lngLat.lng, event.point.x, event.point.y, []);
    }
  }

  // For fingers, which have no right button: the next tap opens the menu of its place.
  function setMapPointPicking(isPicking) {
    _isPickingMapPoint = Boolean(isPicking);
    showMapPointPicking();
  }

  function showMapPointPicking() {
    if (_map) _map.getContainer().classList.toggle("map-point-picking", _isPickingMapPoint);
  }

  function resize() {
    const map = ensureMap();
    if (map) map.resize();
  }

  function markerElement(className, html) {
    const el = document.createElement("div");
    el.className = className;
    el.innerHTML = html;
    el.style.cursor = "pointer";
    return el;
  }

  function divSvg(html, width, height) {
    return '<div style="width:' + width + 'px;height:' + height + 'px;filter:drop-shadow(0 2px 6px rgba(0,0,0,.42));">' + html + "</div>";
  }

  function makeNodeElement(color) {
    const c = palette();
    return markerElement("mmpr-map-icon mmpr-map-icon-node", divSvg(
      '<svg viewBox="0 0 34 34" width="34" height="34" aria-hidden="true">' +
        '<rect x="6" y="6" width="22" height="22" rx="7" fill="' + c.surface + '" stroke="' + color + '" stroke-width="2.4"></rect>' +
        '<circle cx="17" cy="17" r="4.2" fill="' + color + '"></circle>' +
      "</svg>", 34, 34));
  }

  function makeTrackElement(color, tqi, opacity, trackKind, provisional) {
    const c = palette();
    const outlineDash = provisional ? ' stroke-dasharray="' + PROVISIONAL_TRACK_STROKE_DASHARRAY + '"' : "";
    // Hollow centre: a ring instead of a filled dot.
    const centre = provisional
      ? '<circle cx="17" cy="17" r="4.4" fill="none" stroke="' + color + '" stroke-width="1.6"></circle>'
      : '<circle cx="17" cy="17" r="4.4" fill="' + color + '"></circle>';
    const size = 34 + Math.round((tqi || 0) * 6);
    // Bluetooth glyph overlaid in the corner for BLE-sourced tracks. The
    // diamond marker (status color/size) is otherwise unchanged.
    const bleBadge = trackKind === "ble"
      ? '<g transform="translate(23.5 3) scale(0.42)">' +
          '<circle cx="9" cy="9" r="9" fill="' + c.surface + '" stroke="' + color + '" stroke-width="1.6"></circle>' +
          '<path d="M9 3.4v11.2l3.4-3.4-6-6M9 14.6V3.4l-3.4 3.4 6 6" fill="none" stroke="' + color + '" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"></path>' +
        '</g>'
      : "";
    return markerElement("mmpr-map-icon mmpr-map-icon-track", divSvg(
      '<svg viewBox="0 0 34 34" width="' + size + '" height="' + size + '" aria-hidden="true" style="opacity:' + (opacity ?? 1) + '">' +
        '<polygon points="17,4 30,17 17,30 4,17" fill="' + (provisional ? "none" : c.surface) + '" stroke="' + color + '" stroke-width="2.2"' + outlineDash + '></polygon>' +
        centre +
        bleBadge +
      "</svg>", size, size));
  }

  function trackColorForStatus(status, colors) {
    if (status === "dropped" || status === "lost") return colors.trackDropped;
    if (status === "coasting") return colors.trackCoasting;
    return colors.track;
  }

  function trackOpacityForStatus(status) {
    if (status === "dropped") return 0.38;
    if (status === "lost") return 0.62;
    return 1.0;
  }

  // Status (coasting/dropped/lost) outranks category: liveness is the more
  // urgent read. An unknown or empty category keeps the default track colour.
  function trackMarkerStyle(status, labelCategory, provisional, colors) {
    const statusColor = trackColorForStatus(status, colors);
    const categoryColor = colors.trackCategory ? colors.trackCategory[labelCategory || ""] : undefined;
    const color = statusColor === colors.track && categoryColor ? categoryColor : statusColor;
    const opacity = trackOpacityForStatus(status) * (provisional ? PROVISIONAL_TRACK_OPACITY_FACTOR : 1.0);
    return { color, opacity, provisional: Boolean(provisional) };
  }

  function emitSelection(kind, id) {
    // While an outline is drawn, a click on the map places a point and nothing else.
    if (_selectionCallback && !_zoneDraft && !_isPickingMapPoint) _selectionCallback(kind, id);
  }

  function setMarker(key, marker, kind, id, timestampNs, status) {
    const old = _markers[key];
    if (old) old.remove();
    marker.getElement().addEventListener("click", function (event) {
      event.stopPropagation();
      emitSelection(kind, id);
    });
    marker._mmprStacking = { kind, id, timestampNs, status, sequence: ++_markerStackSequence };
    _markers[key] = marker;
    const map = ensureMap();
    if (map) marker.addTo(map);
    refreshMarkerStacking();
  }

  function removeMarker(key) {
    if (_markers[key]) {
      _markers[key].remove();
      delete _markers[key];
    }
    refreshMarkerStacking();
  }

  function refreshMarkerStacking() {
    const stackable = Object.values(_markers).filter(Boolean);
    stackable.sort(function (a, b) {
      const at = Number(a._mmprStacking?.timestampNs) || 0;
      const bt = Number(b._mmprStacking?.timestampNs) || 0;
      return at - bt;
    });
    stackable.forEach(function (marker, index) {
      let offset = (index + 1) * MARKER_STACK_STEP;
      if (_highlightedCopItem && marker._mmprStacking?.kind === _highlightedCopItem.kind && marker._mmprStacking?.id === _highlightedCopItem.id) {
        offset += MARKER_SELECTED_Z_INDEX_OFFSET;
      }
      marker.getElement().style.zIndex = String(offset);
    });
  }

  function setNodeMarker(nodeId, lat, lon, healthClass) {
    const color = healthClass === "ok" || healthClass === "active" ? palette().node : palette().warn;
    setMarker("node:" + nodeId, new maplibregl.Marker({ element: makeNodeElement(color) }).setLngLat([lon, lat]), "node", nodeId, 0, healthClass);
  }

  function removeNodeMarker(nodeId) { removeMarker("node:" + nodeId); }

  function setTrackMarker(trackId, lat, lon, label, tqi, status, lastUpdateNs, trackKind, labelCategory, provisional) {
    const style = trackMarkerStyle(status, labelCategory, provisional, palette());
    _trackStyleById[trackId] = style;
    setMarker("track:" + trackId, new maplibregl.Marker({ element: makeTrackElement(style.color, tqi, style.opacity, trackKind, style.provisional) }).setLngLat([lon, lat]), "track", trackId, lastUpdateNs, status);
    if (_trackRemoveTimers[trackId]) clearTimeout(_trackRemoveTimers[trackId]);
    if (status === "dropped") {
      _trackRemoveTimers[trackId] = setTimeout(function () { removeTrack(trackId); }, DROPPED_TRACK_LINGER_MS);
    }
  }

  function setTrackVelocityVector(trackId, lat, lon, velLat, velLon, status, provisional) {
    const map = ensureMap();
    if (!map) return;
    const sourceId = "velocity-" + trackId;
    const layerId = sourceId;
    const data = {
      type: "FeatureCollection",
      features: [{ type: "Feature", geometry: { type: "LineString", coordinates: [[lon, lat], [lon + velLon, lat + velLat]] }, properties: {} }],
    };
    // Same colour as the marker (category-aware), set by setTrackMarker just before.
    const markerStyle = _trackStyleById[trackId];
    const color = markerStyle ? markerStyle.color : trackColorForStatus(status, palette());
    const paint = { "line-color": color, "line-width": 2, "line-opacity": 0.68 };
    if (provisional) paint["line-dasharray"] = PROVISIONAL_VELOCITY_LINE_DASHARRAY;
    upsertGeojsonLayer(sourceId, layerId, data, { type: "line", paint });
    // upsertGeojsonLayer applies paint only on creation; a track that changes
    // category or leaves provisional must restyle its existing vector.
    if (map.getLayer(layerId)) {
      map.setPaintProperty(layerId, "line-color", color);
      map.setPaintProperty(layerId, "line-dasharray", provisional ? PROVISIONAL_VELOCITY_LINE_DASHARRAY : null);
    }
    _vectors[trackId] = layerId;
  }

  function removeTrack(trackId) {
    removeMarker("track:" + trackId);
    removeLayer("velocity-" + trackId);
    delete _vectors[trackId];
    delete _trackStyleById[trackId];
    if (_trackRemoveTimers[trackId]) clearTimeout(_trackRemoveTimers[trackId]);
  }

  function pulseTrackMarker(trackId) {
    const marker = _markers["track:" + trackId];
    if (!marker) return;
    marker.getElement().classList.remove("mmpr-map-pulse");
    void marker.getElement().offsetWidth;
    marker.getElement().classList.add("mmpr-map-pulse");
  }

  // ---- Calls and birds -------------------------------------------------------
  // Their sources and layers are part of the base style, so data can never arrive
  // before its layer, and their order is fixed: areas under rings, both above
  // everything that is added later. Shape says what is known: a ring is a measured
  // position, a dashed wedge a direction, and nothing is drawn for "only heard".

  function emptyCollection() {
    return { type: "FeatureCollection", features: [] };
  }

  // The latest data of each source, for a map that is created or loads later.
  const _callAndBirdData = {
    [COP_UNCERTAINTY_SOURCE_ID]: emptyCollection(),
    [DETECTION_DIRECTION_SOURCE_ID]: emptyCollection(),
    [DETECTION_SOURCE_ID]: emptyCollection(),
    [BIRD_AREA_SOURCE_ID]: emptyCollection(),
    [BIRD_POINT_SOURCE_ID]: emptyCollection(),
  };
  const _birdLabels = globalThis.mapBirdLabels.create(ensureMap, function (id) { emitSelection("bird", id); });

  function callAndBirdSources() {
    return Object.fromEntries(Object.entries(_callAndBirdData).map(function ([sourceId, data]) {
      const clustering = sourceId === DETECTION_SOURCE_ID
        ? { cluster: true, clusterRadius: 44, clusterMaxZoom: 15 }
        : {};
      return [sourceId, Object.assign({ type: "geojson", data }, clustering)];
    }));
  }

  function callAndBirdLayers() {
    const c = palette();
    const areaColor = ["match", ["get", "kind"], "track", c.track, c.detection];
    const birdColor = ["match", ["get", "shape"], "direction", c.warn, c.trackCategory.wildlife];
    const isArea = ["==", ["geometry-type"], "Polygon"];
    const isEdge = ["==", ["geometry-type"], "LineString"];
    const isPulsing = ["==", ["get", "pulse"], true];
    return [
      {
        id: COP_UNCERTAINTY_LAYER_ID, source: COP_UNCERTAINTY_SOURCE_ID, type: "fill",
        paint: { "fill-color": areaColor, "fill-opacity": 0.14 },
      },
      {
        id: "cop-uncertainty-edge", source: COP_UNCERTAINTY_SOURCE_ID, type: "line",
        paint: { "line-color": areaColor, "line-opacity": 0.9, "line-width": 2 },
      },
      {
        id: "detection-directions-area", source: DETECTION_DIRECTION_SOURCE_ID, type: "fill", filter: isArea,
        paint: { "fill-color": c.bearing, "fill-opacity": 0.16 },
      },
      {
        id: "detection-directions-edge", source: DETECTION_DIRECTION_SOURCE_ID, type: "line", filter: isEdge,
        paint: {
          "line-color": c.bearing, "line-opacity": 0.85, "line-width": 1.6, "line-dasharray": DIRECTION_EDGE_DASHARRAY,
        },
      },
      {
        id: "bird-entity-direction-area", source: BIRD_AREA_SOURCE_ID, type: "fill", filter: isArea,
        paint: { "fill-color": birdColor, "fill-opacity": 0.2 },
      },
      {
        id: "bird-entity-direction-edge", source: BIRD_AREA_SOURCE_ID, type: "line",
        filter: ["all", isEdge, ["==", ["get", "shape"], "direction"]],
        paint: {
          "line-color": birdColor, "line-opacity": 0.95, "line-width": 2, "line-dasharray": DIRECTION_EDGE_DASHARRAY,
        },
      },
      {
        id: "bird-entity-uncertainty-edge", source: BIRD_AREA_SOURCE_ID, type: "line",
        filter: ["all", isEdge, ["==", ["get", "shape"], "position"]],
        paint: { "line-color": birdColor, "line-opacity": 0.95, "line-width": 1.6 },
      },
      {
        id: "detections-clusters", source: DETECTION_SOURCE_ID, type: "circle",
        filter: ["has", "point_count"],
        paint: {
          "circle-color": c.detection, "circle-opacity": 0.34,
          "circle-radius": ["step", ["get", "point_count"], 16, 10, 22, 30, 30],
          "circle-stroke-color": c.surface, "circle-stroke-width": 2,
        },
      },
      {
        // As strong for a faint call as for a loud one: faint is often far away, not doubtful.
        id: "detections-points", source: DETECTION_SOURCE_ID, type: "circle",
        filter: ["!", ["has", "point_count"]],
        paint: {
          "circle-color": c.detection, "circle-opacity": 0.2, "circle-radius": DETECTION_RING_RADIUS_PX,
          "circle-stroke-color": c.detection, "circle-stroke-width": 2.4,
        },
      },
      {
        id: "bird-entity-rings", source: BIRD_POINT_SOURCE_ID, type: "circle",
        paint: {
          "circle-color": c.surface, "circle-opacity": 0.55,
          "circle-radius": ["case", isPulsing, BIRD_PULSE_RING_RADIUS_PX, BIRD_RING_RADIUS_PX],
          "circle-stroke-color": birdColor, "circle-stroke-width": 3,
        },
      },
      {
        id: "bird-entity-centres", source: BIRD_POINT_SOURCE_ID, type: "circle",
        paint: { "circle-color": birdColor, "circle-radius": 4 },
      },
    ];
  }

  function setCallAndBirdData(sourceId, collection) {
    _callAndBirdData[sourceId] = collection;
    const map = ensureMap();
    const source = map && map.getSource(sourceId);
    if (source) source.setData(collection);
  }

  // Runs on every "style.load": before the first one there are no sources.
  function showCallsAndBirds() {
    Object.keys(_callAndBirdData).forEach(function (sourceId) {
      setCallAndBirdData(sourceId, _callAndBirdData[sourceId]);
    });
    _birdLabels.show();
  }

  function recolorCallsAndBirds() {
    const map = ensureMap();
    if (!map || !styleTakesChanges(map)) return;
    callAndBirdLayers().concat(zoneDraftLayers()).forEach(function (layer) {
      Object.entries(layer.paint).forEach(function ([property, value]) {
        if (property.endsWith("-color")) map.setPaintProperty(layer.id, property, value);
      });
    });
  }

  // A wedge of unknown length has no far edge: an arc there would read as a distance.
  function withEdge(feature) {
    const ring = feature.geometry.coordinates[0];
    const edge = feature.properties.distance_unknown ? [ring[1], ring[0], ring[ring.length - 2]] : ring;
    return [feature, {
      type: "Feature", properties: feature.properties, geometry: { type: "LineString", coordinates: edge },
    }];
  }

  // Located calls are points; a direction is a polygon, which a clustered source cannot hold.
  function setDetectionLayerData(dataJson) {
    const features = (typeof dataJson === "string" ? JSON.parse(dataJson) : dataJson).features;
    const isPoint = function (feature) { return feature.geometry.type === "Point"; };
    setCallAndBirdData(DETECTION_SOURCE_ID, { type: "FeatureCollection", features: features.filter(isPoint) });
    setCallAndBirdData(DETECTION_DIRECTION_SOURCE_ID, {
      type: "FeatureCollection",
      features: features.filter(function (feature) { return !isPoint(feature); }).flatMap(withEdge),
    });
  }

  // `areas`: wedges and uncertainty ellipses; `points`: measured positions;
  // `labels`: one button per drawn bird, which is also how the keyboard reaches it.
  function setBirdEntities(dataJson) {
    const { areas, points, labels } = JSON.parse(dataJson);
    setCallAndBirdData(BIRD_AREA_SOURCE_ID, { type: "FeatureCollection", features: areas.flatMap(withEdge) });
    setCallAndBirdData(BIRD_POINT_SOURCE_ID, { type: "FeatureCollection", features: points });
    _birdLabels.setLabels(labels);
  }

  function callOrBirdAt(map, point) {
    if (_zoneDraft || !styleTakesChanges(map)) return null;
    const layers = callAndBirdLayers()
      .filter(function (layer) { return COP_KIND_BY_SOURCE_ID[layer.source]; })
      .map(function (layer) { return layer.id; });
    // Topmost first; a cluster has no id of its own.
    const feature = map.queryRenderedFeatures(point, { layers }).find(function (candidate) {
      return candidate.properties.id;
    });
    return feature ? { kind: COP_KIND_BY_SOURCE_ID[feature.source], id: feature.properties.id } : null;
  }

  // One handler for all of them: a handler per layer would select every layer under
  // the pointer in turn, and the last, not the topmost, would win.
  function installCallAndBirdPointerHandlers(map) {
    map.on("click", function (event) {
      if (_isPickingMapPoint) {
        openMapPointMenu(event);
        return;
      }
      const item = callOrBirdAt(map, event.point);
      if (item) emitSelection(item.kind, item.id);
    });
    let pointerIsOverItem = false;
    map.on("mousemove", function (event) {
      if (_zoneDraft) return;
      const isOverItem = Boolean(callOrBirdAt(map, event.point));
      if (isOverItem === pointerIsOverItem) return;
      pointerIsOverItem = isOverItem;
      map.getCanvas().style.cursor = isOverItem ? "pointer" : "";
    });
  }

  // A chip beside the node, not an area around it: an area would claim where the sound was.
  function setNodeHeardOnlyChip(nodeId, lat, lon, evidenceText, callCount) {
    const map = ensureMap();
    let chip = _heardOnlyChips[nodeId];
    if (!chip) {
      const element = document.createElement("div");
      element.className = "map-heard-only-chip";
      const content = document.createElement("span");
      content.className = "map-heard-only-chip-content";
      const cue = document.createElement("span");
      cue.className = "location-cue location-cue-heard";
      cue.setAttribute("aria-hidden", "true");
      const text = document.createElement("span");
      content.append(cue, text);
      element.append(content);
      const marker = new maplibregl.Marker({ element, anchor: "left", offset: [HEARD_ONLY_CHIP_OFFSET_PX, 0] });
      chip = _heardOnlyChips[nodeId] = { content, text, marker, map: null };
    }
    chip.text.textContent = evidenceText + " · " + callCount;
    chip.marker.setLngLat([lon, lat]);
    if (map && chip.map !== map) {
      chip.marker.addTo(map);
      chip.map = map;
    }
  }

  function removeNodeHeardOnlyChip(nodeId) {
    const chip = _heardOnlyChips[nodeId];
    if (!chip) return;
    chip.marker.remove();
    delete _heardOnlyChips[nodeId];
  }

  /** "Just heard" at a node; its chip appears with the next summary when there is none yet. */
  function pulseNodeHeardOnlyChip(nodeId) {
    const chip = _heardOnlyChips[nodeId];
    if (!chip) return;
    chip.content.classList.remove("mmpr-map-pulse");
    void chip.content.offsetWidth;
    chip.content.classList.add("mmpr-map-pulse");
  }

  function covarianceEllipseCoordinates(lat, lon, covariance) {
    if (!Array.isArray(covariance) || covariance.length < 2 || !Array.isArray(covariance[0]) || !Array.isArray(covariance[1])) return null;
    const a = Number(covariance[0][0]);
    const b = Number(covariance[0][1] ?? covariance[1][0] ?? 0);
    const d = Number(covariance[1][1]);
    if (![a, b, d].every(Number.isFinite)) return null;
    const trace = a + d;
    const disc = Math.sqrt(Math.max(0, (a - d) * (a - d) + 4 * b * b));
    const major = Math.sqrt(Math.max(0, (trace + disc) / 2));
    const minor = Math.sqrt(Math.max(0, (trace - disc) / 2));
    const angle = 0.5 * Math.atan2(2 * b, a - d);
    const cappedMajor = Math.min(major, MAX_DISPLAY_UNCERTAINTY_RADIUS_M);
    const cappedMinor = Math.min(minor, MAX_DISPLAY_UNCERTAINTY_RADIUS_M);
    const latMeters = 111_320;
    const lonMeters = Math.max(1, latMeters * Math.cos(lat * Math.PI / 180));
    const coordinates = [];
    for (let i = 0; i <= 72; i += 1) {
      const t = (i / 72) * Math.PI * 2;
      const x = cappedMajor * Math.cos(t);
      const y = cappedMinor * Math.sin(t);
      const xr = x * Math.cos(angle) - y * Math.sin(angle);
      const yr = x * Math.sin(angle) + y * Math.cos(angle);
      coordinates.push([lon + xr / lonMeters, lat + yr / latMeters]);
    }
    return coordinates;
  }

  function setCopUncertainty(kind, id, lat, lon, covariance) {
    const coordinates = covarianceEllipseCoordinates(lat, lon, covariance);
    setCallAndBirdData(COP_UNCERTAINTY_SOURCE_ID, {
      type: "FeatureCollection",
      features: coordinates
        ? [{ type: "Feature", geometry: { type: "Polygon", coordinates: [coordinates] }, properties: { id, kind } }]
        : [],
    });
  }

  function clearCopUncertainty() {
    setCallAndBirdData(COP_UNCERTAINTY_SOURCE_ID, emptyCollection());
  }

  function setZone(zoneId, latlngs, label) {
    const coordinates = Array.isArray(latlngs) ? latlngs.map(function (p) { return [p[1], p[0]]; }) : [];
    if (coordinates.length < 3) return;
    if (coordinates[0][0] !== coordinates[coordinates.length - 1][0] || coordinates[0][1] !== coordinates[coordinates.length - 1][1]) {
      coordinates.push(coordinates[0]);
    }
    const id = "zone:" + zoneId;
    const data = { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Polygon", coordinates: [coordinates] }, properties: { label } }] };
    upsertGeojsonLayer(id, id, data, { type: "fill", paint: { "fill-color": palette().warn, "fill-opacity": 0.09 } });
    upsertGeojsonLayer(id + "-line", id + "-line", { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "LineString", coordinates }, properties: {} }] }, { type: "line", paint: { "line-color": palette().warn, "line-opacity": 0.72, "line-width": 2 } });
    const map = ensureMap();
    if (map && !_zoneClickHandlers[zoneId]) {
      const handler = function (event) {
        event.preventDefault();
        // What lies in the zone is on top of it.
        if (callOrBirdAt(map, event.point)) return;
        emitSelection("zone", zoneId);
      };
      map.on("click", id, handler);
      _zoneClickHandlers[zoneId] = handler;
    }
    _zones[zoneId] = true;
  }

  function removeZone(zoneId) {
    const map = ensureMap();
    if (map && _zoneClickHandlers[zoneId]) {
      map.off("click", "zone:" + zoneId, _zoneClickHandlers[zoneId]);
      delete _zoneClickHandlers[zoneId];
    }
    removeLayer("zone:" + zoneId);
    removeLayer("zone:" + zoneId + "-line");
    delete _zones[zoneId];
  }

  // Where a movement goes, until it ends. It aims at the middle that the map had when it began;
  // the details of an item chosen on a phone take room from the map just then.
  let _panGoal = null;

  function panTo(lat, lon) {
    const map = ensureMap();
    if (!map) return;
    _liveMapHasItsPlace = true;
    // Ends the movement before it, and with that its goal.
    map.panTo([lon, lat], { duration: 500 });
    _panGoal = { lat, lon };
    map.once("moveend", function () { _panGoal = null; });
  }

  // On the map's own event: MapLibre also resizes by itself, before our observer does.
  function aimAgainAtPanGoal() {
    if (_panGoal) panTo(_panGoal.lat, _panGoal.lon);
  }

  function flyTo(lat, lon, zoom) {
    const map = ensureMap();
    if (map) map.flyTo({ center: [lon, lat], zoom: zoom || map.getZoom(), duration: 700 });
  }

  function highlightCopItem(kind, id) {
    _highlightedCopItem = { kind, id };
    refreshMarkerStacking();
  }

  // A direction gets its two sides, dashed as the wedge itself; the ring is for a place.
  // Part of the base style, not added on demand: adding has to wait until no source
  // is loading, which on a busy map can take seconds, and hover cannot wait.
  // The ring has a fixed size on screen and no fill, so it is visible at every
  // zoom and cannot be read as an uncertainty area.
  function copHighlightLayers() {
    const color = palette().highlight;
    return [
      {
        id: COP_HIGHLIGHT_OUTLINE_LAYER_ID, source: COP_HIGHLIGHT_SOURCE_ID, type: "line",
        filter: ["==", ["geometry-type"], "LineString"],
        paint: {
          "line-color": color, "line-width": 4, "line-opacity": 0.95, "line-dasharray": DIRECTION_EDGE_DASHARRAY,
        },
      },
      {
        id: COP_HIGHLIGHT_RING_LAYER_ID, source: COP_HIGHLIGHT_SOURCE_ID, type: "circle",
        filter: ["==", ["geometry-type"], "Point"],
        paint: {
          "circle-radius": COP_HIGHLIGHT_RING_RADIUS_PX, "circle-opacity": 0,
          "circle-stroke-color": color, "circle-stroke-width": 3, "circle-stroke-opacity": 0.95,
        },
      },
    ];
  }

  function setCopHighlight(dataJson) {
    _copHighlightData = typeof dataJson === "string" ? JSON.parse(dataJson) : dataJson;
    showCopHighlight();
  }

  // Also runs on every "style.load": before the first one there is no source.
  function showCopHighlight() {
    const map = ensureMap();
    const source = map && map.getSource(COP_HIGHLIGHT_SOURCE_ID);
    if (!source) return;
    source.setData(_copHighlightData);
    if (_copHighlightData.features.length === 0) return;
    const color = palette().highlight;
    map.setPaintProperty(COP_HIGHLIGHT_OUTLINE_LAYER_ID, "line-color", color);
    map.setPaintProperty(COP_HIGHLIGHT_RING_LAYER_ID, "circle-stroke-color", color);
    // Above whatever was added since.
    map.moveLayer(COP_HIGHLIGHT_OUTLINE_LAYER_ID);
    map.moveLayer(COP_HIGHLIGHT_RING_LAYER_ID);
  }

  function clearCopHighlight() {
    _highlightedCopItem = null;
    refreshMarkerStacking();
  }

  function setCopSelectionCallback(callback) {
    _selectionCallback = typeof callback === "function" ? callback : null;
  }

  function setContextMenuCallback(callback) {
    _contextMenuCallback = typeof callback === "function" ? callback : null;
  }

  // Calls per place differ by thousands. The square root and the floor keep a quiet
  // place visible beside a busy one.
  function heatmapWeight(maxIntensity) {
    const busiest = maxIntensity > 0 ? maxIntensity : 1;
    return ["max", HEATMAP_LEAST_WEIGHT, ["sqrt", ["/", ["get", "value"], busiest]]];
  }

  function setHeatmapPoints(points, maxIntensity) {
    const features = Array.isArray(points) ? points.map(function (p) {
      const lat = Number(p.lat ?? p[0]);
      const lon = Number(p.lon ?? p[1]);
      const value = Number(p.intensity ?? p.value ?? p[2] ?? 1);
      return { type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: { value } };
    }).filter(function (f) { return Number.isFinite(f.geometry.coordinates[0]) && Number.isFinite(f.geometry.coordinates[1]); }) : [];
    const data = { type: "FeatureCollection", features };
    upsertGeojsonLayer("heatmap", "heatmap", data, {
      type: "heatmap",
      paint: {
        "heatmap-weight": heatmapWeight(maxIntensity),
        "heatmap-intensity": 1.2,
        "heatmap-radius": 28,
        "heatmap-opacity": 0.72,
      },
    });
    _heatmapSources.heatmap = true;
  }

  function clearHeatmap() { removeLayer("heatmap"); delete _heatmapSources.heatmap; }

  function fitBoundsLatLons(points) {
    const map = ensureMap();
    if (!map || !Array.isArray(points) || points.length === 0) return;
    const bounds = new maplibregl.LngLatBounds();
    points.forEach(function (p) {
      const lat = Number(p.lat ?? p[0]);
      const lon = Number(p.lon ?? p[1]);
      if (Number.isFinite(lat) && Number.isFinite(lon)) bounds.extend([lon, lat]);
    });
    if (!bounds.isEmpty()) map.fitBounds(bounds, { padding: 48, duration: 500, maxZoom: FIT_BOUNDS_MAX_ZOOM });
  }

  function schedulePendingUpsertFlush() {
    if (_pendingUpsertTimer !== null) return;
    _pendingUpsertTimer = setTimeout(function () {
      _pendingUpsertTimer = null;
      const queued = Object.keys(_pendingUpsertsByLayerId).map(function (layerId) {
        const entry = _pendingUpsertsByLayerId[layerId];
        delete _pendingUpsertsByLayerId[layerId];
        return entry;
      });
      // Entries that still find the style loading re-queue and re-arm the timer.
      queued.forEach(function (entry) {
        upsertGeojsonLayer(entry.sourceId, entry.layerId, entry.data, entry.spec);
      });
    }, STYLE_RETRY_DELAY_MS);
  }

  // data === null (ensureLayer) keeps an existing source's data; a new source
  // takes data queued by setLayerData, else an empty collection.
  function upsertGeojsonLayer(sourceId, layerId, data, spec) {
    const map = ensureMap();
    if (!map) return;
    if (!styleTakesChanges(map)) {
      const previous = _pendingUpsertsByLayerId[layerId];
      _pendingUpsertsByLayerId[layerId] = {
        sourceId: sourceId,
        layerId: layerId,
        data: data === null && previous ? previous.data : data,
        spec: spec,
      };
      schedulePendingUpsertFlush();
      return;
    }
    // The style can finish loading before the queue's timer runs. What is still queued
    // then is older than this call and must not be drawn over it.
    const queued = _pendingUpsertsByLayerId[layerId];
    delete _pendingUpsertsByLayerId[layerId];
    if (data === null && queued) data = queued.data;
    if (data === null && _pendingLayerData[sourceId]) data = _pendingLayerData[sourceId];
    delete _pendingLayerData[sourceId];
    const source = map.getSource(sourceId);
    if (source) {
      if (data !== null) source.setData(data);
    } else {
      map.addSource(sourceId, { type: "geojson", data: data !== null ? data : { type: "FeatureCollection", features: [] } });
    }
    if (!map.getLayer(layerId)) {
      map.addLayer(Object.assign({ id: layerId, source: sourceId }, spec), COP_UNCERTAINTY_LAYER_ID);
      return;
    }
    // The paint can depend on the data, as the weight of the heat layer does.
    Object.entries(spec.paint || {}).forEach(function ([property, value]) {
      map.setPaintProperty(layerId, property, value);
    });
  }

  function ensureLayer(layerId, specJson) {
    const spec = typeof specJson === "string" ? JSON.parse(specJson) : specJson;
    if (!spec || spec.type !== "geojson") return;
    upsertGeojsonLayer(layerId, layerId, null, spec.layer || { type: "circle", paint: {} });
  }

  function setLayerData(layerId, dataJson) {
    const map = ensureMap();
    const data = typeof dataJson === "string" ? JSON.parse(dataJson) : dataJson;
    if (map && map.getSource(layerId)) {
      map.getSource(layerId).setData(data);
      return;
    }
    const queued = _pendingUpsertsByLayerId[layerId];
    if (queued && queued.sourceId === layerId) queued.data = data;
    else _pendingLayerData[layerId] = data;
  }

  function setLayerVisible(layerId, visible) {
    const map = ensureMap();
    if (map && map.getLayer(layerId)) map.setLayoutProperty(layerId, "visibility", visible ? "visible" : "none");
  }

  function removeLayer(layerId) {
    delete _pendingLayerData[layerId];
    delete _pendingUpsertsByLayerId[layerId];
    const map = ensureMap();
    if (!map || !styleTakesChanges(map)) return;
    if (map.getLayer(layerId)) map.removeLayer(layerId);
    if (map.getSource(layerId)) map.removeSource(layerId);
  }

  function setImageOverlay(id, url, corners, opacity) {
    const map = ensureMap();
    if (!map || !Array.isArray(corners) || corners.length !== 4) return;
    const coordinates = corners.map(function (p) { return [p[1], p[0]]; });
    removeMapOverlay(id);
    map.addSource(id, { type: "image", url, coordinates });
    map.addLayer({ id, type: "raster", source: id, paint: { "raster-opacity": opacity ?? 0.72 } }, COP_UNCERTAINTY_LAYER_ID);
    _imageOverlays[id] = true;
  }

  function removeMapOverlay(id) {
    const map = ensureMap();
    if (!map || !styleTakesChanges(map)) return;
    [id + "-point", id + "-line", id + "-fill", id].forEach(function (layerId) {
      if (map.getLayer(layerId)) map.removeLayer(layerId);
    });
    if (map.getSource(id)) map.removeSource(id);
    delete _imageOverlays[id];
  }

  function setGeoJsonOverlay(id, dataJson, opacity) {
    const map = ensureMap();
    if (!map || !styleTakesChanges(map)) return;
    const data = typeof dataJson === "string" ? JSON.parse(dataJson) : dataJson;
    if (!data || data.type !== "FeatureCollection") return;
    const source = map.getSource(id);
    if (source && typeof source.setData === "function") {
      source.setData(data);
    } else {
      if (map.getSource(id)) removeMapOverlay(id);
      map.addSource(id, { type: "geojson", data });
    }
    const alpha = opacity ?? 0.72;
    if (!map.getLayer(id + "-fill")) {
      map.addLayer({
        id: id + "-fill",
        type: "fill",
        source: id,
        filter: ["match", ["geometry-type"], ["Polygon", "MultiPolygon"], true, false],
        paint: {
          "fill-color": readCssColor("--mmp-sys-color-info", "#4cc9f0"),
          "fill-opacity": Math.max(0.08, alpha * 0.28)
        }
      }, COP_UNCERTAINTY_LAYER_ID);
    }
    if (!map.getLayer(id + "-line")) {
      map.addLayer({
        id: id + "-line",
        type: "line",
        source: id,
        filter: ["match", ["geometry-type"], ["LineString", "MultiLineString", "Polygon", "MultiPolygon"], true, false],
        paint: {
          "line-color": readCssColor("--mmp-sys-color-info", "#4cc9f0"),
          "line-width": 2,
          "line-opacity": Math.max(0.18, alpha)
        }
      }, COP_UNCERTAINTY_LAYER_ID);
    }
    if (!map.getLayer(id + "-point")) {
      map.addLayer({
        id: id + "-point",
        type: "circle",
        source: id,
        filter: ["match", ["geometry-type"], ["Point", "MultiPoint"], true, false],
        paint: {
          "circle-color": readCssColor("--mmp-sys-color-info", "#4cc9f0"),
          "circle-radius": 5,
          "circle-opacity": Math.max(0.18, alpha),
          "circle-stroke-color": readCssColor("--md-sys-color-surface", "#111"),
          "circle-stroke-width": 1.5
        }
      }, COP_UNCERTAINTY_LAYER_ID);
    }
  }

  // ---- Drawing a zone's outline ----------------------------------------------
  // The page owns the points; the map shows them and reports what is done to them:
  // onEvent(kind, index, lat, lon), kind = add, insert, move, select or remove.
  // Each point is a button that can be dragged; "+" buttons on the sides add points.

  function zoneDraftLayers() {
    const color = palette().highlight;
    return [
      {
        id: "zone-draft-area", source: ZONE_DRAFT_SOURCE_ID, type: "fill",
        filter: ["==", ["geometry-type"], "Polygon"],
        paint: { "fill-color": color, "fill-opacity": 0.16 },
      },
      {
        id: "zone-draft-line", source: ZONE_DRAFT_SOURCE_ID, type: "line",
        paint: { "line-color": color, "line-opacity": 0.95, "line-width": 2.5, "line-dasharray": [2, 1] },
      },
    ];
  }

  /** Two points are a line, more an area; one is only its button. */
  function zoneDraftCollection(points) {
    const coordinates = points.map(function (point) { return [point[1], point[0]]; });
    if (coordinates.length < 2) return emptyCollection();
    const geometry = coordinates.length === 2
      ? { type: "LineString", coordinates }
      : { type: "Polygon", coordinates: [coordinates.concat([coordinates[0]])] };
    return { type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry }] };
  }

  // In the base style, as the calls and birds are, so it never waits for another source.
  function drawZoneDraft(points) {
    _zoneDraftData = zoneDraftCollection(points);
    const map = ensureMap();
    const source = map && map.getSource(ZONE_DRAFT_SOURCE_ID);
    if (source) source.setData(_zoneDraftData);
  }

  function beginZoneDraft(onEvent) {
    endZoneDraft();
    _zoneDraft = {
      onEvent, points: [], selected: null, clicksAddPoints: false, isLocked: false,
      pointHandles: [], sideHandles: [], keepsFocusOnPoint: false, detachFromMap: null, map: null,
    };
    attachZoneDraft();
  }

  function attachZoneDraft() {
    const map = ensureMap();
    const draft = _zoneDraft;
    if (!map || !draft || draft.map === map) return;
    if (draft.detachFromMap) draft.detachFromMap();
    const addPoint = function (event) {
      if (!draft.clicksAddPoints || draft.isLocked) return;
      const place = event.lngLat.wrap();
      draft.onEvent("add", 0, place.lat, place.lng);
    };
    const container = map.getContainer();
    map.on("click", addPoint);
    map.on("zoom", placeZoneSideHandles);
    // Two quick points are two points.
    map.doubleClickZoom.disable();
    container.classList.add("zone-draft-open");
    draft.map = map;
    draft.detachFromMap = function () {
      draft.pointHandles.concat(draft.sideHandles).forEach(function (handle) { handle.marker.remove(); });
      draft.pointHandles = [];
      draft.sideHandles = [];
      map.off("click", addPoint);
      map.off("zoom", placeZoneSideHandles);
      map.doubleClickZoom.enable();
      container.classList.remove("zone-draft-open");
      map.getCanvas().style.cursor = "";
    };
  }

  function endZoneDraft() {
    if (!_zoneDraft) return;
    if (_zoneDraft.detachFromMap) _zoneDraft.detachFromMap();
    _zoneDraft = null;
    drawZoneDraft([]);
  }

  // MapLibre ends a drag only when the button is released over the map.
  function endDragAnywhere(map) {
    // "touchend" comes from the handle, wherever the finger is; the map hears it itself.
    const endings = ["mouseup", "touchend", "touchcancel"];
    const release = function (event) {
      endings.forEach(function (name) { document.removeEventListener(name, release, true); });
      if (event.type === "touchcancel" || !map.getCanvasContainer().contains(event.target)) map.fire("mouseup");
    };
    endings.forEach(function (name) { document.addEventListener(name, release, true); });
  }

  /** `pointsWhileDragged(place)`: the outline to show with the handle at `place`. */
  function createZoneHandle(className, zIndex, onPlaced, pointsWhileDragged) {
    const element = document.createElement("button");
    element.type = "button";
    element.className = className;
    element.append(document.createElement("span"));
    element.style.zIndex = String(zIndex);
    const marker = new maplibregl.Marker({ element, draggable: true });
    const handle = { element, marker, index: 0 };
    const place = function () {
      const lngLat = marker.getLngLat().wrap();
      return [lngLat.lat, lngLat.lng];
    };
    marker.on("dragstart", function () { endDragAnywhere(_zoneDraft.map); });
    marker.on("drag", function () { drawZoneDraft(pointsWhileDragged(handle, place())); });
    marker.on("dragend", function () { onPlaced(handle, place()); });
    return handle;
  }

  function createZonePointHandle() {
    const draft = _zoneDraft;
    const handle = createZoneHandle(
      "zone-point", ZONE_POINT_Z_INDEX,
      function (moved, place) { draft.onEvent("move", moved.index, place[0], place[1]); },
      function (moved, place) { return draft.points.with(moved.index, place); },
    );
    handle.element.addEventListener("click", function (event) {
      event.stopPropagation();
      if (!draft.isLocked) draft.onEvent("select", handle.index, 0, 0);
    });
    handle.element.addEventListener("keydown", function (event) {
      const step = ZONE_POINT_KEY_STEPS_PX[event.key];
      const removes = event.key === "Delete" || event.key === "Backspace";
      if (!step && !removes) return;
      // Else the arrow keys also move the map.
      event.preventDefault();
      event.stopPropagation();
      if (draft.isLocked) return;
      if (removes) {
        draft.keepsFocusOnPoint = true;
        draft.onEvent("remove", handle.index, 0, 0);
        return;
      }
      const from = draft.map.project(handle.marker.getLngLat());
      const to = draft.map.unproject([from.x + step[0], from.y + step[1]]).wrap();
      draft.onEvent("move", handle.index, to.lat, to.lng);
    });
    return handle;
  }

  function createZoneSideHandle() {
    const draft = _zoneDraft;
    const insert = function (handle, place) {
      draft.keepsFocusOnPoint = document.activeElement === handle.element;
      draft.onEvent("insert", handle.index + 1, place[0], place[1]);
    };
    const handle = createZoneHandle(
      "zone-side", ZONE_SIDE_Z_INDEX, insert,
      function (moved, place) { return draft.points.toSpliced(moved.index + 1, 0, place); },
    );
    handle.element.firstChild.textContent = "+";
    handle.element.addEventListener("click", function (event) {
      event.stopPropagation();
      if (!draft.isLocked) insert(handle, zoneSideMiddle(draft.points, handle.index));
    });
    return handle;
  }

  function zoneSideMiddle(points, index) {
    const from = points[index];
    const to = points[(index + 1) % points.length];
    return [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
  }

  /** Exactly `count` handles; the ones that stay keep their element and so the focus. */
  function resizeZoneHandles(handles, count, create) {
    while (handles.length > count) handles.pop().marker.remove();
    while (handles.length < count) handles.push(create());
  }

  function placeZoneSideHandles() {
    const draft = _zoneDraft;
    if (!draft || !draft.map) return;
    const points = draft.points;
    // Two points have one side, not a way there and one back.
    resizeZoneHandles(draft.sideHandles, points.length > 2 ? points.length : Math.max(0, points.length - 1), createZoneSideHandle);
    draft.sideHandles.forEach(function (handle, index) {
      const next = (index + 1) % points.length;
      const middle = zoneSideMiddle(points, index);
      const from = draft.map.project([points[index][1], points[index][0]]);
      const to = draft.map.project([points[next][1], points[next][0]]);
      handle.index = index;
      handle.element.setAttribute("aria-label", "Add a point between point " + (index + 1) + " and point " + (next + 1));
      // On a short side it would cover the points themselves.
      handle.element.hidden = from.dist(to) < ZONE_SIDE_MIN_LENGTH_PX;
      showZoneHandle(handle, middle);
    });
  }

  function showZoneHandle(handle, point) {
    handle.marker.setLngLat([point[1], point[0]]);
    if (!handle.isOnMap) handle.marker.addTo(_zoneDraft.map);
    handle.isOnMap = true;
    handle.marker.setDraggable(!_zoneDraft.isLocked);
  }

  /** `stateJson`: `{points: [[lat, lon]], selected, clicks_add_points, is_locked}`. */
  function showZoneDraft(stateJson) {
    const draft = _zoneDraft;
    if (!draft) return;
    const state = JSON.parse(stateJson);
    draft.points = state.points;
    draft.selected = state.selected;
    draft.clicksAddPoints = state.clicks_add_points;
    draft.isLocked = state.is_locked;
    showZoneDraftOnMap();
  }

  // Also runs on every "style.load": a new map knows nothing of the draft.
  function showZoneDraftOnMap() {
    const draft = _zoneDraft;
    if (!draft) return;
    attachZoneDraft();
    drawZoneDraft(draft.points);
    if (!draft.map) return;
    draft.map.getCanvas().style.cursor = draft.clicksAddPoints ? "crosshair" : "";
    resizeZoneHandles(draft.pointHandles, draft.points.length, createZonePointHandle);
    draft.pointHandles.forEach(function (handle, index) {
      handle.index = index;
      handle.element.setAttribute("aria-label", "Point " + (index + 1) + " of " + draft.points.length);
      handle.element.setAttribute("aria-pressed", String(index === draft.selected));
      showZoneHandle(handle, draft.points[index]);
    });
    placeZoneSideHandles();
    const selectedHandle = draft.pointHandles[draft.selected];
    if (draft.keepsFocusOnPoint && selectedHandle) selectedHandle.element.focus({ preventScroll: true });
    draft.keepsFocusOnPoint = false;
  }

  /** The part of the map that no dock and no panel covers, in pixels of the map. */
  function freeMapBox(map) {
    const box = map.getContainer().getBoundingClientRect();
    const center = document.querySelector(".workspace-center");
    const editor = document.querySelector(".zone-editor");
    const between = center ? center.getBoundingClientRect() : box;
    return {
      left: between.left - box.left, right: between.right - box.left,
      top: editor ? editor.getBoundingClientRect().bottom - box.top : 0, bottom: box.height, width: box.width,
    };
  }

  function freeMapCenter() {
    const map = ensureMap();
    if (!map) return undefined;
    const free = freeMapBox(map);
    const place = map.unproject([(free.left + free.right) / 2, (free.top + free.bottom) / 2]).wrap();
    return [place.lat, place.lng];
  }

  function fitMapToZoneDraft() {
    if (!_zoneDraft || !_zoneDraft.map || _zoneDraft.points.length === 0) return;
    const map = _zoneDraft.map;
    _liveMapHasItsPlace = true;
    const bounds = new maplibregl.LngLatBounds();
    _zoneDraft.points.forEach(function (point) { bounds.extend([point[1], point[0]]); });
    const free = freeMapBox(map);
    map.fitBounds(bounds, {
      padding: {
        left: free.left + ZONE_FIT_MARGIN_PX, right: free.width - free.right + ZONE_FIT_MARGIN_PX,
        top: free.top + ZONE_FIT_MARGIN_PX, bottom: ZONE_FIT_MARGIN_PX,
      },
      maxZoom: ZONE_FIT_MAX_ZOOM, duration: 500,
    });
  }

  function setTheme(theme) {
    _activeTheme = theme === "light" ? "light" : "dark";
    applyBasemapTheme();
    recolorCallsAndBirds();
  }

  globalThis.mapInterop = {
    init, initHeatmapPage, closeHeatmapPage, disposeCopMap, resize, invalidateMapSize: resize, liveMapHasItsPlace: () => _liveMapHasItsPlace, panTo, flyTo, fitBoundsLatLons, setTheme,
    setSelectionCallback: setCopSelectionCallback,
    setCopSelectionCallback,
    setContextMenuCallback, setMapPointPicking,
    setNodeMarker, removeNodeMarker, setNodeHeardOnlyChip, removeNodeHeardOnlyChip, pulseNodeHeardOnlyChip,
    setDetectionLayerData, setBirdEntities,
    setTrackMarker, setTrackVelocityVector, removeTrack, pulseTrackMarker,
    setZone, removeZone,
    highlightCopItem, setCopHighlight, clearCopHighlight, setCopUncertainty, clearCopUncertainty,
    setHeatmapPoints, clearHeatmap,
    ensureLayer, setLayerData, setLayerVisible, removeLayer, setImageOverlay, setGeoJsonOverlay, removeMapOverlay,
    beginZoneDraft, showZoneDraft, endZoneDraft, fitMapToZoneDraft, freeMapCenter,
    _test: {
      fallbackTileDataUrl,
      covarianceEllipseCoordinates,
      readCssColor,
      trackMarkerStyle,
      makeTrackElement,
      zoneDraftCollection,
      basemapPaintForTheme,
      canReuseExistingMap,
      canReattachParkedMap,
      showCopHighlight,
      showCallsAndBirds,
      // Lets node tests drive the generic-layer path with a stub map.
      useMapForTest: function (map) { _map = map; },
    },
  };
}());
