// The one map serves the live map and the heatmap page. While the heatmap page has it, it shows only
// the base map and the heat; afterwards it is as the live map left it.
(function () {
  "use strict";

  // Hides the markers (`styles/map.css`).
  const HEATMAP_ONLY_CLASS = "map-shows-heatmap-only";
  const LAYERS_OF_THE_HEATMAP_PAGE = ["osm", "heatmap"];

  /** `camera`: the live map's `{ center, zoom }`; null when there was no live map yet. */
  function show(map, camera) {
    const hiddenLayerIds = new Set();
    // Again with each change of the style: it can still be loading, and setting this up is part of it.
    function hideLayersOfTheLiveMap() {
      if (!map.getLayer("osm")) return;
      map.getStyle().layers.forEach(function (layer) {
        if (LAYERS_OF_THE_HEATMAP_PAGE.includes(layer.id) || layer.layout?.visibility === "none") return;
        hiddenLayerIds.add(layer.id);
        map.setLayoutProperty(layer.id, "visibility", "none");
      });
    }
    map.getContainer().classList.add(HEATMAP_ONLY_CLASS);
    map.on("styledata", hideLayersOfTheLiveMap);
    hideLayersOfTheLiveMap();

    return {
      /** Returns whether the live map has its camera back. */
      end: function () {
        map.off("styledata", hideLayersOfTheLiveMap);
        map.getContainer().classList.remove(HEATMAP_ONLY_CLASS);
        hiddenLayerIds.forEach(function (layerId) {
          if (map.getLayer(layerId)) map.setLayoutProperty(layerId, "visibility", "visible");
        });
        // Ends the movement to the places of the heat.
        map.stop();
        if (camera) map.jumpTo(camera);
        return Boolean(camera);
      },
    };
  }

  globalThis.mapHeatmapPage = { show };
})();
