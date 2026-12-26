// The bird labels on the map: where each goes when several birds are close together.
//
// A direction is labelled to the left of the node it starts at, a position to the right
// of its ring. Labels that would cover each other are stacked; what does not fit in a
// stack goes into a list behind one chip, so that every bird can always be reached.
(function () {
  "use strict";

  // Also the largest size in `workspace-map.css`; a longer name is cut off there.
  const LABEL_WIDTH_PX = 190;
  const LABEL_HEIGHT_PX = 34;
  const STACK_STEP_PX = 38;
  const MAX_STACKED_LABELS = 3;
  // Clear of the bird's ring, and of the marker of the node a direction starts at.
  const POSITION_LABEL_OFFSET_PX = 16;
  const DIRECTION_LABEL_OFFSET_PX = 22;
  // Above the node and track markers, which are numbered from 8 up (selected: from 1,000,000).
  const LABEL_Z_INDEX = 500_000;
  const SELECTED_LABEL_Z_INDEX = 1_500_000;
  const OPEN_LIST_Z_INDEX = 2_000_000;

  const isDirection = function (label) { return label.shape === "direction"; };

  /** On screen, `level` steps above the label's own place. */
  function boxAt(label, point, level) {
    const left = isDirection(label)
      ? point.x - DIRECTION_LABEL_OFFSET_PX - LABEL_WIDTH_PX
      : point.x + POSITION_LABEL_OFFSET_PX;
    return { left, top: point.y - LABEL_HEIGHT_PX / 2 - level * STACK_STEP_PX };
  }

  function overlap(a, b) {
    return Math.abs(a.left - b.left) < LABEL_WIDTH_PX && Math.abs(a.top - b.top) < LABEL_HEIGHT_PX;
  }

  function placeInOrder(labels, project) {
    const levelById = new Map();
    const takenBoxes = [];
    const crowds = [];
    labels.forEach(function (label) {
      const point = project(label);
      const isFree = function (level) {
        const box = boxAt(label, point, level);
        return !takenBoxes.some(function (taken) { return overlap(box, taken); });
      };
      const take = function (level) {
        const box = boxAt(label, point, level);
        takenBoxes.push(box);
        return box;
      };
      for (let level = 0; level < MAX_STACKED_LABELS; level += 1) {
        if (!isFree(level)) continue;
        take(level);
        levelById.set(label.id, level);
        return;
      }
      const crowdHere = crowds.find(function (crowd) {
        for (let level = 0; level <= crowd.level; level += 1) {
          if (overlap(boxAt(label, point, level), crowd.box)) return true;
        }
        return false;
      });
      if (crowdHere) {
        crowdHere.labels.push(label);
        return;
      }
      let level = MAX_STACKED_LABELS;
      while (!isFree(level)) level += 1;
      crowds.push({ level, box: take(level), labels: [label] });
    });
    // A chip takes as much room as the one label it would hide.
    const isWorthAChip = function (crowd) { return crowd.labels.length > 1; };
    crowds.forEach(function (crowd) {
      if (!isWorthAChip(crowd)) levelById.set(crowd.labels[0].id, crowd.level);
    });
    return { levelById, crowds: crowds.filter(isWorthAChip) };
  }

  /** `levelById`: labels shown on the map; `crowds`: `{ level, labels }`, one chip each. */
  function placeLabels(labels, project) {
    const placement = placeInOrder(labels, project);
    const selected = labels.find(function (label) { return label.selected; });
    if (!selected || placement.levelById.has(selected.id)) return placement;
    // What is selected must be seen to be selected.
    return placeInOrder([selected].concat(labels.filter(function (label) { return label !== selected; })), project);
  }

  /** `element` is what the map moves about, `button` the label in it. MapLibre leaves its
   *  classes and its transform on an element it had, so the button itself is never given
   *  to it: in the list they would push it out of sight. */
  function createLabel(id, onSelect) {
    const element = document.createElement("div");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "map-bird-label";
    button.dataset.entityId = id;
    const cue = document.createElement("span");
    cue.setAttribute("aria-hidden", "true");
    const text = document.createElement("span");
    text.className = "map-bird-label-text";
    const name = document.createElement("strong");
    const evidence = document.createElement("span");
    text.append(name, evidence);
    button.append(cue, text);
    button.addEventListener("click", function (event) {
      event.stopPropagation();
      onSelect(id);
    });
    return { element, button, cue, name, evidence, marker: null, map: null, shape: null };
  }

  function updateLabel(shown, label) {
    shown.cue.className = "location-cue location-cue-" + label.shape;
    shown.name.textContent = label.name;
    shown.evidence.textContent = label.evidence;
    shown.button.title = label.name;
    shown.button.setAttribute("aria-label", label.name + ", " + label.evidence);
    shown.button.setAttribute("aria-pressed", String(label.selected));
  }

  function createCrowd(shape) {
    const element = document.createElement("div");
    element.className = "map-bird-crowd";
    element.setAttribute("role", "group");
    element.setAttribute("aria-label", "More birds here");
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "map-bird-crowd-chip";
    const list = document.createElement("div");
    list.className = "map-bird-crowd-list";
    element.append(chip, list);
    const crowd = { element, chip, list, shape, marker: null, map: null };
    setListOpen(crowd, false);
    chip.addEventListener("click", function (event) {
      event.stopPropagation();
      setListOpen(crowd, list.hidden);
    });
    element.addEventListener("keydown", function (event) {
      if (event.key !== "Escape" || list.hidden) return;
      event.stopPropagation();
      setListOpen(crowd, false);
    });
    // Scrolling the list must not zoom the map, nor a press in it drag the map.
    ["wheel", "mousedown", "touchstart", "dblclick"].forEach(function (type) {
      list.addEventListener(type, function (event) { event.stopPropagation(); }, { passive: true });
    });
    return crowd;
  }

  function setListOpen(crowd, isOpen) {
    // A hidden element cannot keep the focus.
    if (!isOpen && crowd.list.contains(document.activeElement)) crowd.chip.focus({ preventScroll: true });
    crowd.list.hidden = !isOpen;
    crowd.chip.setAttribute("aria-expanded", String(isOpen));
    crowd.element.style.zIndex = String(isOpen ? OPEN_LIST_Z_INDEX : LABEL_Z_INDEX);
    if (isOpen) putListWhereThereIsRoom(crowd);
  }

  function putListWhereThereIsRoom(crowd) {
    crowd.element.classList.remove("opens-upward");
    const mapBottom = crowd.map.getContainer().getBoundingClientRect().bottom;
    crowd.element.classList.toggle("opens-upward", crowd.list.getBoundingClientRect().bottom > mapBottom);
  }

  /** Puts `item.element` on the map at the label's place, `level` steps up. */
  function pin(item, map, label, level) {
    if (item.map !== map || item.shape !== label.shape || !item.marker) {
      // MapLibre fixes the side of a marker when it is made.
      if (item.marker) item.marker.remove();
      item.marker = new maplibregl.Marker({ element: item.element, anchor: isDirection(label) ? "right" : "left" });
      item.marker.setLngLat([label.lon, label.lat]).addTo(map);
      // MapLibre names an unnamed marker "Map marker"; the button in it has the real name.
      if (item.button) item.element.removeAttribute("aria-label");
      item.map = map;
      item.shape = label.shape;
    }
    item.marker.setLngLat([label.lon, label.lat]);
    item.marker.setOffset([
      isDirection(label) ? -DIRECTION_LABEL_OFFSET_PX : POSITION_LABEL_OFFSET_PX, -level * STACK_STEP_PX,
    ]);
  }

  function unpin(item) {
    if (item.marker) item.marker.remove();
    item.marker = null;
  }

  /** `currentMap()` is the live map or null; `onSelect(id)` is called for a clicked label. */
  function create(currentMap, onSelect) {
    let labels = [];
    let listenedMap = null;
    let selectedId = null;
    const shownById = new Map();
    const crowdByPlace = new Map();

    function closeLists() {
      crowdByPlace.forEach(function (crowd) { if (!crowd.list.hidden) setListOpen(crowd, false); });
    }

    function listenTo(map) {
      if (listenedMap === map) return;
      listenedMap = map;
      // Zooming changes which labels are in each other's way.
      map.on("moveend", show);
      map.on("click", closeLists);
    }

    function removeMissing(shownItems, wantedKeys) {
      shownItems.forEach(function (item, key) {
        if (wantedKeys.has(key)) return;
        unpin(item);
        // A listed label is not in its own element.
        if (item.button) item.button.remove();
        shownItems.delete(key);
      });
    }

    function showCrowds(map, crowds) {
      const places = new Set();
      crowds.forEach(function (crowd) {
        const first = crowd.labels[0];
        // By place, so that an open list stays open while birds in it come and go.
        const place = [first.shape, first.lat, first.lon].join();
        places.add(place);
        if (!crowdByPlace.has(place)) crowdByPlace.set(place, createCrowd(first.shape));
        const shown = crowdByPlace.get(place);
        pin(shown, map, first, crowd.level);
        shown.chip.textContent = crowd.labels.length + " more birds";
        crowd.labels.forEach(function (label, index) {
          const item = shownById.get(label.id);
          unpin(item);
          if (shown.list.children[index] !== item.button) {
            shown.list.insertBefore(item.button, shown.list.children[index] || null);
          }
        });
      });
      return places;
    }

    function show() {
      if (!labels.length && !shownById.size) return;
      const map = currentMap();
      const labelsById = new Map(labels.map(function (label) { return [label.id, label]; }));
      // Moving an element drops its focus.
      const focused = document.activeElement;
      removeMissing(shownById, labelsById);
      if (!map) return;
      if (labels.length) listenTo(map);
      const { levelById, crowds } = placeLabels(labels, function (label) { return map.project([label.lon, label.lat]); });
      labels.forEach(function (label) {
        if (!shownById.has(label.id)) shownById.set(label.id, createLabel(label.id, onSelect));
        const shown = shownById.get(label.id);
        updateLabel(shown, label);
        if (!levelById.has(label.id)) return;
        shown.element.style.zIndex = String(label.selected ? SELECTED_LABEL_Z_INDEX : LABEL_Z_INDEX);
        if (shown.button.parentNode !== shown.element) shown.element.append(shown.button);
        pin(shown, map, label, levelById.get(label.id));
      });
      removeMissing(crowdByPlace, showCrowds(map, crowds));
      if (focused && focused !== document.activeElement && focused.isConnected) {
        // A label that now lies in a closed list leaves the focus to the list's chip.
        const closedList = focused.closest(".map-bird-crowd-list[hidden]");
        (closedList ? closedList.previousElementSibling : focused).focus({ preventScroll: true });
      }
      const selected = labels.find(function (label) { return label.selected; });
      const newSelectedId = selected ? selected.id : null;
      if (newSelectedId !== selectedId) closeLists();
      selectedId = newSelectedId;
      crowdByPlace.forEach(function (crowd) { if (!crowd.list.hidden) putListWhereThereIsRoom(crowd); });
    }

    return {
      setLabels: function (newLabels) {
        labels = newLabels;
        show();
      },
      show,
    };
  }

  globalThis.mapBirdLabels = { create, _test: { placeLabels, MAX_STACKED_LABELS } };
})();
