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
  const MAX_LIST_HEIGHT_PX = 240;
  /** Between the list and its chip, and between the list and the edge of the map. */
  const LIST_GAP_PX = 4;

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

  function createCrowd() {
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
    const crowd = { element, chip, list, memberIds: new Set(), marker: null, map: null, shape: null };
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
    const { element, chip, list } = crowd;
    list.style.right = "0";
    list.style.translate = "";
    list.style.maxHeight = MAX_LIST_HEIGHT_PX + "px";
    const map = crowd.map.getContainer().getBoundingClientRect();
    const chipBox = chip.getBoundingClientRect();
    const box = list.getBoundingClientRect();
    const roomBelow = map.bottom - chipBox.bottom - 2 * LIST_GAP_PX;
    const roomAbove = chipBox.top - map.top - 2 * LIST_GAP_PX;
    const opensUpward = box.height > roomBelow && roomAbove > roomBelow;
    element.classList.toggle("opens-upward", opensUpward);
    // The chip can be off the map, with more room on one side of it than the map has.
    const roomOnMap = map.height - 2 * LIST_GAP_PX;
    list.style.maxHeight = Math.min(MAX_LIST_HEIGHT_PX, opensUpward ? roomAbove : roomBelow, roomOnMap) + "px";
    // To the left of zero is outside on the left, and the other way round.
    const outsideLeft = Math.max(0, map.left + LIST_GAP_PX - box.left);
    const outsideRight = Math.max(0, box.right - (map.right - LIST_GAP_PX));
    list.style.right = (outsideRight - outsideLeft) + "px";
    const placed = list.getBoundingClientRect();
    const outsideTop = Math.max(0, map.top + LIST_GAP_PX - placed.top);
    const outsideBottom = Math.max(0, placed.bottom - (map.bottom - LIST_GAP_PX));
    list.style.translate = "0 " + (outsideTop - outsideBottom) + "px";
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
    let shownCrowds = [];

    function openCrowds() {
      return shownCrowds.filter(function (crowd) { return !crowd.list.hidden; });
    }

    function closeLists() {
      openCrowds().forEach(function (crowd) { setListOpen(crowd, false); });
    }

    function listenTo(map) {
      if (listenedMap === map) return;
      listenedMap = map;
      // Zooming changes which labels are in each other's way.
      map.on("moveend", show);
      map.on("click", closeLists);
    }

    function removeMissingLabels(wantedIds) {
      shownById.forEach(function (item, id) {
        if (wantedIds.has(id)) return;
        unpin(item);
        // A listed label is not in its own element.
        item.button.remove();
        shownById.delete(id);
      });
    }

    /** The shown crowd that each of `crowds` continues: one it shares birds with. Not by
     *  place, which changes a little with every new estimate. When crowds merge or split,
     *  the list in use goes on, with the focused bird in it; otherwise the larger share. */
    function findContinued(crowds, focusBefore) {
      const focusedId = focusBefore.focused && focusBefore.focused.dataset.entityId;
      const focusRank = function (crowd, shown) {
        if (shown !== focusBefore.crowd) return 0;
        return crowd.labels.some(function (label) { return label.id === focusedId; }) ? 2 : 1;
      };
      const pairs = crowds.flatMap(function (crowd) {
        return shownCrowds.map(function (shown) {
          const sharedCount = crowd.labels.filter(function (label) { return shown.memberIds.has(label.id); }).length;
          return { crowd, shown, sharedCount, focusRank: focusRank(crowd, shown), openRank: shown.list.hidden ? 0 : 1 };
        });
      });
      const continued = new Map();
      const taken = new Set();
      pairs
        .filter(function (pair) { return pair.sharedCount > 0; })
        .sort(function (a, b) {
          return b.focusRank - a.focusRank || b.openRank - a.openRank || b.sharedCount - a.sharedCount;
        })
        .forEach(function ({ crowd, shown }) {
          if (continued.has(crowd) || taken.has(shown)) return;
          continued.set(crowd, shown);
          taken.add(shown);
        });
      return continued;
    }

    function showCrowds(map, crowds, focusBefore) {
      const continued = findContinued(crowds, focusBefore);
      const nowShown = crowds.map(function (crowd) {
        const shown = continued.get(crowd) || createCrowd();
        shown.memberIds = new Set(crowd.labels.map(function (label) { return label.id; }));
        pin(shown, map, crowd.labels[0], crowd.level);
        shown.chip.textContent = crowd.labels.length + " more birds";
        crowd.labels.forEach(function (label, index) {
          const item = shownById.get(label.id);
          unpin(item);
          if (shown.list.children[index] !== item.button) {
            shown.list.insertBefore(item.button, shown.list.children[index] || null);
          }
        });
        return shown;
      });
      shownCrowds.forEach(function (shown) { if (!nowShown.includes(shown)) unpin(shown); });
      shownCrowds = nowShown;
    }

    /** Returns what puts the open lists back where they were scrolled to. */
    function rememberScroll(focused) {
      const scrolledTo = openCrowds().map(function (crowd) { return [crowd.list, crowd.list.scrollTop]; });
      const openListOfFocused = function () { return focused && focused.closest(".map-bird-crowd-list:not([hidden])"); };
      const listBefore = openListOfFocused();
      const topBefore = listBefore ? focused.offsetTop - listBefore.scrollTop : 0;
      return function () {
        scrolledTo.forEach(function ([list, scrollTop]) { list.scrollTop = scrollTop; });
        // Birds that join or leave above the focused one must not push it out of view.
        const listNow = openListOfFocused();
        if (listBefore && listNow) listNow.scrollTop = focused.offsetTop - topBefore;
      };
    }

    /** The labels and chips in view on the map, the nearest to `button` first. */
    function nearestOnMap(button, map) {
      const mapBox = map.getContainer().getBoundingClientRect();
      const middleOf = function (element) {
        const box = element.getBoundingClientRect();
        return { x: box.left + box.width / 2, y: box.top + box.height / 2 };
      };
      const from = middleOf(button);
      const labelsOnMap = Array.from(shownById.values()).filter(function (item) { return item.marker; });
      return labelsOnMap.map(function (item) { return item.button; })
        .concat(shownCrowds.map(function (crowd) { return crowd.chip; }))
        .filter(function (element) { return element !== button; })
        .map(function (element) { return { element, at: middleOf(element) }; })
        .filter(function ({ at }) {
          return at.x > mapBox.left && at.x < mapBox.right && at.y > mapBox.top && at.y < mapBox.bottom;
        })
        .map(function ({ element, at }) { return { element, distance: Math.hypot(at.x - from.x, at.y - from.y) }; })
        .sort(function (a, b) { return a.distance - b.distance; })
        .map(function ({ element }) { return element; });
    }

    /** What has the focus, and what is beside it in its list or on the map, before anything moves. */
    function rememberFocus(map) {
      const focused = document.activeElement;
      const isMapLabel = Array.from(shownById.values()).some(function (item) {
        return item.button === focused && item.marker;
      });
      if (isMapLabel && map) return { focused, crowd: undefined, neighbours: nearestOnMap(focused, map) };
      const crowd = shownCrowds.find(function (shown) { return shown.element.contains(focused); });
      const entries = crowd ? Array.from(crowd.list.children) : [];
      const index = entries.indexOf(focused);
      const neighbours = entries.slice(index + 1).concat(entries.slice(0, Math.max(index, 0)).reverse());
      return { focused, crowd, neighbours };
    }

    /** Moving an element drops its focus, and so does removing it. */
    function restoreFocus({ focused, crowd, neighbours }, map) {
      if (!focused || focused === document.activeElement) return;
      let target = focused;
      if (!focused.isConnected) {
        const isOnMap = function (element) { return element.isConnected; };
        const isStillListed = function (element) { return crowd.list.contains(element); };
        const chip = crowd && crowd.chip;
        // Without a list any more, its last bird has a label on the map.
        target = chip && isOnMap(chip) ? neighbours.find(isStillListed) || chip : neighbours.find(isOnMap);
      }
      // With no bird left to go to, the arrow keys still work on the map.
      if (!target) target = map.getCanvas();
      // An entry of a closed list leaves the focus to the list's chip.
      const closedList = target.closest(".map-bird-crowd-list[hidden]");
      (closedList ? closedList.previousElementSibling : target).focus({ preventScroll: true });
    }

    function show() {
      if (!labels.length && !shownById.size) return;
      const map = currentMap();
      const labelsById = new Map(labels.map(function (label) { return [label.id, label]; }));
      const focusBefore = rememberFocus(map);
      const restoreScroll = rememberScroll(focusBefore.focused);
      removeMissingLabels(labelsById);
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
      showCrowds(map, crowds, focusBefore);
      restoreFocus(focusBefore, map);
      const selected = labels.find(function (label) { return label.selected; });
      const newSelectedId = selected ? selected.id : null;
      if (newSelectedId !== selectedId) closeLists();
      selectedId = newSelectedId;
      openCrowds().forEach(putListWhereThereIsRoom);
      restoreScroll();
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
