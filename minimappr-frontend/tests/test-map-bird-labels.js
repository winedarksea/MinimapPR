const assert = require("node:assert/strict");
const test = require("node:test");

require("../map-bird-labels.js");

const { placeLabels, MAX_STACKED_LABELS } = globalThis.mapBirdLabels._test;

const label = (id, x, y, changes = {}) => ({ id, lon: x, lat: y, shape: "position", selected: false, ...changes });
/** One degree is one pixel at zoom 1. */
const atZoom = (zoom) => ({ lon, lat }) => ({ x: lon * zoom, y: lat * zoom });
const many = (count, changes) => Array.from({ length: count }, (_, i) => label(`bird-${i}`, 500, 500, changes));

test("a label that is in nobody's way stays at its place", () => {
  const { levelById, crowds } = placeLabels([label("a", 0, 0), label("b", 400, 0), label("c", 0, 100)], atZoom(1));
  assert.deepEqual([...levelById], [["a", 0], ["b", 0], ["c", 0]]);
  assert.deepEqual(crowds, []);
});

test("birds at nearly one place get a label each, on a level of its own", () => {
  const birds = [0, 1, 2, 3].map((i) => label(`bird-${i}`, 500 + i, 500));
  const { levelById, crowds } = placeLabels(birds, atZoom(1));
  assert.deepEqual([...levelById.values()], [0, 1, 2, 3]);
  assert.deepEqual(crowds, []);
});

test("labels part again when the map is zoomed in", () => {
  const birds = [label("a", 0, 0), label("b", 20, 0)];
  assert.equal(placeLabels(birds, atZoom(1)).levelById.get("b"), 1);
  assert.equal(placeLabels(birds, atZoom(20)).levelById.get("b"), 0);
});

test("what does not fit in a stack is behind one chip, and no bird is lost", () => {
  const { levelById, crowds } = placeLabels(many(12, { shape: "direction" }), atZoom(1));
  assert.equal(levelById.size, MAX_STACKED_LABELS);
  assert.equal(crowds.length, 1);
  assert.equal(crowds[0].level, MAX_STACKED_LABELS);
  const reachable = [...levelById.keys(), ...crowds[0].labels.map((bird) => bird.id)];
  assert.deepEqual(reachable.sort(), many(12).map((bird) => bird.id).sort());
});

test("the selected bird is always on the map", () => {
  const birds = many(12);
  birds[9].selected = true;
  const { levelById, crowds } = placeLabels(birds, atZoom(1));
  assert.ok(levelById.has("bird-9"));
  assert.equal(levelById.size + crowds[0].labels.length, 12);
});
