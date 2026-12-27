// Loads the recorded server answers (see tests/ux_fixture_recorder.py) and small variations of them.
const fs = require("node:fs");
const path = require("node:path");

const FIXTURE_DIRECTORY = path.join(__dirname, "..", "fixtures");
const NANOSECONDS_PER_MILLISECOND = 1e6;
const WAV_SAMPLE_RATE_HZ = 16000;

function loadFixture(name) {
  return JSON.parse(fs.readFileSync(path.join(FIXTURE_DIRECTORY, `${name}.json`), "utf8"));
}

/** A fresh, editable copy of the whole scene. Change it before `open`, or later: polls see the change. */
function loadScene() {
  const names = fs.readdirSync(FIXTURE_DIRECTORY).map((fileName) => path.basename(fileName, ".json"));
  const scene = Object.fromEntries(names.map((name) => [name, loadFixture(name)]));
  // The recorded server had just started; the scene's has worked for a while.
  Object.assign(scene.fusion_status.health, {
    has_examined_a_sound: true, seconds_since_last_examined_sound: 5, seconds_since_a_sound_got_through: 5,
  });
  return scene;
}

const SCENE_NOW_NS = loadFixture("clock").now_ns;
const SCENE_NOW_MS = SCENE_NOW_NS / NANOSECONDS_PER_MILLISECOND;

/** Nanoseconds for a moment before the scene's "now", whole milliseconds. */
function secondsAgoNs(seconds) {
  return (SCENE_NOW_MS - Math.round(seconds * 1000)) * NANOSECONDS_PER_MILLISECOND;
}

function findDetection(scene, detectionId) {
  const recorded = [
    ...scene.detections, ...scene.analytics_label_detail.recent, ...scene.analytics_detections.detections,
  ];
  return recorded.filter((detection) => detection.id === detectionId);
}

/** A new detection made from a recorded one, heard and reported `heardSecondsAgo` before "now". */
function detectionLike(scene, detectionId, { heardSecondsAgo = 0, ...changes }) {
  const [original] = findDetection(scene, detectionId);
  if (!original) throw new Error(`No detection ${detectionId} in the scene`);
  const heardNs = secondsAgoNs(heardSecondsAgo);
  const id = changes.id;
  if (!id) throw new Error("A detection made from another needs its own id");
  return {
    ...structuredClone(original), event_id: id, timestamp_ns: heardNs, toa_ns: heardNs, tor_ns: heardNs, ...changes,
  };
}

/** `/ws/live` envelope of a detection, as the fusion node sends it. */
function detectionEvent(detection) {
  return {
    type: "detection",
    detection,
    position: { local_m: detection.position_m, geo: detection.position_geo },
    provenance: { track_id: detection.track_id },
    server_time_ns: detection.tor_ns,
  };
}

/** `/ws/live` envelope of a bird; `event`: created, updated, absorbed, state_changed, expired. */
function entityEvent(entity, event = "updated") {
  return { type: "entity", event, previous_state: null, entity, server_time_ns: entity.last_heard_ns };
}

/** One second of a rising tone, so a waveform and a spectrogram have something to show. */
function chirpWav() {
  const sampleCount = WAV_SAMPLE_RATE_HZ;
  const wav = Buffer.alloc(44 + sampleCount * 2);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + sampleCount * 2, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(WAV_SAMPLE_RATE_HZ, 24);
  wav.writeUInt32LE(WAV_SAMPLE_RATE_HZ * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(sampleCount * 2, 40);
  for (let index = 0; index < sampleCount; index += 1) {
    const time = index / WAV_SAMPLE_RATE_HZ;
    wav.writeInt16LE(Math.round(12000 * Math.sin(2 * Math.PI * (2000 + 1000 * time) * time)), 44 + index * 2);
  }
  return wav;
}

module.exports = {
  SCENE_NOW_MS, SCENE_NOW_NS, chirpWav, detectionEvent, detectionLike, entityEvent, findDetection, loadFixture, loadScene,
  secondsAgoNs,
};
