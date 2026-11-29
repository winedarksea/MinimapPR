"""Room speech scenes for S6 qualification: cached ``minimappr-sim --stems`` render + ground truth.

A scene is one M6 room TOML (``minimappr-sim/scenarios/room``). Loading it yields the single
tetra's PCM16 mixture (what the server would receive), the capsule positions (site ENU), and per
source: position, label category, emission window, and - for talkers - the ground-truth voiced
spans and manifest transcript.

Ground-truth speech time comes from the *dry* clip (exactly what the simulator played, honouring
``max_duration_s``): 20 ms frames within ``voiced_relative_threshold_db`` of the clip's loudest
frame, in runs of >= ``voiced_min_run_frames`` frames, shifted to session time by the emission
start plus the direct-path delay to the node. Reverb tails are not "speech time".

Cache key = SHA-256 of the TOML, every referenced WAV and the simulator binary (same rule as the
separation scoreboard), so a re-render only happens when one of them changes.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from minimappr.sim.separation.separation_scene_rendering import scenario_clip_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOM_SCENARIO_DIRECTORY = REPO_ROOT / "minimappr-sim" / "scenarios" / "room"
ROOM_AUDIO_MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "room_audio" / "manifest.toml"
ROOM_SPEECH_SCENE_IDS = ("room_two_talkers", "room_talker_and_music")
SPEECH_LABEL_CATEGORY = "speech"
PCM16_FULL_SCALE = 32767.0
NANOSECONDS_PER_SECOND = 1_000_000_000
CACHE_KEY_HEX_LENGTH = 16


@dataclass(frozen=True, slots=True)
class SpeechSceneGroundTruthConfig:
    """How ground-truth speech time is cut from the dry clips (see module docstring)."""

    voiced_frame_seconds: float = 0.02
    voiced_relative_threshold_db: float = 35.0
    voiced_min_run_frames: int = 3
    render_timeout_seconds: float = 120.0


@dataclass(frozen=True, slots=True)
class SceneSource:
    """One simulated source; times are seconds from the scene (bundle) start."""

    source_id: str
    label_category: str
    position_site_m: tuple[float, float, float]
    emission_start_s: float
    emission_end_s: float
    # Talkers only: ground-truth voiced spans (session seconds) and the reference transcript.
    voiced_spans_s: tuple[tuple[float, float], ...] = ()
    reference_transcript: str | None = None
    # True when the scene plays a trimmed prefix of the clip (``max_duration_s``): the
    # transcript then covers more words than were spoken (WER uses a prefix alignment).
    reference_truncated_by_scene: bool = False
    # The generator's clip and how much of it the scene plays (seconds).
    clip_path: Path | None = None
    played_clip_seconds: float = 0.0

    @property
    def is_talker(self) -> bool:
        return self.label_category == SPEECH_LABEL_CATEGORY


@dataclass(frozen=True, slots=True, eq=False)
class RenderedSpeechScene:
    scene_id: str
    bundle_path: Path
    node_id: str
    sample_rate_hz: int
    # (channels, samples) float32 in ``channel_sensor_ids`` order, full scale = 1.0.
    mixture: np.ndarray
    channel_sensor_ids: tuple[str, ...]
    # (channels, 3) capsule positions, site ENU.
    sensor_positions_site_m: np.ndarray
    speed_of_sound_mps: float
    sources: tuple[SceneSource, ...]

    @property
    def duration_s(self) -> float:
        return self.mixture.shape[1] / float(self.sample_rate_hz)

    @property
    def talkers(self) -> tuple[SceneSource, ...]:
        return tuple(source for source in self.sources if source.is_talker)


def room_scenario_path(scene_id: str) -> Path:
    return ROOM_SCENARIO_DIRECTORY / f"{scene_id}.toml"


def room_scene_cache_key(scenario_path: Path, sim_binary: Path) -> str:
    digest = hashlib.sha256()
    digest.update(scenario_path.read_bytes())
    for clip_path in sorted(set(scenario_clip_paths(scenario_path))):
        digest.update(clip_path.name.encode())
        digest.update(clip_path.read_bytes())
    digest.update(Path(sim_binary).read_bytes())
    return digest.hexdigest()[:CACHE_KEY_HEX_LENGTH]


def render_room_scene_bundle(
    scene_id: str, cache_directory: Path, sim_binary: Path, config: SpeechSceneGroundTruthConfig = SpeechSceneGroundTruthConfig()
) -> Path:
    """The scene's bundle zip (mixture + stems), rendering only on a cache miss."""
    scenario_path = room_scenario_path(scene_id)
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_directory / f"{scene_id}-{room_scene_cache_key(scenario_path, sim_binary)}.zip"
    if bundle_path.exists():
        return bundle_path
    partial_path = bundle_path.with_suffix(".partial.zip")
    completed = subprocess.run(
        [str(sim_binary), "render-bundle", "--scenario", str(scenario_path), "--out", str(partial_path), "--stored", "--stems"],
        capture_output=True,
        text=True,
        timeout=config.render_timeout_seconds,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"minimappr-sim failed to render {scene_id} (exit {completed.returncode}): {completed.stderr.strip()}")
    partial_path.replace(bundle_path)
    return bundle_path


def voiced_spans_of_clip(samples: np.ndarray, sample_rate_hz: int, config: SpeechSceneGroundTruthConfig) -> list[tuple[float, float]]:
    """Voiced spans (clip seconds) of a dry mono clip; see module docstring."""
    frame = int(round(config.voiced_frame_seconds * sample_rate_hz))
    frame_count = samples.size // frame
    if frame_count == 0:
        return []
    frame_rms = np.sqrt(np.mean(np.square(samples[: frame_count * frame].reshape(frame_count, frame), dtype=np.float64), axis=1))
    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    active = frame_db > frame_db.max() - config.voiced_relative_threshold_db
    spans: list[tuple[float, float]] = []
    run_start: int | None = None
    for index, is_active in enumerate([*active.tolist(), False]):
        if is_active and run_start is None:
            run_start = index
        elif not is_active and run_start is not None:
            if index - run_start >= config.voiced_min_run_frames:
                spans.append((run_start * frame / sample_rate_hz, index * frame / sample_rate_hz))
            run_start = None
    return spans


def read_mono_clip(path: Path) -> tuple[np.ndarray, int]:
    import soundfile

    samples, sample_rate_hz = soundfile.read(path, dtype="float32")
    if samples.ndim != 1:
        raise ValueError(f"{path}: expected a mono clip, got shape {samples.shape}")
    return samples, int(sample_rate_hz)


def _manifest_transcripts_by_file_name() -> dict[str, str]:
    manifest = tomllib.loads(ROOM_AUDIO_MANIFEST_PATH.read_text(encoding="utf-8"))
    return {clip["file"]: clip["transcript"] for clip in manifest["clip"] if clip.get("role") == "speech"}


def _scene_sources(
    scenario_path: Path, node_position_m: np.ndarray, speed_of_sound_mps: float, config: SpeechSceneGroundTruthConfig
) -> tuple[SceneSource, ...]:
    scenario = tomllib.loads(scenario_path.read_text(encoding="utf-8"))
    transcripts = _manifest_transcripts_by_file_name()
    sources = []
    for source in scenario["sources"]:
        calls = source.get("calls", [])
        if len(calls) != 1:
            raise ValueError(f"{scenario_path.name}: source {source['individual_id']!r} must have exactly one call")
        call, generator = calls[0], calls[0]["generator"]
        clip_path = (scenario_path.parent / generator["path"]).resolve()
        samples, sample_rate_hz = read_mono_clip(clip_path)
        max_duration_s = generator.get("max_duration_s")
        truncated = max_duration_s is not None and max_duration_s * sample_rate_hz < samples.size
        if truncated:
            samples = samples[: int(round(max_duration_s * sample_rate_hz))]
        position = tuple(float(value) for value in source["position_m"])
        start_s = float(call["start_s"])
        category = str(source.get("label_category", ""))
        voiced: tuple[tuple[float, float], ...] = ()
        transcript = None
        if category == SPEECH_LABEL_CATEGORY:
            direct_path_delay_s = float(np.linalg.norm(np.asarray(position) - node_position_m)) / speed_of_sound_mps
            offset_s = start_s + direct_path_delay_s
            voiced = tuple((offset_s + a, offset_s + b) for a, b in voiced_spans_of_clip(samples, sample_rate_hz, config))
            transcript = transcripts[clip_path.name]
        sources.append(
            SceneSource(
                source_id=str(source["individual_id"]),
                label_category=category,
                position_site_m=position,  # type: ignore[arg-type]
                emission_start_s=start_s,
                emission_end_s=start_s + samples.size / sample_rate_hz,
                voiced_spans_s=voiced,
                reference_transcript=transcript,
                reference_truncated_by_scene=bool(truncated and transcript is not None),
                clip_path=clip_path,
                played_clip_seconds=samples.size / sample_rate_hz,
            )
        )
    return tuple(sources)


def played_dry_clip(source: SceneSource) -> tuple[np.ndarray, int]:
    """The dry samples the simulator played for ``source`` (trimmed like the scene)."""
    if source.clip_path is None:
        raise ValueError(f"source {source.source_id!r} has no clip")
    samples, sample_rate_hz = read_mono_clip(source.clip_path)
    return samples[: int(round(source.played_clip_seconds * sample_rate_hz))], sample_rate_hz


def load_rendered_speech_scene(
    scene_id: str, bundle_path: Path, config: SpeechSceneGroundTruthConfig = SpeechSceneGroundTruthConfig()
) -> RenderedSpeechScene:
    """Decode the single node's PCM16 mixture and attach the scene's ground truth."""
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if len(manifest["nodes"]) != 1:
            raise ValueError(f"{scene_id}: room speech scenes have exactly one node")
        node = manifest["nodes"][0]
        sample_rate_hz, pcm = wavfile.read(io.BytesIO(archive.read(node["audio_file"])))
    if pcm.dtype != np.int16:
        raise ValueError(f"{bundle_path}: mixture WAV is {pcm.dtype}, expected PCM16")
    rotated = {axis: value for axis, value in (node.get("orientation") or {}).items() if float(value) != 0.0}
    if rotated:
        raise ValueError(f"{scene_id}: node rotated {rotated}; the speech scenes keep it unrotated")
    if int(node["audio_start_time_ns"]) != int(manifest["time_window"]["start_ns"]):
        raise ValueError(f"{scene_id}: node audio does not start at the scene start")
    node_position_m = np.asarray(node["position_m"], dtype=np.float64)
    speed_of_sound_mps = float(manifest["environment"]["speed_of_sound_mps"])
    return RenderedSpeechScene(
        scene_id=scene_id,
        bundle_path=Path(bundle_path),
        node_id=str(node["node_id"]),
        sample_rate_hz=int(sample_rate_hz),
        mixture=(np.atleast_2d(pcm.T).astype(np.float32) / PCM16_FULL_SCALE),
        channel_sensor_ids=tuple(node["channel_sensor_ids"]),
        sensor_positions_site_m=node_position_m + np.asarray(node["sensor_offsets_m"], dtype=np.float64),
        speed_of_sound_mps=speed_of_sound_mps,
        sources=_scene_sources(room_scenario_path(scene_id), node_position_m, speed_of_sound_mps, config),
    )


def render_and_load_room_scene(
    scene_id: str, cache_directory: Path, sim_binary: Path, config: SpeechSceneGroundTruthConfig = SpeechSceneGroundTruthConfig()
) -> RenderedSpeechScene:
    return load_rendered_speech_scene(scene_id, render_room_scene_bundle(scene_id, cache_directory, sim_binary, config), config)
