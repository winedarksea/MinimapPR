"""Single-node recording render acceptance (plan acceptance 1-3), simulation only.

Scenes come from M5's catalog rendered by ``minimappr-sim --stems`` (real field clips, one
Sirith tetra, open air with a ground reflection; plus M6's reverberant shoebox room for the
reverberant SIR floor). Ground-truth trajectories are injected
(the renderer's trajectory source is a seam; R13 plugs the offline localizer in).

The extractor's stems estimate the source pressure at the capsule centroid. Scoring compares
against the source's image at reference mic 0, so each stem is re-projected to mic 0 through
the same near-field steering model the extractor uses (the stem's own estimate of the
reference image); scoring is scale-invariant but not delay-invariant.

Skips when the simulator binary is unavailable (``MINIMAPPR_SIM_BINARY``).
"""

from __future__ import annotations

import asyncio
import json
import zipfile
from dataclasses import dataclass

import numpy as np
import pytest
from scipy import signal as scipy_signal

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning, default_object_extraction_config
from minimappr.object_render.steering_vectors import centroid_relative_microphone_positions, near_field_steering_vectors
from minimappr.object_render.types import (
    ActivityInterval,
    CovarianceTier,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.recording_render.single_node_object_render import render_single_node_objects
from minimappr.recording_render.trajectories import InjectedSourceTrajectoryProvider, TrajectoryRequest
from minimappr.sim.separation.oracle_reference_separators import make_true_direction_delay_and_sum_separator
from minimappr.sim.separation.separation_metrics import BandLimitConfig, SeparationMetricConfig
from minimappr.sim.separation.separation_report import evaluate_source_estimates
from minimappr.sim.separation.separation_scene_catalog import scene_by_id
from minimappr.sim.separation.separation_scene_rendering import (
    load_rendered_scene,
    render_scene_bundle,
    resolve_sim_binary,
)
from minimappr.spatial_audio.ambisonic_convention import azimuth_elevation_from_unit_direction
from minimappr.spatial_audio.linear_atob import atob_foa

NANOSECONDS_PER_SECOND = 1_000_000_000
REFERENCE_CHANNEL = 0
W_CHANNEL = 0


@dataclass(frozen=True)
class SingleNodeAcceptance:
    """Plan thresholds (provisional) and how they are measured."""

    separation_scene_id: str = "sep_two_birds_030deg"
    # Every gated two-bird scene >= 30 deg apart (the 15 deg scene is below the tetra's resolution).
    separation_scene_ids: tuple[str, ...] = ("sep_two_birds_030deg", "sep_two_birds_060deg", "sep_two_birds_120deg")
    reverberant_scene_id: str = "sep_two_birds_060deg_reverberant_room"
    separation_band: BandLimitConfig = BandLimitConfig(2000.0, 8000.0)
    minimum_stem_sir_db: float = 20.0
    minimum_stem_si_sdr_db: float = 10.0
    minimum_sir_gain_over_delay_and_sum_db: float = 15.0
    # Reverberant scene: SIR only (the reverberant reference image makes SI-SDR a
    # dereverberation score, which the extractor does not attempt).
    minimum_reverberant_stem_sir_db: float = 10.0
    # Fidelity: one-third-octave bands, H1 transfer estimate stem/true reference image.
    fidelity_source_id: str = "scta-1"
    fidelity_low_hz: float = 1000.0
    fidelity_high_hz: float = 10000.0
    fidelity_bands_per_octave: int = 3
    fidelity_tolerance_db: float = 1.0
    fidelity_welch_segment: int = 4096
    # The robin clip has little energy outside 2-5 kHz; there the post-filter rightly
    # suppresses noise-dominated bins, so its bands are only checked where band SNR is high.
    fidelity_secondary_source_id: str = "amro-1"
    fidelity_secondary_minimum_band_snr_db: float = 10.0
    # Bed consistency: residual-bed W energy in the bird band over the bird's activity,
    # against the plain A-to-B bed of the same capture.
    bed_band: BandLimitConfig = BandLimitConfig(2000.0, 8000.0)
    minimum_bed_band_energy_drop_db: float = 10.0
    render_timeout_seconds: float = 120.0


ACCEPTANCE = SingleNodeAcceptance()


@dataclass(frozen=True)
class GroundTruthScene:
    rendered: object
    microphone_offsets_m: np.ndarray
    trajectories: dict[str, SourceTrajectory]
    centroid_relative_positions_m: dict[str, np.ndarray]
    start_time_ns: int
    sample_rate_hz: int
    speed_of_sound_mps: float


def _ground_truth_trajectory(source, node_id, centroid_site_m, speed_of_sound_mps):
    """Static node-local trajectory at the true position; activity = emissions shifted by travel time."""
    position = source.trajectory_rows_seconds()[0, 1:] - centroid_site_m
    distance_m = float(np.linalg.norm(position))
    azimuth, elevation = (float(np.degrees(v)) for v in azimuth_elevation_from_unit_direction(position / distance_m))
    travel_s = distance_m / speed_of_sound_mps
    intervals = tuple(
        ActivityInterval(round((start + travel_s) * NANOSECONDS_PER_SECOND), round((end + travel_s) * NANOSECONDS_PER_SECOND))
        for start, end in source.emission_intervals_seconds()
    )
    samples = tuple(
        SourceDirectionSample(time_ns, azimuth, elevation, distance_m, azimuth, elevation, distance_m, True)
        for interval in intervals
        for time_ns in (interval.start_ns, interval.end_ns - 1)
    )
    trajectory = SourceTrajectory(source.source_id, source.source_id, node_id, TrajectoryOrigin.LIVE_TRACK, samples, intervals)
    return trajectory, position


def _load_ground_truth_scene(scene_id: str, cache_directory, sim_binary) -> GroundTruthScene:
    scene = scene_by_id(scene_id)
    bundle_path = render_scene_bundle(scene, cache_directory, sim_binary, ACCEPTANCE.render_timeout_seconds)
    rendered = load_rendered_scene(bundle_path, scene, REFERENCE_CHANNEL)
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    node = next(entry for entry in manifest["nodes"] if entry["node_id"] == scene.node_id)
    offsets = np.asarray(node["sensor_offsets_m"], dtype=np.float64)
    centroid_site_m = np.asarray(node["position_m"], dtype=np.float64) + offsets.mean(axis=0)
    truth = rendered.ground_truth
    trajectories, positions = {}, {}
    for source_id in scene.scored_source_ids:
        trajectories[source_id], positions[source_id] = _ground_truth_trajectory(
            truth.stem_bundle.source(source_id), scene.node_id, centroid_site_m, truth.speed_of_sound_mps
        )
    return GroundTruthScene(
        rendered=rendered,
        microphone_offsets_m=offsets,
        trajectories=trajectories,
        centroid_relative_positions_m=positions,
        start_time_ns=round(truth.audio_start_session_seconds * NANOSECONDS_PER_SECOND),
        sample_rate_hz=truth.sample_rate_hz,
        speed_of_sound_mps=truth.speed_of_sound_mps,
    )


@pytest.fixture(scope="module")
def scene_loader(tmp_path_factory):
    try:
        sim_binary = resolve_sim_binary()
    except FileNotFoundError as missing:
        pytest.skip(f"single-node acceptance SKIPPED: {missing}")
    cache_directory = tmp_path_factory.mktemp("r8_scene_cache")
    loaded: dict[str, GroundTruthScene] = {}

    def load(scene_id: str) -> GroundTruthScene:
        if scene_id not in loaded:
            loaded[scene_id] = _load_ground_truth_scene(scene_id, cache_directory, sim_binary)
        return loaded[scene_id]

    return load


@pytest.fixture(scope="module")
def separation_scene(scene_loader) -> GroundTruthScene:
    return scene_loader(ACCEPTANCE.separation_scene_id)


def _render(scene: GroundTruthScene, microphone_signals: np.ndarray, source_ids: tuple[str, ...]):
    truth = scene.rendered.ground_truth
    return render_single_node_objects(
        node_id=truth.node_id,
        microphone_signals=microphone_signals,
        sample_rate_hz=scene.sample_rate_hz,
        start_time_ns=scene.start_time_ns,
        microphone_positions_node_local_m=scene.microphone_offsets_m,
        microphone_geometry_source="simulation_manifest",
        trajectories=tuple(scene.trajectories[source_id] for source_id in source_ids),
        extraction_config=default_object_extraction_config(),
        extractor_tuning=LcmvExtractorTuning(speed_of_sound_mps=scene.speed_of_sound_mps),
    )


def _stem_at_reference_microphone(scene: GroundTruthScene, stem: np.ndarray, source_id: str) -> np.ndarray:
    sample_count = stem.size
    fft_size = 1 << int(np.ceil(np.log2(sample_count + scene.sample_rate_hz)))
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / scene.sample_rate_hz)
    steering = near_field_steering_vectors(
        scene.centroid_relative_positions_m[source_id][None, :],
        frequencies,
        centroid_relative_microphone_positions(scene.microphone_offsets_m),
        scene.speed_of_sound_mps,
    )[0][:, REFERENCE_CHANNEL]
    return np.fft.irfft(np.fft.rfft(stem.astype(np.float64), n=fft_size) * steering, n=fft_size)[:sample_count]


def _lone_source_mixture(scene: GroundTruthScene, source_id: str) -> np.ndarray:
    bundle, node_id = scene.rendered.ground_truth.stem_bundle, scene.rendered.ground_truth.node_id
    return (bundle.source_stem(node_id, source_id) + bundle.residual_stem(node_id)).astype(np.float32)


def _activity_slice(scene: GroundTruthScene, source_id: str) -> slice:
    intervals = scene.trajectories[source_id].activity_intervals
    to_sample = lambda time_ns: round((time_ns - scene.start_time_ns) * scene.sample_rate_hz / NANOSECONDS_PER_SECOND)
    return slice(max(0, to_sample(intervals[0].start_ns)), to_sample(intervals[-1].end_ns))


@pytest.mark.parametrize("scene_id", ACCEPTANCE.separation_scene_ids)
def test_two_birds_at_least_30deg_apart_meet_separation_acceptance(scene_loader, scene_id, record_property) -> None:
    separation_scene = scene_loader(scene_id)
    truth = separation_scene.rendered.ground_truth
    mixture = separation_scene.rendered.mixture
    render = _render(separation_scene, mixture, truth.scored_source_ids)
    estimates = {
        rendered.source_id: _stem_at_reference_microphone(separation_scene, rendered.stem.samples, rendered.source_id)
        for rendered in render.objects
    }
    metric_config = SeparationMetricConfig().with_band(ACCEPTANCE.separation_band)
    lcmv = {
        r.source_id: r
        for r in evaluate_source_estimates(
            truth.stem_bundle, truth.node_id, estimates, scene_id, "r8_lcmv",
            REFERENCE_CHANNEL, metric_config,
        ).results
    }
    delay_and_sum = {
        r.source_id: r
        for r in evaluate_source_estimates(
            truth.stem_bundle, truth.node_id, make_true_direction_delay_and_sum_separator()(mixture, truth),
            scene_id, "delay_and_sum_true_direction", REFERENCE_CHANNEL, metric_config,
        ).results
    }
    for source_id in truth.scored_source_ids:
        result, baseline = lcmv[source_id], delay_and_sum[source_id]
        record_property(f"{source_id}_sir_db", round(float(result.sir_db), 2))
        record_property(f"{source_id}_si_sdr_db", round(float(result.si_sdr_db), 2))
        record_property(f"{source_id}_das_sir_db", round(float(baseline.sir_db), 2))
        assert result.sir_db >= ACCEPTANCE.minimum_stem_sir_db, (source_id, result)
        assert result.si_sdr_db >= ACCEPTANCE.minimum_stem_si_sdr_db, (source_id, result)
        assert result.sir_db - baseline.sir_db >= ACCEPTANCE.minimum_sir_gain_over_delay_and_sum_db, (
            source_id, result.sir_db, baseline.sir_db,
        )
    # Manifest facts: each stem nulls the other bird from a target-silent covariance.
    entries = {entry["source_id"]: entry for entry in render.manifest_payload()["objects"]}
    for source_id, other_id in (truth.scored_source_ids, tuple(reversed(truth.scored_source_ids))):
        assert entries[source_id]["covariance_tier"] == CovarianceTier.TARGET_SILENT_FRAMES.value
        assert entries[source_id]["nulled_source_ids"] == [other_id]
        assert entries[source_id]["dropped_nulls"] == []
        assert entries[source_id]["direction_provenance_counts"]["no_sample_in_activity_interval"] == 0


def test_reverberant_two_birds_meet_the_reverberant_sir_floor(scene_loader, record_property) -> None:
    """Plan acceptance 1, reverberant scene: stem SIR >= 10 dB in 2-8 kHz (M6 shoebox room)."""
    scene_id = ACCEPTANCE.reverberant_scene_id
    if not scene_by_id(scene_id).is_renderable:
        pytest.fail(f"{scene_id} is not renderable: {scene_by_id(scene_id).pending_reason}")
    reverberant_scene = scene_loader(scene_id)
    truth = reverberant_scene.rendered.ground_truth
    render = _render(reverberant_scene, reverberant_scene.rendered.mixture, truth.scored_source_ids)
    estimates = {
        rendered.source_id: _stem_at_reference_microphone(reverberant_scene, rendered.stem.samples, rendered.source_id)
        for rendered in render.objects
    }
    results = evaluate_source_estimates(
        truth.stem_bundle, truth.node_id, estimates, scene_id, "r8_lcmv",
        REFERENCE_CHANNEL, SeparationMetricConfig().with_band(ACCEPTANCE.separation_band),
    ).results
    assert {result.source_id for result in results} == set(truth.scored_source_ids)
    for result in results:
        record_property(f"{result.source_id}_reverberant_sir_db", round(float(result.sir_db), 2))
        assert result.sir_db >= ACCEPTANCE.minimum_reverberant_stem_sir_db, (result.source_id, result)


def _third_octave_transfer_db(true_reference, estimate, noise, sample_rate_hz):
    """[(centre_hz, |H1| dB, band SNR dB)] over the fidelity range."""
    segment = ACCEPTANCE.fidelity_welch_segment
    frequencies, cross = scipy_signal.csd(true_reference, estimate, fs=sample_rate_hz, nperseg=segment)
    _, true_power = scipy_signal.welch(true_reference, fs=sample_rate_hz, nperseg=segment)
    _, noise_power = scipy_signal.welch(noise, fs=sample_rate_hz, nperseg=segment)
    octaves = np.log2(ACCEPTANCE.fidelity_high_hz / ACCEPTANCE.fidelity_low_hz)
    band_count = int(round(octaves * ACCEPTANCE.fidelity_bands_per_octave)) + 1
    half_band = 2.0 ** (0.5 / ACCEPTANCE.fidelity_bands_per_octave)
    rows = []
    for index in range(band_count):
        centre = ACCEPTANCE.fidelity_low_hz * 2.0 ** (index / ACCEPTANCE.fidelity_bands_per_octave)
        in_band = (frequencies >= centre / half_band) & (frequencies < centre * half_band)
        transfer = np.sum(cross[in_band]) / np.sum(true_power[in_band])
        band_snr_db = 10.0 * np.log10(np.sum(true_power[in_band]) / np.sum(noise_power[in_band]))
        rows.append((centre, 20.0 * np.log10(np.abs(transfer)), band_snr_db))
    return rows


def _lone_source_transfer(scene: GroundTruthScene, source_id: str):
    truth = scene.rendered.ground_truth
    render = _render(scene, _lone_source_mixture(scene, source_id), (source_id,))
    estimate = _stem_at_reference_microphone(scene, render.objects[0].stem.samples, source_id)
    return _third_octave_transfer_db(
        truth.stem_bundle.source_stem(truth.node_id, source_id)[REFERENCE_CHANNEL],
        estimate,
        truth.stem_bundle.residual_stem(truth.node_id)[REFERENCE_CHANNEL],
        scene.sample_rate_hz,
    )


def test_lone_bird_stem_is_flat_within_1db_from_1_to_10_khz(separation_scene, record_property) -> None:
    rows = _lone_source_transfer(separation_scene, ACCEPTANCE.fidelity_source_id)
    record_property("transfer_db_by_band", {int(round(float(c))): round(float(h), 2) for c, h, _ in rows})
    worst = max(rows, key=lambda row: abs(row[1]))
    assert abs(worst[1]) <= ACCEPTANCE.fidelity_tolerance_db, rows


def test_lone_robin_stem_is_flat_where_the_call_has_energy(separation_scene) -> None:
    rows = _lone_source_transfer(separation_scene, ACCEPTANCE.fidelity_secondary_source_id)
    checked = [row for row in rows if row[2] >= ACCEPTANCE.fidelity_secondary_minimum_band_snr_db]
    assert len(checked) >= 3, rows
    assert all(abs(transfer_db) <= ACCEPTANCE.fidelity_tolerance_db for _, transfer_db, _ in checked), checked


def _band_energy(signal: np.ndarray, band: BandLimitConfig, sample_rate_hz: int) -> float:
    sos = scipy_signal.butter(band.butterworth_order, [band.low_hz, band.high_hz], btype="band", fs=sample_rate_hz, output="sos")
    return float(np.sum(scipy_signal.sosfiltfilt(sos, signal.astype(np.float64)) ** 2))


@pytest.mark.parametrize("source_id", ["amro-1", "scta-1"])
def test_residual_bed_drops_bird_band_energy_by_10db(separation_scene, source_id, record_property) -> None:
    mixture = _lone_source_mixture(separation_scene, source_id)
    render = _render(separation_scene, mixture, (source_id,))
    plain_bed = atob_foa(mixture, separation_scene.sample_rate_hz, mic_positions_m=separation_scene.microphone_offsets_m)
    active = _activity_slice(separation_scene, source_id)
    band, rate = ACCEPTANCE.bed_band, separation_scene.sample_rate_hz
    drop_db = 10.0 * np.log10(
        _band_energy(plain_bed[W_CHANNEL, active], band, rate)
        / _band_energy(render.residual_bed_ambix[W_CHANNEL, active], band, rate)
    )
    record_property("bed_band_energy_drop_db", round(float(drop_db), 2))
    assert drop_db >= ACCEPTANCE.minimum_bed_band_energy_drop_db


def test_zero_objects_leave_the_bed_bit_identical(separation_scene) -> None:
    mixture = separation_scene.rendered.mixture.astype(np.float32)
    render = _render(separation_scene, mixture, ())
    plain_bed = atob_foa(mixture, separation_scene.sample_rate_hz, mic_positions_m=separation_scene.microphone_offsets_m)
    assert render.objects == ()
    assert np.array_equal(render.residual_microphone_signals, mixture)
    assert np.array_equal(render.residual_bed_ambix, plain_bed)


def test_injected_provider_hands_ground_truth_to_the_renderer(separation_scene) -> None:
    trajectories = list(separation_scene.trajectories.values())
    foreign = SourceTrajectory("other", None, "other-node", TrajectoryOrigin.LIVE_TRACK, trajectories[0].samples, trajectories[0].activity_intervals)
    provider = InjectedSourceTrajectoryProvider([*trajectories, foreign])
    result = asyncio.run(
        provider.source_trajectories(
            TrajectoryRequest(trajectories[0].node_id, None, separation_scene.start_time_ns, separation_scene.start_time_ns + 1)
        )
    )
    assert result.trajectories == tuple(trajectories)
    assert "other nodes" in result.notes[0]
