"""Whole sessions from audio: alignment, refusals, merged bundle, replay and the command line.

Truth comes from ``phone_alignment_session_simulator`` (continuous-time sweeps, no
code of the tool). ``scripts/measure_phone_alignment.py`` runs the same sessions
over many seeds; here a few prove the wiring.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.bundle_validation import validate_calibration_bundle
from minimappr.calibration.phone_alignment.merged_bundle_writer import SWEEP_LABEL
from minimappr.calibration.phone_alignment.session_alignment import SessionNotAlignableError, align_session
from minimappr.calibration.phone_alignment.session_description import load_session_file
from minimappr.classifiers.base import AudioClassifier
from minimappr.models import ClassificationResult
from minimappr.sim.replay import build_fusion_for_bundle, evaluate_bundle, replay_bundle
from minimappr.sim.sim_scenario_scoring import collect_settled_detections, drain_fusion_queues
from scripts.align_phone_session import main as align_phone_session_main
from tests.phone_alignment_session_simulator import (
    PHONE_RATE,
    SWEEP_SECONDS,
    TETRA_RATE,
    SimulatedPhone,
    SimulatedTetra,
    SimulationSetup,
    acceptance_setup,
    simulate_session,
    sweep_value,
)

class _OneLabelClassifier(AudioClassifier):
    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        return ClassificationResult(label=SWEEP_LABEL, confidence=0.9, scores={SWEEP_LABEL: 0.9}, features={})


# A right answer is this close to the truth, in its own stated 1-sigma.
MAXIMUM_SIGMA = 4.0


def _align(folder: Path, setup: SimulationSetup, seed: int):
    session_path, truth = simulate_session(folder, setup, seed)
    bundle_path, entries = load_session_file(session_path)
    return align_session(load_bundle(bundle_path), entries), truth


def _assert_clocks_are_honest(alignment, truth, *, maximum_std_s: float = 1e-3) -> None:
    for phone_id, phone in alignment.solution.phones.items():
        for segment in phone.clock.offset_s_by_segment:
            samples = [
                item.time_s * PHONE_RATE
                for item in alignment.solution.arrivals_used
                if item.receiver_id == phone_id and item.segment == segment
            ]
            for sample in (min(samples), max(samples)):
                error_s = float(phone.clock.time_at_sample(sample, segment)) - truth.phone_time_s(phone_id, sample)
                std_s = phone.clock.std_at_sample(sample, segment)
                assert std_s <= maximum_std_s
                assert abs(error_s) <= MAXIMUM_SIGMA * std_s, (phone_id, segment, error_s, std_s)


def _one_phone(**changes) -> SimulationSetup:
    phone = SimulatedPhone("phone-a", (6.0, 9.0, 1.2), 0.0, period_count=20, **changes)
    return SimulationSetup([phone], [SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0)])


def test_lost_audio_splits_the_clock_instead_of_bending_it(tmp_path: Path) -> None:
    setup = acceptance_setup(1)
    setup.phones[0].capture_drop = (50.3, 0.527)
    alignment, truth = _align(tmp_path, setup, 1)
    assert not alignment.unaligned_reason_by_phone
    assert len(alignment.solution.phones["phone-a"].clock.offset_s_by_segment) == 2
    _assert_clocks_are_honest(alignment, truth, maximum_std_s=0.4e-3)
    assert alignment.solution.phones["phone-a"].rate_offset_ppm == pytest.approx(
        setup.phones[0].drift_ppm, abs=0.5
    )


def test_two_phones_with_swapped_positions_never_get_each_others_clock(tmp_path: Path) -> None:
    """Swapping their identities too fits every other receiver; only their own recordings object."""
    setup = acceptance_setup(0)
    first, second = setup.phones[:2]
    shift = np.subtract(second.position_m, first.position_m)
    first.position_error_m, second.position_error_m = tuple(shift), tuple(-shift)
    # Without that objection this draw gives both clocks 1.785 s wrong, stated good to 0.3 ms.
    with pytest.raises(SessionNotAlignableError, match="contradictory arrivals.*which phone stood where"):
        _align(tmp_path, setup, 9000)


def test_a_sweep_inside_another_phones_echoes_is_not_timed(tmp_path: Path) -> None:
    """81 ms behind a nearer phone: the overlap repeats every period, so its error looks like a delay."""
    places = [(6.0, 9.0, 1.2), (-8.0, 5.0, 1.0), (3.0, -12.0, 1.4), (20.0, -6.0, 1.0), (9.0, 20.0, 1.1)]
    clock_errors = np.random.default_rng(777).normal(0.0, 0.7, 5)
    phones = [
        SimulatedPhone(
            f"p{i}", place, 0.8 * i, first_period=1 + (i * 3) % 5, period_count=17 + i, clock_error_s=clock_errors[i]
        )
        for i, place in enumerate(places)
    ]
    tetras = [SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0), SimulatedTetra("tetra-2", (14.0, 3.0, 1.6), -30.0)]
    alignment, truth = _align(tmp_path, SimulationSetup(phones, tetras), 15000)
    assert not alignment.unaligned_reason_by_phone
    assert not alignment.solution.dropped_paths
    assert alignment.mistimed_arrival_count > 50
    _assert_clocks_are_honest(alignment, truth)


def test_a_phone_nobody_heard_shares_no_sweeps(tmp_path: Path) -> None:
    with pytest.raises(SessionNotAlignableError, match="no shared sweeps"):
        _align(tmp_path, _one_phone(muted_periods=tuple(range(40))), 2)


def test_only_a_free_running_tetra_cannot_give_gps_time(tmp_path: Path) -> None:
    setup = _one_phone()
    setup.tetras[0].time_quality = "free_running"
    with pytest.raises(SessionNotAlignableError, match="of GPS time"):
        _align(tmp_path, setup, 3)


def test_a_phone_of_unknown_place_is_marked_undetermined(tmp_path: Path) -> None:
    alignment, truth = _align(tmp_path, _one_phone(position_source="none"), 8002)
    phone = alignment.solution.phones["phone-a"]
    assert not phone.clock_is_determined
    assert not phone.position_is_determined
    _assert_clocks_are_honest(alignment, truth, maximum_std_s=np.inf)


@pytest.fixture(scope="module")
def merged_session(tmp_path_factory):
    """(output folder, session.json, truth, exit status) of the command line on one acceptance session."""
    folder = tmp_path_factory.mktemp("phones") / "bench"
    session_path, truth = simulate_session(folder, acceptance_setup(3), 3)
    output = folder.parent / "aligned"
    broken = folder.parent / "broken"
    broken.mkdir()
    (broken / "session.json").write_text(json.dumps({"bundle": "missing.zip", "phones": []}))
    status = align_phone_session_main([str(session_path), "--output-dir", str(output)])
    status_with_broken = align_phone_session_main(
        [str(broken / "session.json"), str(session_path), "--output-dir", str(output)]
    )
    return output, truth, status, status_with_broken


def test_command_line_reports_each_session_and_its_failures(merged_session) -> None:
    output, _, status, status_with_broken = merged_session
    assert status == 0
    assert status_with_broken == 1  # the broken session did not stop the good one
    assert not (output / "broken_merged.zip").exists()
    report = json.loads((output / "bench_alignment.json").read_text())
    assert set(report["phones"]) == {"phone-a", "phone-b", "phone-c"}
    assert report["unaligned_phones"] == {}
    for heading in report["tetra_accuracy"]["headings"]:
        assert abs(heading["yaw_error_deg"]) < 1.0
        assert heading["yaw_is_cross_checked"]
    for source in report["tetra_accuracy"]["sources"]:
        assert abs(source["tetras_only"]["bearing_error_deg"]) < 2.0
        assert source["phone_id"] not in source["helping_phone_ids"]


def test_merged_bundle_is_valid_and_its_phone_audio_is_on_gps_time(merged_session) -> None:
    output, truth, *_ = merged_session
    path = output / "bench_merged.zip"
    report = validate_calibration_bundle(path)
    assert not report.has_errors, [finding for finding in report.findings]
    bundle = load_bundle(path)
    start_ns = int(bundle.manifest["time_window"]["start_ns"])
    phone_id = "phone-b"
    channels, rate = bundle.node_audio(phone_id)
    assert rate == TETRA_RATE
    entry = next(node for node in bundle.manifest["nodes"] if node["node_id"] == phone_id)
    clock_std_s = entry["phone_alignment"]["clock_std_s"]
    checked = 0
    for (emitter, _), play_s in truth.play_times_s.items():
        if emitter != phone_id:
            continue
        # Where the phone's own sweep truly reached its microphone (0.15 m away).
        arrival_s = play_s + 0.15 / 344.0
        grid = int(entry["audio_start_time_ns"]) - start_ns
        first = int((arrival_s - 0.005) * rate)
        window = channels[0, first : first + int((SWEEP_SECONDS + 0.010) * rate)].astype(np.float64)
        times = grid / 1e9 + (first + np.arange(window.size)) / rate
        shifts = np.arange(-2e-3, 2e-3, 5e-6)
        fit = [abs(float(window @ sweep_value(times - arrival_s - shift))) for shift in shifts]
        assert abs(shifts[int(np.argmax(fit))]) < MAXIMUM_SIGMA * clock_std_s + 50e-6
        checked += 1
    assert checked >= 20


# 128 ms. Python ingest ends a solve window with the first loud frame, so a short
# frame misses the sweep at nodes 10 m from the phone that played it (TODO.md,
# "Short sounds misplaced on direct Python ingest").
REPLAY_FRAME_SAMPLES = 4096


@pytest.mark.parametrize(("arguments", "expected_nodes"), [([], 5), (["--phones-as-reference"], 2)])
def test_merged_bundle_replays_and_scores(tmp_path: Path, arguments: list[str], expected_nodes: int) -> None:
    setup = acceptance_setup(3)
    setup.seconds = 40.0  # a replay runs the whole server
    for phone, first_period in zip(setup.phones, (1, 1, 2)):
        phone.first_period, phone.period_count = first_period, 6
    session_path, truth = simulate_session(tmp_path / "short", setup, 3)
    assert align_phone_session_main([str(session_path), "--output-dir", str(tmp_path), *arguments]) == 0
    bundle = load_bundle(tmp_path / "short_merged.zip")

    async def run():
        fusion, storage, _ = await build_fusion_for_bundle(
            bundle, tmp_path / "replay", overrides={"trigger_rms": 0.008, "classification_window_seconds": 1.0}, classifier=_OneLabelClassifier()
        )
        try:
            accepted = await replay_bundle(fusion, bundle, frame_samples=REPLAY_FRAME_SAMPLES)
            await drain_fusion_queues(fusion)
            detections = await collect_settled_detections(storage, fusion)
            replayed = {node.spec.id for node in await fusion.registry.list_nodes()}
        finally:
            await fusion.stop()
            await storage.close()
        return accepted, detections, replayed

    accepted, detections, replayed = asyncio.run(run())
    recorded_frames_per_node = setup.seconds * bundle.node_audio("tetra-1")[1] / REPLAY_FRAME_SAMPLES
    assert accepted > 0.8 * recorded_frames_per_node * expected_nodes  # the phones start late and stop early
    assert len(replayed) == expected_nodes
    assert detections
    report = evaluate_bundle(detections, bundle)
    assert len(report.event_results) == len(bundle.events)
    assert report.event_recall > 0.0
    assert report.median_position_error_m is not None
    assert all(result.label_correct for result in report.event_results if result.matched)
    if not arguments:
        # The server itself places sweeps by the phones' merged clocks.
        start_ns = int(bundle.manifest["time_window"]["start_ns"])
        phones_placed = {
            phone_id
            for detection in detections
            if detection["reporting_modality"] == "localized"
            for (phone_id, _), play_s in truth.play_times_s.items()
            if abs((detection["timestamp_ns"] - start_ns) / 1e9 - play_s) < 0.2
            and np.linalg.norm(np.subtract(detection["position_m"], truth.speakers_m[phone_id])[:2]) < 0.5
        }
        assert len(phones_placed) >= 2
