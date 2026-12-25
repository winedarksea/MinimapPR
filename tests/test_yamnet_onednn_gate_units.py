"""The oneDNN gate's own arithmetic; the measurements themselves run by hand."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench"))

import yamnet_clip_length_weights  # noqa: E402
import yamnet_onednn_gate as gate  # noqa: E402


def _summary(**high_by_name: float) -> dict[str, dict]:
    return {
        "off": {
            "executable_growth_bytes": 0,
            "max_pooled_score_difference": 0.0,
            "time_ratio_to_on": {name: {"high": high} for name, high in high_by_name.items()},
        }
    }


def test_gate_fails_on_cpu_time_alone() -> None:
    passed = gate.judge(_summary(wall_30s=0.8, cpu_30s=1.2))
    assert passed["wall_time"] and not passed["cpu_time"]


def test_real_clip_mix_decides_when_it_is_known() -> None:
    passed = gate.judge(_summary(wall_60s=1.3, cpu_60s=1.3, wall_real_clip_mix=0.8, cpu_real_clip_mix=1.05))
    assert passed["wall_time"] and passed["cpu_time"]


@pytest.mark.parametrize(("sample_count", "patch_count"), [(100, 1), (15_600, 1), (15_601, 2), (480_000, 62), (960_000, 124)])
def test_patch_count_matches_the_published_yamnet_padding(sample_count: int, patch_count: int) -> None:
    assert gate.patches_for_samples(sample_count) == patch_count


def test_padding_keeps_only_the_clips_own_patches() -> None:
    seen_lengths = []

    def model(waveform: np.ndarray):
        seen_lengths.append(waveform.size)
        rows = np.arange(gate.patches_for_samples(waveform.size))
        return rows, rows, None

    scores, embeddings, _ = gate.pad_to_fixed_lengths(model)(np.ones(20_000, dtype=np.float32))
    assert seen_lengths == [gate.samples_for_patches(gate.FIXED_PATCH_COUNTS[0])]
    assert len(scores) == len(embeddings) == 2


def test_weights_count_only_clips_yamnet_scored(tmp_path: Path) -> None:
    database_path = tmp_path / "live.db"
    connection = sqlite3.connect(database_path)
    connection.execute("CREATE TABLE detections (timestamp_ns INTEGER, feature_summary_json TEXT)")
    features = [{"drone_head:frame_count": 62.0}, {"drone_head:frame_count": 62.0}, {"drone_head:frame_count": 3.0}, {}]
    connection.executemany("INSERT INTO detections VALUES (?, ?)", [(10, json.dumps(item)) for item in features])
    connection.commit()
    connection.close()
    counts = yamnet_clip_length_weights.count_clips_by_patch_count(database_path, days=1)
    assert counts == {"3": 1, "62": 2}
    weights = gate.weights_per_measured_length(counts)
    assert weights[gate.PATCH_COUNTS.index(62)] == pytest.approx(2 / 3)
