"""The heatmap shows located calls only, and says how many it leaves out."""

from __future__ import annotations

import itertools
import math

import pytest

from minimappr.core.effector_aim_target import detection_is_direction_only
from minimappr.storage.detection_location_evidence import DIRECTION_ONLY, HEARD_ONLY, LOCATED, LOCATION_EVIDENCE_SQL
from tests.analytics_route_test_helpers import analysis_client, answer_of, store_call

RANGE_MODE = "localization_range_projection_mode"
RANGE_OBSERVABILITY = "localization_range_observability"


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


async def test_only_the_located_call_is_on_the_map_and_the_others_are_counted(served) -> None:
    client, storage = served
    await store_call(storage, geo=(45.0, -93.0), **{RANGE_MODE: "range_refined"})
    await store_call(storage, geo=(45.1, -93.0), **{RANGE_MODE: "range_boundary"})
    await store_call(storage, geo=(45.2, -93.0), modality="omni")
    await store_call(storage, geo=(45.3, -93.0), **{RANGE_MODE: "range_bearing_projected"})
    heatmap = await answer_of(client, "heatmap", window="24h")
    assert heatmap["bins"] == [{"lat": 45.0, "lon": -93.0, "weight": 1}]
    assert heatmap["excluded"] == {"direction_only": 2, "heard_only": 1, "no_map_position": 0}


async def test_calls_at_one_place_share_a_bin(served) -> None:
    client, storage = served
    for offset in (0.0, 0.00001, -0.00002, 0.00003):
        await store_call(storage, geo=(45.0 + offset, -93.0 - offset))
    await store_call(storage, geo=(45.0002, -93.0))
    heatmap = await answer_of(client, "heatmap", window="24h", bin=0.0001)
    assert heatmap["bins"] == [
        {"lat": 45.0, "lon": -93.0, "weight": 4}, {"lat": 45.0002, "lon": -93.0, "weight": 1},
    ]
    # The bin has the size asked for, not the next power of ten.
    assert [row["weight"] for row in (await answer_of(client, "heatmap", bin=0.0005))["bins"]] == [5]


async def test_bins_past_the_limit_are_still_counted(served) -> None:
    client, storage = served
    for index in range(3):
        await store_call(storage, geo=(45.0 + index, -93.0))
    await store_call(storage, geo=None)
    heatmap = await answer_of(client, "heatmap", max_bins=2)
    assert (len(heatmap["bins"]), heatmap["bin_count"], heatmap["located_calls"]) == (2, 3, 3)
    assert heatmap["excluded"]["no_map_position"] == 1


async def test_the_sql_rule_agrees_with_the_camera_aim_rule_for_every_evidence(served) -> None:
    _, storage = served
    modes = [
        None, "range_refined", "range_asymptotic", "range_boundary", "range_bearing_projected", "prior_projected",
        "bounded_grid_boundary", "something_new", 3,
    ]
    observabilities = [None, 0, 0.05, 0.1, 0.1000001, 1, True, False, "0.05", [0.0], math.inf]
    db = storage._require_db()
    seen = set()
    for modality, mode, observability in itertools.product(("localized", "omni"), modes, observabilities):
        detection_id = await store_call(
            storage, modality=modality, **{RANGE_MODE: mode, RANGE_OBSERVABILITY: observability}
        )
        await _agrees(storage, db, detection_id, seen)
    for unreadable in ("null", "[1]", "{broken", "", "3", '{"localization_range_observability": Infinity}'):
        detection_id = await store_call(storage)
        await db.execute("UPDATE detections SET feature_summary_json = ? WHERE id = ?", (unreadable, detection_id))
        await _agrees(storage, db, detection_id, seen)
    assert seen == {LOCATED, DIRECTION_ONLY, HEARD_ONLY}


async def _agrees(storage, db, detection_id: str, seen: set[str]) -> None:
    row = await (await db.execute(f"SELECT *, {LOCATION_EVIDENCE_SQL} AS evidence FROM detections WHERE id = ?", (detection_id,))).fetchone()
    detection = storage._row_to_detection(row)
    if detection.spatial_display_mode == "node_only":
        expected = HEARD_ONLY
    else:
        expected = DIRECTION_ONLY if detection_is_direction_only(detection) else LOCATED
    assert row["evidence"] == expected, detection.feature_summary
    seen.add(expected)
