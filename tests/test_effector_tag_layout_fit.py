"""Calibration from tape, heights and compass, against rooms with a known answer."""

from __future__ import annotations

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from minimappr.core.effectors.ptz_mount_calibration import CalibrationError, MountModel
from minimappr.core.effectors.tag_layout_fit import TagToTagDistance, TapedTag, fit_tag_layout

# East, north, up from the camera; one side of a room, as in a real setup.
_ROOM = {
    0: (-0.24, -1.31, 0.43),
    1: (-2.46, 0.90, 0.64),
    2: (-1.46, -1.73, -0.16),
    3: (-0.88, 0.74, 0.03),
    4: (-2.78, -1.30, -0.07),
}
_PAIRS = ((0, 3), (0, 4), (1, 3), (1, 4), (2, 4))


def _measure(mount: MountModel, *, seed: int, compass_offset_deg: float = 0.0):
    noise = random.Random(seed)
    tags, angles = [], {}
    for tag_id, offset in _ROOM.items():
        distance = float(np.linalg.norm(offset))
        bearing = math.degrees(math.atan2(offset[0], offset[1])) % 360.0
        tags.append(
            TapedTag(
                tag_id,
                distance + noise.gauss(0, 0.02),
                offset[2] + noise.gauss(0, 0.007),
                bearing + compass_offset_deg + noise.gauss(0, 4.0),
            )
        )
        pan, elevation = mount.pan_and_elevation(np.array(offset) / distance)
        angles[tag_id] = (pan + noise.gauss(0, 0.2), elevation + noise.gauss(0, 0.2))
    pairs = [
        TagToTagDistance(a, b, math.dist(_ROOM[a], _ROOM[b]) + noise.gauss(0, 0.025)) for a, b in _PAIRS
    ]
    return tags, pairs, angles


def _aim_error_deg(actual: MountModel, fitted: MountModel, offset) -> float:
    direction = np.array(offset) / np.linalg.norm(offset)
    looked = actual.site_direction(*fitted.pan_and_elevation(direction))
    return math.degrees(math.acos(min(1.0, float(looked @ direction))))


def test_rough_bearings_and_a_tape_give_a_good_calibration() -> None:
    mount = MountModel(322.0, 0.5, 1.5, -1.0)
    errors, sigmas = [], []
    for seed in range(12):
        fit = fit_tag_layout(*_measure(mount, seed=seed), upside_down=False)
        assert fit.mount.method == "full"
        errors.append(max(_aim_error_deg(mount, fit.mount.mount, offset) for offset in _ROOM.values()))
        sigmas.append(fit.heading_sigma_deg)
        relative = {tag: np.linalg.norm(fit.tag_offsets_m[tag]) - np.linalg.norm(_ROOM[tag]) for tag in _ROOM}
        assert max(map(abs, relative.values())) < 0.08
    # Five compass bearings of 4 degrees each: north is good to about 2.
    assert float(np.sqrt(np.mean(np.square(errors)))) < 3.0
    assert all(1.0 < sigma < 5.0 for sigma in sigmas)


def test_a_wrong_tape_distance_is_named() -> None:
    tags, pairs, angles = _measure(MountModel(10.0), seed=1)
    pairs[2] = TagToTagDistance(1, 3, pairs[2].distance_m + 0.4)
    assert "tag 1 to tag 3" in fit_tag_layout(tags, pairs, angles, upside_down=False).doubtful


def test_swapped_tags_and_wrong_signs_are_contradicted_but_good_tapes_are_not() -> None:
    mount = MountModel(322.0, 0.5, 1.5, -1.0)
    for seed in range(12):
        assert fit_tag_layout(*_measure(mount, seed=seed), upside_down=False).contradicted_tag_id is None
    tags, pairs, angles = _measure(mount, seed=4)
    swapped = {**angles, 1: angles[4], 4: angles[1]}
    assert fit_tag_layout(tags, pairs, swapped, upside_down=False).contradicted_tag_id is not None
    tags[1] = replace(tags[1], height_above_camera_m=-tags[1].height_above_camera_m)
    assert fit_tag_layout(tags, pairs, angles, upside_down=False).contradicted_tag_id is not None


def test_tags_the_camera_missed_do_not_prevent_a_fit() -> None:
    mount = MountModel(100.0)
    tags, pairs, angles = _measure(mount, seed=2)
    fit = fit_tag_layout(tags, pairs, {0: angles[0], 2: angles[2]}, upside_down=False)
    assert (fit.mount.method, fit.mount.level_mount_reason) == ("level_mount", "too_few_points")
    assert set(fit.mount.error_deg_by_label) == {"0", "2"}
    assert _aim_error_deg(mount, fit.mount.mount, _ROOM[4]) < 8.0


def test_impossible_input_is_refused_with_a_reason() -> None:
    tags, pairs, angles = _measure(MountModel(0.0), seed=3)
    with pytest.raises(CalibrationError, match="no_sightings"):
        fit_tag_layout(tags, pairs, {}, upside_down=False)
    with pytest.raises(CalibrationError, match="height_exceeds_distance:9"):
        fit_tag_layout([TapedTag(9, 1.0, 1.2, 0.0)], [], {9: (0.0, 0.0)}, upside_down=False)
    with pytest.raises(CalibrationError, match="tag_pair_unknown"):
        fit_tag_layout(tags, [TagToTagDistance(0, 7, 1.0)], angles, upside_down=False)
