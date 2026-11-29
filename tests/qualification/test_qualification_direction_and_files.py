"""R15 qualification, acceptance 4-5 end to end: directions (incl. a rotated node) and files.

Directions are measured on the downloaded third-order AmbiX over each bird's solo activity:
the encoded object with the order-3 signed steered response, the bed with first-order active
intensity in its valid band (<= 3 kHz). The rotated case declares the node yawed 40 deg (see
``qualification_session_support``), so the expected listener bearing is the site bearing - 40 deg.
"""

from __future__ import annotations

import shutil

import pytest

from minimappr.sim.separation.recording_export_scoring import (
    RecordingExportScoringConfig,
    adm_block_timing_max_gap_seconds,
    check_download_contents,
    probe_third_order_layouts,
    score_adm_object_speakers,
    score_first_order_bed_direction,
    score_third_order_object_direction,
    solo_activity_windows_s,
)
from tests.qualification.qualification_session_support import DOWNLOAD_FORMATS, load_residual_bed_from_directory

DIRECTION_TOLERANCE_DEG = 5.0
DIRECTION_CASES = {
    "unrotated_030deg": ("sep_two_birds_030deg", 0.0),
    "yawed_40deg_060deg": ("sep_two_birds_060deg", 40.0),
}
MINIMUM_EXPECTED_SPEAKER_SHARE = 0.5
# Decimal AXML times may truncate a frame-exact time; anything below this is rounding, not misplacement.
MAXIMUM_ADM_BLOCK_GAP_SECONDS = 1e-9
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _solo_windows(run) -> dict:
    return {source_id: solo_activity_windows_s(run.scene.truths, source_id, run.scene.duration_s) for source_id in run.scene.truths}


def _assert_signed_within_tolerance(score, context) -> None:
    assert abs(score.error.signed_azimuth_error_deg) <= DIRECTION_TOLERANCE_DEG, (context, score)
    assert abs(score.error.signed_elevation_error_deg) <= DIRECTION_TOLERANCE_DEG, (context, score)


def _record_direction(measurements, case, kind, score) -> None:
    measurements.setdefault("direction", {}).setdefault(case, {})[f"{score.source_id}/{kind}"] = {
        "true_az": round(score.true_azimuth_deg, 2), "true_el": round(score.true_elevation_deg, 2),
        "signed_az_err": round(score.error.signed_azimuth_error_deg, 2),
        "signed_el_err": round(score.error.signed_elevation_error_deg, 2),
    }


@pytest.mark.parametrize("trajectory_source", ["offline", "ground_truth"])
@pytest.mark.parametrize("case", list(DIRECTION_CASES))
def test_bed_and_object_bearings_within_5deg_signed(qualification_runs, qualification_measurements, case, trajectory_source):
    scene_id, yaw_deg = DIRECTION_CASES[case]
    run = qualification_runs.get(scene_id, yaw_deg=yaw_deg)
    if trajectory_source == "offline":
        ambix = run.downloads.ambix()
    else:
        import soundfile

        result, _ = run.ground_truth_rerender()
        ambix_path = next(a.path for a in result.artifacts if a.export_format == "ambix")
        ambix = soundfile.read(str(ambix_path), dtype="float64", always_2d=True)[0].T
    windows = _solo_windows(run)
    for source_id, truth in run.scene.truths.items():
        object_score = score_third_order_object_direction(ambix, run.scene.sample_rate_hz, truth, windows[source_id])
        bed_score = score_first_order_bed_direction(ambix, run.scene.sample_rate_hz, truth, windows[source_id])
        _record_direction(qualification_measurements, f"{case}/{trajectory_source}", "object_order3", object_score)
        _record_direction(qualification_measurements, f"{case}/{trajectory_source}", "bed_first_order", bed_score)
        _assert_signed_within_tolerance(object_score, (case, trajectory_source, "object"))
        _assert_signed_within_tolerance(bed_score, (case, trajectory_source, "bed"))


def test_zero_object_bed_azimuth_is_right_on_the_rotated_node(qualification_runs, qualification_measurements):
    scene_id, yaw_deg = DIRECTION_CASES["yawed_40deg_060deg"]
    run = qualification_runs.get(scene_id, yaw_deg=yaw_deg)
    _, exports_dir = run.zero_object_rerender()
    bed = load_residual_bed_from_directory(exports_dir)
    windows = _solo_windows(run)
    for source_id, truth in run.scene.truths.items():
        score = score_first_order_bed_direction(bed, run.scene.sample_rate_hz, truth, windows[source_id])
        _record_direction(qualification_measurements, "yawed_40deg_060deg/zero_objects", "bed_first_order", score)
        # Azimuth only: with no objects the bed is the whole sound field, ground reflection included
        # (image 17 deg below the horizon at 0.4), which pulls the intensity elevation down by design.
        assert abs(score.error.signed_azimuth_error_deg) <= DIRECTION_TOLERANCE_DEG, score


def test_every_format_downloads_with_stems_and_trajectories_for_every_object(qualification_runs, qualification_measurements):
    run = qualification_runs.get("sep_two_birds_030deg")
    downloads = run.downloads
    expected = {export_format: 200 for export_format in DOWNLOAD_FORMATS if export_format != "iamf" or HAS_FFMPEG}
    assert {k: downloads.status_codes[k] for k in expected} == expected, downloads.status_codes
    presence = check_download_contents(downloads.stems_archive_names, downloads.trajectories, downloads.object_source_ids())
    qualification_measurements["downloads"] = {"status_codes": downloads.status_codes, "objects": downloads.object_source_ids()}
    assert presence.complete, presence
    assert len(downloads.object_source_ids()) == run.session.object_count >= 2
    assert any(name.endswith("manifest.json") for name in downloads.raw_archive_names)
    assert downloads.manifest["config_snapshot"]["render"]["trajectory_provider"] == "offline_onset_localizer"


def test_ambix_iamf_and_mp4_are_sixteen_channel_third_order(qualification_runs, qualification_measurements):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    run = qualification_runs.get("sep_two_birds_030deg")
    report = probe_third_order_layouts(run.downloads.paths["ambix"], run.downloads.paths["iamf"], run.downloads.paths["video"])
    qualification_measurements["third_order_layouts"] = {
        "ambix_channels": report.ambix_channel_count, "iamf": report.iamf_layouts, "mp4": report.mp4_layouts,
    }
    assert report.is_third_order(), report
    assert report.ambix_frame_count == run.scene.capture.shape[1]


def test_adm_parses_with_one_object_per_stem_and_frame_exact_blocks(qualification_runs, qualification_measurements):
    pytest.importorskip("ear")
    run = qualification_runs.get("sep_two_birds_030deg")
    pairs, gap_seconds = adm_block_timing_max_gap_seconds(run.downloads.paths["adm"])
    qualification_measurements["adm_block_timing"] = {"block_pairs": pairs, "max_gap_seconds": gap_seconds}
    assert pairs > 0
    assert gap_seconds < MAXIMUM_ADM_BLOCK_GAP_SECONDS


@pytest.mark.xfail(
    strict=True,
    reason=(
        "R7 adm_bwf_writer: block boundaries at frames k/48000 with k % 3 != 0 are non-terminating decimals; "
        "ear truncates them in the AXML and its renderer then sees 1e-28 s overlaps ('overlapping blocks'). "
        "Fix: snap interior block boundaries to decimal-exact frames (see the R15 report)."
    ),
)
@pytest.mark.parametrize("case", list(DIRECTION_CASES))
def test_adm_renders_in_the_ebu_renderer_with_objects_in_their_speakers(qualification_runs, qualification_measurements, case):
    pytest.importorskip("ear")
    scene_id, yaw_deg = DIRECTION_CASES[case]
    run = qualification_runs.get(scene_id, yaw_deg=yaw_deg)
    strict = RecordingExportScoringConfig(adm_fail_on_block_timing_warnings=True)
    scores = score_adm_object_speakers(run.downloads.paths["adm"], run.scene.truths, _solo_windows(run), strict)
    qualification_measurements.setdefault("adm_speakers", {})[case] = {
        source_id: {"expected": s.expected_speaker, "loudest": s.loudest_speaker, "share": round(s.expected_speaker_share, 3)}
        for source_id, s in scores.items()
    }
    for score in scores.values():
        if score.speaker_is_unambiguous:
            assert score.loudest_speaker == score.expected_speaker, score
            assert score.expected_speaker_share >= MINIMUM_EXPECTED_SPEAKER_SHARE, score
