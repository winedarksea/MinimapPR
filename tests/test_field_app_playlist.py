"""Playlist catalogue and dry-run schedule of scripts/field_app/play_test_calls.py
(no audio is played)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from birdnet_v3_label_lookup import BirdnetV3Label, BirdnetV3LabelTable, normalise_species_name  # noqa: E402
from field_test_playlist import (  # noqa: E402
    ROLE_AMBIENCE, SOURCE_FIXTURES, SOURCE_HOUSE_FINCH, PlaylistSelection, bluefin_calls, build_playlist,
)
from play_test_calls import PlaybackOptions, afplay_command, play_playlist  # noqa: E402

LABEL_TABLE = BirdnetV3LabelTable([
    BirdnetV3Label(11173, "Turdus migratorius", "American Robin", "Aves"),
    BirdnetV3Label(4874, "Haemorhous mexicanus", "House Finch", "Aves"),
    BirdnetV3Label(7283, "Nycticorax nycticorax", "Black-crowned Night Heron", "Aves"),
])


def test_name_normalisation_folds_hyphens_and_case():
    assert normalise_species_name("Black-crowned Night-Heron") == normalise_species_name("black crowned night heron")
    assert LABEL_TABLE.find("black-crowned night-heron").label_id == 7283


def test_fixture_and_house_finch_catalogue_with_v3_labels():
    playlist = build_playlist(PlaylistSelection(sources=(SOURCE_FIXTURES, SOURCE_HOUSE_FINCH)), LABEL_TABLE)
    by_file = {call.name: call for call in playlist}
    assert len([call for call in playlist if call.source == SOURCE_FIXTURES]) >= 7
    robin = by_file["amro_song_xc132864.wav"]
    assert (robin.expected_label_id, robin.expected_scientific_name) == (11173, "Turdus migratorius")
    assert by_file["house_finch.wav"].expected_label_id == 4874
    assert by_file["wtsp_whistle_xc569523.wav"].expected_label_id is None  # not in this small table
    ambience = by_file["ambience_forest_breeze_xc980972.wav"]
    assert ambience.role == ROLE_AMBIENCE and ambience.expected_common_name is None


def test_filters_repeat_and_shuffle():
    selection = PlaylistSelection(sources=(SOURCE_FIXTURES,), name_filters=("amro", "Blue Jay"), repeat_count=3, shuffle_seed=7)
    playlist = build_playlist(selection, None)
    assert len(playlist) == 6
    assert {call.name for call in playlist} == {"amro_song_xc132864.wav", "blja_call_xc935610.wav"}
    assert build_playlist(selection, None) == playlist  # seeded: reproducible
    no_ambience = build_playlist(PlaylistSelection(sources=(SOURCE_FIXTURES,), include_ambience=False, maximum_clip_count=2), None)
    assert len(no_ambience) == 2 and all(call.role != ROLE_AMBIENCE for call in no_ambience)


def test_bluefin_labels_from_snippets_csv(tmp_path):
    import wave

    bundle = tmp_path / "bluefin_bird_snippets_v1" / "bluefin_bird_snippets_v1"
    bundle.mkdir(parents=True)
    for name in ("bird_det-1.wav", "ambience_det-2.wav"):
        with wave.open(str(bundle / name), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(32_000)
            handle.writeframes(b"\x00\x00" * 32_000)
    (bundle / "snippets.csv").write_text(
        "role,file,id,timestamp_ns,source_node_id,label,label_category,label_confidence,snippet_path\n"
        "bird,bird_det-1.wav,det-1,1,n,black-crowned night-heron,unknown,0.84,x\n"
        "ambience,ambience_det-2.wav,det-2,1,n,Wind,unknown,0.15,x\n"
        "bird,missing.wav,det-3,1,n,house finch,wildlife,0.9,x\n"
    )
    calls = bluefin_calls(tmp_path / "bluefin_bird_snippets_v1")
    assert [call.name for call in calls] == ["bird_det-1.wav", "ambience_det-2.wav"]
    assert calls[0].duration_s == pytest.approx(1.0)
    assert calls[0].label_confidence == pytest.approx(0.84)
    assert calls[1].expected_common_name is None


def test_dry_run_logs_schedule_without_playing(tmp_path):
    playlist = build_playlist(PlaylistSelection(sources=(SOURCE_FIXTURES,), name_filters=("amro", "chsp")), LABEL_TABLE)
    log_path = tmp_path / "log.jsonl"

    def forbidden(*_arguments, **_keywords):
        raise AssertionError("dry run must not play or sleep")

    options = PlaybackOptions(volume_percent=30, gap_s=4.0, lead_in_s=2.0, maximum_clip_s=None, dry_run=True)
    records = play_playlist(playlist, options, log_path, clock=lambda: 1000.0, sleep=forbidden, run=forbidden)
    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert lines[0]["type"] == "playback_session" and lines[0]["dry_run"] is True
    assert [record["file"] for record in records] == ["chsp_trill_xc320440.wav", "amro_song_xc132864.wav"]
    first, second = records
    assert first["mac_start_s"] == pytest.approx(1002.0)
    assert first["mac_end_s"] == pytest.approx(1002.0 + first["duration_s"])
    assert second["mac_start_s"] == pytest.approx(first["mac_end_s"] + 4.0)
    assert second["expected_label_id"] == 11173


def test_afplay_truncates_long_clips_only():
    playlist = build_playlist(PlaylistSelection(sources=(SOURCE_FIXTURES,), name_filters=("ambience",)), None)
    assert afplay_command(playlist[0], 10.0)[-2:] == ["-t", "10.000"]
    assert "-t" not in afplay_command(playlist[0], None)


def test_call_spacing_fixtures_build_play_and_log_truth(tmp_path):
    """Builds from the real fixture calls; re-detects every onset in the
    output with an independent threshold scan (no audio is played)."""
    from build_call_spacing_fixtures import (
        DEFAULT_ONSET_INTERVALS_S, above_threshold_runs, build_fixtures, frame_energy_dbfs, read_mono_wav,
    )
    from field_test_playlist import SOURCE_CALL_SPACING

    bundle = tmp_path / "call_spacing_v1"
    truth = build_fixtures(bundle, calls_per_clip=3)
    assert len(truth["clips"]) == 2 * len(DEFAULT_ONSET_INTERVALS_S) + 1
    cuts = {cut["code"]: cut for cut in truth["source_calls"]}
    assert all(cut["call_duration_s"] < min(DEFAULT_ONSET_INTERVALS_S) - 0.2 for cut in cuts.values())
    threshold_by_species = {cut["common_name"]: cut["threshold_dbfs"] for cut in cuts.values()}
    frame_s, minimum_quiet_s = 0.005, 0.13
    for clip in truth["clips"]:
        samples, rate = read_mono_wav(bundle / clip["file"])
        energy = frame_energy_dbfs(samples, int(frame_s * rate))
        onsets, previous_end = [], -10**9
        for start, end in above_threshold_runs(energy > min(threshold_by_species[name] for name in clip["call_species"])):
            if (start - previous_end) * frame_s >= minimum_quiet_s:
                onsets.append(start * frame_s)
            previous_end = end
        assert len(onsets) == clip["call_count"] == 3, clip["file"]
        assert onsets == pytest.approx(clip["onset_offsets_s"], abs=2 * frame_s), clip["file"]
    alternation = next(clip for clip in truth["clips"] if clip["kind"] == "alternation")
    assert alternation["call_species"] == ["American Crow", "Blue Jay", "American Crow"]

    table = BirdnetV3LabelTable([BirdnetV3Label(2892, "Corvus brachyrhynchos", "American Crow", "Aves"),
                                 BirdnetV3Label(3205, "Cyanocitta cristata", "Blue Jay", "Aves")])
    playlist = build_playlist(PlaylistSelection(sources=(SOURCE_CALL_SPACING,), name_filters=("alt_", "amcr_x3_0700")), table,
                              call_spacing_directory=bundle)
    assert [call.name for call in playlist] == ["amcr_x3_0700ms.wav", alternation["file"]]
    assert playlist[1].expected_call_label_ids == (2892, 3205, 2892)
    options = PlaybackOptions(volume_percent=30, gap_s=4.0, lead_in_s=2.0, maximum_clip_s=None, dry_run=True)
    records = play_playlist(playlist, options, tmp_path / "log.jsonl", clock=lambda: 1000.0)
    logged = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()][1:]
    assert logged[0]["expected_call_count"] == 3 and logged[0]["expected_call_onsets_s"] == [0.5, 1.2, 1.9]
    assert logged[1]["expected_call_species"] == ["American Crow", "Blue Jay", "American Crow"]
    assert records[0]["source"] == SOURCE_CALL_SPACING
    assert build_playlist(PlaylistSelection(sources=(SOURCE_CALL_SPACING,)), None, call_spacing_directory=tmp_path / "missing") == []
