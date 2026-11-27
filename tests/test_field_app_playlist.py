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
