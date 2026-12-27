"""Coyote review scripts: fair sampling, a blind local page, safe answers and correct training crops."""

from __future__ import annotations

import gzip
import http.client
import json
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest
import soundfile

from minimappr.training.wav_dataset import load_promoted
from scripts.coyote_review import build_media, export_training_crops, select_model_round, select_round1, select_round2
from scripts.coyote_review.answers import AnswerConflictError, AnswerStore
from scripts.coyote_review.common import EXCLUDED_NODE_ID, night_of
from scripts.coyote_review.evidence import ClipEvidence, fused_order, load_clip_evidence
from scripts.coyote_review.labels import LabelledClip, binomial_interval, choose_held_out_nights, load_labelled_clips
from scripts.coyote_review.serve_review import LOOPBACK_ADDRESS, make_server

RATE_HZ = 16_000
CLIP_SECONDS = 12
FIRST_TIMESTAMP_NS = 1_796_800_000 * 1_000_000_000
BOUT_SPACING_NS = 3 * 3600 * 1_000_000_000
FIELD_NODE_ID = "field-node"


def _evidence(index: int, peak: float, timestamp_ns: int) -> ClipEvidence:
    return ClipEvidence(f"det-{index:03d}", timestamp_ns, peak, peak, peak, peak, 0.0, np.ones(4))


def _write_dataset(data_directory, clip_count: int = 100, excluded_index: int = 0) -> None:
    """Clips three hours apart; every third one holds strong evidence at second 5."""
    generator = np.random.default_rng(1)
    for folder in ("clips", "scores"):
        (data_directory / folder).mkdir(parents=True)
    with gzip.open(data_directory / "rows.jsonl.gz", "wt") as lines:
        for index in range(clip_count):
            detection_id = f"det-{index:03d}"
            node_id = EXCLUDED_NODE_ID if index == excluded_index else FIELD_NODE_ID
            row = {
                "id": detection_id,
                "timestamp_ns": FIRST_TIMESTAMP_NS + index * BOUT_SPACING_NS,
                "label": "coyote",
                "clip_bytes": 1000,
                "source_node_id": node_id,
                "source_sensors_json": json.dumps([f"{node_id}:ch0"]),
                "reference_sensor": f"{node_id}:ch0",
            }
            lines.write(json.dumps(row) + "\n")
            noise = 0.01 * generator.standard_normal(CLIP_SECONDS * RATE_HZ)
            soundfile.write(data_directory / "clips" / f"{detection_id}.wav", noise, RATE_HZ, subtype="PCM_16")
            starts = np.arange(0.0, CLIP_SECONDS - 1.5, 1.5, dtype=np.float32)
            birdnet = np.full((starts.size, 3), 0.01, np.float32)
            birdnet[starts == 4.5, 0] = 0.9 if index % 3 == 0 else 0.02
            frames = 24
            yamnet = generator.uniform(0.0, 0.01, (frames, 8)).astype(np.float32)
            embedding = generator.uniform(0.0, 1.0, (frames, 1024)).astype(np.float16)
            np.savez(
                data_directory / "scores" / f"{detection_id}.npz",
                birdnet_raw=birdnet, birdnet_band=birdnet, yamnet_raw=yamnet, yamnet_band=yamnet,
                embedding_raw=embedding, embedding_band=embedding, birdnet_starts=starts,
            )


def _run(module, monkeypatch, *arguments) -> None:
    monkeypatch.setattr("sys.argv", ["script", *map(str, arguments)])
    module.main()


@pytest.fixture
def round1(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    _run(select_round1, monkeypatch, "--data-dir", tmp_path)
    _run(build_media, monkeypatch, "--data-dir", tmp_path)
    return tmp_path


def _answer_round1_truthfully(data_directory) -> list[dict]:
    selection = json.loads((data_directory / "round1/selection.json").read_text())["items"]
    durations = {entry["item"]: float(CLIP_SECONDS) for entry in selection}
    store = AnswerStore(data_directory / "round1/answers.json", durations)
    for entry in selection:
        is_coyote = int(entry["detection_id"][4:]) % 3 == 0
        marks = {"start_seconds": 5.0, "end_seconds": 7.0, "mark_source": "hand"} if is_coyote else {}
        store.record({"item": entry["item"], "answer": "yes" if is_coyote else "no", "base_version": 0, **marks})
    store.close()
    return selection


def test_systematic_sample_gives_every_clip_the_same_chance():
    population = [(index, f"det-{index}") for index in range(103)]
    counts = dict.fromkeys((detection_id for _, detection_id in population), 0)
    draws = 4000
    for seed in range(draws):
        sample = select_round1.systematic_sample(population, 20, seed)
        assert len(set(sample)) == 20
        for detection_id in sample:
            counts[detection_id] += 1
    observed = np.asarray(list(counts.values())) / draws
    assert observed == pytest.approx(20 / 103, abs=0.04)
    assert select_round1.systematic_sample(population, 20, 7) == select_round1.systematic_sample(population[::-1], 20, 7)


def test_top_clips_come_from_different_bouts_and_nights():
    minute_ns = 60 * 1_000_000_000
    same_bout = [_evidence(i, 0.9 - 0.001 * i, FIRST_TIMESTAMP_NS + i * minute_ns) for i in range(9)]
    later = [_evidence(20 + i, 0.5, FIRST_TIMESTAMP_NS + (1 + i) * BOUT_SPACING_NS) for i in range(3)]
    chosen = [clip.detection_id for _, clip in select_round1.choose_top_clips(same_bout + later, set(), 10)]
    assert sum(detection_id < "det-009" for detection_id in chosen) == 1
    assert {"det-020", "det-021", "det-022"} <= set(chosen)

    one_night = [_evidence(i, 0.9, FIRST_TIMESTAMP_NS + i * 11 * minute_ns) for i in range(20)]
    nights = [night_of(clip.timestamp_ns) for _, clip in select_round1.choose_top_clips(one_night, set(), 20)]
    assert max(nights.count(night) for night in nights) <= select_round1.MAX_TOP_CLIPS_PER_NIGHT


def test_excerpt_covers_the_strongest_seconds(tmp_path):
    _write_dataset(tmp_path, clip_count=2, excluded_index=1)
    clip = load_clip_evidence(tmp_path / "scores/det-000.npz", 0)
    assert clip.birdnet_peak == pytest.approx(0.9)
    assert clip.excerpt_start_seconds <= 4.5 and clip.excerpt_start_seconds + 6.0 >= 7.5
    assert fused_order([_evidence(0, 0.1, 0), _evidence(1, 0.9, BOUT_SPACING_NS)])[0] == 1


def test_selection_is_repeatable_and_leaves_out_the_test_node(round1, monkeypatch):
    path = round1 / "round1/selection.json"
    first = path.read_text()
    _run(select_round1, monkeypatch, "--data-dir", round1)
    assert path.read_text() == first
    selection = json.loads(first)
    items = selection["items"]
    assert selection["random_population"] == 99
    assert sum(entry["source"] == "random" for entry in items) == select_round1.RANDOM_CLIP_COUNT
    assert "det-000" not in {entry["detection_id"] for entry in items}
    assert len({entry["detection_id"] for entry in items}) == len(items)
    sources = [entry["source"] for entry in items]
    assert sources != sorted(sources) and sources != sorted(sources, reverse=True)

    (round1 / "round1/answers.json").write_text("{}")
    with pytest.raises(SystemExit, match="already has answers"):
        _run(select_round1, monkeypatch, "--data-dir", round1)


@pytest.fixture
def review_server(round1):
    server = make_server(round1 / "round1", round1 / "throwaway.json", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*server.server_address, timeout=5)
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        return response.status, response.read()

    yield server, request, round1
    server.shutdown()
    server.server_close()


def test_page_is_local_and_reveals_nothing_about_the_selection(review_server):
    server, request, data_directory = review_server
    assert server.server_address[0] == LOOPBACK_ADDRESS == "127.0.0.1"
    status, body = request("GET", "/api/items")
    assert status == 200
    allowed = {"item", "duration_seconds", "excerpt_start_seconds", "excerpt_end_seconds", "answer"}
    assert all(set(entry) == allowed for entry in json.loads(body))
    assert b"det-" not in body and b"random" not in body and b"rank" not in body
    for path in ("/round1/selection.json", "/media/../selection.json", "/media/r1-999.png", "/throwaway.json"):
        assert request("GET", path)[0] == 404
    assert request("GET", "/api/items", headers={"Host": "attacker.example"})[0] == 403
    for suffix, magic in (("call.wav", b"RIFF"), ("raw.wav", b"RIFF"), ("png", b"\x89PNG")):
        status, body = request("GET", f"/media/r1-001.{suffix}")
        assert status == 200 and body.startswith(magic)


def test_answers_are_saved_at_once_and_survive_a_restart(review_server):
    server, request, data_directory = review_server
    headers = {"Content-Type": "application/json"}
    good = {"item": "r1-001", "answer": "yes", "start_seconds": 1.0, "end_seconds": 2.5, "mark_source": "hand"}
    good["base_version"] = 0
    assert request("POST", "/api/answer", json.dumps(good), headers)[0] == 200
    saved = json.loads((data_directory / "throwaway.json").read_text())
    assert saved["r1-001"]["answer"] == "yes" and saved["r1-001"]["end_seconds"] == 2.5
    assert request("POST", "/api/answer", json.dumps(good))[0] == 400, "a form post from another page must fail"
    for bad in ({"answer": "maybe"}, {"item": "r1-999"}, {"end_seconds": 0.5}, {"end_seconds": 99}, {"end_seconds": None}, {"base_version": None}):
        assert request("POST", "/api/answer", json.dumps({**good, **bad}), headers)[0] == 400
    assert json.loads((data_directory / "throwaway.json").read_text()) == saved
    assert not (data_directory / "round1/answers.json").exists()

    server.server_close()
    reopened = AnswerStore(data_directory / "throwaway.json", {"r1-001": 12.0})
    assert reopened.snapshot() == saved
    reopened.close()


def test_an_outdated_tab_cannot_replace_a_newer_answer(review_server):
    _, request, data_directory = review_server
    headers = {"Content-Type": "application/json"}

    def answer(value, base_version):
        status, body = request("POST", "/api/answer", json.dumps({"item": "r1-001", "answer": value, "base_version": base_version}), headers)
        return status, json.loads(body)

    assert answer("no", 0)[1]["version"] == 1
    assert answer("unsure", 1)[1]["version"] == 2
    for outdated in (0, 1, 3):
        status, body = answer("yes", outdated)
        assert status == 409 and body["current"]["answer"] == "unsure"
    assert json.loads((data_directory / "throwaway.json").read_text())["r1-001"]["answer"] == "unsure"
    history = [json.loads(line) for line in (data_directory / "throwaway.history.jsonl").read_text().splitlines()]
    assert [(entry["item"], entry["answer"], entry["version"]) for entry in history] == [("r1-001", "no", 1), ("r1-001", "unsure", 2)]


def test_a_second_server_is_refused_until_the_first_dies(tmp_path):
    path = tmp_path / "answers.json"
    hold = "import sys, pathlib; from scripts.coyote_review.answers import AnswerStore; s = AnswerStore(pathlib.Path(sys.argv[1]), {}); print('held', flush=True); sys.stdin.read()"
    first = subprocess.Popen([sys.executable, "-c", hold, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert first.stdout.readline() == b"held\n"
        with pytest.raises(RuntimeError, match="already using"):
            AnswerStore(tmp_path / "." / "answers.json", {})
    finally:
        first.kill()
        first.communicate()
    AnswerStore(path, {}).close()


def test_the_hardest_no_clips_are_kept_when_there_are_too_many(monkeypatch):
    def clip(name, round_number, source, order):
        return LabelledClip(name, round_number, "n", source, "no", None, None, None, 0.0, 0, False, order)

    clips = [clip("random", 1, "random", 3), clip("weak", 1, "top", 40), clip("strong", 1, "top", 2),
             clip("later", 2, "uncertain", 0.1), clip("hardest", 2, "strongest", -4.0)]
    monkeypatch.setattr(export_training_crops, "MAX_NEGATIVE_CROPS", 3)
    kept, left_out = export_training_crops.negatives_to_keep(clips)
    assert [c.detection_id for c in kept] == ["hardest", "later", "strong"]
    assert [c.detection_id for c in left_out] == ["weak", "random"]


def test_a_damaged_answers_file_is_not_overwritten(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text("{broken")
    with pytest.raises(ValueError):
        AnswerStore(path, {"r1-001": 12.0})
    assert path.read_text() == "{broken"


def test_exported_crops_load_as_training_examples_and_test_nights_stay_apart(round1, monkeypatch):
    selection = _answer_round1_truthfully(round1)
    _run(export_training_crops, monkeypatch, "--data-dir", round1)
    parts = {name: load_promoted(round1 / "training_crops" / name, ["ambient", "drone", "coyote"]) for name in ("train", "held_out")}
    night_by_id = {entry["detection_id"]: entry["night"] for entry in selection}
    nights = {name: {night_by_id[example.path.stem] for example in examples} for name, examples in parts.items()}
    assert nights["train"] and nights["held_out"] and not nights["train"] & nights["held_out"]
    for examples in parts.values():
        assert {example.label for example in examples} == {"coyote", "ambient"}
        for example in examples:
            is_coyote = int(example.path.stem[4:]) % 3 == 0
            assert example.label == ("coyote" if is_coyote else "ambient")
            assert soundfile.info(example.path).duration == pytest.approx(2.0 if is_coyote else 6.0, abs=0.01)
    with pytest.raises(SystemExit, match="move it away"):
        _run(export_training_crops, monkeypatch, "--data-dir", round1)


def test_all_nights_export_keeps_only_fully_heard_no_clips_whole():
    def clip(answer, heard):
        return LabelledClip("det", 1, "2026-12-11", "top", answer, 2.0, 5.0, "hand", 6.0, 0, heard, 1.0)

    bounds = export_training_crops.crop_bounds
    assert bounds(clip("no", True), 30.0, whole_negatives=True) == (0.0, 30.0)
    assert bounds(clip("no", False), 30.0, whole_negatives=True) == (6.0, 12.0)
    assert bounds(clip("yes", True), 30.0, whole_negatives=True) == (2.0, 5.0)


def test_round2_uses_new_bouts_and_never_the_test_nights(round1, monkeypatch):
    _answer_round1_truthfully(round1)
    monkeypatch.setattr(select_round2, "UNCERTAIN_CLIP_COUNT", 5)
    monkeypatch.setattr(select_round2, "STRONGEST_CLIP_COUNT", 5)
    _run(select_round2, monkeypatch, "--data-dir", round1)
    round2 = json.loads((round1 / "round2/selection.json").read_text())
    set_aside = set(json.loads((round1 / "held_out_nights.json").read_text())["nights"])
    heard = {clip.detection_id for clip in load_labelled_clips(round1)}
    assert round2["items"] and round2["leave_one_night_out_auc"] > 0.9
    assert not {entry["night"] for entry in round2["items"]} & set_aside
    assert not {entry["detection_id"] for entry in round2["items"]} & heard


def test_round2_waits_for_every_round1_answer(round1, monkeypatch):
    _answer_round1_truthfully(round1)
    path = round1 / "round1/answers.json"
    answers = json.loads(path.read_text())
    answers.popitem()
    path.write_text(json.dumps(answers))
    with pytest.raises(SystemExit, match="not finished"):
        _run(select_round2, monkeypatch, "--data-dir", round1)


def test_coyotes_on_a_single_night_cannot_be_split(round1):
    _answer_round1_truthfully(round1)
    clips = [clip for clip in load_labelled_clips(round1)]
    only_night = next(clip.night for clip in clips if clip.answer == "yes")
    with pytest.raises(SystemExit, match="fewer than two nights"):
        choose_held_out_nights([clip for clip in clips if clip.answer != "yes" or clip.night == only_night])


def test_interval_for_zero_of_twenty_still_allows_real_coyotes():
    low, high = binomial_interval(0, 20)
    assert low == 0.0 and high == pytest.approx(0.168, abs=0.002)


def test_a_drone_answer_becomes_a_drone_training_example(round1, monkeypatch):
    selection = _answer_round1_truthfully(round1)
    path = round1 / "round1/answers.json"
    answers = json.loads(path.read_text())
    drone = next(entry for entry in selection if answers[entry["item"]]["answer"] == "no")
    answers[drone["item"]].update(answer="drone", start_seconds=2.0, end_seconds=6.0, mark_source="hand")
    path.write_text(json.dumps(answers))
    _run(export_training_crops, monkeypatch, "--data-dir", round1, "--all-nights")
    examples = {e.path.stem: e for e in load_promoted(round1 / "training_crops/all", ["ambient", "drone", "coyote"])}
    assert [name for name, example in examples.items() if example.label == "drone"] == [drone["detection_id"]]
    assert soundfile.info(examples[drone["detection_id"]].path).duration == pytest.approx(4.0, abs=0.01)


def test_split_export_keeps_drones_and_leaves_out_unsure_clips(round1, monkeypatch):
    selection = _answer_round1_truthfully(round1)
    path = round1 / "round1/answers.json"
    answers = json.loads(path.read_text())
    drone, unsure = [entry for entry in selection if answers[entry["item"]]["answer"] == "no"][:2]
    answers[drone["item"]].update(answer="drone", start_seconds=2.0, end_seconds=6.0, mark_source="hand")
    answers[unsure["item"]].update(answer="unsure")
    path.write_text(json.dumps(answers))
    _run(export_training_crops, monkeypatch, "--data-dir", round1)
    manifests = {p.stem: json.loads(p.read_text()) for p in (round1 / "training_crops").rglob("*.json")}
    assert unsure["detection_id"] not in manifests
    training = manifests[drone["detection_id"]]["training"]
    assert (training["label"], training["label_category"]) == ("drone", "mechanical")
    _run(export_training_crops, monkeypatch, "--data-dir", _moved_aside(round1), "--all-nights")
    assert not list((round1 / "training_crops").rglob(f"{unsure['detection_id']}.*"))


def _moved_aside(data_directory):
    (data_directory / "training_crops").rename(data_directory / "earlier_training_crops")
    return data_directory


def test_media_built_for_another_selection_is_refused(round1):
    _answer_round1_truthfully(round1)
    path = round1 / "round1/selection.json"
    selection = json.loads(path.read_text())
    first, second = selection["items"][:2]
    first["detection_id"], second["detection_id"] = second["detection_id"], first["detection_id"]
    path.write_text(json.dumps(selection))
    with pytest.raises(RuntimeError, match="another selection"):
        make_server(round1 / "round1", round1 / "round1/answers.json", 0)
    with pytest.raises(RuntimeError, match="another selection"):
        load_labelled_clips(round1)


def test_answers_of_a_third_round_count(round1):
    _answer_round1_truthfully(round1)
    first_round = load_labelled_clips(round1)
    shutil.copytree(round1 / "round1", round1 / "round3")
    assert len(load_labelled_clips(round1)) == 2 * len(first_round)


def test_model_round_picks_unheard_clips_the_head_reacts_to(round1, monkeypatch, tmp_path_factory):
    _answer_round1_truthfully(round1)
    heard = {clip.detection_id for clip in load_labelled_clips(round1)}
    unheard = sorted({path.stem for path in (round1 / "clips").glob("*.wav")} - heard - {"det-000"})
    embeddings, drone_like = tmp_path_factory.mktemp("embeddings"), unheard[:2]
    for path in (round1 / "clips").glob("*.wav"):
        frames = np.random.default_rng(int(path.stem[4:])).uniform(0.0, 0.1, (24, 1024)).astype(np.float32)
        # The stand-in head reads its drone probability from column 0: strong from frame 12 on.
        frames[:, 0] = 0.0
        frames[12:, 0] = 0.9 if path.stem in drone_like else 0.0
        np.save(embeddings / f"{path.stem}.npy", frames)

    def stand_in_head(_):
        def score(frames):
            return np.column_stack([1.0 - frames[:, 0], frames[:, 0], np.zeros(len(frames))])
        return score, ["ambient", "drone", "coyote"]

    monkeypatch.setattr(select_model_round, "load_head", stand_in_head)
    monkeypatch.setattr(select_model_round, "GROUP_COUNTS", {"coyote": 3, "drone": 2, "novel": 3, "random": 3})
    _run(select_model_round, monkeypatch, "--data-dir", round1, "--embeddings-dir", embeddings)
    items = json.loads((round1 / "round2/selection.json").read_text())["items"]
    ids = [entry["detection_id"] for entry in items]
    assert len(set(ids)) == len(ids) == 11 and not set(ids) & heard
    drones = [entry for entry in items if entry["source"] == "model_drone"]
    assert {entry["detection_id"] for entry in drones} == set(drone_like)
    assert all(entry["excerpt_start_seconds"] >= 5.0 for entry in drones)
    _run(build_media, monkeypatch, "--data-dir", round1, "--round", "2")
    (round1 / "round2/answers.json").write_text("{}")
    with pytest.raises(SystemExit, match="already has answers"):
        _run(select_model_round, monkeypatch, "--data-dir", round1, "--embeddings-dir", embeddings)
