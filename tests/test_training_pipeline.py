"""Unit tests for the WAV-only drone-head training pipeline.

No TensorFlow required — the YAMNet embedder is replaced with a fake, and the
per-class group split / dataset discovery / augmentation are pure numpy.
"""

from __future__ import annotations

import json
import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from minimappr.training.augment import (
    AMBIENT_NOISE_PROFILE_NAMES,
    augment_waveform,
    synthesize_ambient_windows,
)
from minimappr.classifiers.yamnet import YAMNET_PREPROCESS_VERSION
from minimappr.training.embedding_cache import EmbeddingCache
from minimappr.training.wav_dataset import (
    discover_wavs,
    group_key_for,
    WavExample,
    load_promoted,
)

SR = 16_000


def _write_wav(path: Path, seconds: float, freq: float = 440.0, rate: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * rate)) / rate
    data = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    pcm = (data * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- #
# discover_wavs
# --------------------------------------------------------------------------- #
def test_discover_wavs_maps_labels_and_skips_unknown(tmp_path, caplog):
    _write_wav(tmp_path / "ambient" / "a.wav", 2.0)
    _write_wav(tmp_path / "drone" / "d.wav", 2.0)
    _write_wav(tmp_path / "junk" / "x.wav", 2.0)  # unknown label dir
    examples = discover_wavs(tmp_path, ["ambient", "drone", "coyote"])
    labels = {e.label for e in examples}
    assert labels == {"ambient", "drone"}
    assert all(e.origin == "wav" for e in examples)


def test_discover_wavs_segments_long_files(tmp_path):
    _write_wav(tmp_path / "coyote" / "long.wav", 20.0)
    examples = discover_wavs(tmp_path, ["coyote"], segment_seconds=4.0, segment_overlap=0.5)
    # 20s file with 4s windows @ 50% overlap -> many segments, all one group.
    assert len(examples) > 5
    assert len({e.group for e in examples}) == 1
    # Offsets are strictly increasing and within the file.
    offs = sorted(e.offset_s for e in examples)
    assert offs[0] == 0.0
    assert all(o < 20.0 for o in offs)


def test_discover_wavs_short_file_single_segment(tmp_path):
    _write_wav(tmp_path / "drone" / "s.wav", 2.0)
    examples = discover_wavs(tmp_path, ["drone"], segment_seconds=4.0)
    assert len(examples) == 1
    assert examples[0].offset_s == 0.0


# --------------------------------------------------------------------------- #
# group_key_for
# --------------------------------------------------------------------------- #
def test_group_key_timestamp_minute_stability():
    a = group_key_for(Path("2026-07-12_10-30-01_0.wav"))
    b = group_key_for(Path("2026-07-12_10-30-59_9.wav"))
    assert a == b  # same minute
    c = group_key_for(Path("2026-07-12_10-31-00_0.wav"))
    assert a != c


def test_group_key_hash_fallback_is_stable():
    p = Path("hf-abc123.wav")
    assert group_key_for(p) == group_key_for(p)
    assert group_key_for(Path("hf-def456.wav")) != group_key_for(p)


# --------------------------------------------------------------------------- #
# load_promoted
# --------------------------------------------------------------------------- #
def _write_promoted(dirpath: Path, det_id: str, label: str, kind: str, *, wav=True, npy=True):
    dirpath.mkdir(parents=True, exist_ok=True)
    manifest = {"training": {"label": label, "example_kind": kind}}
    (dirpath / f"{det_id}.json").write_text(json.dumps(manifest))
    if wav:
        _write_wav(dirpath / f"{det_id}.wav", 1.0)
    if npy:
        np.save(dirpath / f"{det_id}.npy", np.ones(1024, dtype=np.float32))


def test_load_promoted_negative_maps_to_ambient(tmp_path):
    _write_promoted(tmp_path, "det1", "drone", "negative")
    examples = load_promoted(tmp_path, ["ambient", "drone", "coyote"])
    assert len(examples) == 1
    assert examples[0].label == "ambient"


def test_load_promoted_prefers_wav_over_npy(tmp_path):
    _write_promoted(tmp_path, "det2", "drone", "positive", wav=True, npy=True)
    examples = load_promoted(tmp_path, ["ambient", "drone"])
    assert examples[0].origin == "promoted"


def test_load_promoted_npy_fallback(tmp_path):
    _write_promoted(tmp_path, "det3", "coyote", "positive", wav=False, npy=True)
    examples = load_promoted(tmp_path, ["ambient", "drone", "coyote"])
    assert examples[0].origin == "promoted_npy"
    assert examples[0].label == "coyote"


def test_load_promoted_alias_no_drone(tmp_path):
    _write_promoted(tmp_path, "det4", "no_drone", "positive")
    examples = load_promoted(tmp_path, ["ambient", "drone"])
    assert examples[0].label == "ambient"


def test_load_promoted_keeps_one_reviewed_night_in_one_group(tmp_path):
    for det_id, night in (("a", "2026-12-11"), ("b", "2026-12-11"), ("c", "2026-12-14")):
        _write_promoted(tmp_path, det_id, "coyote", "negative")
        manifest_path = tmp_path / f"{det_id}.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["crop"] = {"night": night}
        manifest_path.write_text(json.dumps(manifest))
    first, second, other = (example.group for example in load_promoted(tmp_path, ["ambient", "coyote"]))
    assert first == second != other


def test_promoted_clips_get_their_own_aug_copies_floor():
    examples = [
        WavExample(Path("site.wav"), "ambient", "promoted-night:x", 0.0, 0.0, "promoted"),
        WavExample(Path("other.wav"), "ambient", "g", 0.0, 4.0, "wav"),
    ]
    from scripts.train_drone_head import build_variant_plan

    plan = build_variant_plan(
        examples, ["ambient"], aug_copies=1, aug_copies_per_label={}, synth_ambient_count=0,
        segment_seconds=4.0, seed=1, promoted_aug_copies=5,
    )
    assert [sum(p.example is example for p in plan) for example in examples] == [6, 2]


def test_load_promoted_ignores_tmp(tmp_path):
    _write_promoted(tmp_path, "det5", "drone", "positive")
    (tmp_path / "det6.json.tmp").write_text("{}")
    examples = load_promoted(tmp_path, ["ambient", "drone"])
    assert len(examples) == 1


# --------------------------------------------------------------------------- #
# augment
# --------------------------------------------------------------------------- #
def test_augment_deterministic():
    wave_arr = np.sin(np.linspace(0, 10, SR)).astype(np.float32)
    a = augment_waveform(wave_arr, seed=7)
    b = augment_waveform(wave_arr, seed=7)
    assert np.array_equal(a, b)
    c = augment_waveform(wave_arr, seed=8)
    assert not np.array_equal(a, c)


def test_augment_bounds_and_shape():
    wave_arr = np.sin(np.linspace(0, 10, SR)).astype(np.float32)
    out = augment_waveform(wave_arr, seed=3)
    assert out.shape == wave_arr.shape
    assert np.max(np.abs(out)) <= 1.0


def test_synthesize_ambient_all_profiles_and_determinism():
    a = list(synthesize_ambient_windows(8, 4.0, seed=1))
    b = list(synthesize_ambient_windows(8, 4.0, seed=1))
    assert len(a) == 8
    for (ka, wa), (kb, wb) in zip(a, b):
        assert ka == kb
        assert np.array_equal(wa, wb)
    profiles = {key.split("-")[1] if "-" in key else key for key, _ in a}
    for name in AMBIENT_NOISE_PROFILE_NAMES:
        assert any(name in key for key, _ in a), name
    for _, w in a:
        assert w.shape[0] == int(4.0 * SR)
        assert np.max(np.abs(w)) <= 1.0


# --------------------------------------------------------------------------- #
# EmbeddingCache
# --------------------------------------------------------------------------- #
class _FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, waveform, sample_rate=SR):
        self.calls += 1
        return np.full((2, 1024), float(len(waveform)), dtype=np.float32)


def test_embedding_cache_hit_and_key(tmp_path):
    cache = EmbeddingCache(tmp_path, prep_version="v1")
    fake = _FakeEmbedder()
    key = cache.make_key("hash", offset_ms=0, dur_ms=4000, variant="orig")
    assert key == "hash-v1-0-4000-orig"
    a = cache.get_or_compute(key, lambda: fake.embed(np.zeros(100)))
    b = cache.get_or_compute(key, lambda: fake.embed(np.zeros(100)))
    assert fake.calls == 1  # second call served from disk
    assert np.array_equal(a, b)
    assert cache.hits == 1 and cache.misses == 1


def test_embedding_cache_atomic_no_tmp_left(tmp_path):
    cache = EmbeddingCache(tmp_path)
    cache.get_or_compute("k", lambda: np.ones((1, 1024), np.float32))
    assert not list(tmp_path.rglob("*.tmp"))
    assert (tmp_path / YAMNET_PREPROCESS_VERSION / "k" / "k.npy").exists()


def _age_tree(root, seconds_ago=7 * 24 * 3600.0):
    old = time.time() - seconds_ago
    for path in [root, *root.rglob("*")] if root.is_dir() else [root]:
        os.utime(path, (old, old))


def test_embedding_cache_prunes_superseded_generations_only(tmp_path):
    stale_generation = tmp_path / "yamnet-prep-v1-oldfingerprint" / "ab"
    stale_generation.mkdir(parents=True)
    np.save(stale_generation / "abcd-yamnet-prep-v1-0-0-orig.npy", np.ones(4, np.float32))
    np.save(tmp_path / "legacy-flat-entry.npy", np.ones(4, np.float32))
    _age_tree(tmp_path / "yamnet-prep-v1-oldfingerprint")
    _age_tree(tmp_path / "legacy-flat-entry.npy")
    unrelated_directory = tmp_path / "notes"
    unrelated_directory.mkdir()
    (unrelated_directory / "readme.txt").write_text("keep me")

    with EmbeddingCache(tmp_path, prep_version="v2") as current:
        current.get_or_compute("abcd-v2", lambda: np.ones((1, 1024), np.float32))
    EmbeddingCache(tmp_path, prep_version="v2").close()  # reopening must not prune its own generation

    assert not (tmp_path / "yamnet-prep-v1-oldfingerprint").exists()
    assert not (tmp_path / "legacy-flat-entry.npy").exists()
    assert (unrelated_directory / "readme.txt").exists()
    assert (tmp_path / "v2" / "ab" / "abcd-v2.npy").exists()


def test_embedding_cache_keeps_sibling_generation_open_in_another_trainer(tmp_path):
    """Two trainers on one cache dir with different profiles must not delete each other's entries."""
    other_trainer = EmbeddingCache(tmp_path, prep_version="profile-a")
    other_trainer.get_or_compute("abcd-a", lambda: np.ones((1, 1024), np.float32))
    _age_tree(tmp_path / "profile-a")  # idle by age: only the lock protects it

    EmbeddingCache(tmp_path, prep_version="profile-b").close()
    assert (tmp_path / "profile-a" / "ab" / "abcd-a.npy").exists()

    other_trainer.close()
    EmbeddingCache(tmp_path, prep_version="profile-b").close()
    assert not (tmp_path / "profile-a").exists()


def test_embedding_cache_keeps_recently_written_unlocked_generation(tmp_path):
    """A trainer from before the lock holds none: a generation it is still writing is kept by age."""
    pre_lock_generation = tmp_path / "pre-lock-profile" / "ab"
    pre_lock_generation.mkdir(parents=True)
    np.save(pre_lock_generation / "abcd.npy", np.ones(4, np.float32))

    EmbeddingCache(tmp_path, prep_version="current").close()
    assert (pre_lock_generation / "abcd.npy").exists()


def test_embedding_cache_reopens_a_generation_a_pruner_removed(tmp_path, monkeypatch):
    """A pruner can delete the directory between our mkdir and opening the lock file: recreate, don't crash."""
    from minimappr.training import embedding_cache as cache_module

    real_open = os.open
    removed: list[str] = []

    def open_after_concurrent_prune(path, flags, mode=0o777):
        if str(path).endswith(cache_module.GENERATION_LOCK_FILE_NAME) and not removed:
            removed.append(str(path))
            os.rmdir(os.path.dirname(path))
        return real_open(path, flags, mode)

    monkeypatch.setattr(cache_module.os, "open", open_after_concurrent_prune)
    with EmbeddingCache(tmp_path, prep_version="v3") as cache:
        cache.get_or_compute("k3", lambda: np.ones((1, 1024), np.float32))
    assert removed and (tmp_path / "v3" / cache_module.GENERATION_LOCK_FILE_NAME).exists()


def test_embedding_cache_prune_skips_a_generation_removed_concurrently(tmp_path, monkeypatch):
    from minimappr.training import embedding_cache as cache_module

    (tmp_path / "other-profile" / "ab").mkdir(parents=True)

    def already_pruned(generation_dir, idle_before):
        raise FileNotFoundError(generation_dir)

    monkeypatch.setattr(cache_module, "_prune_generation_if_idle", already_pruned)
    with EmbeddingCache(tmp_path, prep_version="v4") as cache:
        assert cache.prune_stale_generations() == 0


def test_synthetic_ambient_keys_name_seed_and_window_length():
    """Different seeds or window lengths make different waveforms: they must not share cache keys."""
    base = [key for key, _ in synthesize_ambient_windows(3, 4.0, seed=1)]
    assert base != [key for key, _ in synthesize_ambient_windows(3, 4.0, seed=2)]
    assert base != [key for key, _ in synthesize_ambient_windows(3, 2.0, seed=1)]
    assert base == [key for key, _ in synthesize_ambient_windows(3, 4.0, seed=1)]


# --------------------------------------------------------------------------- #
# per-class group split
# --------------------------------------------------------------------------- #
def test_static_quantization_reader_yields_every_embedding_frame_in_batches():
    from scripts.train_drone_head import FullDatasetCalibrationDataReader

    frames = np.arange(5 * 1024, dtype=np.float64).reshape(5, 1024)
    reader = FullDatasetCalibrationDataReader("embedding", frames, batch_size=2)

    batches = []
    while (item := reader.get_next()) is not None:
        assert set(item) == {"embedding"}
        batches.append(item["embedding"])

    assert [len(batch) for batch in batches] == [2, 2, 1]
    received = np.concatenate(batches)
    assert received.dtype == np.float32
    assert np.array_equal(received, frames.astype(np.float32))

    reader.rewind()
    assert np.array_equal(reader.get_next()["embedding"], frames[:2].astype(np.float32))


def test_quantized_model_quality_metrics_prioritize_decisions_over_single_prob_delta():
    from scripts.train_drone_head import quantized_model_quality_metrics

    labels = np.array([0, 1, 1])
    float_probs = np.array([[0.95, 0.05], [0.05, 0.95], [0.01, 0.99]], dtype=np.float32)
    # One softmax score moves by 0.45, but neither prediction nor accuracy changes.
    int8_probs = np.array([[0.51, 0.49], [0.49, 0.51], [0.46, 0.54]], dtype=np.float32)

    metrics = quantized_model_quality_metrics(float_probs, int8_probs, labels)

    assert metrics["max_probability_difference"] == pytest.approx(0.45)
    assert metrics["prediction_agreement"] == 1.0
    assert metrics["float_accuracy"] == 1.0
    assert metrics["int8_accuracy"] == 1.0
    assert metrics["accuracy_drop"] == 0.0


def test_empty_quantized_model_quality_metrics_allows_datasets_without_test_frames():
    from scripts.train_drone_head import empty_quantized_model_quality_metrics

    metrics = empty_quantized_model_quality_metrics()

    assert metrics["prediction_agreement"] == 1.0
    assert metrics["accuracy_drop"] == 0.0


def test_per_class_group_split_invariants():
    from scripts.train_drone_head import per_class_group_split

    labels = ["ambient", "drone", "coyote"]
    # Build frames: many groups per class; coyote has 4 groups.
    y = []
    groups = []
    train_only = []
    for li, name in enumerate(labels):
        n_groups = 4 if name == "coyote" else 20
        for g in range(n_groups):
            for _ in range(5):  # 5 frames/group
                y.append(li)
                groups.append(f"{name}-g{g}")
                train_only.append(False)
    # Add augmentation frames sharing a real coyote group + synthetic ambient.
    for _ in range(5):
        y.append(2)
        groups.append("coyote-g0")  # aug shares a real source group
        train_only.append(True)
    for _ in range(5):
        y.append(0)
        groups.append("synth:x")
        train_only.append(True)

    y = np.asarray(y)
    groups = np.asarray(groups, dtype=object)
    train_only = np.asarray(train_only, dtype=bool)

    is_tr, is_va, is_te = per_class_group_split(y, groups, train_only, labels, seed=1)

    # Folds are disjoint; every real frame is kept in exactly one fold.
    assert not (is_tr & is_va).any() and not (is_tr & is_te).any() and not (is_va & is_te).any()
    real = ~train_only
    assert (is_tr | is_va | is_te)[real].all()

    # No group's real frames straddle folds.
    for g in np.unique(groups):
        mask = (groups == g) & real
        if not mask.any():
            continue
        folds = (is_tr[mask].any(), is_va[mask].any(), is_te[mask].any())
        assert sum(folds) == 1, f"group {g} straddles folds"

    # Train-only frames never appear in val/test (kept only in train, or dropped).
    assert not is_va[train_only].any()
    assert not is_te[train_only].any()
    # Synthetic ambient group (pure train-only) stays in train.
    synth = groups == "synth:x"
    assert is_tr[synth].all()


def test_retained_train_frame_counts_include_only_frames_that_contribute_loss():
    from scripts.train_drone_head import retained_train_frame_counts

    labels = ["ambient", "drone", "coyote"]
    # Two real ambient frames and one synthetic ambient frame are retained. The
    # final coyote augmentation was dropped with its held-out source group.
    y = np.asarray([0, 0, 0, 1, 2, 2], dtype=np.int64)
    is_train = np.asarray([True, True, True, True, True, False], dtype=bool)

    assert retained_train_frame_counts(y, is_train, labels) == {
        "ambient": 3,
        "drone": 1,
        "coyote": 1,
    }


# --------------------------------------------------------------------------- #
# auto-balance
# --------------------------------------------------------------------------- #
def test_estimate_real_frame_weights_sums_durations():
    from minimappr.training.wav_dataset import WavExample
    from scripts.train_drone_head import estimate_real_frame_weights

    examples = [
        WavExample(Path("a.wav"), "drone", "g1", 0.0, 4.0, "wav"),
        WavExample(Path("b.wav"), "drone", "g2", 0.0, 4.0, "wav"),
        WavExample(Path("c.wav"), "coyote", "g3", 0.0, 2.0, "wav"),
        WavExample(Path("promoted.wav"), "ambient", "promoted:x", 0.0, 0.0, "promoted"),  # whole-file
    ]
    weights = estimate_real_frame_weights(examples, ["ambient", "drone", "coyote"], segment_seconds=4.0)
    assert weights["drone"] == pytest.approx(8.0)
    assert weights["coyote"] == pytest.approx(2.0)
    # duration_s == 0 (whole-file) falls back to segment_seconds.
    assert weights["ambient"] == pytest.approx(4.0)


def test_auto_balance_boosts_only_classes_below_ratio():
    from scripts.train_drone_head import compute_auto_balance_aug_copies

    weights = {"ambient": 6000.0, "drone": 10000.0, "coyote": 200.0}
    manual = {"coyote": 8}
    result = compute_auto_balance_aug_copies(weights, target_ratio=3.0, manual_per_label=manual, base_aug_copies=1)

    # drone is the reference class and ambient is already within ratio -> not
    # added to the result dict, so callers fall back to base_aug_copies (1).
    assert result.get("drone", 1) == 1
    assert result.get("ambient", 1) == 1
    # coyote: manual floor of 8 copies (200*9=1800) still short of target (10000/3=3333.3)
    # -> bumped up so 200*(1+copies) >= 3333.3  =>  copies >= 15.67 -> 16.
    assert result["coyote"] == 16


def test_auto_balance_never_lowers_manual_value():
    from scripts.train_drone_head import compute_auto_balance_aug_copies

    # Manual copies already exceed what the ratio requires -> left untouched.
    weights = {"ambient": 1000.0, "coyote": 900.0}
    result = compute_auto_balance_aug_copies(
        weights, target_ratio=3.0, manual_per_label={"coyote": 50}, base_aug_copies=1
    )
    assert result["coyote"] == 50


def test_auto_balance_disabled_at_zero_ratio():
    from scripts.train_drone_head import compute_auto_balance_aug_copies

    weights = {"ambient": 6000.0, "coyote": 10.0}
    manual = {"coyote": 8}
    result = compute_auto_balance_aug_copies(weights, target_ratio=0.0, manual_per_label=manual, base_aug_copies=1)
    assert result == manual  # untouched, pass-through


def test_auto_balance_skips_zero_weight_labels():
    from scripts.train_drone_head import compute_auto_balance_aug_copies

    weights = {"ambient": 6000.0, "coyote": 0.0}  # no coyote examples discovered at all
    result = compute_auto_balance_aug_copies(weights, target_ratio=3.0, manual_per_label={}, base_aug_copies=1)
    assert "coyote" not in result or result.get("coyote", 1) == 1  # nothing to multiply


def test_per_class_split_gives_coyote_val_and_test():
    from scripts.train_drone_head import per_class_group_split

    labels = ["ambient", "drone", "coyote"]
    y, groups, train_only = [], [], []
    for li, name in enumerate(labels):
        for g in range(6):
            y.append(li)
            groups.append(f"{name}-{g}")
            train_only.append(False)
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=object)
    train_only = np.asarray(train_only, dtype=bool)
    is_tr, is_va, is_te = per_class_group_split(y, groups, train_only, labels, seed=2)
    coy = y == 2
    # With 6 groups the coyote class should land >=1 group in both val and test.
    assert is_va[coy].any()
    assert is_te[coy].any()


def test_clip_stats_by_recording_mean_and_fraction_vote():
    from scripts.train_drone_head import _fraction_metrics, clip_stats_by_recording

    # Two clips: "a" = 1 hot frame of 4 (fraction 0.25), "b" = all-cold negatives.
    frame_scores = np.asarray([0.9, 0.1, 0.1, 0.1, 0.2, 0.2], dtype=np.float64)
    groups = np.asarray(["a", "a", "a", "a", "b", "b"], dtype=object)
    y_pos = np.asarray([1, 1, 1, 1, 0, 0])
    clip_means, clip_frames, clip_labels = clip_stats_by_recording(frame_scores, groups, y_pos)
    assert clip_means == pytest.approx([0.3, 0.2])
    assert list(clip_labels) == [1, 0]

    # At fraction floor 0.2 the hot clip is predicted positive; at 0.5 it is not.
    loose = _fraction_metrics(clip_frames, clip_labels, threshold=0.5, min_frame_fraction=0.2)
    assert loose["tp"] == 1 and loose["fp"] == 0
    strict = _fraction_metrics(clip_frames, clip_labels, threshold=0.5, min_frame_fraction=0.5)
    assert strict["tp"] == 0 and strict["fn"] == 1


def test_a_night_shared_by_two_labels_stays_in_one_fold():
    from scripts.train_drone_head import per_class_group_split

    y, groups = [], []
    for night in range(12):
        y += [0, 0, 2]
        groups += [f"promoted-night:{night}"] * 3
    for recording in range(6):
        y.append(2)
        groups.append(f"coyote-{recording}")
    y, groups = np.asarray(y), np.asarray(groups, dtype=object)
    for seed in range(20):
        folds = np.column_stack(per_class_group_split(y, groups, np.zeros(len(y), bool), ["ambient", "drone", "coyote"], seed))
        assert (folds.sum(axis=1) == 1).all() and folds[y == 2].any(axis=0).all()
        for group in np.unique(groups):
            assert folds[groups == group].any(axis=0).sum() == 1


def test_reviewed_clips_of_one_night_are_scored_as_separate_recordings():
    from scripts.train_drone_head import PlannedVariant, _recording_of

    def planned(name, origin):
        example = WavExample(Path(name), "ambient", "promoted-night:2026-12-11", 0.0, 0.0, origin)
        return PlannedVariant(example=example, label="ambient", group=example.group, variant="orig")

    assert _recording_of(planned("det-1.wav", "promoted")) != _recording_of(planned("det-2.wav", "promoted"))
    assert _recording_of(planned("a.wav", "wav")) == "promoted-night:2026-12-11"


@pytest.mark.parametrize("raw", ["coyote=16k", "coyotee=5", "coyote", "coyote=0", "coyote=-3"])
def test_a_mistyped_count_stops_the_run(raw):
    from scripts.train_drone_head import _parse_per_label

    with pytest.raises(ValueError):
        _parse_per_label(raw, ["ambient", "drone", "coyote"], minimum=1)
    assert _parse_per_label(" Coyote = 5, drone=2 ", ["ambient", "drone", "coyote"], minimum=1) == {"coyote": 5, "drone": 2}
