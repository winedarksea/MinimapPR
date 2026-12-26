"""Compact YAMNet embeddings: transport, persistence, expiry and similarity API."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.chaining import ChainedClassifier
from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.embedding_codec import (
    COMPACT_EMBEDDING_FEATURE_KEY,
    compact_embedding_from_wire,
    decode_compact_embedding,
    encode_compact_embedding,
    pop_compact_embedding,
    quantize_embedding,
    strip_compact_embeddings,
)
from minimappr.classifiers.routing import default_routing, parse_routing_document, routing_to_dict
from minimappr.cleanup_policy import CleanupPolicy
from minimappr.models import ClassificationResult, DetectionEvent
from minimappr.sidecar_classifier_helper import _json_safe_features
from minimappr.storage.db import Storage

EMBEDDING_DIM = 1024
MODEL_ID = "yamnet/1"
PREP_VERSION = "prep-test"


def _non_negative_embedding(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).gamma(0.5, 1.0, EMBEDDING_DIM).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── codec ──────────────────────────────────────────────────────────────────


def test_codec_round_trip_preserves_cosine_and_is_json_safe() -> None:
    vector = _non_negative_embedding(1)
    payload = encode_compact_embedding(vector, MODEL_ID, PREP_VERSION)
    wire = json.loads(json.dumps(payload))
    decoded = decode_compact_embedding(wire)
    assert decoded.dtype == np.float32
    assert np.linalg.norm(decoded) == pytest.approx(1.0, abs=1e-5)
    assert 1.0 - _cosine(decoded, vector) < 1e-3
    assert wire["model"] == MODEL_ID and wire["prep"] == PREP_VERSION and wire["dim"] == EMBEDDING_DIM
    assert len(json.dumps(payload)) < 1600


def test_codec_rejects_signed_embeddings_and_malformed_payloads() -> None:
    with pytest.raises(ValueError):
        encode_compact_embedding(np.array([0.5, -0.5], dtype=np.float32), MODEL_ID, PREP_VERSION)
    payload = encode_compact_embedding(_non_negative_embedding(2), MODEL_ID, PREP_VERSION)
    with pytest.raises(ValueError):
        compact_embedding_from_wire({**payload, "dim": 10})
    with pytest.raises(ValueError):
        compact_embedding_from_wire({k: v for k, v in payload.items() if k != "b64"})


def test_pop_compact_embedding_removes_every_namespaced_copy_and_prefers_primary() -> None:
    primary = encode_compact_embedding(_non_negative_embedding(3), MODEL_ID, "primary")
    member = encode_compact_embedding(_non_negative_embedding(4), MODEL_ID, "member")
    features = {"model": "yamnet", "yamnet:embedding_compact": member, COMPACT_EMBEDDING_FEATURE_KEY: primary}
    popped = pop_compact_embedding(features)
    assert popped is not None and popped.prep_version == "primary"
    assert features == {"model": "yamnet"}
    assert pop_compact_embedding({"model": "yamnet"}) is None


# ── classifier strip points ────────────────────────────────────────────────


class _EmbeddingEmittingClassifier(AudioClassifier):
    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        del samples, sample_rate_hz
        clip = _non_negative_embedding(5)
        return ClassificationResult(
            label="bird",
            confidence=0.9,
            scores={"bird": 0.9},
            features={
                "embedding": clip,
                "embedding_frames": clip[None, :],
                "embedding_model": MODEL_ID,
                COMPACT_EMBEDDING_FEATURE_KEY: encode_compact_embedding(clip, MODEL_ID, PREP_VERSION),
            },
        )


def _assert_compact_survives_and_raw_is_stripped(features: dict, compact_key: str) -> None:
    assert compact_key in features
    json.dumps(features)  # nothing non-serialisable left behind
    assert not any(key.endswith(("embedding", "embedding_frames")) for key in features)


def test_compact_key_survives_chained_composite_and_helper_while_raw_arrays_are_stripped() -> None:
    samples = np.zeros(16_000, dtype=np.float32)
    composite = CompositeClassifier(
        [
            CompositeMember("primary", ChainedClassifier(_EmbeddingEmittingClassifier())),
            CompositeMember("yamnet", _EmbeddingEmittingClassifier()),
        ]
    )
    features = composite.classify(samples, 16_000).features
    _assert_compact_survives_and_raw_is_stripped(features, COMPACT_EMBEDDING_FEATURE_KEY)
    assert "yamnet:embedding_compact" in features
    assert set(_json_safe_features(features)) == set(features)


# ── routing ────────────────────────────────────────────────────────────────


def test_routing_round_trip_keeps_compact_embedding_and_default_enables_it_for_yamnet() -> None:
    routing = default_routing()
    assert routing.classifiers["yamnet"].compact_embedding is True
    assert routing.classifiers["birdnet"].compact_embedding is False
    serialized = routing_to_dict(routing)
    assert serialized["classifiers"]["yamnet"]["compact_embedding"] is True
    assert "compact_embedding" not in serialized["classifiers"]["birdnet"]
    reparsed = parse_routing_document(serialized, source="round-trip")
    assert reparsed.classifiers["yamnet"].compact_embedding is True


# ── storage ────────────────────────────────────────────────────────────────


def _detection(detection_id: str, *, label: str = "house sparrow", timestamp_ns: int = 1_000) -> DetectionEvent:
    return DetectionEvent(
        id=detection_id,
        timestamp_ns=timestamp_ns,
        position_m=(0.0, 0.0, 0.0),
        confidence=0.5,
        gdop=1.5,
        label=label,
        label_category="wildlife",
        label_confidence=0.8,
        reference_sensor="node-a:ch0",
        feature_summary={"winner_member": "yamnet"},
    )


async def _insert_with_embedding(
    storage: Storage,
    snippet_dir: Path,
    detection_id: str,
    vector: np.ndarray,
    *,
    label: str = "house sparrow",
    prep_version: str = PREP_VERSION,
    timestamp_ns: int = 1_000,
    snippet_expires_ns: int | None = None,
) -> Path:
    snippet_path = snippet_dir / f"{detection_id}.wav"
    snippet_path.write_bytes(b"wav")
    await storage.insert_detection(
        _detection(detection_id, label=label, timestamp_ns=timestamp_ns),
        snippet_path=str(snippet_path),
        snippet_expires_ns=snippet_expires_ns,
        retention_tier="short",
    )
    await storage.upsert_detection_embedding(
        detection_id=detection_id,
        embedding=quantize_embedding(vector, MODEL_ID, prep_version),
        modality="localized",
        created_ns=timestamp_ns,
    )
    return snippet_path


@pytest.mark.asyncio
async def test_embedding_expires_with_snippet_and_cascades_with_detection(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "emb.db")
    await storage.initialize()
    try:
        await _insert_with_embedding(storage, tmp_path, "det-expiring", _non_negative_embedding(1), snippet_expires_ns=10)
        await _insert_with_embedding(storage, tmp_path, "det-policy", _non_negative_embedding(2), timestamp_ns=1)
        # Young enough that the policy pass below keeps it.
        await _insert_with_embedding(
            storage, tmp_path, "det-deleted", _non_negative_embedding(3), timestamp_ns=10 * 1_000_000_000
        )

        assert await storage.cleanup_expired_snippets(now_ns=100) == 1
        assert await storage.get_detection_embedding("det-expiring") is None

        policy = CleanupPolicy.from_dict(
            {"version": 1}, default_snippet_max_age_seconds=1, default_artifact_max_age_seconds=1
        )
        await storage.cleanup_policy_managed_files(now_ns=2 * 1_000_000_000, policy=policy)
        assert await storage.get_detection_embedding("det-policy") is None

        assert await storage.get_detection_embedding("det-deleted") is not None
        db = storage._require_db()
        await db.execute("DELETE FROM detections WHERE id = ?", ("det-deleted",))
        await db.commit()
        assert await storage.get_detection_embedding("det-deleted") is None
    finally:
        await storage.close()


# ── assembly ───────────────────────────────────────────────────────────────


async def _assemble_once(
    tmp_path: Path,
    storage: Storage,
    monkeypatch,
    *,
    snippet_retention_seconds: float,
    with_compact_embedding: bool = True,
    existing_detection: dict | None = None,
    label: str = "house sparrow",
    label_confidence: float = 0.9,
):
    from minimappr.audio_processing.chain import NodePreprocessorFactory
    from minimappr.config import Settings
    from minimappr.core import assembly as assembly_module
    from minimappr.core.assembly import DetectionAssembler
    from minimappr.core.assembly_track_resolution import TrackResolution
    from minimappr.core.geo import LocalCoordinateFrame
    from minimappr.core.node_registry import NodeRegistry
    from minimappr.core.retention import RetentionPolicy
    from minimappr.core.zones import ZoneMatcher
    from minimappr.models import GeoPoint, TimeQuality

    async def _no_track(**_kwargs):
        return TrackResolution(track=None)

    monkeypatch.setattr(assembly_module, "resolve_detection_track", _no_track)
    snippet_dir = tmp_path / "snippets"
    snippet_dir.mkdir(exist_ok=True)
    assembler = DetectionAssembler(
        storage=storage,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
        registry=NodeRegistry(),
        preprocessor_factory=NodePreprocessorFactory(Settings(db_path=tmp_path / "unused.db")),
        retention_policy=RetentionPolicy(permanent_labels=set(), security_long_confidence=0.99),
        snippet_dir=snippet_dir,
        snippet_retention_seconds=snippet_retention_seconds,
        event_stale_seconds=30.0,
    )
    compact = encode_compact_embedding(_non_negative_embedding(9), MODEL_ID, PREP_VERSION)
    signal = np.full(1600, 0.05, dtype=np.float32)
    return await assembler.assemble(
        localization_position_m=(1.0, 2.0, 0.0),
        localization_confidence=0.7,
        localization_gdop=1.2,
        localization_position_covariance_m2=None,
        localization_range_observability=None,
        localization_residual_rms_seconds=None,
        localization_range_projection_mode=None,
        reference_sensor="node-a:ch0",
        tdoa_s={},
        selected_sensor_ids=["node-a:ch0"],
        reference_signal=signal,
        capability_tier="full_3d",
        localization_method="gcc_phat",
        environment={},
        classification_label=label,
        classification_confidence=label_confidence,
        classification_scores={label: label_confidence},
        classification_features={
            "winner_member": "yamnet",
            **({COMPACT_EMBEDDING_FEATURE_KEY: compact} if with_compact_embedding else {}),
            "classification_audio_modality": "omni",
        },
        classification_path="omni",
        omni_confidence=0.9,
        beamformed_classification_confidence=None,
        beamformed_classification_label=None,
        beamforming_error=None,
        classification_signal=signal,
        label_category="wildlife",
        iff_category="unknown",
        label_id=None,
        report_window_start_ns=None,
        report_window_end_ns=None,
        reporting_modality="localized",
        branch_evidence=None,
        event_time_ns=5_000,
        source_type="raw_sensor",
        time_quality=TimeQuality.GPS_LOCKED,
        source_observation_ids=[],
        sample_rate_hz=16_000,
        tracker=None,
        storage_batch_ctx=_null_batch,
        existing_detection=existing_detection,
        persist_mode="insert" if existing_detection is None else "update",
    )


@contextlib.asynccontextmanager
async def _null_batch():
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("snippet_retention_seconds,expects_embedding", [(3600.0, True), (0.0, False)])
async def test_assembly_strips_compact_embedding_and_stores_it_only_with_a_kept_snippet(
    tmp_path: Path, monkeypatch, snippet_retention_seconds: float, expects_embedding: bool
) -> None:
    storage = Storage(tmp_path / "assembly.db")
    await storage.initialize()
    try:
        result = await _assemble_once(
            tmp_path, storage, monkeypatch, snippet_retention_seconds=snippet_retention_seconds
        )
        detection = result.detection
        assert COMPACT_EMBEDDING_FEATURE_KEY not in detection.feature_summary
        assert "embedding_compact" not in json.dumps(detection.model_dump(mode="json"))
        stored = await storage.get_detection(detection.id)
        assert "embedding_compact" not in json.dumps(stored)
        assert (detection.snippet_path is not None) is expects_embedding
        embedding = await storage.get_detection_embedding(detection.id)
        assert (embedding is not None) is expects_embedding
        if embedding is not None:
            assert embedding.modality == "omni"
            assert embedding.embedding.prep_version == PREP_VERSION
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_snippet_upgrade_without_embedding_clears_the_previous_vector(tmp_path: Path, monkeypatch) -> None:
    storage = Storage(tmp_path / "upgrade.db")
    await storage.initialize()
    try:
        first = await _assemble_once(tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0)
        assert await storage.get_detection_embedding(first.detection.id) is not None
        existing = await storage.get_detection(first.detection.id)
        upgraded = await _assemble_once(
            tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0,
            with_compact_embedding=False, existing_detection=existing,
        )
        assert upgraded.detection.id == first.detection.id
        assert upgraded.detection.snippet_path is not None
        assert await storage.get_detection_embedding(first.detection.id) is None
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("earlier_label", "label", "keeps_earlier_audio"),
    [("house sparrow", "Silence", False), ("house sparrow", "Hiss", True), ("Silence", "Silence", True)],
)
async def test_a_row_relabelled_to_a_non_event_leaves_no_audio_behind(
    tmp_path: Path, monkeypatch, earlier_label: str, label: str, keeps_earlier_audio: bool
) -> None:
    storage = Storage(tmp_path / "relabel.db")
    await storage.initialize()
    try:
        first = await _assemble_once(tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0)
        snippet_file = Path(first.detection.snippet_path)
        existing = {**await storage.get_detection(first.detection.id), "label": earlier_label}
        await _assemble_once(
            tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0,
            existing_detection=existing, label=label, label_confidence=0.1,
        )
        row = await storage.get_detection(first.detection.id)
        assert row["label"] == label
        assert snippet_file.exists() is (row["snippet_path"] is not None) is keeps_earlier_audio
        embedding = await storage.get_detection_embedding(first.detection.id)
        assert (embedding is not None) is keeps_earlier_audio
    finally:
        await storage.close()


def test_strip_compact_embeddings_removes_primary_and_member_keys() -> None:
    features = {COMPACT_EMBEDDING_FEATURE_KEY: {}, "yamnet:embedding_compact": {}, "winner_member": "yamnet"}
    strip_compact_embeddings(features)
    assert features == {"winner_member": "yamnet"}


# ── similarity API ─────────────────────────────────────────────────────────


def _seed_similarity_rows(db_path: Path, snippet_dir: Path) -> None:
    base = _non_negative_embedding(100)
    rng = np.random.default_rng(7)
    # Recent rows, so startup retention passes keep their snippets (and embeddings).
    now_ns = time.time_ns()

    async def _seed() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            await _insert_with_embedding(storage, snippet_dir, "det-query", base, timestamp_ns=now_ns + 10)
            await _insert_with_embedding(
                storage, snippet_dir, "det-near", base + rng.gamma(0.5, 0.05, EMBEDDING_DIM), timestamp_ns=now_ns + 11
            )
            await _insert_with_embedding(
                storage, snippet_dir, "det-mid", base + rng.gamma(0.5, 0.6, EMBEDDING_DIM),
                label="crow", timestamp_ns=now_ns + 12,
            )
            await _insert_with_embedding(storage, snippet_dir, "det-far", _non_negative_embedding(200), timestamp_ns=now_ns + 13)
            # Identical vector but a different preprocessing: never comparable.
            await _insert_with_embedding(
                storage, snippet_dir, "det-other-prep", base, prep_version="other", timestamp_ns=now_ns + 14
            )
            await storage.insert_detection(
                _detection("det-no-embedding", timestamp_ns=now_ns), snippet_path=None, snippet_expires_ns=None
            )
        finally:
            await storage.close()

    asyncio.run(_seed())


def _configure_env(monkeypatch, tmp_path: Path) -> Path:
    db_path = tmp_path / "similar.db"
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(db_path))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    # Keep startup cleanup from expiring the seeded snippets.
    monkeypatch.setenv("MINIMAPPR_SNIPPET_RETENTION_SECONDS", "0")
    return db_path


def test_similar_endpoint_orders_by_similarity_filters_and_404s(monkeypatch, tmp_path: Path) -> None:
    from minimappr.main import app

    db_path = _configure_env(monkeypatch, tmp_path)
    snippet_dir = tmp_path / "snippets"
    snippet_dir.mkdir()
    _seed_similarity_rows(db_path, snippet_dir)

    with TestClient(app) as client:
        response = client.get("/api/v1/detections/det-query/similar")
        assert response.status_code == 200
        matches = response.json()
        ids = [match["detection"]["id"] for match in matches]
        assert ids == ["det-near", "det-mid", "det-far"]
        similarities = [match["similarity"] for match in matches]
        assert similarities == sorted(similarities, reverse=True)

        assert [m["detection"]["id"] for m in client.get(
            "/api/v1/detections/det-query/similar", params={"label": "crow"}
        ).json()] == ["det-mid"]
        assert [m["detection"]["id"] for m in client.get(
            "/api/v1/detections/det-query/similar", params={"limit": 1}
        ).json()] == ["det-near"]
        floor = (similarities[0] + similarities[1]) / 2
        assert [m["detection"]["id"] for m in client.get(
            "/api/v1/detections/det-query/similar", params={"min_similarity": floor}
        ).json()] == ["det-near"]
        assert client.get(
            "/api/v1/detections/det-query/similar", params={"modality": "omni"}
        ).json() == []

        assert client.get("/api/v1/detections/det-no-embedding/similar").status_code == 404
        assert client.get("/api/v1/detections/missing/similar").status_code == 404


@pytest.mark.asyncio
async def test_similarity_index_reference_mean_centring_and_cache_invalidation(tmp_path: Path) -> None:
    from minimappr.core.embedding_similarity import DetectionEmbeddingSimilarityIndex

    storage = Storage(tmp_path / "index.db")
    await storage.initialize()
    try:
        shared = _non_negative_embedding(50) * 5.0
        query = shared + _non_negative_embedding(51)
        near = shared + _non_negative_embedding(51) * 0.9 + _non_negative_embedding(52) * 0.1
        far = shared + _non_negative_embedding(53)
        for detection_id, vector, timestamp_ns in (("q", query, 1), ("near", near, 2), ("far", far, 3)):
            await _insert_with_embedding(storage, tmp_path, detection_id, vector, timestamp_ns=timestamp_ns)
        query_embedding = (await storage.get_detection_embedding("q")).embedding

        plain = DetectionEmbeddingSimilarityIndex()
        centred = DetectionEmbeddingSimilarityIndex(
            reference_means={(MODEL_ID, PREP_VERSION): shared / np.linalg.norm(query)}
        )
        plain_ranked = await plain.rank_similar(storage, query_detection_id="q", query_embedding=query_embedding)
        centred_ranked = await centred.rank_similar(storage, query_detection_id="q", query_embedding=query_embedding)
        assert [c.detection_id for c in plain_ranked] == ["near", "far"]
        assert [c.detection_id for c in centred_ranked] == ["near", "far"]
        # The shared component crowds plain cosines together; centring spreads them.
        plain_gap = plain_ranked[0].similarity - plain_ranked[1].similarity
        centred_gap = centred_ranked[0].similarity - centred_ranked[1].similarity
        assert centred_gap > plain_gap

        # A new row invalidates the cached matrix.
        await _insert_with_embedding(storage, tmp_path, "twin", query, timestamp_ns=4)
        refreshed = await plain.rank_similar(storage, query_detection_id="q", query_embedding=query_embedding)
        assert refreshed[0].detection_id == "twin"

        # Replacing an older row keeps row count and max timestamp unchanged;
        # the warm matrix must still see the new vector.
        await storage.upsert_detection_embedding(
            detection_id="near",
            embedding=quantize_embedding(far, MODEL_ID, PREP_VERSION),
            modality="localized",
            created_ns=2,
        )
        replaced = await plain.rank_similar(storage, query_detection_id="q", query_embedding=query_embedding)
        fresh = await DetectionEmbeddingSimilarityIndex().rank_similar(
            storage, query_detection_id="q", query_embedding=query_embedding
        )
        assert [(c.detection_id, c.similarity) for c in replaced] == [(c.detection_id, c.similarity) for c in fresh]
    finally:
        await storage.close()
