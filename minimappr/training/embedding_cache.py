"""YAMNet embedding computation + on-disk cache for the drone-head trainer.

:class:`YamnetEmbedder` loads tfhub YAMNet once and turns waveforms into
``[n_frames, 1024]`` embeddings, applying the *identical* runtime conditioning
(:func:`prepare_waveform_for_yamnet`) so train and serve see the same input.

:class:`EmbeddingCache` memoizes embeddings to ``.npy`` files keyed by content
hash + preprocessing version + segment + variant, so re-running the trainer
(warm cache) skips the expensive YAMNet forward pass. Augmented variants are
cached too — they are deterministic per seed, and the forward pass is the cost
being avoided.

Layout: ``<cache_dir>/<prep_version>/<key[:2]>/<key>.npy``. Any change to the
preprocessing version or YAMNet profile fingerprint orphans every entry, so each
generation lives in its own directory and superseded generations are pruned on
open (a stale generation once grew to 10 GB / 500k files that could never hit).
The two-char shard keeps directories small enough for fast listing.

Two trainers can share one ``cache_dir`` with different generations (e.g. two
audio-processing profiles), so a sibling generation is only pruned when it is
provably idle: every open cache holds a shared ``flock`` on its generation's
lock file (released by the OS when the process exits, so a crash never pins a
generation), and the pruner must win an exclusive non-blocking lock first.
A trainer running code that predates the lock takes no lock at all, so a
generation is also left alone until nothing in it was modified for
``stale_generation_min_idle_seconds`` (the lock alone would let it be deleted
under that trainer).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

from minimappr.classifiers.yamnet import (
    YAMNET_PREPROCESS_VERSION,
    prepare_waveform_for_yamnet,
)
from minimappr.classifiers.yamnet_model import load_bundled_yamnet_model
from minimappr.audio_processing.profiles import AudioProcessingProfile
from minimappr.training.shared_file_lock import lock_shared, try_lock_exclusive

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
EMBEDDING_DIM = 1024
# Chunk long waveforms so a single YAMNet forward never holds an unbounded
# spectrogram in memory. ~60 s at 16 kHz.
_CHUNK_SAMPLES = 60 * SAMPLE_RATE
# YAMNet's patch grid: 0.96 s of 25 ms spectrogram frames, a new patch every 0.48 s.
_PATCH_SAMPLES = 15_600
_PATCH_HOP_SAMPLES = 7_680
# Room for the end of a clip's last patch, so no patch of it reaches the next clip.
_PATCH_OVERHANG_HOPS = 2
GENERATION_LOCK_FILE_NAME = ".generation.lock"
# A trainer from before the lock writes entries continuously; one idle this long is finished.
DEFAULT_STALE_GENERATION_MIN_IDLE_SECONDS = 6 * 3600.0


class YamnetEmbedder:
    """Wraps bundled YAMNet embedding extraction with runtime-parity preprocessing."""

    def __init__(self, preprocess_profile: AudioProcessingProfile | None = None) -> None:
        self._model = load_bundled_yamnet_model()
        self._preprocess_profile = preprocess_profile

    def embed(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        """Return ``[n_frames, 1024]`` float32 embeddings for ``waveform``."""
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if sample_rate != SAMPLE_RATE and waveform.size:
            waveform = resample_poly(waveform, up=SAMPLE_RATE, down=sample_rate).astype(np.float32)
        waveform = prepare_waveform_for_yamnet(
            waveform, preprocess_profile=self._preprocess_profile
        )
        if waveform.size == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, waveform.size, _CHUNK_SAMPLES):
            chunk = waveform[start : start + _CHUNK_SAMPLES]
            _, embeddings, _ = self._model(chunk)
            chunks.append(np.asarray(embeddings.numpy(), dtype=np.float32))
        if not chunks:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        return np.concatenate(chunks, axis=0)


    def embed_many(self, waveforms: list[np.ndarray]) -> list[np.ndarray]:
        """:meth:`embed` for several short 16 kHz clips in one model call, about three times faster.

        Each clip starts on the patch grid, so its patches hold only its own samples and the zeros
        YAMNet would pad it with. Results match :meth:`embed` to rounding error.
        """
        prepared = [
            prepare_waveform_for_yamnet(
                np.asarray(waveform, dtype=np.float32).reshape(-1), preprocess_profile=self._preprocess_profile
            )
            for waveform in waveforms
        ]
        if any(samples.size == 0 for samples in prepared):
            raise ValueError("embed_many needs clips that hold audio")
        patch_counts = [
            1 + int(np.ceil(max(0, samples.size - _PATCH_SAMPLES) / _PATCH_HOP_SAMPLES)) for samples in prepared
        ]
        first_patches = np.cumsum([0] + [count + _PATCH_OVERHANG_HOPS for count in patch_counts])
        joined = np.zeros(int(first_patches[-1]) * _PATCH_HOP_SAMPLES + _PATCH_SAMPLES, dtype=np.float32)
        for samples, first in zip(prepared, first_patches):
            joined[first * _PATCH_HOP_SAMPLES : first * _PATCH_HOP_SAMPLES + samples.size] = samples
        embeddings = np.asarray(self._model(joined)[1].numpy(), dtype=np.float32)
        return [embeddings[first : first + count] for first, count in zip(first_patches, patch_counts)]


def file_content_hash(path: Path) -> str:
    """Return the first 16 hex chars of the sha256 of file bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


class EmbeddingCache:
    """Content-addressed ``.npy`` embedding cache with atomic writes."""

    def __init__(
        self,
        cache_dir: Path,
        prep_version: str = YAMNET_PREPROCESS_VERSION,
        *,
        prune_stale_generations: bool = True,
        stale_generation_min_idle_seconds: float = DEFAULT_STALE_GENERATION_MIN_IDLE_SECONDS,
    ) -> None:
        self._cache_root = Path(cache_dir)
        self._prep_version = prep_version
        self._generation_dir = self._cache_root / prep_version
        self._generation_dir.mkdir(parents=True, exist_ok=True)
        self._stale_generation_min_idle_seconds = stale_generation_min_idle_seconds
        self._generation_lock_fd: int | None = _acquire_shared_generation_lock(self._generation_dir)
        self.hits = 0
        self.misses = 0
        if prune_stale_generations:
            self.prune_stale_generations()

    def close(self) -> None:
        """Release this cache's hold on its generation (also released at process exit)."""
        if self._generation_lock_fd is not None:
            os.close(self._generation_lock_fd)
            self._generation_lock_fd = None

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def prune_stale_generations(self) -> int:
        """Delete cache entries no current key can reach and no other trainer uses; return bytes freed.

        Removes idle sibling generation directories and idle legacy flat ``*.npy``
        files written before the per-generation layout existed (see the module
        docstring for "idle"). Only ``.npy`` files and directories that contain
        them are touched, so a mistyped ``cache_dir`` pointing at unrelated data
        is left alone.
        """
        freed_bytes = 0
        idle_before = time.time() - self._stale_generation_min_idle_seconds
        for entry in self._cache_root.iterdir():
            if entry == self._generation_dir:
                continue
            try:
                if entry.is_file() and entry.suffix in (".npy", ".tmp"):
                    stat = entry.stat()
                    if stat.st_mtime < idle_before:
                        freed_bytes += stat.st_size
                        entry.unlink(missing_ok=True)
                elif entry.is_dir() and _looks_like_cache_generation(entry):
                    freed_bytes += _prune_generation_if_idle(entry, idle_before)
            except FileNotFoundError:
                # Another trainer's pruner removed it first: nothing left to prune.
                continue
        if freed_bytes:
            logger.info("Embedding cache: pruned %.1f MB of stale entries", freed_bytes / 1e6)
        return freed_bytes

    def make_key(
        self,
        content_hash: str,
        *,
        offset_ms: int = 0,
        dur_ms: int = 0,
        variant: str = "orig",
    ) -> str:
        """Build the cache key for a segment/variant of a content-hashed source."""
        return f"{content_hash}-{self._prep_version}-{offset_ms}-{dur_ms}-{variant}"

    def get_or_compute(self, key: str, fn: Callable[[], np.ndarray]) -> np.ndarray:
        """Return cached embeddings for ``key`` or compute + persist them."""
        path = self._generation_dir / key[:2] / f"{key}.npy"
        if path.exists():
            try:
                arr = np.load(path)
                self.hits += 1
                return np.asarray(arr, dtype=np.float32)
            except (OSError, ValueError) as exc:
                logger.warning("Corrupt cache entry %s (%s); recomputing", path, exc)
        arr = np.asarray(fn(), dtype=np.float32)
        self.misses += 1
        self._atomic_save(path, arr)
        return arr

    def _atomic_save(self, path: Path, arr: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            with tmp.open("wb") as f:
                np.save(f, arr)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def _looks_like_cache_generation(directory: Path) -> bool:
    """True if ``directory`` holds only cache shards / ``.npy`` entries (and its lock file)."""
    return all(
        (child.is_dir() and len(child.name) == 2)
        or child.suffix in (".npy", ".tmp")
        or child.name == GENERATION_LOCK_FILE_NAME
        for child in directory.iterdir()
    )


def _acquire_shared_generation_lock(generation_dir: Path) -> int:
    """Hold a shared lock on the generation's lock file; returns the fd keeping it.

    A pruner may hold the exclusive lock while deleting this generation: after the
    blocking wait, re-check that the path still names the locked inode and retry
    on the recreated file otherwise, so the hold is never on an unlinked file.
    """
    lock_path = generation_dir / GENERATION_LOCK_FILE_NAME
    while True:
        generation_dir.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except FileNotFoundError:
            continue  # a pruner removed the directory after our mkdir: recreate it
        lock_shared(fd)
        try:
            if os.stat(lock_path).st_ino == os.fstat(fd).st_ino:
                return fd
        except FileNotFoundError:
            pass
        os.close(fd)


def _prune_generation_if_idle(generation_dir: Path, idle_before: float) -> int:
    # Created when absent (pre-lock generations) so a trainer opening this generation mid-prune
    # blocks on it, then sees the inode replaced and re-creates its generation cleanly.
    lock_fd = os.open(generation_dir / GENERATION_LOCK_FILE_NAME, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try_lock_exclusive(lock_fd)
    except BlockingIOError:
        os.close(lock_fd)
        logger.info("Embedding-cache generation %s is open in another trainer; not pruned", generation_dir.name)
        return 0
    try:
        entry_files = [f for f in generation_dir.rglob("*") if f.is_file() and f.name != GENERATION_LOCK_FILE_NAME]
        if any(f.stat().st_mtime >= idle_before for f in entry_files):
            logger.info("Embedding-cache generation %s was written recently; not pruned", generation_dir.name)
            return 0
        freed_bytes = sum(f.stat().st_size for f in entry_files)
        shutil.rmtree(generation_dir, ignore_errors=True)
        logger.info("Pruned stale embedding-cache generation %s", generation_dir.name)
        return freed_bytes
    finally:
        os.close(lock_fd)
        if os.name == "nt":
            _remove_emptied_generation(generation_dir)


def _remove_emptied_generation(generation_dir: Path) -> None:
    """Finish a prune on Windows, where our own open lock file blocked ``rmtree``.

    Safe after releasing the lock: Windows refuses to delete the lock file while
    another trainer has it open, and ``rmdir`` only removes an empty directory.
    """
    if any(entry.name != GENERATION_LOCK_FILE_NAME for entry in generation_dir.iterdir()):
        return
    with contextlib.suppress(OSError):
        (generation_dir / GENERATION_LOCK_FILE_NAME).unlink()
        generation_dir.rmdir()


__all__ = ["YamnetEmbedder", "EmbeddingCache", "file_content_hash", "EMBEDDING_DIM"]
