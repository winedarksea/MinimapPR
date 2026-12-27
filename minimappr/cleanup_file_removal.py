"""Deletes whole files and directories for a full cleanup; ``dry_run`` only counts."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

_KNOWN_RUNTIME_CACHE_PATHS: tuple[Path, ...] = (
    Path("data/yamnet_class_map.csv"),
)


async def remove_known_runtime_cache_paths(*, dry_run: bool) -> list[dict[str, Any]]:
    return list(
        await asyncio.gather(
            *[
                remove_path_async(path, dry_run=dry_run)
                for path in _KNOWN_RUNTIME_CACHE_PATHS
            ]
        )
    )


async def remove_tree_async(path: Path, *, dry_run: bool) -> dict[str, Any]:
    return await asyncio.to_thread(_remove_tree, path, dry_run=dry_run)


async def remove_path_async(path: Path, *, dry_run: bool) -> dict[str, Any]:
    return await asyncio.to_thread(_remove_path, path, dry_run=dry_run)


def _remove_tree(path: Path, *, dry_run: bool) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "removed": False, "file_count": 0}
    file_count = sum(1 for child in path.rglob("*") if child.is_file())
    if not dry_run:
        shutil.rmtree(path)
    return {"path": str(path), "removed": True, "file_count": file_count}


def _remove_path(path: Path, *, dry_run: bool) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "removed": False, "kind": "missing"}
    if path.is_dir():
        file_count = sum(1 for child in path.rglob("*") if child.is_file())
        if not dry_run:
            shutil.rmtree(path)
        return {"path": str(path), "removed": True, "kind": "directory", "file_count": file_count}
    if not dry_run:
        path.unlink(missing_ok=True)
    return {"path": str(path), "removed": True, "kind": "file"}
