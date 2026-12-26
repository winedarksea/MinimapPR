"""Memory figures of this process in the diagnostics endpoint."""

from __future__ import annotations

import sys

import pytest

from minimappr.core import system_info
from minimappr.core.process_memory import (
    parse_process_status,
    read_process_memory,
    sum_anonymous_executable_bytes,
)

MEBIBYTE = 1024 * 1024

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


def test_only_unnamed_executable_regions_count_as_generated_code() -> None:
    memory_maps = (
        b"1000-3000 r-xp 00000000 00:00 0 \n"
        b"4000-5000 rwxp 00000000 00:00 0 [anon:jit]\n"
        b"6000-9000 rw-p 00000000 00:00 0 \n"
        b"a000-f000 r-xp 00000000 08:01 42 /usr/lib/libc with space.so\n"
        b"f000-10000 r-xp 00000000 00:00 0 [vdso]\n"
    )
    assert sum_anonymous_executable_bytes(memory_maps) == 0x2000 + 0x1000


def test_status_figures_are_bytes() -> None:
    status = "Name:\tpython\nVmRSS:\t    2048 kB\nRssAnon:\t 1024 kB\nVmSwap:\t       0 kB\n"
    assert parse_process_status(status) == {
        "resident_bytes": 2048 * 1024,
        "resident_anonymous_bytes": 1024 * 1024,
        "swapped_bytes": 0,
    }


@linux_only
def test_diagnostics_include_current_memory() -> None:
    memory = system_info.collect()["process"]["memory"]
    assert memory["resident_bytes"] >= memory["resident_anonymous_bytes"] > 0
    assert memory["anonymous_executable_mapped_bytes"] >= 0


@linux_only
def test_generated_code_is_visible_as_soon_as_it_is_mapped() -> None:
    import mmap

    before = read_process_memory()["anonymous_executable_mapped_bytes"]
    try:
        region = mmap.mmap(
            -1,
            64 * MEBIBYTE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_EXEC,
        )
    except PermissionError:
        pytest.skip("this system forbids executable anonymous memory")
    try:
        assert read_process_memory()["anonymous_executable_mapped_bytes"] - before == 64 * MEBIBYTE
    finally:
        region.close()
