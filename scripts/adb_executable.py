"""Where ``adb`` is (standard library only): the ``ADB`` variable, else PATH."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping

ADB_ENVIRONMENT_VARIABLE = "ADB"


def find_adb_executable(environment: Mapping[str, str] = os.environ) -> str:
    """A set ``ADB`` that names no program is an error, not a reason to use another adb."""
    configured = environment.get(ADB_ENVIRONMENT_VARIABLE)
    wanted = os.path.expanduser(configured) if configured else "adb"
    executable = shutil.which(wanted, path=environment.get("PATH"))
    if executable is None:
        if configured:
            raise FileNotFoundError(f"{ADB_ENVIRONMENT_VARIABLE}={configured!r} is not an executable program")
        raise FileNotFoundError(f"adb not found: put it on PATH or set {ADB_ENVIRONMENT_VARIABLE} to its path")
    return executable
