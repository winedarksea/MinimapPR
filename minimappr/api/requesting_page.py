"""For routers of cameras: whose request it is; see ``core/effectors/requesting_page``."""

from __future__ import annotations

from typing import Annotated

from fastapi import Header

from minimappr.core.effectors.requesting_page import UNNAMED_PROGRAM, requesting_page


async def remember_requesting_page(x_minimappr_page: Annotated[str | None, Header(max_length=64)] = None) -> None:
    # ``async``: a plain function runs in a thread, where setting it would be lost.
    requesting_page.set(x_minimappr_page or UNNAMED_PROGRAM)
