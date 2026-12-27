"""Which open page sent the request that is being handled.

Two people are told apart by it. It is not a proof of who they are, and nothing is allowed because of it.
"""

from __future__ import annotations

from contextvars import ContextVar

# A request without a page id: another program, or a page from before pages had one.
UNNAMED_PROGRAM = ""

# None: no request at all, so a rule or the server itself.
requesting_page: ContextVar[str | None] = ContextVar("requesting_page", default=None)
