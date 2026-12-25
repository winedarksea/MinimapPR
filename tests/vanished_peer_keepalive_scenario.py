"""Subprocess body for the vanished-peer tests in test_tcp_keepalive.py.

Runs under ``unshare -rn``: inside a private network namespace an unprivileged
process may drop a socket without telling its peer (TCP_REPAIR) or cut loopback.
Usage: python -m tests.vanished_peer_keepalive_scenario {forgets|unreachable}
"""

from __future__ import annotations

import subprocess
import sys
import time

from minimappr.core.tcp_keepalive import TcpKeepaliveOptions, open_connection_count, uvicorn_http_protocol
from tests.uvicorn_thread_server import UvicornThreadServer, wait_until

LINUX_TCP_REPAIR = 19  # linux/tcp.h; Python's socket module does not name it
IPPROTO_TCP = 6
FAST_OPTIONS = TcpKeepaliveOptions(idle_seconds=1, probe_interval_seconds=1, probe_count=2)


def main(scenario: str) -> None:
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    with UvicornThreadServer(http=uvicorn_http_protocol(FAST_OPTIONS)) as server:
        vanishing_client = server.connect()
        live_idle_client = server.connect()
        assert wait_until(lambda: open_connection_count() == 2)
        if scenario == "forgets":
            # Like a node whose reset packet was lost: its side is gone, ours is not told.
            vanishing_client.setsockopt(IPPROTO_TCP, LINUX_TCP_REPAIR, 1)
            vanishing_client.close()
            time.sleep(0.3)
            assert open_connection_count() == 2, "the server was told about the close; scenario is invalid"
            expected_remaining = 1
        else:
            subprocess.run(["ip", "link", "set", "lo", "down"], check=True)
            expected_remaining = 0
        assert wait_until(lambda: open_connection_count() == expected_remaining, 8.0), open_connection_count()
        if scenario == "forgets":
            time.sleep(2 * FAST_OPTIONS.dead_peer_timeout_seconds)
            assert open_connection_count() == 1, "the idle but live client was dropped"
        live_idle_client.close()
    print("scenario passed")


if __name__ == "__main__":
    main(sys.argv[1])
