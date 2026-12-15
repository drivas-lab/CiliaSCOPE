"""Parent-owned supervision proof for runtime child processes."""

from __future__ import annotations

import os
import secrets
import socket
import threading
import time
from pathlib import Path

from ciliascope.io.atomic import atomic_write_text
from ciliascope.runtime.runtime_safety import (
    SUPERVISED_CHILD_ENV_VAR,
    SUPERVISION_DEADLINE_MONOTONIC_ENV_VAR,
    SUPERVISION_HANDSHAKE_HOST_ENV_VAR,
    SUPERVISION_HANDSHAKE_PORT_ENV_VAR,
    SUPERVISION_PARENT_PID_ENV_VAR,
    SUPERVISION_TOKEN_ENV_VAR,
    SUPERVISION_TOKEN_PATH_ENV_VAR,
)


_HANDSHAKE_SOCKET_TIMEOUT_SECONDS = 10.0


class SupervisionHandshakeServer:
    """Loopback token verifier for one supervised child-process spawn."""

    def __init__(
        self,
        *,
        token: str,
        deadline: float,
        thread_name: str = "ciliascope-supervision-handshake",
    ) -> None:
        self._token = token
        self._deadline = deadline
        self._stop_event = threading.Event()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(1)
        self._socket.settimeout(0.2)
        self.host, self.port = self._socket.getsockname()
        self._thread = threading.Thread(
            target=self._serve,
            name=thread_name,
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._socket.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)

    def _serve(self) -> None:
        while not self._stop_event.is_set() and time.monotonic() < self._deadline:
            try:
                conn, _addr = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with conn:
                conn.settimeout(_HANDSHAKE_SOCKET_TIMEOUT_SECONDS)
                try:
                    received = conn.recv(4096).decode("utf-8").strip()
                    if secrets.compare_digest(received, self._token):
                        conn.sendall(b"OK\n")
                        return
                    conn.sendall(b"NO\n")
                except OSError:
                    return


def install_supervision_proof(
    env: dict[str, str],
    proof_dir: Path,
    *,
    timeout_seconds: float,
    thread_name: str = "ciliascope-supervision-handshake",
) -> SupervisionHandshakeServer:
    """Install the parent-owned child proof in a spawn environment."""

    proof_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    token_path = proof_dir / "supervision-token.txt"
    deadline = time.monotonic() + float(timeout_seconds)
    handshake = SupervisionHandshakeServer(
        token=token,
        deadline=deadline,
        thread_name=thread_name,
    )
    atomic_write_text(token_path, token, encoding="utf-8")
    env[SUPERVISED_CHILD_ENV_VAR] = "1"
    env[SUPERVISION_TOKEN_ENV_VAR] = token
    env[SUPERVISION_TOKEN_PATH_ENV_VAR] = str(token_path)
    env[SUPERVISION_PARENT_PID_ENV_VAR] = str(os.getpid())
    env[SUPERVISION_DEADLINE_MONOTONIC_ENV_VAR] = f"{deadline:.9f}"
    env[SUPERVISION_HANDSHAKE_HOST_ENV_VAR] = str(handshake.host)
    env[SUPERVISION_HANDSHAKE_PORT_ENV_VAR] = str(handshake.port)
    return handshake
