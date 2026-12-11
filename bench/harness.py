"""Start/stop a server process for benchmarks (or reuse one that is already up)."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


class Server:
    """`async with Server(port=8765, env={...}) as url:` -> ws url.

    With `url=` pointing at a running server nothing is spawned.
    """

    def __init__(self, port: int = 8765, env: dict | None = None, url: str | None = None,
                 log: str | Path | None = None, startup_timeout: float = 180.0) -> None:
        self.port = port
        self.env = env or {}
        self.external = url
        self.log = Path(log) if log else None
        self.timeout = startup_timeout
        self.proc: subprocess.Popen | None = None

    @property
    def http(self) -> str:
        if self.external:
            return self.external.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> str:
        if self.external:
            return self.external
        env = dict(os.environ, HOST="127.0.0.1", PORT=str(self.port), **{k: str(v) for k, v in self.env.items()})
        out = open(self.log, "w") if self.log else subprocess.DEVNULL
        self.proc = subprocess.Popen([sys.executable, "-m", "vagent"], cwd=ROOT, env=env, stdout=out, stderr=out)
        deadline = time.time() + self.timeout
        async with httpx.AsyncClient() as c:
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited with {self.proc.returncode}; see {self.log}")
                try:
                    if (await c.get(f"{self.http}/api/health", timeout=2)).status_code == 200:
                        return f"ws://127.0.0.1:{self.port}/ws"
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        raise TimeoutError("server did not come up")

    async def __aexit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    async def metrics(self) -> dict:
        async with httpx.AsyncClient() as c:
            return (await c.get(f"{self.http}/api/metrics", timeout=5)).json()
