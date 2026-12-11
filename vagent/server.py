"""HTTP + WebSocket front door.

    GET  /                 browser client (web/)
    WS   /ws?session=<id>  media + control channel (see protocol.py)
    GET  /api/health       loaded engines, model reachability
    GET  /api/config       effective configuration (no secrets)
    GET  /api/metrics      latency percentiles over all sessions of this process
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import protocol as P
from .config import ROOT, Settings
from .engines import Engines
from .pipeline.metrics import aggregate
from .session import Session
from .util import now, setup_logging

log = logging.getLogger("vagent.server")


class SessionStore:
    def __init__(self, settings: Settings, engines: Engines) -> None:
        self.settings = settings
        self.engines = engines
        self.sessions: dict[str, Session] = {}
        self.active: set[str] = set()
        self.history: list[dict] = []
        self.bargeins: list[dict] = []

    def open(self, sid: str | None) -> tuple[Session, bool]:
        if sid and sid in self.sessions and sid not in self.active:
            self.active.add(sid)
            return self.sessions[sid], True
        sid = sid if sid and sid not in self.sessions else uuid.uuid4().hex
        s = Session(sid, self.settings, self.engines)
        self.sessions[sid] = s
        self.active.add(sid)
        return s, False

    def release(self, s: Session) -> None:
        self.active.discard(s.id)
        s.detach()

    async def reap(self) -> None:
        """Drop sessions nobody reconnected to within the TTL."""
        while True:
            await asyncio.sleep(10)
            for sid, s in list(self.sessions.items()):
                if sid not in self.active and now() - s.last_seen > self.settings.session_ttl_s:
                    self.history += s.metrics.turns
                    self.bargeins += s.metrics.bargeins
                    del self.sessions[sid]
                    await s.close()

    def all_turns(self) -> tuple[list[dict], list[dict]]:
        turns = list(self.history)
        bargeins = list(self.bargeins)
        for s in self.sessions.values():
            turns += s.metrics.turns
            bargeins += s.metrics.bargeins
        return turns, bargeins

    async def close(self) -> None:
        for s in list(self.sessions.values()):
            await s.close()
        self.sessions.clear()


def create_app(settings: Settings | None = None, engines: Engines | None = None, *, warmup: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eng = engines or Engines(settings)
        if warmup:
            await eng.warmup()
        store = SessionStore(settings, eng)
        reaper = asyncio.create_task(store.reap())
        app.state.engines, app.state.store = eng, store
        log.info("listening on http://%s:%d", settings.host, settings.port)
        yield
        reaper.cancel()
        await store.close()
        await eng.close()

    app = FastAPI(title="vagent", version=__version__, lifespan=lifespan)

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": __version__, "engines": await app.state.engines.health(),
                "sessions": len(app.state.store.active)}

    @app.get("/api/config")
    async def config():
        return settings.public()

    @app.get("/api/metrics")
    async def metrics():
        turns, bargeins = app.state.store.all_turns()
        return JSONResponse({"turns": len(turns), "bargeins": len(bargeins), **aggregate(turns, bargeins)})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        store: SessionStore = app.state.store
        session, resumed = store.open(ws.query_params.get("session"))
        outbox = session.attach()
        log.info("session %s %s", session.id[:8], "resumed" if resumed else "started")
        await ws.send_text(P.dumps({"type": "ready", "session_id": session.id, "resumed": resumed,
                                    "config": settings.public(), "engines": app.state.engines.status,
                                    "history": session.conversation.transcript()}))

        async def sender():
            while True:
                item = await outbox.get()
                if isinstance(item, bytes):
                    await ws.send_bytes(item)
                else:
                    await ws.send_text(item)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is not None:
                    try:
                        session.handle_media(P.decode_media(data))
                    except P.ProtocolError as e:
                        log.debug("dropped packet: %s", e)
                    continue
                text = msg.get("text")
                if text:
                    try:
                        session.handle_control(json.loads(text))
                    except (ValueError, TypeError) as e:
                        log.debug("bad control message: %s", e)
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            store.release(session)
            log.info("session %s disconnected", session.id[:8])

    web = ROOT / "web"
    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    setup_logging(settings.log_level)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="warning",
                ws_max_size=8 * 1024 * 1024, ws_ping_interval=20, ws_ping_timeout=20)
