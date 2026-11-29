"""Web server: serves the listener page and pushes captions + audio over a WebSocket.

Listeners open http://<this-mac>:8080 on their phone, tap once, and hear the
Spanish audio through their own earbuds. Nothing leaves the building.
"""
import asyncio
import logging
from pathlib import Path

from aiohttp import web

log = logging.getLogger("hub")
STATIC = Path(__file__).resolve().parent.parent / "static"


class Hub:
    def __init__(self, sample_rate: int, control=None):
        self.sample_rate = sample_rate
        self.control = control
        self.clients: set[web.WebSocketResponse] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pipeline = None  # set by main: health() and catch_up() for the operator page
        self.info: dict = {}  # set by main: settings shown on the operator page (voice, filter, ...)

    # ---- called from worker threads -------------------------------------
    def publish_json(self, obj: dict) -> None:
        self._publish(obj=obj)

    def publish_audio(self, pcm: bytes) -> None:
        self._publish(data=pcm)

    def _publish(self, **kw) -> None:
        """Hand a broadcast to the server loop. While the app shuts down the loop may already be closed: then
        nothing is sent, and the caller (the translator) still records the sentence (Nov 29: "Event loop is
        closed" here dropped the last sentence from the session)."""
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        coro = self._broadcast(**kw)
        try:
            asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError:  # closed between the check and the call
            coro.close()

    # ---- event-loop side -------------------------------------------------
    async def _send(self, ws, obj, data):
        try:
            if obj is not None:
                await asyncio.wait_for(ws.send_json(obj), 3)
            else:
                await asyncio.wait_for(ws.send_bytes(data), 3)
        except Exception:
            self.clients.discard(ws)

    async def _broadcast(self, obj=None, data=None):
        if self.clients:
            await asyncio.gather(*(self._send(ws, obj, data) for ws in list(self.clients)))

    async def _ws(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        await ws.send_json({"type": "hello", "sampleRate": self.sample_rate})
        self.clients.add(ws)
        log.info("Listener joined (%d connected)", len(self.clients))
        try:
            async for _ in ws:
                pass
        finally:
            self.clients.discard(ws)
            log.info("Listener left (%d connected)", len(self.clients))
        return ws

    async def _status(self, request):
        return web.json_response({"listeners": len(self.clients)})

    async def _index(self, request):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    async def _core_js(self, request):
        return web.FileResponse(STATIC / "listener-core.js", headers={"Cache-Control": "no-cache"})

    async def _keepalive(self):
        """Something every 10 s so phones can tell a dead Wi-Fi connection from a quiet preacher."""
        while True:
            await asyncio.sleep(10)
            await self._broadcast(obj={"type": "ping"})

    async def _on_startup(self, app):
        app["keepalive"] = asyncio.create_task(self._keepalive())

    async def _on_cleanup(self, app):
        app["keepalive"].cancel()

    async def _control_page(self, request):
        return web.FileResponse(STATIC / "control.html", headers={"Cache-Control": "no-cache"})

    async def _state(self, request):
        s = self.control.state() if self.control else {}
        s["listeners"] = len(self.clients)
        if self.pipeline is not None:
            s.update(self.pipeline.health())
        s["info"] = self.info
        return web.json_response(s)

    async def _set(self, request):
        c = self.control
        if c is None:
            return web.json_response({"error": "no control"}, status=404)
        if c.pin and request.headers.get("X-Pin") != c.pin:
            return web.json_response({"error": "pin"}, status=403)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "bad request"}, status=400)
        if c.set_mode(data.get("mode")):
            log.info("Mode set to %s", c.mode)
        if "gate_db" in data:
            c.set_gate_db(data["gate_db"])
        if data.get("mark") and c.session:
            c.session.mark(str(data["mark"])[:80])
            log.info("Mark: %s", data["mark"])
        out = c.state()
        if data.get("catch_up") and self.pipeline is not None:
            out["dropped"] = self.pipeline.catch_up()
        return web.json_response(out)

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes([
            web.get("/", self._index),
            web.get("/listener-core.js", self._core_js),
            web.get("/ws", self._ws),
            web.get("/api/status", self._status),
            web.get("/control", self._control_page),
            web.get("/api/state", self._state),
            web.post("/api/control", self._set),
        ])
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)
        return app
