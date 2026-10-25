"""Checks the web hub end to end without any ML or audio hardware."""
import asyncio, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import aiohttp
from aiohttp import web
from svc.hub import Hub


async def main():
    from svc.control import Control
    ctl = Control(pin="1234")
    hub = Hub(22050, ctl)
    hub.loop = asyncio.get_running_loop()
    runner = web.AppRunner(hub.app()); await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18080).start()

    async with aiohttp.ClientSession() as s:
        page = await (await s.get("http://127.0.0.1:18080/")).text()
        assert "Escuchar en español" in page and "listener-core.js" in page
        core = await (await s.get("http://127.0.0.1:18080/listener-core.js")).text()
        assert "spanish-player" in core
        async with s.ws_connect("http://127.0.0.1:18080/ws") as ws:
            assert (await ws.receive_json())["sampleRate"] == 22050
            await asyncio.sleep(0.1)
            assert (await (await s.get("http://127.0.0.1:18080/api/status")).json())["listeners"] == 1
            hub.publish_json({"type": "caption", "en": "Hi", "es": "Hola"})
            hub.publish_audio(b"\x00\x01" * 100)
            m1 = await asyncio.wait_for(ws.receive(), 2)
            m2 = await asyncio.wait_for(ws.receive(), 2)
            assert m1.json()["es"] == "Hola" and len(m2.data) == 200
        # control endpoints: PIN enforced, mode + threshold change
        u = "http://127.0.0.1:18080/api/control"
        assert (await s.post(u, json={"mode": "off"})).status == 403
        r = await s.post(u, json={"mode": "off", "gate_db": -50}, headers={"X-Pin": "1234"})
        st = await r.json()
        assert st["mode"] == "off" and st["gate_db"] == -50
        assert "Translator Control" in await (await s.get("http://127.0.0.1:18080/control")).text()
    print("smoke test passed")
    await runner.cleanup()

asyncio.run(main())
