"""Headless-Chrome check of the phone listener page (optional; needs `pip install playwright` and Chrome).

Serves static/ with a fake /ws that streams a 22.05 kHz tone, taps Start, and checks: AudioWorklet path in
use, audio routed through <audio>.srcObject and playing, the worklet reports audio, captions shown,
reconnect after the server drops the socket, and recovery after a simulated visibilitychange.
Real iPhone/Android lock-screen behaviour still has to be checked on a phone.
    python tests/browser_check.py
"""
import asyncio, pathlib, sys
import numpy as np
from aiohttp import web, WSMsgType

STATIC = pathlib.Path(__file__).resolve().parent.parent / "static"
conns = []


async def ws_handler(request):
    ws = web.WebSocketResponse(); await ws.prepare(request)
    conns.append(ws)
    await ws.send_json({"type": "hello", "sampleRate": 22050})
    t = np.arange(2205) / 22050
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
    try:
        for k in range(1000):
            if ws.closed: break
            if k % 10 == 0:
                await ws.send_json({"type": "caption", "en": "Hi", "es": f"Hola {k}"})
            await ws.send_bytes(tone)
            await asyncio.sleep(0.1)
    except Exception:
        pass
    return ws


async def main():
    from playwright.async_api import async_playwright
    app = web.Application()
    app.add_routes([web.get("/", lambda r: web.FileResponse(STATIC / "index.html")),
                    web.get("/listener-core.js", lambda r: web.FileResponse(STATIC / "listener-core.js")),
                    web.get("/ws", ws_handler)])
    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18099).start()
    async with async_playwright() as p:
        kw = dict(headless=True, args=["--autoplay-policy=no-user-gesture-required", "--use-fake-ui-for-media-stream"])
        try:
            b = await p.chromium.launch(channel="chrome", **kw)
        except Exception:
            b = await p.chromium.launch(**kw)
        page = await b.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto("http://127.0.0.1:18099/")
        await page.click("#start")
        await page.wait_for_timeout(2500)
        st = await page.evaluate("""() => ({legacy, node: !!node, src: !!player.srcObject, paused: player.paused,
            ctx: ctx.state, rate: ctx.sampleRate, status: document.getElementById('status').textContent,
            caps: document.getElementById('captions').children.length})""")
        print("after start:", st)
        assert not errors, errors
        assert st["node"] and not st["legacy"], "AudioWorklet path not used"
        assert st["src"] and not st["paused"], "audio element not playing the MediaStream"
        assert st["ctx"] == "running" and "En vivo" in st["status"] and st["caps"] > 0
        # server drops the connection -> page reconnects
        n = len(conns); await conns[-1].close()
        await page.wait_for_timeout(3000)
        assert len(conns) > n, "no reconnect"
        # simulated background/foreground
        await page.evaluate("() => { ctx.suspend(); player.pause(); }")
        await page.wait_for_timeout(200)
        await page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
        await page.wait_for_timeout(1500)
        st2 = await page.evaluate("() => ({ctx: ctx.state, paused: player.paused})")
        print("after suspend + visibilitychange:", st2)
        assert st2["ctx"] == "running" and not st2["paused"]
        await b.close()
    await runner.cleanup()
    print("browser check ok")

asyncio.run(main())
