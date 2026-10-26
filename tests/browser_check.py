"""Headless-Chrome check of the phone listener page (optional; needs `pip install playwright` and Chrome).

Serves static/ with a fake /ws that streams a 22.05 kHz tone, taps Start, and checks: AudioWorklet path in
use, audio routed through <audio>.srcObject and playing, the worklet reports audio, captions shown,
reconnect after the server drops the socket, and recovery after a simulated visibilitychange.
Real iPhone/Android lock-screen behaviour still has to be checked on a phone.
    python tests/browser_check.py
"""
import asyncio, pathlib, socket, sys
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
            if k == 25:   # burst (phone unlocked after a backlog): 10 s of audio at once
                for _ in range(100):
                    await ws.send_bytes(tone)
            if k % 10 == 0:
                await ws.send_json({"type": "caption", "en": "Hi", "es": f"Hola {k}"})
            await ws.send_bytes(tone)
            await asyncio.sleep(0.1)
    except Exception:
        pass
    return ws


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]; s.close()
        return None if ip.startswith("127.") else ip
    except Exception:
        return None


SPY = """
(() => {
  window.__srcs = [];
  const P = AudioBufferSourceNode.prototype, st = P.start, sp = P.stop;
  P.start = function (when) { this.__rec = { start: when || this.context.currentTime, dur: this.buffer.duration };
                              window.__srcs.push(this.__rec); return st.apply(this, arguments); };
  P.stop = function () { if (this.__rec) this.__rec.stopAt = this.context.currentTime; return sp.apply(this, arguments); };
})();
"""


async def check(b, url, expect):
    conns.clear()
    page = await b.new_page()
    await page.add_init_script(SPY)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    await page.goto(url)
    await page.click("#start")
    await page.wait_for_timeout(4000)
    st = await page.evaluate("() => ({...window.__listener(), status: document.getElementById('status').textContent,"
                             " caps: document.getElementById('captions').children.length, src: !!player.srcObject})")
    print(url, "after start:", st)
    assert not errors, errors
    assert st["mode"] == expect, st
    assert st["routed"] and st["src"] and not st["paused"], "audio element not playing the MediaStream"
    assert st["ctx"] == "running" and "En vivo" in st["status"] and st["caps"] > 0
    assert st["sockets"] == 1
    # server drops the connection -> exactly one new live socket
    n = len(conns); await conns[-1].close()
    await page.wait_for_timeout(3000)
    assert len(conns) > n, "no reconnect"
    # simulated background/foreground, several recovery events at once
    await page.evaluate("() => { ctx.suspend(); player.pause(); }")
    await page.wait_for_timeout(200)
    await page.evaluate("() => { document.dispatchEvent(new Event('visibilitychange')); "
                        "window.dispatchEvent(new Event('pageshow')); window.dispatchEvent(new Event('online')); }")
    await page.wait_for_timeout(2000)
    st2 = await page.evaluate("() => window.__listener()")
    live = sum(1 for w in conns if not w.closed)
    print(url, "after suspend + recovery events:", st2, "server-side open sockets:", live)
    assert st2["ctx"] == "running" and not st2["paused"] and st2["sockets"] == 1 and live == 1, (st2, live)
    if expect == "buffer":   # no two AudioBufferSources ever audible at the same moment
        recs = await page.evaluate("() => window.__srcs")
        iv = sorted((r["start"], min(r["start"] + r["dur"], max(r["start"], r.get("stopAt", 1e9)))) for r in recs)
        iv = [x for x in iv if x[1] > x[0] + 1e-6]
        over = sum(1 for (a0, a1), (b0, b1) in zip(iv, iv[1:]) if b0 < a1 - 1e-4)
        cut = sum(1 for r in recs if "stopAt" in r and r["start"] + 1e-3 < r["stopAt"] < r["start"] + r["dur"] - 1e-3)
        assert cut == 0, f"{cut} phrases stopped while playing"
        print(url, f"{len(recs)} chunks scheduled, overlaps: {over}, lag skips: {st2['skips']}")
        assert over == 0 and len(recs) > 20
    await page.close()


async def main():
    from playwright.async_api import async_playwright
    app = web.Application()
    app.add_routes([web.get("/", lambda r: web.FileResponse(STATIC / "index.html")),
                    web.get("/listener-core.js", lambda r: web.FileResponse(STATIC / "listener-core.js")),
                    web.get("/ws", ws_handler)])
    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", 18099).start()
    async with async_playwright() as p:
        kw = dict(headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        try:
            b = await p.chromium.launch(channel="chrome", **kw)
        except Exception:
            b = await p.chromium.launch(**kw)
        await check(b, "http://127.0.0.1:18099/", "worklet")
        lan = lan_ip()
        if lan:   # plain http on a LAN address is NOT a secure context: no AudioWorklet (what phones get)
            await check(b, f"http://{lan}:18099/", "buffer")
        else:
            print("no LAN address found; skipped the plain-http (phone) path")
        await b.close()
    await runner.cleanup()
    print("browser check ok")

asyncio.run(main())
