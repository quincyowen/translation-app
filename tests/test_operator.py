"""Operator page (/control) back end: health shown to the volunteer, "catch up to live", bad requests.
No models, audio or network beyond localhost.

    .venv/bin/python tests/test_operator.py
"""
import asyncio, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import aiohttp
from aiohttp import web
from svc.control import Control
from svc.hub import Hub
from svc.pipeline import Pipeline


def test_health_and_catch_up():
    p = Pipeline(lambda en, hist: "ES:" + en)
    h = p.health()
    assert h["caption_age_s"] is None and h["translating_s"] is None and h["waiting_en"] == 0, h
    for i in range(4):
        p.put(f"Sentence {i}.", 0.0, 1.0)
    p.voice_q.put({"voice": "x"})
    p.play_end = time.monotonic() + 12
    h = p.health()
    assert h["waiting_en"] == 4 and h["waiting_es"] == 1 and 11 <= h["voice_behind_s"] <= 12, h
    assert p.catch_up() == 5 and p.sentence_q.empty() and p.voice_q.empty()
    assert p.catch_up() == 0
    print("ok health + catch up")


def test_translated_sentence_shows_on_operator_page():
    p = Pipeline(lambda en, hist: "Hola.")
    stop = __import__("threading").Event()
    p.start(stop); p.put("Hello.", 0.0, 1.0)
    t0 = time.monotonic()
    while p.last_es != "Hola." and time.monotonic() - t0 < 3:
        time.sleep(0.05)
    stop.set()
    h = p.health()
    assert h["last_en"] == "Hello." and h["last_es"] == "Hola." and h["caption_age_s"] is not None, h
    print("ok last caption")


async def _api():
    ctl = Control()
    hub = Hub(22050, ctl)
    hub.pipeline = Pipeline(lambda en, hist: "ES")
    hub.info = {"voice": "ef_dora", "filter": True, "recording": False}
    hub.loop = asyncio.get_running_loop()
    runner = web.AppRunner(hub.app()); await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
    port = site._server.sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession() as s:
            page = await (await s.get(base + "/control")).text()
            for needle in ('id="conn"', 'id="health"', 'id="catchup"', "Turn the Spanish OFF?", 'id="es"'):
                assert needle in page, needle
            st = await (await s.get(base + "/api/state")).json()
            assert st["info"]["voice"] == "ef_dora" and "voice_behind_s" in st and "last_es" in st, st
            hub.pipeline.put("Waiting.", 0.0, 1.0); hub.pipeline.put("Also waiting.", 1.0, 2.0)
            r = await (await s.post(base + "/api/control", json={"catch_up": True})).json()
            assert r["dropped"] == 2, r
            bad = await s.post(base + "/api/control", data="not json")
            assert bad.status == 400
            r = await (await s.post(base + "/api/control", json={"mode": "off"})).json()
            assert r["mode"] == "off" and "dropped" not in r, r
    finally:
        await runner.cleanup()
    print("ok operator API")


def test_operator_api():
    asyncio.run(_api())


if __name__ == "__main__":
    test_health_and_catch_up()
    test_translated_sentence_shows_on_operator_page()
    test_operator_api()
