#!/usr/bin/env python3
"""Live English -> Spanish interpreter for in-house services (Apple Silicon Mac).

    English audio in -> streaming ASR -> sentences -> Spanish text -> Spanish voice
                                                         |-> browser page (phones)
                                                         |-> audio device / Dante channel
"""
import argparse
import asyncio
import json
import logging
import os
import queue
import signal
import threading
import time

from aiohttp import web

from svc import tts as tts_mod
from svc.hub import Hub

log = logging.getLogger("main")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list-devices", action="store_true", help="show audio devices and exit")
    p.add_argument("--list-voices", action="store_true", help="show Spanish macOS voices and exit")
    p.add_argument("--input-device", help="audio input device name or index (e.g. Dante Virtual Soundcard)")
    p.add_argument("--input-channel", default="1",
                   help="1-based channel(s) carrying the speaking mics, comma-separated to mix (e.g. 1,2)")
    p.add_argument("--gate-db", type=float, default=-44.0,
                   help="speaking-mic level (dBFS) that counts as 'someone is speaking' (tune on /control)")
    p.add_argument("--gate-hold", type=float, default=1.5, help="seconds the gate stays open after speech stops")
    p.add_argument("--control-pin", help="optional PIN required to change mode/threshold on /control")
    p.add_argument("--output-device", help="also play Spanish to this device (e.g. Dante Virtual Soundcard)")
    p.add_argument("--output-channel", type=int, default=2, help="1-based channel for Spanish (default 2)")
    p.add_argument("--tts", choices=["kokoro", "voxtral", "say"], default="kokoro",
                   help="Spanish voice engine: kokoro (default, fast), voxtral (most natural, heavier, non-commercial "
                        "licence), say (macOS voices)")
    p.add_argument("--voice", help="voice name: kokoro ef_dora/em_alex, voxtral es_female/es_male, or a macOS voice "
                                   "(see --list-voices)")
    p.add_argument("--tts-speed", type=float, default=1.05,
                   help="Kokoro base speaking speed (default 1.05); raised automatically while the voice is behind")
    p.add_argument("--max-speed", type=float, default=1.25,
                   help="highest speed the catch-up may use (Kokoro); set equal to --tts-speed to disable")
    p.add_argument("--condense-at", type=float, default=8.0,
                   help="seconds of queued Spanish after which the LLM is asked for shorter translations")
    p.add_argument("--translator", choices=["llm", "opus", "claude"], default="llm",
                   help="llm = offline local Gemma 3 (default); opus = offline, small, literal; "
                        "claude = API, needs ANTHROPIC_API_KEY")
    p.add_argument("--llm-tier", choices=["auto", "large", "medium", "small"], default="auto",
                   help="local model size; auto picks by unified memory (>=48 GB 27B, >=24 GB 12B, else 4B)")
    p.add_argument("--llm-model", help="override the mlx-lm model id (any mlx-community instruct model)")
    p.add_argument("--glossary", help="text file of preferred English->Spanish terms (llm and claude translators)")
    p.add_argument("--no-filter", action="store_true", help="turn OFF the explicit-content filter (not recommended)")
    p.add_argument("--filter-words", help="extra words to filter, one per line")
    p.add_argument("--exit-when-done", action="store_true", help="with --file: stop once the file is translated")
    p.add_argument("--bench-json", help="write per-sentence timings and memory to this JSON file at exit")
    p.add_argument("--no-tts", action="store_true", help="captions only, no voice")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--asr-chunk", type=float, default=1.2,
                   help="seconds of audio per recognizer update; raise if the log warns the ASR is falling behind")
    p.add_argument("--silence-rms", type=float, default=0.004, help="level below which audio counts as a pause")
    p.add_argument("--file", help="test with an audio file instead of a live input")
    p.add_argument("--no-record", action="store_true", help="don't save transcripts/audio for this run")
    p.add_argument("--session-dir", default="sessions", help="where service recordings are saved")
    p.add_argument("--session-name", help="optional label appended to the session folder name")
    p.add_argument("--also-save-to", help="second folder (e.g. a NAS share) that gets a copy: text every minute, "
                                          "everything when the service ends")
    return p.parse_args()


def dev(v):
    if v is None:
        return None
    return int(v) if v.isdigit() else v


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = parse()

    if a.list_devices:
        from svc.audio_io import list_devices
        print(list_devices())
        return
    if a.list_voices:
        print(tts_mod.list_spanish_voices())
        return

    from svc import audio_io
    from svc.asr import StreamingASR
    from svc.translate import make_translator

    stop = threading.Event()
    audio_q: "queue.Queue" = queue.Queue()
    from svc.control import Control
    from svc.session import Session
    ctl = Control(a.gate_db, a.gate_hold, a.control_pin)
    session = None
    if not a.no_record:
        try:
            session = Session(a.session_dir, a.session_name, voice_rate=tts_mod.SAMPLE_RATE, copy_to=a.also_save_to)
        except OSError as e:
            log.warning("Can't save to %s (%s) - using ./sessions instead", a.session_dir, e)
            session = Session("sessions", a.session_name, voice_rate=tts_mod.SAMPLE_RATE, copy_to=a.also_save_to)
    ctl.session = session
    if session:
        log.info("Recording this service to %s", session.dir)
    hub = Hub(tts_mod.SAMPLE_RATE, ctl)

    from svc.content_filter import ContentFilter, NoFilter
    from svc.pipeline import Pipeline
    cfilter = NoFilter() if a.no_filter else ContentFilter(a.filter_words)
    t_load = time.monotonic()
    translate = make_translator(a.translator, a.glossary, a.llm_tier, a.llm_model)
    speak = None if a.no_tts else tts_mod.make_tts(a.tts, a.voice, a.tts_speed)
    log.info("Models loaded in %.1fs", time.monotonic() - t_load)
    out = None
    if a.output_device and speak:
        out = audio_io.DeviceOutput(tts_mod.SAMPLE_RATE, dev(a.output_device), a.output_channel)

    pipe = Pipeline(translate, speak, hub, session, ctl, out, cfilter, base_speed=a.tts_speed,
                    max_speed=a.max_speed, condense_at=a.condense_at, rate=tts_mod.SAMPLE_RATE)

    asr = StreamingASR(on_sentence=pipe.put,
                       chunk_s=a.asr_chunk, silence_rms=a.silence_rms, control=ctl, session=session)
    pipe.start(stop)
    threading.Thread(target=asr.run, args=(audio_q, stop), daemon=True, name="asr").start()

    def write_bench():
        """--bench-json: timings and memory, written by the feeder thread once the file is done."""
        import resource
        try:
            import mlx.core as mx
            peak = mx.get_peak_memory() / 2**30
        except Exception:
            peak = None
        try:
            with open(a.bench_json, "w") as f:
                json.dump({"translator": a.translator, "llm_tier": getattr(translate, "tier", None),
                           "llm_model": getattr(translate, "model_id", None), "tts": a.tts,
                           "mlx_peak_gb": peak, "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30,
                           "session": str(session.dir) if session else None, "units": pipe.stats}, f, indent=1)
            log.info("Benchmark written to %s", a.bench_json)
        except Exception:
            log.exception("Could not write %s", a.bench_json)

    stream = None
    if a.file:
        def feed():
            audio_io.feed_file(a.file, audio_q, stop)
            if a.exit_when_done:
                time.sleep(3)
                while not (audio_q.empty() and pipe.idle()):
                    time.sleep(0.5)
                time.sleep(2)
                if a.bench_json:
                    write_bench()
                log.info("File finished - stopping")
                os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=feed, daemon=True).start()
    else:
        chans = [int(c) for c in a.input_channel.split(",")]
        stream = audio_io.start_input(audio_q, dev(a.input_device), chans)

    async def serve():
        hub.loop = asyncio.get_running_loop()
        runner = web.AppRunner(hub.app())
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", a.port).start()
        log.info("Listener page: http://<this-mac-ip>:%d   Operator page: /control   (Ctrl-C to stop)", a.port)
        while True:
            await asyncio.sleep(3600)

    def on_term(signum, frame):
        raise KeyboardInterrupt  # `kill` / launchd stop: shut down like Ctrl-C so the wav files are finalized

    signal.signal(signal.SIGTERM, on_term)
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if stream:
            stream.stop()
        time.sleep(0.5)  # let the worker threads finish their last write
        if session:
            session.close()
            log.info("Session saved: %s", session.dir)



if __name__ == "__main__":
    main()
