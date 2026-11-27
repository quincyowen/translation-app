#!/usr/bin/env python3
"""Live English -> Spanish interpreter for in-house services (Apple Silicon Mac).

    English audio in -> streaming ASR -> sentences -> Spanish text -> Spanish voice
                                                         |-> browser page (phones)
                                                         |-> audio device / Dante channel
"""
import argparse
import asyncio
import json
import sys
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
    p.add_argument("--sentence-gap", type=float, default=0.4,
                   help="seconds of silence between Spanish sentences (shrinks to 0 while the voice is 2-6 s behind; "
                        "0 = off)")
    p.add_argument("--condense-at", type=float, default=8.0,
                   help="seconds of queued Spanish after which the LLM is asked for shorter translations")
    p.add_argument("--translator", choices=["llm", "opus", "claude"], default="llm",
                   help="llm = offline local Gemma 3 (default); opus = offline Opus-MT, lightest option for 8-16 GB "
                        "Macs (runs on the CPU, about 1 GB, leaves the GPU to speech and voice) but more literal and "
                        "uses tú; claude = API, needs ANTHROPIC_API_KEY")
    p.add_argument("--llm-tier", choices=["auto", "large", "medium", "small"], default="auto",
                   help="local model size; auto = small (Gemma 3 4B, fastest, ~6-7 GB). medium (12B, needs >=24 GB) and "
                        "large (27B, needs >=48 GB) are better translators but much slower and only used when chosen here")
    p.add_argument("--mlx-cache-gb", type=float, default=None,
                   help="cap on MLX's freed-buffer cache in GB (default by tier: small 1.5, medium 2, large 3; "
                        "0 = no caching, -1 = MLX default/unlimited)")
    p.add_argument("--llm-model", help="override the mlx-lm model id (any mlx-community instruct model)")
    p.add_argument("--glossary", help="text file of preferred English->Spanish terms (llm and claude translators)")
    p.add_argument("--no-filter", action="store_true", help="turn OFF the explicit-content filter (not recommended)")
    p.add_argument("--filter-words", help="extra words to filter, one per line")
    p.add_argument("--exit-when-done", action="store_true", help="with --file: stop once the file is translated")
    p.add_argument("--bench-json", help="write per-sentence timings and memory to this JSON file at exit")
    p.add_argument("--no-tts", action="store_true", help="captions only, no voice")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--asr", choices=["mlx", "coreml"], default="mlx",
                   help="speech recognizer: mlx = parakeet-mlx on the GPU (default); coreml = the same Parakeet v3 on "
                        "the Neural Engine via native/stasr (no GPU time; falls back to mlx if the helper or models "
                        "are missing)")
    p.add_argument("--asr-window", type=float, default=14.0,
                   help="coreml: seconds of audio re-transcribed on every update (max ~15)")
    p.add_argument("--asr-models", help="coreml: folder holding the Core ML Parakeet v3 models "
                                        "(default: FluidAudio's folder in ~/Library/Application Support)")
    p.add_argument("--asr-helper", help="coreml: path to the stasr helper (default native/stasr/.build/release/stasr)")
    p.add_argument("--asr-no-confirm", action="store_true",
                   help="coreml: hand out words without waiting for a second update to confirm them (about 1.2 s "
                        "less lag, but more early sentence breaks and one-off misreadings reach the translator)")
    p.add_argument("--asr-prepare", action="store_true",
                   help="download the Core ML models if needed, compile them for the Neural Engine, then exit "
                        "(run once after native/stasr/build.sh so the first service starts fast)")
    p.add_argument("--asr-chunk", type=float, default=None,
                   help="seconds of audio per recognizer update (default 1.2 for mlx, 0.6 for coreml); raise if the "
                        "log warns the ASR is falling behind")
    p.add_argument("--asr-context", default="128,128",
                   help="recognizer left,right context in encoder frames (80 ms each); 128,128 (~10 s window) is about "
                        "half the work of 256,256 with ~1%% word difference")
    p.add_argument("--asr-preroll", type=float, default=0.5,
                   help="seconds of audio from just before the speech gate opens that are fed to the recognizer, so "
                        "the first word isn't clipped (0 = off)")
    p.add_argument("--hold-fragment", type=float, default=8.0,
                   help="when the gate closes mid-sentence, hold the unfinished words and join them to the next speech; "
                        "sent alone after this many seconds of closed gate (0 = never hold)")
    p.add_argument("--silence-rms", type=float, default=0.004, help="level below which audio counts as a pause")
    p.add_argument("--file", help="test with an audio file instead of a live input")
    p.add_argument("--no-record", action="store_true", help="don't save transcripts/audio for this run")
    p.add_argument("--session-dir", default="sessions", help="where service recordings are saved")
    p.add_argument("--session-name", help="optional label appended to the session folder name")
    p.add_argument("--also-save-to", help="second folder (e.g. a NAS share) that gets a copy: text every minute, "
                                          "everything when the service ends")
    return p.parse_args()


CACHE_GB = {"small": 1.5, "medium": 2.0, "large": 3.0}


def mlx_cache_limit(a):
    """Cap MLX's cache of freed Metal buffers (otherwise the footprint grows far past what is in use)."""
    try:
        import mlx.core as mx
    except Exception:
        return
    gb = a.mlx_cache_gb
    if gb is None:
        from svc.translate import resolve_tier
        gb = CACHE_GB.get(resolve_tier(a.llm_tier), 1.5) if a.translator == "llm" else 1.0
    if gb < 0:
        log.info("MLX cache: MLX default (no cap)")
        return
    mx.set_cache_limit(int(gb * 2**30))
    log.info("MLX cache capped at %.1f GB", gb)


def clear_mlx_cache():
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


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

    if a.asr_prepare:
        from svc.asr_coreml import prepare
        sys.exit(0 if prepare(a.asr_helper, a.asr_models) else 1)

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
    mlx_cache_limit(a)
    t_load = time.monotonic()
    if a.translator == "llm":
        from svc.translate import memory_gb
        if memory_gb() < 12:
            log.warning("This Mac has %.0f GB of memory; if the Spanish voice falls behind, try --translator opus "
                        "(lighter, runs on the CPU)", memory_gb())
    translate = make_translator(a.translator, a.glossary, a.llm_tier, a.llm_model)
    speak = None if a.no_tts else tts_mod.make_tts(a.tts, a.voice, a.tts_speed)
    clear_mlx_cache()  # load + warm-up buffers
    log.info("Models loaded in %.1fs", time.monotonic() - t_load)
    out = None
    if a.output_device and speak:
        out = audio_io.DeviceOutput(tts_mod.SAMPLE_RATE, dev(a.output_device), a.output_channel)

    pipe = Pipeline(translate, speak, hub, session, ctl, out, cfilter, base_speed=a.tts_speed,
                    max_speed=a.max_speed, condense_at=a.condense_at, rate=tts_mod.SAMPLE_RATE,
                    sentence_gap=a.sentence_gap)
    hub.pipeline = pipe
    hub.info = {"translator": a.translator, "voice": "off" if speak is None else (a.voice or a.tts),
                "filter": not a.no_filter, "asr": a.asr, "recording": session is not None}

    asr_ctx = tuple(int(x) for x in a.asr_context.split(","))
    asr = StreamingASR(on_sentence=pipe.put, context_size=asr_ctx,
                       chunk_s=a.asr_chunk, silence_rms=a.silence_rms, pre_roll_s=a.asr_preroll,
                       hold_max_s=a.hold_fragment, control=ctl, session=session,
                       backend=a.asr, window_s=a.asr_window, coreml_helper=a.asr_helper,
                       coreml_models=a.asr_models, coreml_confirm=not a.asr_no_confirm)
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
                json.dump({"asr": asr.backend, "translator": a.translator, "llm_tier": getattr(translate, "tier", None),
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
