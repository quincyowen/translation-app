#!/usr/bin/env python3
"""Live English -> Spanish interpreter for in-house services (Apple Silicon Mac).

    English audio in -> streaming ASR -> sentences -> Spanish text -> Spanish voice
                                                         |-> browser page (phones)
                                                         |-> audio device / Dante channel
"""
import argparse
import asyncio
import logging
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
    p.add_argument("--voice", default="Paulina", help="macOS Spanish voice (see --list-voices)")
    p.add_argument("--translator", choices=["opus", "claude"], default="opus",
                   help="opus = offline; claude = better quality, needs ANTHROPIC_API_KEY")
    p.add_argument("--glossary", help="text file of preferred English->Spanish terms (claude translator)")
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
    sentence_q: "queue.Queue[tuple[str, float, float]]" = queue.Queue()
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

    translate = make_translator(a.translator, a.glossary)
    speak = None if a.no_tts else tts_mod.SayTTS(a.voice)
    out = None
    if a.output_device and speak:
        out = audio_io.DeviceOutput(tts_mod.SAMPLE_RATE, dev(a.output_device), a.output_channel)

    def pipeline():
        history: list[str] = []
        while not stop.is_set():
            try:
                en, ts, te = sentence_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if ctl.mode == "off":
                log.info("Mode OFF - dropped: %s", en)
                continue
            t0 = time.monotonic()
            try:
                es = translate(en, history[-3:])
                history.append(en)
                hub.publish_json({"type": "caption", "en": en, "es": es})
                t1 = time.monotonic()
                pcm = None
                if speak:
                    pcm = speak(es)
                    hub.publish_audio(pcm)
                    if out:
                        out.play(pcm)
                if session:
                    session.add_segment(en, es, ts, te, pcm)
                log.info("EN: %s\nES: %s   [translate %.2fs, total %.2fs, sentences waiting: %d]",
                         en, es, t1 - t0, time.monotonic() - t0, sentence_q.qsize())
            except Exception:
                log.exception("Pipeline error on: %s", en)

    asr = StreamingASR(on_sentence=lambda t, s, e: sentence_q.put((t, s, e)),
                       chunk_s=a.asr_chunk, silence_rms=a.silence_rms, control=ctl, session=session)
    threading.Thread(target=pipeline, daemon=True, name="pipeline").start()
    threading.Thread(target=asr.run, args=(audio_q, stop), daemon=True, name="asr").start()

    stream = None
    if a.file:
        threading.Thread(target=audio_io.feed_file, args=(a.file, audio_q, stop), daemon=True).start()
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
