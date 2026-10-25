"""Per-service recording: transcripts, timecodes (kept adjacent, never inline), gate log, audio.

Everything lands in sessions/<date_time>/ . Time zero is the first audio the app
received. Files:

  transcript_en.txt   clean English, one segment per line, no timecodes
  transcript_es.txt   clean Spanish, line N = same segment as line N of the English
  transcript_en_raw.txt / transcript_es_raw.txt   the same lines WITHOUT the explicit-content filter
                      (the other files, captions and the voice are filtered)
  segments.csv        line, start, end, wall-clock start, speech span, Spanish voice start, EN, ES
  captions_en.srt     the same segments as standard caption files
  captions_es.srt
  gate_log.csv        every time the speaking mics opened/closed the gate, plus operator marks
  speaking_mics.wav   the speaking-mic audio exactly as the app heard it (16 kHz mono)
  spanish_voice.wav   the generated Spanish voice on the same timeline (22.05 kHz mono)

Live timecodes come from the recognizer's word timestamps (about +/- 0.3 s). For exact word timing in post, re-transcribe speaking_mics.wav.
"""
import csv
import functools
import logging
import shutil
import threading
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ABOUT = __doc__
log = logging.getLogger("session")


def _safe(fn):
    """Recording problems (full disk, a network share that dropped) are logged once and
    never interrupt the live translation."""
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception as e:
            self._warn(fn.__name__, e)
    return wrapper


def tc(t: float, sep: str = ".") -> str:
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _one_line(s: str) -> str:
    return " ".join(s.split())


class Session:
    def __init__(self, root: str = "sessions", label: str | None = None,
                 asr_rate: int = 16000, voice_rate: int = 22050, copy_to: str | None = None):
        self.start_wall = datetime.now().astimezone()
        self._warned: set[str] = set()
        name = self.start_wall.strftime("%Y-%m-%d_%H%M") + (f"_{label}" if label else "")
        self.dir = Path(root) / name
        self.copy_to = Path(copy_to) / name if copy_to else None
        self._stop = threading.Event()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.voice_rate = voice_rate
        self.audio_t = 0.0          # updated by the ASR thread
        self.n = 0
        self.spans: list[list] = []  # [open_t, close_t or None]
        self.lock = threading.Lock()
        self._stem_pos = 0

        (self.dir / "about.txt").write_text(ABOUT, encoding="utf-8")
        self._en = open(self.dir / "transcript_en.txt", "w", encoding="utf-8")
        self._es = open(self.dir / "transcript_es.txt", "w", encoding="utf-8")
        self._en_raw = open(self.dir / "transcript_en_raw.txt", "w", encoding="utf-8")
        self._es_raw = open(self.dir / "transcript_es_raw.txt", "w", encoding="utf-8")
        self._seg_f = open(self.dir / "segments.csv", "w", newline="", encoding="utf-8")
        self._seg = csv.writer(self._seg_f)
        self._seg.writerow(["line", "start", "end", "start_wall", "span", "spanish_voice_start", "english", "spanish"])
        self._gate_f = open(self.dir / "gate_log.csv", "w", newline="", encoding="utf-8")
        self._gate = csv.writer(self._gate_f)
        self._gate.writerow(["event", "label", "time", "seconds", "wall"])
        self._srt_en = open(self.dir / "captions_en.srt", "w", encoding="utf-8")
        self._srt_es = open(self.dir / "captions_es.srt", "w", encoding="utf-8")
        self._mic = self._wav("speaking_mics.wav", asr_rate)
        self._stem = self._wav("spanish_voice.wav", voice_rate)
        if self.copy_to:
            threading.Thread(target=self._mirror_loop, daemon=True, name="mirror").start()

    def _warn(self, what: str, err: Exception) -> None:
        if what not in self._warned:
            self._warned.add(what)
            log.warning("Recording problem (%s): %s - translation continues", what, err)

    def _mirror(self, everything: bool) -> None:
        """Copy the session folder to the second location (text files during the service,
        everything including the audio once it ends)."""
        if not self.copy_to:
            return
        try:
            self.copy_to.mkdir(parents=True, exist_ok=True)
            for p in self.dir.iterdir():
                if p.suffix == ".wav" and not everything:
                    continue  # still being written
                shutil.copy2(p, self.copy_to / p.name)
        except Exception as e:
            self._warn("copy", e)

    def _mirror_loop(self) -> None:
        while not self._stop.wait(60):
            self._mirror(False)

    def _wav(self, name, rate):
        w = wave.open(str(self.dir / name), "wb")
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        return w

    def wall(self, t: float) -> str:
        return (self.start_wall + timedelta(seconds=t)).isoformat(timespec="milliseconds")

    # ---- called from the ASR thread ------------------------------------
    @_safe
    def write_mic(self, chunk: np.ndarray) -> None:
        pcm = (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()
        with self.lock:
            self._mic.writeframes(pcm)

    @_safe
    def gate_event(self, active: bool, t: float) -> None:
        with self.lock:
            if active:
                self.spans.append([t, None])
            elif self.spans and self.spans[-1][1] is None:
                self.spans[-1][1] = t
            self._gate.writerow(["open" if active else "close", "", tc(t), f"{t:.3f}", self.wall(t)])
            self._gate_f.flush()

    @_safe
    def mark(self, label: str) -> None:
        t = self.audio_t
        with self.lock:
            self._gate.writerow(["mark", label, tc(t), f"{t:.3f}", self.wall(t)])
            self._gate_f.flush()

    # ---- called from the pipeline thread -------------------------------
    def span_for(self, t: float) -> int:
        for i in range(len(self.spans) - 1, -1, -1):
            if self.spans[i][0] <= t + 1.0:
                return i + 1
        return 0

    @_safe
    def add_segment(self, en: str, es: str, t_start: float, t_end: float, voice_pcm: bytes | None,
                    en_raw: str | None = None, es_raw: str | None = None) -> None:
        """en / es are the filtered (listener-facing) text; en_raw / es_raw the unfiltered originals."""
        en, es = _one_line(en), _one_line(es)
        en_raw = _one_line(en_raw) if en_raw is not None else en
        es_raw = _one_line(es_raw) if es_raw is not None else es
        with self.lock:
            self.n += 1
            voice_start = ""
            if voice_pcm:
                target = int(t_start * self.voice_rate)
                if target > self._stem_pos:
                    self._stem.writeframes(b"\x00\x00" * (target - self._stem_pos))
                    self._stem_pos = target
                voice_start = tc(self._stem_pos / self.voice_rate)
                self._stem.writeframes(voice_pcm)
                self._stem_pos += len(voice_pcm) // 2
            self._en.write(en + "\n"); self._es.write(es + "\n")
            self._en_raw.write(en_raw + "\n"); self._es_raw.write(es_raw + "\n")
            self._seg.writerow([self.n, tc(t_start), tc(t_end), self.wall(t_start),
                                self.span_for(t_start), voice_start, en, es])
            cue = f"{self.n}\n{tc(t_start, ',')} --> {tc(max(t_end, t_start + 0.5), ',')}\n"
            self._srt_en.write(cue + en + "\n\n")
            self._srt_es.write(cue + es + "\n\n")
            for f in (self._en, self._es, self._en_raw, self._es_raw, self._seg_f, self._srt_en, self._srt_es):
                f.flush()

    def close(self) -> None:
        self._stop.set()
        with self.lock:
            for f in (self._en, self._es, self._en_raw, self._es_raw, self._seg_f, self._gate_f, self._srt_en, self._srt_es,
                      self._mic, self._stem):
                try:
                    f.close()
                except Exception as e:
                    self._warn("close", e)
        self._mirror(everything=True)
