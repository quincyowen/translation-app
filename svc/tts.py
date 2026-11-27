"""Spanish text-to-speech. Every engine is an object with ``__call__(text) -> bytes`` returning raw
16-bit mono PCM at SAMPLE_RATE (22.05 kHz, what the hub, the Dante output and the session wav expect).

* ``KokoroTTS``  - Kokoro-82M through mlx-audio (default; tiny, fast on any Apple Silicon Mac, Apache-2.0)
* ``VoxtralTTS`` - Voxtral-4B TTS through mlx-audio (most natural; ~3 GB; CC BY-NC licence = non-commercial)
* ``SayTTS``     - macOS `say` (always available fallback)
"""
import logging
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("tts")
SAMPLE_RATE = 22050


def to_pcm(audio, src_rate: int, dst_rate: int = SAMPLE_RATE, gain: float = 1.0) -> bytes:
    """float audio at src_rate -> int16 mono PCM bytes at dst_rate (polyphase resampling)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_rate != dst_rate and len(x):
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(src_rate, dst_rate)
        x = resample_poly(x, dst_rate // g, src_rate // g).astype(np.float32)
    x = x * gain
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    return (x * 32767).astype("<i2").tobytes()


def trim_silence(x: np.ndarray, rate: int, thresh_db: float = -45.0, pad: float = 0.04, max_gap: float = 0.3):
    """Cut leading/trailing silence (keeping `pad` s) and shorten pauses inside a unit to at most `max_gap` s."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    hop = max(1, int(rate * 0.01))
    n = len(x) // hop
    if n < 3:
        return x
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    loud = 20 * np.log10(rms) > thresh_db
    if not loud.any():
        return x[:0]
    first, last = int(np.argmax(loud)), n - 1 - int(np.argmax(loud[::-1]))
    keep, gap, pad_f, gap_f = [], 0, int(pad / 0.01), int(max_gap / 0.01)
    for i in range(max(0, first - pad_f), min(n, last + 1 + pad_f)):
        if loud[i] or i < first or i > last:
            gap = 0; keep.append(i)
        else:
            gap += 1
            if gap <= gap_f:
                keep.append(i)
    idx = (np.asarray(keep)[:, None] * hop + np.arange(hop)[None, :]).reshape(-1)
    return x[idx]


def split_sentences(text: str) -> list[str]:
    """Sentences of a (possibly merged) Spanish unit, for the pause between them."""
    # no split after a lone letter and a full stop ("p. m.", "C. S. Lewis"): an abbreviation, not an ending
    return [s for s in re.split(r"(?<=[.!?…][\"”»)])\s+|(?<=[.!?…])(?<!\b[^\W\d_]\.)\s+", text) if s.strip()]


def join_with_gaps(parts: list[np.ndarray], rate: int, gap: float) -> np.ndarray:
    """Trimmed sentence audio joined with `gap` s of silence (added after trimming, so it is never cut)."""
    sil = np.zeros(int(round(gap * rate)), np.float32)
    out = []
    for k, p in enumerate(parts):
        if k and len(sil):
            out.append(sil)
        out.append(p)
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# Abbreviations the voice would spell out letter by letter -> the words a reader says. Titles come before a name;
# the ones in _SPOKEN_END can end a sentence, so their full stop is kept when the sentence ends there.
_SPOKEN_TITLES = [(r"\bSra\.", "señora"), (r"\bSrta\.", "señorita"), (r"\bSr\.", "señor"), (r"\bDra\.", "doctora"),
                  (r"\bDr\.", "doctor"), (r"\bHna\.", "hermana"), (r"\bHno\.", "hermano"), (r"\bSta\.", "Santa"),
                  (r"\bSto\.", "Santo"), (r"\bp\.\s?ej\.", "por ejemplo")]
_SPOKEN_END = [(r"\bEE\.\s?UU\.", "Estados Unidos"), (r"\betc\.", "etcétera")]
_ENDS = re.compile(r"\s*(?:$|[A-ZÁÉÍÓÚÑ¿¡])")  # end of the text, or the next sentence starts


_UNITS = {"km": ("un kilómetro", "kilómetros"), "kg": ("un kilo", "kilos"), "cm": ("un centímetro", "centímetros"),
          "min": ("un minuto", "minutos"), "hr": ("una hora", "horas"), "hrs": ("una hora", "horas")}


def _unit(m):
    """'5 km' -> '5 kilómetros', '1 hr' -> 'una hora' (the digits are spelled out afterwards)."""
    one, many = _UNITS[m[2]]
    return one if m[1] == "1" else m[1] + " " + many


def speakable(text: str) -> str:
    """Small clean-ups so voices read sermon text well."""
    from .numbers_es import numbers_to_words
    t = text.replace("a.C.", "antes de Cristo").replace("d.C.", "después de Cristo")
    for rx, word in _SPOKEN_TITLES:
        t = re.sub(rx, word, t)
    for rx, word in _SPOKEN_END:  # keep the full stop when the sentence ends right after ("... etc. Luego")
        t = re.sub(rx, lambda m, w=word: w + ("." if _ENDS.match(m.string, m.end()) else ""), t)
    t = re.sub(r"\bvv\.\s*(?=\d)", "versículos ", t)  # Bible/book abbreviations before a number
    t = re.sub(r"\bv\.\s*(?=\d)", "versículo ", t)
    t = re.sub(r"\bcap\.\s*(?=\d)", "capítulo ", t)
    t = re.sub(r"\bpág\.\s*(?=\d)", "página ", t)
    t = re.sub(r"\bN(?:\.?º|o\.)\s?(?=\d)", "número ", t)  # "N.º 5" / "No. 5"
    t = re.sub(r"\b(\d+(?:[.,]\d+)?)\s?(km|kg|cm|min|hrs?)\b", _unit, t)  # "5 km" -> "5 kilómetros"
    t = numbers_to_words(t)  # "2025" -> "dos mil veinticinco": voice only, captions keep the digits
    t = re.sub(r"\s*&(?:amp;)?\s*", " y ", t)  # "Pedro & Juan" / "&amp;" -> "Pedro y Juan"
    t = re.sub(r"</?[A-Za-z][A-Za-z0-9]*\s*/?>", " ", t)  # HTML-style tags like <i> </i> <br/>: drop the whole tag
    t = re.sub(r"[*_#\[\]{}<>]", "", t)
    return " ".join(t.split())


class _MlxAudioTTS:
    sample_rate = 24000
    merge_short = True   # pipeline may join very short sentences before speaking them
    adjustable_speed = False
    sentence_gaps = True  # __call__(..., gap=s) puts s seconds of silence between sentences

    def _load(self, model_id):
        from mlx_audio.tts.utils import load_model
        log.info("Loading %s ...", model_id)
        self.model = load_model(model_id)
        self.sample_rate = getattr(self.model, "sample_rate", self.sample_rate)

    def _chunks(self, text, **kw):
        for r in self.model.generate(text=text, **kw):
            yield np.asarray(r.audio, dtype=np.float32), getattr(r, "sample_rate", self.sample_rate)

    def _synth(self, text, kw):
        parts, rate = [], self.sample_rate
        for a, rate in self._chunks(text, **kw):
            parts.append(a)
        return (trim_silence(np.concatenate(parts), rate) if parts else np.zeros(0, np.float32)), rate

    def __call__(self, text: str, speed: float | None = None, gap: float = 0.0) -> bytes:
        """`gap` > 0: each sentence is synthesized and trimmed on its own, then joined with `gap` s of
        silence, so a unit of several (merged) sentences keeps a natural pause at every sentence end
        (trim_silence would otherwise shorten it to 0.3 s or less)."""
        text = speakable(text)
        if not text:
            return b""
        kw = dict(self.kwargs)
        if speed is not None and self.adjustable_speed:
            kw["speed"] = speed
        sents = split_sentences(text) if gap > 0 else [text]
        audio, rate = [], self.sample_rate
        for s in sents:
            a, rate = self._synth(s, kw)
            if len(a):
                audio.append(a)
        if not audio:
            return b""
        return to_pcm(join_with_gaps(audio, rate, gap), rate, SAMPLE_RATE, self.gain)


def split_for_kokoro(text: str, max_chars: int = 180) -> str:
    """Kokoro's Spanish (espeak) path does not chunk long input and may truncate it: put each sentence, and
    each comma-part of a very long sentence, on its own line."""
    lines = []
    for sent in re.split(r"(?<=[.!?…;:])(?<!\b[^\W\d_]\.)\s+", text):  # not after "p." / "C." (initials)
        while len(sent) > max_chars:
            cut = sent.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else sent.rfind(" ", 0, max_chars)
            if cut <= 0:
                break
            lines.append(sent[:cut + 1].strip()); sent = sent[cut + 1:].strip()
        if sent:
            lines.append(sent)
    return "\n".join(lines)


class KokoroTTS(_MlxAudioTTS):
    adjustable_speed = True   # the pipeline raises the speed a little while the voice is behind

    def _chunks(self, text, **kw):
        return super()._chunks(split_for_kokoro(text), **kw)

    def __init__(self, voice: str = "ef_dora", speed: float = 1.0, model_id: str = "mlx-community/Kokoro-82M-bf16"):
        self._load(model_id)
        self.kwargs = dict(voice=voice, speed=speed, lang_code="e")
        self.gain = 1.0
        self("Bienvenidos.")  # warm-up: loads the voice and the Spanish phonemizer


class VoxtralTTS(_MlxAudioTTS):
    def __init__(self, voice: str = "es_female", model_id: str = "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit"):
        self._load(model_id)
        self.kwargs = dict(voice=voice)
        self.gain = 1.0
        self("Bienvenidos.")


class SayTTS:
    sample_rate = SAMPLE_RATE
    merge_short = False

    def __init__(self, voice: str = "Paulina", rate_wpm: int | None = 185):
        self.voice = voice
        self.rate = rate_wpm

    def __call__(self, text: str) -> bytes:
        text = speakable(text)
        if not text:
            return b""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.wav"
            cmd = ["say", "-v", self.voice]
            if self.rate:
                cmd += ["-r", str(self.rate)]
            cmd += ["--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", "-o", str(out), "-f", "-"]
            subprocess.run(cmd, input=text.encode("utf-8"), check=True)
            with wave.open(str(out), "rb") as w:
                return w.readframes(w.getnframes())


def make_tts(kind: str, voice: str | None = None, speed: float = 1.0):
    """kind: kokoro | voxtral | say. Falls back to `say` if an mlx-audio voice can't load."""
    try:
        if kind == "kokoro":
            return KokoroTTS(voice or "ef_dora", speed)
        if kind == "voxtral":
            return VoxtralTTS(voice or "es_female")
    except Exception:
        log.exception("Could not load the %s voice - falling back to macOS say", kind)
        return SayTTS()
    return SayTTS(voice or "Paulina")


def list_spanish_voices() -> str:
    res = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    say = "\n".join(l for l in res.stdout.splitlines() if " es_" in l)
    return ("Kokoro (--tts kokoro): ef_dora (female), em_alex (male), em_santa\n"
            "Voxtral (--tts voxtral): es_female, es_male\n\nmacOS say (--tts say --voice NAME):\n" + say)
