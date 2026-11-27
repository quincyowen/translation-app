"""Speech recognition on the Apple Neural Engine (`--asr coreml`).

The model (Parakeet TDT 0.6B v3, Core ML conversion by FluidInference) runs in a small Swift
helper, `native/stasr` (build it with native/stasr/build.sh). It takes no GPU time, which leaves
the GPU to the translator and the voice; on base M1/M2 Macs that is the difference between
keeping up and falling behind.

How it maps onto StreamingASR: the helper is stateless. Every `chunk_s` the newest
`window_s` seconds of the current stream (default 14 s, about 0.17 s per update on an M1 Max;
10 s is ~20% cheaper but cut more sentences at the wrong place in tests) are transcribed from scratch. Words near the end
of the window get revised from one update to the next, exactly like parakeet-mlx's draft words,
and StreamingASR's time-based sentence cutting already handles that. Words that are about to
slide out of the window are frozen ("finalized") so a long unfinished sentence keeps its start.
A word is handed out only once two consecutive updates agree on it (local agreement): with no
audio after them the newest words, and whether a sentence ends there, change from update to
update; agreement costs ~1.2 s of extra lag (`--asr-no-confirm` turns it off).
Gate, pre-roll, held fragments and flushing are unchanged: a gate opening starts a fresh
CoreMLStream (pre-roll audio first), a gate closing decodes what is buffered and flushes.

Stalls: the Neural Engine is shared. When macOS runs Apple Intelligence (notification/mail summaries,
Writing Tools) an update can take 2-3 s instead of ~0.2 s (reproduced with Apple's on-device model:
2.7-3.3 s per update while it generates). The helper runs at user-interactive priority, which caps
that at ~3 s (9.5 s at default priority under continuous load) but cannot remove it; a warning is
logged, and on the service Mac Apple Intelligence (or at least notification summaries) should be off.
"""
import time
import json
import logging
import os
import pathlib
import re
import struct
import subprocess
import threading
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("asr")

SAMPLE_RATE = 16000
REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_HELPER = REPO / "native" / "stasr" / ".build" / "release" / "stasr"
MIN_WINDOW_S = 1.0  # very short windows are padded with silence at the end


@dataclass
class Token:
    text: str        # word piece; a piece that starts a word begins with a space
    start: float     # seconds from the start of the recognizer stream
    duration: float


class HelperError(RuntimeError):
    pass


class CoreMLHelper:
    """Runs `stasr serve` and transcribes 16 kHz mono windows through it."""

    def __init__(self, helper: str | os.PathLike | None = None, models: str | None = None,
                 precision: str = "int8-v2", units: str = "ane", ready_timeout: float = 300.0):
        path = pathlib.Path(helper) if helper else DEFAULT_HELPER
        if not path.exists():
            raise HelperError(f"helper not built ({path}); run native/stasr/build.sh")
        cmd = [str(path), "serve", "--precision", precision, "--units", units]
        if models:
            cmd += ["--models", str(pathlib.Path(models).expanduser())]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self._stderr: list[str] = []
        self._busy_warned = 0.0
        # A hung helper must not block the recognizer forever: no answer within this many seconds ->
        # HelperError, and CoreMLStream restarts it. Normal updates take ~0.2 s, Neural Engine stalls up to ~3 s.
        self.answer_timeout = 15.0
        threading.Thread(target=self._drain, daemon=True, name="stasr-log").start()
        self.lock = threading.Lock()
        self._args = (helper, models, precision, units, ready_timeout)
        line = self._readline(ready_timeout)
        msg = json.loads(line) if line else {"error": "helper exited: " + " | ".join(self._stderr[-3:])}
        if not msg.get("ready"):
            self.close()
            raise HelperError(msg.get("error", "helper did not start"))
        self.info = msg

    def _drain(self):
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            self._stderr.append(line)
            del self._stderr[:-20]
            log.debug("%s", line)

    def _readline(self, timeout: float | None = None) -> bytes:
        if timeout is None:
            return self.proc.stdout.readline()
        out: list[bytes] = []
        t = threading.Thread(target=lambda: out.append(self.proc.stdout.readline()), daemon=True)
        t.start(); t.join(timeout)
        if t.is_alive():
            self.proc.kill()
            raise HelperError(f"helper did not answer within {timeout:.0f} s")
        return out[0]

    def transcribe(self, audio: np.ndarray) -> tuple[list[Token], float]:
        """Returns (tokens with times from the start of `audio`, helper compute ms)."""
        audio = np.ascontiguousarray(audio, dtype="<f4")
        if len(audio) < MIN_WINDOW_S * SAMPLE_RATE:
            audio = np.concatenate([audio, np.zeros(int(MIN_WINDOW_S * SAMPLE_RATE) - len(audio), "<f4")])
        with self.lock:
            if self.proc.poll() is not None:
                raise HelperError("helper exited: " + " | ".join(self._stderr[-3:]))
            self.proc.stdin.write(struct.pack("<I", len(audio)) + audio.tobytes())
            self.proc.stdin.flush()
            line = self._readline(self.answer_timeout)
        if not line:
            raise HelperError("helper exited: " + " | ".join(self._stderr[-3:]))
        msg = json.loads(line)
        if "error" in msg:
            raise HelperError(msg["error"])
        ms = float(msg.get("ms", 0.0))
        if ms > 1500 and time.monotonic() - self._busy_warned > 60:
            self._busy_warned = time.monotonic()
            log.warning("Neural Engine busy: a recognizer update took %.1f s (usually Apple Intelligence on this Mac; "
                        "turn it off, or at least notification summaries, for services)", ms / 1000)
        return [Token(t, s, max(0.0, e - s)) for t, s, e in msg["tokens"]], ms

    def restart(self):
        self.close()
        self.__init__(*self._args)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(struct.pack("<I", 0)); self.proc.stdin.flush()
                self.proc.wait(timeout=3)
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()


def prepare(helper: str | None = None, models: str | None = None, precision: str = "int8-v2") -> bool:
    """`main.py --asr-prepare`: download the models if missing and compile them for the Neural Engine."""
    path = pathlib.Path(helper) if helper else DEFAULT_HELPER
    if not path.exists():
        log.error("Core ML helper not built (%s): run native/stasr/build.sh first", path)
        return False
    cmd = [str(path), "prepare", "--precision", precision] + (["--models", str(pathlib.Path(models).expanduser())] if models else [])
    log.info("Preparing the Neural Engine recognizer (first time: download + compile, about 1-2 minutes)...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stderr.splitlines():
        log.info("%s", line)
    ok = r.returncode == 0 and '"ready"' in r.stdout
    (log.info if ok else log.error)("Core ML recognizer %s", "ready" if ok else "prepare failed: " + r.stdout.strip())
    return ok


class CoreMLStream:
    """One recognizer stream (the time between a gate opening and closing).

    Same surface StreamingASR uses from StreamClock: `add(chunk, to_array)` and `tokens`
    (finalized + current draft tokens, times from the start of this stream)."""

    def __init__(self, helper: CoreMLHelper, window_s: float = 14.0, freeze_margin_s: float = 1.0,
                 holdback_s: float = 0.0, agree: bool = True):
        self.helper = helper
        # Local agreement: a word is handed out only once two consecutive updates agree on it
        # (same word, same sentence ending, start within 0.25 s). Each update re-transcribes the
        # window from scratch, and the newest words - especially whether a sentence ends there -
        # change as more audio arrives; a one-off misreading ("know's" for "know what cows") or a
        # premature period would otherwise be translated straight away. Costs one update (~1.2 s).
        self.agree = agree
        self._prev: list[tuple[str, float]] = []
        # Stream time up to which words were already confirmed once. Re-transcribing the window
        # sometimes rewrites older words ("yet." -> "yet"); those were checked already, so they no
        # longer block the newer words behind them.
        self._agreed_until = 0.0
        # Words ending in the last `holdback_s` of the window are left out until the next update:
        # with no audio after them the model tends to end the sentence there (a period where the
        # speaker only took a breath), which would cut sentences early. flush() releases them
        # (gate closing / pause), when the audio really has ended.
        self.holdback_s = holdback_s
        self.window_n = int(window_s * SAMPLE_RATE)
        self.freeze_margin_s = freeze_margin_s
        self.audio = np.zeros(0, np.float32)  # newest window_n samples of this stream
        self.n = 0                            # samples heard since the stream started
        self.final: list[Token] = []          # words that slid (nearly) out of the window
        self.final_until = 0.0                # stream time up to which tokens are final
        self.draft: list[Token] = []
        self.tokens: list[Token] = []
        self.last_ms = 0.0
        # The confirmed words end on an agreed full stop and the latest update starts a new sentence
        # after it (a capital letter) or has nothing after it yet: StreamingASR may send that sentence
        # now instead of waiting for the next confirmed word or a pause.
        self.settled_end = False
        self.settle_s = 0.9

    def add(self, chunk: np.ndarray, to_array=None) -> list[Token]:
        chunk = np.asarray(chunk, np.float32)
        self.n += len(chunk)
        self.audio = np.concatenate([self.audio, chunk])[-self.window_n:]
        w0 = (self.n - len(self.audio)) / SAMPLE_RATE  # stream time of the window's first sample
        if w0 > 0:
            # Words from the last draft that start in the window's first second are about to
            # lose their left context (or drop out entirely): freeze them as they were heard.
            edge = w0 + self.freeze_margin_s
            for word in _words(self.draft):
                if word[0].start >= edge:
                    break
                if word[0].start >= self.final_until - 0.04:
                    self.final += word
                    self.final_until = word[-1].start + word[-1].duration
        try:
            toks, self.last_ms = self.helper.transcribe(self.audio)
        except HelperError as e:
            log.error("Core ML recognizer failed (%s) - restarting it", e)
            self.helper.restart()
            toks, self.last_ms = self.helper.transcribe(self.audio)
        draft = [Token(t.text, t.start + w0, t.duration) for t in toks]
        if draft and not draft[0].text[:1].isspace():
            draft[0].text = " " + draft[0].text  # the window's first piece always starts a word
        # Drop pieces of words that are already final (allow 40 ms of re-timing jitter).
        words = [w for w in _words(draft) if w[0].start >= self.final_until - 0.04]
        self.draft = [t for w in words for t in w]
        w_end = self.n / SAMPLE_RATE
        stable: list[Token] = []
        n_stable = 0  # words in `stable`
        for w in words:
            if w[-1].start + w[-1].duration > w_end - self.holdback_s:
                break
            k = _key(w)
            agreed = any(pk == k and abs(ps - w[0].start) <= 0.25 for pk, ps in self._prev)
            if self.agree and w[0].start < self._agreed_until - 0.04:
                # Confirmed before; a full stop only counts if this update agrees on it too.
                stable += w if agreed else _no_sentence_end(w)
                n_stable += 1
                continue
            if self.agree and not agreed:
                # Same word, but only one of the two updates ends the sentence there ("come." / "come,"):
                # the recognizer keeps flipping that, and waiting for agreement held the whole sentence
                # until the next pause (up to ~6 s late). Send it as a comma instead; the sentence then
                # ends at the next agreed full stop, so no premature cut either.
                if _strip(k) and any(_strip(pk) == _strip(k) and abs(ps - w[0].start) <= 0.25 for pk, ps in self._prev):
                    stable += _no_sentence_end(w)
                    n_stable += 1
                    continue
                break
            stable += w
            n_stable += 1
        if stable:
            self._agreed_until = max(self._agreed_until, stable[-1].start + stable[-1].duration)
        self._prev = [(_key(w), w[0].start) for w in words]
        nxt = "".join(t.text for t in words[n_stable]).strip() if n_stable < len(words) else ""
        # With nothing after it, a full stop at the very end of the audio is often only a breath
        # ("...the age." -> "...the age, because"): then it counts only after settle_s of no words.
        quiet_after = bool(stable) and w_end - (stable[-1].start + stable[-1].duration) >= self.settle_s
        self.settled_end = (self.agree and bool(stable) and _key(_words(stable)[-1]).endswith(".")
                            and (nxt[:1].isupper() if nxt else quiet_after))
        self.tokens = self.final + stable
        return self.tokens

    def flush(self) -> list[Token]:
        """The audio ended (gate closing, pause): every word of the last update counts."""
        self.tokens = self.final + self.draft
        return self.tokens


_SENT_END = re.compile(r'[.!?…]+["”’»)\]]*$')


def _key(word: list[Token]) -> str:
    """Comparison key for local agreement: letters/digits, plus whether it ends a sentence."""
    text = "".join(t.text for t in word).strip()
    return "".join(c for c in text.lower() if c.isalnum() or c == "'") + ("." if _SENT_END.search(text) else "")


def _strip(key: str) -> str:
    """A _key without its sentence-ending flag."""
    return key[:-1] if key.endswith(".") else key


def _no_sentence_end(word: list[Token]) -> list[Token]:
    """The word with its sentence-ending punctuation turned into a comma ("come." -> "come,")."""
    last = word[-1]
    if not _SENT_END.search(last.text):
        return word
    text = re.sub(r'[.!?…]+(?=["”’»)\]]*$)', ",", last.text)  # keeps a closing quote
    if not text.strip():  # the period was a piece of its own
        text = ","
    return word[:-1] + [Token(text, last.start, last.duration)]


def _words(tokens: list[Token]) -> list[list[Token]]:
    words: list[list[Token]] = []
    for t in tokens:
        if not words or t.text[:1].isspace():
            words.append([])
        words[-1].append(t)
    return words
