"""Streaming English speech recognition on Apple Silicon: parakeet-mlx on the GPU (default) or
Parakeet on the Neural Engine through the Core ML helper (`backend="coreml"`, see asr_coreml.py)."""
import collections
import logging
import queue
import re
import threading
import time
from dataclasses import replace
from typing import Callable

import numpy as np

from .segmenter import fragment_breaks, split_spans

log = logging.getLogger("asr")

SAMPLE_RATE = 16000

# A piece "ends a sentence" if its last visible character is sentence-ending punctuation
# (ASCII, Unicode ellipsis, CJK/Arabic full stops), optionally followed by closing quotes/brackets.
# Spanish opening marks (¿ ¡) only ever start a sentence, so they never count.
_SENT_DONE = re.compile(r'[.!?…。！？؟‼⁇⁈⁉]+["”’»›)\]]*\s*$')


def ends_sentence(text: str) -> bool:
    return bool(_SENT_DONE.search(text))


def default_chunk_s(backend: str) -> float:
    """Seconds of audio per recognizer update when --asr-chunk is not given. coreml: 0.6 s - its words wait for two
    agreeing updates, so a shorter update cuts that wait (sermon clip: lag 2.7 -> 1.6-2.4 s, same words, Neural
    Engine work 0.13 -> 0.25 s per s of audio). mlx: 1.2 s (GPU time matters more there)."""
    return 0.6 if backend == "coreml" else 1.2


class StreamClock:
    """Puts parakeet-mlx streaming token times on the stream's own clock.

    The library reports each token's time from the start of the window it was decoded in,
    not from the start of the stream. Each add_audio() re-decodes a draft window of the
    last `drop_size` encoder frames (about 20 s); tokens that slide out of it become final,
    timed from where the previous draft window began.
    """

    def __init__(self, model, stream):
        pre = model.preprocessor_config
        self.hop = pre.hop_length
        self.sub = model.encoder_config.subsampling_factor
        self.frame_s = self.hop * self.sub / pre.sample_rate
        self.stream = stream
        self.mel_frames = 0
        self.draft_off = 0.0
        self.final: list = []
        self.tokens: list = []  # finalized + current draft, in stream time

    def add(self, chunk: np.ndarray, to_array=lambda x: x) -> list:
        st = self.stream
        before = len(st.audio_buffer)
        st.add_audio(to_array(chunk))
        self.mel_frames += (before + len(chunk) - len(st.audio_buffer)) // self.hop
        off = self.draft_off
        self.final += [replace(t, start=t.start + off) for t in st.finalized_tokens[len(self.final):]]
        self.draft_off = max(0, self.mel_frames // self.sub - st.drop_size) * self.frame_s
        self.tokens = self.final + [replace(t, start=t.start + self.draft_off) for t in st.draft_tokens]
        return self.tokens


class StreamingASR:
    """Feeds audio to Parakeet and hands finished sentences to `on_sentence(text, t_start, t_end)`.

    t_start / t_end are seconds on the app's own audio clock (0 = first audio received),
    taken from the recognizer's word timestamps via StreamClock (about +/- 0.3 s).

    The recognizer keeps revising its most recent words (roughly the last 20 s with the
    default context), e.g. "chapter three" later becomes "chapter 3". So we never track a
    position in its text; we remember the time up to which words were already sent and
    rebuild the unsent text from the tokens after that time on every update.

    The gate and pause detection work on each incoming block (0.1 s); the recognizer runs
    every `chunk_s` and only while the gate is open. When the gate closes or the speaker
    pauses, a trailing piece that does not end a sentence ("It's the") is held back instead
    of being translated (a small LLM invents an ending for fragments) and joined to the first
    text after speech resumes; after `hold_max_s` of audio with no new words, or when the
    audio input stops, it is sent on its own so nothing is lost. When the gate opens, the fresh
    recognizer stream is first fed `pre_roll_s` of the audio from just before the opening
    (a ring buffer), so the first word is not clipped; timecodes stay on the app clock. Each run re-processes its whole draft
    window (`context_size`, default 128/128 encoder frames, about 10 s); 128 measured about
    47% less work than 256/256 on an M1 Max (RTF 0.19 vs 0.35) with ~1% word difference.
    """

    def __init__(
        self,
        on_sentence: Callable[[str, float, float], None],
        model_id: str = "mlx-community/parakeet-tdt-0.6b-v3",
        chunk_s: float | None = None,  # None = default_chunk_s(backend)
        silence_rms: float = 0.004,
        silence_s: float = 1.2,
        recycle_s: float = 300.0,
        context_size: tuple[int, int] = (128, 128),
        pre_roll_s: float = 0.5,
        hold_max_s: float = 8.0,
        control=None,
        session=None,
        backend: str = "mlx",
        window_s: float = 14.0,
        coreml_helper: str | None = None,
        coreml_models: str | None = None,
        coreml_confirm: bool = True,
    ):
        self.control = control
        self.session = session
        self.backend = backend  # "mlx" (parakeet-mlx, GPU) or "coreml" (Neural Engine helper, see asr_coreml.py)
        self.window_s = window_s  # coreml: seconds of audio re-transcribed every update
        self.coreml_helper = coreml_helper
        self.coreml_models = coreml_models
        self.coreml_confirm = coreml_confirm  # coreml: words need two agreeing updates (see CoreMLStream)
        self.on_sentence = on_sentence
        self.model_id = model_id
        self.chunk_s = chunk_s
        self.chunk_n = int((chunk_s or default_chunk_s(backend)) * SAMPLE_RATE)
        self.silence_rms = silence_rms
        self.silence_s = silence_s
        self.recycle_s = recycle_s
        self.context_size = context_size
        self.pre_roll_s = max(0.0, pre_roll_s)
        self.hold_max_s = hold_max_s  # <= 0: never hold fragments (old behaviour)
        self.held = None  # (text, t_start, t_end, audio time when first held) of an unfinished piece
        self.audio_t = 0.0  # seconds of audio consumed so far
        self.stream_t0 = 0.0  # audio time at which the current recognizer stream started

    def _open_backend(self):
        """Returns (open_stream, to_array, helper). open_stream() -> (ctx, clock), where clock has
        add(chunk, to_array) and .tokens on the stream's own clock, and ctx.__exit__ ends the stream."""
        helper = None
        if self.backend == "coreml":
            from . import asr_coreml
            try:
                helper = asr_coreml.CoreMLHelper(self.coreml_helper, self.coreml_models)
            except Exception as e:
                log.error("Core ML recognizer unavailable (%s) - falling back to parakeet-mlx on the GPU. "
                          "To use the Neural Engine: native/stasr/build.sh, then main.py --asr-prepare", e)
                self.backend = "mlx"
            else:
                log.info("ASR ready: Parakeet v3 on the Neural Engine (Core ML, %.0f s window, loaded in %.1fs)",
                         self.window_s, helper.info.get("load_s", 0.0))

                class _Stream:
                    def __exit__(self, *a):
                        pass

                def open_stream():
                    return _Stream(), asr_coreml.CoreMLStream(helper, self.window_s, agree=self.coreml_confirm)
                return open_stream, (lambda x: x), helper

        import mlx.core as mx
        from parakeet_mlx import from_pretrained

        log.info("Loading %s (first run downloads the model)...", self.model_id)
        model = from_pretrained(self.model_id)
        try:
            mx.clear_cache()  # drop load-time buffers from MLX's cache
        except Exception:
            pass
        log.info("ASR ready (context %s encoder frames)", self.context_size)

        def open_stream():
            ctx = model.transcribe_stream(context_size=self.context_size)
            stream = ctx.__enter__()
            return ctx, StreamClock(model, stream)
        return open_stream, mx.array, None

    def run(self, audio_q: "queue.Queue[np.ndarray]", stop: threading.Event) -> None:
        open_stream, to_array, helper = self._open_backend()
        if self.chunk_s is None:  # backend is final now (coreml may have fallen back to mlx)
            self.chunk_n = int(default_chunk_s(self.backend) * SAMPLE_RATE)

        # With a speech gate, the recognizer only runs while the gate is open: on close the pending
        # audio is decoded and flushed once and the stream is closed; on open a fresh stream starts
        # with stream_t0 = the audio time of the opening block, so timecodes stay on the app clock.
        gated = self.control is not None
        ctx, clock = (None, None) if gated else open_stream()
        stream_t0 = 0.0  # audio time at which the current recognizer stream started
        sent_until = 0.0  # stream time up to which words have been handed out
        started = time.monotonic()
        buf: list[np.ndarray] = []
        buf_n = 0
        quiet = 0.0
        heard_speech = False
        was_active = False
        warned_at = -1e9
        # Audio heard while the gate is closed, newest last, at most pre_roll_s long: fed to the
        # fresh stream when the gate opens. Only closed-gate blocks go in, so nothing is decoded twice.
        pre_roll: "collections.deque[np.ndarray]" = collections.deque()
        pre_roll_n = 0
        pre_roll_max = int(self.pre_roll_s * SAMPLE_RATE)
        idle_since = time.monotonic()

        last_word = ""  # last word handed out, letters and digits only

        def key(word: list) -> str:
            return "".join(c for t in word for c in t.text.lower() if c.isalnum())

        def deliver(piece: str, t_start: float, t_end: float) -> None:
            if self.held is not None and fragment_breaks(self.held[0], piece):
                flush_held("speaker started a new sentence")  # "... moving to the" + "Because there are ..."
            if self.held is not None:  # join the held fragment to the first text after it
                h_text, h_start, _, _ = self.held
                self.held = None
                piece, t_start = h_text + " " + piece, h_start
            self.on_sentence(piece, t_start, t_end)

        def flush_held(reason: str) -> None:
            if self.held is not None:
                text, ts, te, _ = self.held
                self.held = None
                log.info("Sending held fragment (%s): %s", reason, text)
                self.on_sentence(text, ts, te)

        def emit(final: bool = False, hold: bool = False) -> None:
            """Hand out finished pieces. `hold` (gate closing / pause): an unfinished last piece is
            kept in self.held instead of being sent."""
            nonlocal sent_until, last_word
            # Cut on whole words: tokens are word pieces, and a re-timed piece on the wrong
            # side of the cut would leave a fragment ("ake redients").
            words: list[list] = []
            for t in clock.tokens:
                if not words or t.text[:1].isspace():
                    words.append([])
                words[-1].append(t)
            # A word that starts before the cut belongs to what was already sent, even if
            # the recognizer has since rewritten it ("three." -> "3.").
            words = [w for w in words if w[0].start >= sent_until - 0.1]
            # The last word sent is sometimes stretched or re-timed to just past the cut
            # (the same "yet." again, or its closing punctuation alone); it was already sent.
            while words and (not key(words[0]) or
                             (key(words[0]) == last_word and words[0][0].start < sent_until + 0.5)):
                words.pop(0)
            text, owner = "", []  # owner[i] = token that produced character i
            for t in (t for w in words for t in w):
                text += t.text
                owner += [t] * len(t.text)
            if not final and owner and getattr(clock, "settled_end", False) and ends_sentence(text):
                # coreml: two updates agreed on this full stop and the recognizer starts a new sentence
                # after it (or hears nothing yet), so the sentence is finished. Without this it waited for
                # the next confirmed word or a 1.2 s pause (an aside like "That's right." came ~6 s late).
                text += " "
                owner.append(owner[-1])
            spans, _ = split_spans(text, final)
            for i, (piece, a, b) in enumerate(spans):
                first, last = owner[a], owner[b - 1]
                t_start = stream_t0 + first.start
                t_end = max(t_start, stream_t0 + last.start + last.duration)
                if hold and self.hold_max_s > 0 and i == len(spans) - 1 and not ends_sentence(piece):
                    if self.held is not None:  # still unfinished: grow the held piece, keep its first time
                        h_text, h_start, _, h_at = self.held
                        self.held = (h_text + " " + piece, h_start, t_end, h_at)
                    else:
                        self.held = (piece, t_start, t_end, self.audio_t)
                    log.info("Holding unfinished fragment until speech resumes: %s", self.held[0])
                else:
                    deliver(piece, t_start, t_end)
                sent_until = last.start + last.duration
                last_word = "".join(c for c in piece.rsplit(None, 1)[-1].lower() if c.isalnum())

        try:
            while not stop.is_set():
                try:
                    block = audio_q.get(timeout=0.2)
                except queue.Empty:
                    # The audio input stopped (end of a test file): don't sit on a held fragment.
                    if self.held is not None and time.monotonic() - idle_since > 1.0:
                        flush_held("audio stopped")
                    continue
                idle_since = time.monotonic()
                block = np.asarray(block, dtype=np.float32)
                block_start = self.audio_t
                self.audio_t += len(block) / SAMPLE_RATE
                if self.session is not None:
                    self.session.audio_t = self.audio_t
                    self.session.write_mic(block)  # exactly what the gate heard, before gating

                if audio_q.qsize() > 50 and time.monotonic() - warned_at > 10:
                    warned_at = time.monotonic()
                    log.warning("Audio backlog %d blocks - ASR is falling behind", audio_q.qsize())

                rms = float(np.sqrt(np.mean(block ** 2)))
                # Speech gate: when the speaking mics are quiet (worship, or
                # the translator is switched off) the model only hears silence.
                if self.control is not None:
                    # The gate's hold timer runs on the audio clock, so it behaves the
                    # same even if processing briefly falls behind real time.
                    active = self.control.update_level(rms, now=block_start)
                    if active != was_active and self.session is not None:
                        self.session.gate_event(active, block_start)
                    was_active = active
                    if not active:
                        if ctx is not None:  # gate just closed: decode what is buffered, flush, stop the stream
                            if buf:
                                clock.add(np.concatenate(buf), to_array)
                            getattr(clock, "flush", lambda: None)()  # coreml: release the last, not yet confirmed words
                            emit(final=True, hold=True)
                            ctx.__exit__(None, None, None)
                            ctx, clock = None, None
                            pre_roll.clear(); pre_roll_n = 0
                        buf, buf_n, quiet, heard_speech = [], 0, 0.0, False
                        if self.held is not None and self.audio_t - self.held[3] >= self.hold_max_s:
                            flush_held("gate stayed closed")
                        if pre_roll_max > 0:
                            pre_roll.append(block); pre_roll_n += len(block)
                            while pre_roll and pre_roll_n - len(pre_roll[0]) >= pre_roll_max:
                                pre_roll_n -= len(pre_roll.popleft())
                        continue  # recognizer idle while the gate is closed
                    if ctx is None:  # gate just opened: fresh stream on the app's audio clock
                        lead = np.concatenate(list(pre_roll))[-pre_roll_max:] if pre_roll else np.zeros(0, np.float32)
                        pre_roll.clear(); pre_roll_n = 0
                        # The stream starts `len(lead)` samples before this block, so its token times
                        # (measured from the stream's first sample) stay on the app clock.
                        self.stream_t0 = stream_t0 = block_start - len(lead) / SAMPLE_RATE
                        ctx, clock = open_stream()
                        sent_until, last_word = 0.0, ""
                        started = time.monotonic()
                        if len(lead):
                            buf.append(lead); buf_n += len(lead)
                # Gate open but nothing new recognized for hold_max_s (noise held the gate open):
                # send the held fragment alone rather than sit on it.
                if (self.held is not None and self.audio_t - self.held[3] >= self.hold_max_s
                        and not any(t.start >= sent_until and t.text.strip() for t in clock.tokens)):
                    flush_held("no new words")
                if rms < self.silence_rms:
                    quiet += len(block) / SAMPLE_RATE
                else:
                    quiet = 0.0
                    heard_speech = True

                buf.append(block)
                buf_n += len(block)
                pause = quiet >= self.silence_s and heard_speech
                if buf_n < self.chunk_n and not pause:
                    continue
                clock.add(np.concatenate(buf), to_array)
                buf, buf_n = [], 0
                emit()

                if pause:
                    # A mid-sentence pause ("It's the" ... ) is held too, and joined to what follows.
                    getattr(clock, "flush", lambda: None)()  # coreml: release the last, not yet confirmed words
                    emit(final=True, hold=True)
                    heard_speech = False
                    # Restart the stream occasionally so a 90-minute service
                    # never builds up one enormous context.
                    if time.monotonic() - started > self.recycle_s:
                        ctx.__exit__(None, None, None)
                        ctx, clock = open_stream()
                        self.stream_t0 = stream_t0 = self.audio_t
                        sent_until, last_word = 0.0, ""
                        started = time.monotonic()
                        log.info("ASR stream recycled")
        finally:
            try:
                flush_held("stopping")
            except Exception:
                pass
            try:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            except Exception:
                pass
            if helper is not None:
                helper.close()
