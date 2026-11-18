"""Streaming English speech recognition on Apple Silicon (parakeet-mlx)."""
import logging
import queue
import threading
import time
from dataclasses import replace
from typing import Callable

import numpy as np

from .segmenter import split_spans

log = logging.getLogger("asr")

SAMPLE_RATE = 16000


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
    every `chunk_s` and only while the gate is open. Each run re-processes its whole draft
    window (`context_size`, default 128/128 encoder frames, about 10 s); 128 measured about
    47% less work than 256/256 on an M1 Max (RTF 0.19 vs 0.35) with ~1% word difference.
    """

    def __init__(
        self,
        on_sentence: Callable[[str, float, float], None],
        model_id: str = "mlx-community/parakeet-tdt-0.6b-v3",
        chunk_s: float = 1.2,
        silence_rms: float = 0.004,
        silence_s: float = 1.2,
        recycle_s: float = 300.0,
        context_size: tuple[int, int] = (128, 128),
        control=None,
        session=None,
    ):
        self.control = control
        self.session = session
        self.on_sentence = on_sentence
        self.model_id = model_id
        self.chunk_s = chunk_s
        self.chunk_n = int(chunk_s * SAMPLE_RATE)
        self.silence_rms = silence_rms
        self.silence_s = silence_s
        self.recycle_s = recycle_s
        self.context_size = context_size
        self.audio_t = 0.0  # seconds of audio consumed so far
        self.stream_t0 = 0.0  # audio time at which the current recognizer stream started

    def run(self, audio_q: "queue.Queue[np.ndarray]", stop: threading.Event) -> None:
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

        last_word = ""  # last word handed out, letters and digits only

        def key(word: list) -> str:
            return "".join(c for t in word for c in t.text.lower() if c.isalnum())

        def emit(final: bool = False) -> None:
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
            spans, _ = split_spans(text, final)
            for piece, a, b in spans:
                first, last = owner[a], owner[b - 1]
                t_start = stream_t0 + first.start
                self.on_sentence(piece, t_start, max(t_start, stream_t0 + last.start + last.duration))
                sent_until = last.start + last.duration
                last_word = "".join(c for c in piece.rsplit(None, 1)[-1].lower() if c.isalnum())

        try:
            while not stop.is_set():
                try:
                    block = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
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
                                clock.add(np.concatenate(buf), mx.array)
                            emit(final=True)
                            ctx.__exit__(None, None, None)
                            ctx, clock = None, None
                        buf, buf_n, quiet, heard_speech = [], 0, 0.0, False
                        continue  # recognizer idle while the gate is closed
                    if ctx is None:  # gate just opened: fresh stream on the app's audio clock
                        self.stream_t0 = stream_t0 = block_start
                        ctx, clock = open_stream()
                        sent_until, last_word = 0.0, ""
                        started = time.monotonic()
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
                clock.add(np.concatenate(buf), mx.array)
                buf, buf_n = [], 0
                emit()

                if pause:
                    emit(final=True)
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
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            except Exception:
                pass
