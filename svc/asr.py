"""Streaming English speech recognition on Apple Silicon (parakeet-mlx)."""
import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from .segmenter import split_spans

log = logging.getLogger("asr")

SAMPLE_RATE = 16000


class StreamingASR:
    """Feeds audio to Parakeet and hands finished sentences to `on_sentence(text, t_start, t_end)`.

    t_start / t_end are seconds on the app's own audio clock (0 = first audio received),
    taken from the recognizer's word timestamps (about +/- 0.3 s).

    The recognizer keeps revising its most recent words (roughly the last 20 s with the
    default context), e.g. "chapter three" later becomes "chapter 3". So we never track a
    position in its text; we remember the time up to which words were already sent and
    rebuild the unsent text from the tokens after that time on every update.
    """

    def __init__(
        self,
        on_sentence: Callable[[str, float, float], None],
        model_id: str = "mlx-community/parakeet-tdt-0.6b-v3",
        chunk_s: float = 0.4,
        silence_rms: float = 0.004,
        silence_s: float = 1.2,
        recycle_s: float = 300.0,
        context_size: tuple[int, int] = (256, 256),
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

    def run(self, audio_q: "queue.Queue[np.ndarray]", stop: threading.Event) -> None:
        import mlx.core as mx
        from parakeet_mlx import from_pretrained

        log.info("Loading %s (first run downloads the model)...", self.model_id)
        model = from_pretrained(self.model_id)
        log.info("ASR ready")

        def open_stream():
            ctx = model.transcribe_stream(context_size=self.context_size)
            return ctx, ctx.__enter__()

        ctx, stream = open_stream()
        stream_t0 = 0.0  # audio time at which the current recognizer stream started
        sent_until = 0.0  # stream time up to which words have been handed out
        started = time.monotonic()
        buf: list[np.ndarray] = []
        buf_n = 0
        quiet = 0.0
        heard_speech = False
        was_active = False

        def emit(final: bool = False) -> None:
            nonlocal sent_until
            toks = [t for t in stream.result.tokens if t.start + t.duration / 2 >= sent_until]
            # A sentence's closing punctuation is sometimes re-timed to just after the
            # cut, so it shows up again on its own; it belongs to what was already sent.
            while toks and not any(c.isalnum() for c in toks[0].text):
                toks.pop(0)
            text, owner = "", []  # owner[i] = token that produced character i
            for t in toks:
                text += t.text
                owner += [t] * len(t.text)
            spans, _ = split_spans(text, final)
            for piece, a, b in spans:
                first, last = owner[a], owner[b - 1]
                t_start = stream_t0 + first.start
                self.on_sentence(piece, t_start, max(t_start, stream_t0 + last.start + last.duration))
                sent_until = last.start + last.duration

        try:
            while not stop.is_set():
                try:
                    block = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                buf.append(block)
                buf_n += len(block)
                if buf_n < self.chunk_n:
                    continue

                chunk = np.concatenate(buf).astype(np.float32)
                buf, buf_n = [], 0
                chunk_start = self.audio_t
                self.audio_t += len(chunk) / SAMPLE_RATE
                if self.session is not None:
                    self.session.audio_t = self.audio_t
                    self.session.write_mic(chunk)  # exactly what the gate heard, before gating

                if audio_q.qsize() > 50:
                    log.warning("Audio backlog %d blocks - ASR is falling behind", audio_q.qsize())

                rms = float(np.sqrt(np.mean(chunk ** 2)))
                # Speech gate: when the speaking mics are quiet (worship, or
                # the translator is switched off) the model only hears silence.
                if self.control is not None:
                    # The gate's hold timer runs on the audio clock, so it behaves the
                    # same even if processing briefly falls behind real time.
                    active = self.control.update_level(rms, now=chunk_start)
                    if active != was_active and self.session is not None:
                        self.session.gate_event(active, chunk_start)
                    was_active = active
                    if not active:
                        chunk = np.zeros_like(chunk)
                        rms = 0.0
                if rms < self.silence_rms:
                    quiet += len(chunk) / SAMPLE_RATE
                else:
                    quiet = 0.0
                    heard_speech = True

                stream.add_audio(mx.array(chunk))
                emit()

                if quiet >= self.silence_s and heard_speech:
                    emit(final=True)
                    heard_speech = False
                    # Restart the stream occasionally so a 90-minute service
                    # never builds up one enormous context.
                    if time.monotonic() - started > self.recycle_s:
                        ctx.__exit__(None, None, None)
                        ctx, stream = open_stream()
                        stream_t0, sent_until = self.audio_t, 0.0
                        started = time.monotonic()
                        log.info("ASR stream recycled")
        finally:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
