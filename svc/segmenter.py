"""Turns a growing live transcript into complete, translatable chunks.

The ASR keeps one running transcript. Each time it grows we call
``Segmenter.update(full_text)`` and get back any newly *finished* sentences.
A sentence counts as finished once the next sentence has started (so we know
the punctuation was real), when the speaker pauses (``final=True``), or when
a run-on gets too long to wait for.
"""
import re

# Sentence-ending punctuation, optional closing quote/bracket, then whitespace.
# Requiring the whitespace means the last sentence is held back until more
# text arrives or the speaker pauses.
SENT_END = re.compile(r'[.!?…]+["”’)\]]*\s+')


class Segmenter:
    def __init__(self, max_chars: int = 220):
        self.max_chars = max_chars
        self.done = 0  # characters of the transcript already handed out

    def reset(self) -> None:
        self.done = 0

    def update(self, text: str, final: bool = False) -> list[str]:
        return [p for p, _, _ in self.update_spans(text, final)]

    def update_spans(self, text: str, final: bool = False) -> list[tuple[str, int, int]]:
        """Like update(), but each piece comes with its (start, end) character
        positions in `text`, so callers can look up when it was spoken."""
        base = self.done
        pending = text[base:]
        out: list[tuple[str, int, int]] = []
        cut = 0

        def add(raw: str, at: int) -> None:
            piece = raw.strip()
            if piece:
                lead = len(raw) - len(raw.lstrip())
                out.append((piece, base + at + lead, base + at + lead + len(piece)))

        for m in SENT_END.finditer(pending):
            add(pending[cut:m.end()], cut)
            cut = m.end()

        rest = pending[cut:]

        # A speaker who rolls on without a full stop shouldn't stall the
        # translation: split long runs at a comma, else at a space.
        while len(rest) > self.max_chars:
            idx = rest.rfind(", ", 0, self.max_chars)
            if idx < self.max_chars // 2:
                idx = rest.rfind(" ", 0, self.max_chars)
            if idx <= 0:
                idx = self.max_chars
            add(rest[: idx + 1], cut)
            rest = rest[idx + 1:]
            cut += idx + 1

        if final and rest.strip():
            add(rest, cut)
            cut = len(pending)

        self.done += cut
        return out
