"""Turns a growing live transcript into complete, translatable chunks.

``Segmenter.update(full_text)`` returns any newly *finished* sentences of a transcript
that only ever grows. The live ASR can't rely on that (the recognizer revises its
recent words), so it calls ``split_spans`` on just the not-yet-sent text each time.
A sentence counts as finished once the next sentence has started (so we know
the punctuation was real), when the speaker pauses (``final=True``), or when
a run-on gets too long to wait for.
"""
import re

# Sentence-ending punctuation, optional closing quote/bracket, then whitespace.
# Requiring the whitespace means the last sentence is held back until more
# text arrives or the speaker pauses.
SENT_END = re.compile(r'[.!?…]+["”’)\]]*\s+')
# A single full stop after a title or an initial ("Mr. Smith", "C. S. Lewis", "4 B.C. and") or before a lower-case
# word ("3 p.m. we pray") does not end the sentence.
_ABBR = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Rev|Prof|Gen|Mt|vs)|\b[A-Za-z])\.$")


# A run-on with no usable comma is cut just before a clause word, so the next piece starts a clause
# ("... wasn't community | because this is the friendliest church I've ever been to.") instead of
# leaving a fragment that is translated alone (Nov 29 live test: "I've ever been to." -> "He visto jamás.").
_CLAUSE = re.compile(r" (?=(?:because|and|but|so|or|that|which|who|when|where|while|if|then|until|unless|"
                     r"although|though)\b)", re.I)
# A held fragment that stops on one of these words ("... moving to the") cannot run on into a new sentence that
# starts with one of the STARTERS; if the next speech does, the speaker dropped the thought and started over.
_DANGLING = {"the", "a", "an", "to", "of", "for", "in", "on", "at", "with", "from", "into", "about", "my", "our",
             "your", "his", "their", "its"}
_STARTERS = {"because", "but", "and", "so", "then", "now", "well", "yeah", "okay", "if", "when", "while",
             "although", "we", "you", "he", "she", "they", "it", "this", "that", "these", "those", "there", "what",
             "how", "why", "who", "let", "i", "i'm", "i've"}


def fragment_breaks(held: str, nxt: str) -> bool:
    """True when the held, unfinished fragment `held` should be sent on its own rather than joined to `nxt`:
    it stops on an article or preposition and `nxt` starts a new sentence with a capitalized clause word
    ("When are you moving to the" + "Because there are people who ..."). A name ("to the" + "Bahamas") or a
    lower-case continuation still joins."""
    last = held.rstrip().rsplit(None, 1)[-1].lower() if held.strip() else ""
    first = nxt.lstrip().split(None, 1)[0] if nxt.strip() else ""
    word = first.strip(",.;:!?\"'“”").lower().replace("’", "'")
    return last in _DANGLING and first[:1].isupper() and word in _STARTERS


def _not_an_end(text: str, m) -> bool:
    if m.group().strip() != ".":
        return False
    return bool(_ABBR.search(text[:m.start() + 1])) or text[m.end():m.end() + 1].islower()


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
        out, cut = split_spans(text[base:], final, self.max_chars)
        self.done += cut
        return [(p, base + a, base + b) for p, a, b in out]


def split_spans(pending: str, final: bool = False, max_chars: int = 220) -> tuple[list[tuple[str, int, int]], int]:
    """Finished pieces of `pending` as (text, start, end) character positions, plus how
    many characters they used up. The unfinished tail is left for next time."""
    out: list[tuple[str, int, int]] = []
    cut = 0

    def add(raw: str, at: int) -> None:
        piece = raw.strip()
        if piece:
            lead = len(raw) - len(raw.lstrip())
            out.append((piece, at + lead, at + lead + len(piece)))

    for m in SENT_END.finditer(pending):
        if _not_an_end(pending, m):
            continue
        add(pending[cut:m.end()], cut)
        cut = m.end()

    rest = pending[cut:]

    # A speaker who rolls on without a full stop shouldn't stall the
    # translation: split long runs at a comma, else before a clause word, else at a space.
    while len(rest) > max_chars:
        idx = rest.rfind(", ", 0, max_chars)
        if idx < max_chars // 2:
            idx = max((m.start() for m in _CLAUSE.finditer(rest, 0, max_chars)), default=-1)
        if idx < max_chars // 2:
            idx = rest.rfind(" ", 0, max_chars)
        if idx <= 0:
            idx = max_chars
        add(rest[: idx + 1], cut)
        rest = rest[idx + 1:]
        cut += idx + 1

    if final and rest.strip():
        add(rest, cut)
        cut = len(pending)

    return out, cut
