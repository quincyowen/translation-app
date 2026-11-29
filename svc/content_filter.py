"""Explicit-content filter for everything listeners see or hear.

* ``mask(text)``  -> for captions and the default transcript files: "f***", "m*****"
* ``omit(text)``  -> for the Spanish voice: the word is dropped, so nothing explicit is spoken

Matching is whole-word and case/accent-insensitive. The lists are deliberately church-aware: words
that occur in Scripture or normal preaching are NOT filtered ("hell", "damnation", "ass" (donkey),
"bastard" (KJV Heb 12:8), "infierno", "condenación", "asno"). Spanish words that are clean in most of
Latin America but rude in some regions ("coger", "concha", "polla", "pisto") are also left alone.
Add site-specific words with an extra file (one word or regex per line, ``#`` comments).
"""
import re
import unicodedata
from pathlib import Path

# Each entry is a regex for ONE word (no \b; boundaries are added). Keep them lower-case, unaccented.
EN = [
    r"f+u+c+k+\w*", r"motherf\w*", r"\w*fuck\w*", r"f\*+k\w*",
    r"shit\w*", r"bullshit\w*", r"horseshit", r"shitt\w*",
    r"bitch\w*", r"son of a bitch",
    r"asshole\w*", r"arsehole\w*", r"dumbass\w*", r"smartass\w*", r"badass\w*",
    r"goddamn\w*", r"god damn\w*", r"damn", r"damnit", r"dammit", r"damn it",
    r"cunt\w*", r"dick(?:head|s)?", r"cock(?:sucker\w*)?", r"puss(?:y|ies)",
    r"piss(?:ed|ing)?(?: off)?", r"twat\w*", r"wank\w*", r"bollocks", r"prick\w*",
    r"slut\w*", r"whore\w*", r"skank\w*", r"jackoff", r"jerkoff",
    r"nigg\w*", r"fag(?:s|got\w*)?", r"retard(?:s|ed)?", r"porn\w*",
    r"dipshit\w*", r"apeshit", r"chickenshit\w*", r"jackass\w*", r"douche\w*", r"asshat\w*",
    r"wtf", r"stfu", r"sh!t\w*", r"b!tch\w*",  # chat abbreviations and "!" spellings
    r"fck\w*", r"f-ck\w*", r"sh1t\w*", r"b1tch\w*", r"a\$\$\w*", r"\$h[i1]t\w*",  # digit and symbol spellings
    r"tits", r"titties", r"boobs", r"blowjob\w*", r"handjob\w*", r"dildo\w*", r"horny",  # sexual slang
    r"f\*+ck\w*", r"sh\*+t\w*", r"b\*+tch\w*", r"a\*+hole\w*",  # self-censored spellings ("f*ck", "sh*t")
]
ES = [
    r"mierd\w*", r"put[oa]s?", r"putaz[oa]s?", r"hijo de puta", r"hijos de puta", r"hijueputa\w*",
    r"pendej\w*", r"cabron\w*", r"chingad\w*", r"ching(?:ar|o|a|as|an|ue|uen)", r"chingon\w*",
    r"verga\w*", r"vergud[oa]s?", r"cono", r"jod(?:er|ete|anse|an)", r"jodid\w*", r"carajo",
    r"culero\w*", r"culer[ao]s?", r"maric[oa]n\w*", r"marica\w*", r"pinche\w*", r"cojon\w*",
    r"huev[oó]n\w*", r"gilipollas", r"malparid\w*", r"mamon\w*", r"pija", r"pijas",
    r"zorra\w*", r"ramera(?:s)?", r"porno\w*", r"maldit[oa] sea", r"comemierd\w*", r"puneta\w*", r"mamaguev\w*",
    r"culo(?:s)?", r"cagad[oa]s?", r"cagar", r"me cago", r"pelotud\w*", r"bolud\w*", r"joto(?:s)?", r"cojud\w*",
    r"hdp", r"ptm", r"ctm",  # chat abbreviations
    r"tetas", r"mamadas?", r"foll(?:ar|ando|ado|amos|an|e|en)", r"cachond[oa]s?", r"chupapolla\w*",
    r"pingas?",  # sexual slang
    r"m\*+erd\w*", r"m\*+rd\w*", r"p\*+t[oa]s?", r"p\*+nche\w*", r"pend\*+j\w*",  # self-censored ("m*erda", "p*ta")
]
# "vergu\w*" used to be listed and masked "vergüenza" (shame) in a live sermon; only "vergudo/a" is vulgar.
# NOTE: "ramera" is used by the RV1960 (Rahab, Rev 17); it is listed because the translator could pick it
# for a casual English word, but preachers quoting Scripture may want it allowed: see ALLOW below.
ALLOW_DEFAULT = {"ramera", "rameras", "shittim",  # Rahab (Josh 2), acacia wood (Ex 25)
                 "zorras"}  # foxes (RV1960 Mt 8:20 "Las zorras tienen guaridas", Cnt 2:15, Jue 15:4)
# Scripture phrases where a listed word is the ordinary one: the cock crowing (Peter's denial, KJV) and
# "kick against the pricks" (Acts 9:5, 26:14 KJV).
_COCK_AFTER = re.compile(r"\s+(?:crow|crew|crows|crowed|crowing|had crowed)\b")
_PRICKS_BEFORE = re.compile(r"against\s+the\s+$")


def _fold(s: str) -> str:
    """lower-case and strip accents but keep string length identical (so spans map back)."""
    out = []
    for ch in s:
        d = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in d if unicodedata.category(c) != "Mn")
        out.append(base.lower()[:1] if base else ch.lower()[:1] or ch)
    return "".join(out)


def _is_scripture(folded: str, a: int, b: int) -> bool:
    """'cock' right before crow/crew ("before the cock crow"), 'pricks' right after "against the"."""
    word = folded[a:b]
    if word == "cock":
        return bool(_COCK_AFTER.match(folded[b:]))
    if word == "pricks":
        return bool(_PRICKS_BEFORE.search(folded[:a]))
    return False


def _is_name(text: str, a: int, b: int) -> bool:
    """'Dick' written as a name: capital D and a capitalized word right next to it ("Dick Johnson", "Moby Dick",
    "Philip K. Dick"). The lower-case slang, "Dick move" and "dickhead" are still caught."""
    if text[a:b] != "Dick":
        return False
    return bool(re.match(r"\s+[A-Z][a-z]", text[b:]) or re.search(r"[A-Z][a-z]*\.?\s+$", text[:a]))


class ContentFilter:
    def __init__(self, extra_file: str | None = None, allow: set[str] | None = None):
        words = EN + ES
        if extra_file and Path(extra_file).exists():
            for line in Path(extra_file).read_text(encoding="utf-8").splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    words.append(_fold(line))
        self.allow = {_fold(w) for w in (ALLOW_DEFAULT if allow is None else allow)}
        # longest alternatives first so "son of a bitch" wins over "bitch"
        words = sorted(set(words), key=len, reverse=True)
        self.rx = re.compile(r"(?<![\w*])(?:" + "|".join(w.replace(" ", r"\s+") for w in words) + r")(?![\w*])")

    def _spans(self, text: str):
        folded = _fold(text)
        for m in self.rx.finditer(folded):
            if (m.group(0) not in self.allow and not _is_name(text, m.start(), m.end())
                    and not _is_scripture(folded, m.start(), m.end())):
                yield m.start(), m.end()

    def has(self, text: str) -> bool:
        return any(True for _ in self._spans(text))

    def mask(self, text: str) -> str:
        out, last = [], 0
        for a, b in self._spans(text):
            word = text[a:b]
            out.append(text[last:a])
            out.append(word[0] + "".join("*" if c.isalnum() else c for c in word[1:]))
            last = b
        out.append(text[last:])
        return "".join(out)

    def omit(self, text: str) -> str:
        out, last = [], 0
        for a, b in self._spans(text):
            out.append(text[last:a])
            last = b
        out.append(text[last:])
        s = "".join(out)
        s = re.sub(r"\(\s*\)|\[\s*\]|«\s*»|“\s*”", " ", s)  # brackets or quotes left empty by a removed word
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
        s = re.sub(r"([¡¿])\s+", r"\1", s)
        s = re.sub(r"[,;:]+\s*([.!?…])", r"\1", s)
        s = re.sub(r"([,;:])\s*[,;:]+", r"\1", s)
        s = re.sub(r"\s{2,}", " ", s).strip()
        s = re.sub(r"^[,;:]\s*", "", s)
        # nothing left but punctuation (e.g. "Damn!" -> "!"): speak nothing
        if not any(c.isalnum() for c in s):
            return ""
        return s


class NoFilter:
    def has(self, text): return False
    def mask(self, text): return text
    def omit(self, text): return text
