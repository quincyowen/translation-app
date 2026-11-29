"""English -> Spanish translation.

``OpusTranslator`` is fully offline (Helsinki-NLP Opus-MT).
``LLMTranslator`` is offline too: a local Gemma 3 instruction model through mlx-lm, sized to the Mac's
memory: small 4B by default (auto); medium 12B (>= 24 GB) and large 27B (>= 48 GB) only via --llm-tier. It follows the sermon rules
(usted, RV1960, a.C./d.C., glossary) far better than Opus-MT.
``ClaudeTranslator`` is optional: it sends each sentence to the Claude API,
which handles sermon language, idioms and Scripture better, and costs
pennies per service rather than a subscription. It needs ANTHROPIC_API_KEY.
"""
import logging
import re
from pathlib import Path

log = logging.getLogger("translate")


class OpusTranslator:
    def __init__(self, model_id: str = "Helsinki-NLP/opus-mt-en-es", beams: int = 3):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        log.info("Loading %s ...", model_id)
        self.torch = torch
        self.tok = MarianTokenizer.from_pretrained(model_id)
        self.model = MarianMTModel.from_pretrained(model_id).eval()
        self.model.generation_config.max_length = None  # we pass max_new_tokens; avoids a warning per sentence
        self.beams = beams

    def __call__(self, en: str, history: list[str]) -> str:
        import re
        # Several sentences (a merged backlog) go in as one batch of single sentences: Marian tends to drop a
        # sentence from long multi-sentence input. No split after a title or an initial ("Mr.", "C.").
        parts = [p for p in re.split(r"(?<=[.!?…])(?<!\b[A-Z]\.)(?<!\b(?:Mr|Dr|St|Jr|Sr)\.)(?<!\bMrs\.)\s+",
                                     en.strip()) if p] or [en]
        batch = self.tok(parts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with self.torch.no_grad():
            out = self.model.generate(**batch, num_beams=self.beams, max_new_tokens=256)
        s = " ".join(x.strip() for x in self.tok.batch_decode(out, skip_special_tokens=True))
        return fix_opus_dates(s)


SYSTEM = """You are a live simultaneous interpreter at an English-language church service.
Translate into natural, warm, spoken Latin American Spanish that will be read aloud by a voice.
Rules:
- Output ONLY the Spanish translation of the sentence given. No notes, no quotes, no markdown.
- Earlier sentences are provided for context only; never translate or repeat them.
- Use familiar Spanish Bible names and terms (Reina-Valera style) for Scripture and doctrine.
- Keep it short and speakable; avoid stacked clauses.
- Translate 'BC' as 'a.C.' and 'AD' as 'd.C.'.
- Address the congregation as usted/ustedes. Never add profanity or crude words.
- The transcript is automatic and may contain small errors; interpret the speaker's evident meaning.
- Translate only the words given. If the sentence is an unfinished fragment, translate just the fragment; never complete,
  pad or invent words for it.
"""


class ClaudeTranslator:
    def __init__(self, model: str = "claude-haiku-5-5", glossary_path: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.system = SYSTEM
        if glossary_path and Path(glossary_path).exists():
            self.system += "\nPreferred renderings (use exactly):\n" + Path(glossary_path).read_text()

    def __call__(self, en: str, history: list[str]) -> str:
        ctx = "\n".join(history) if history else "(start of message)"
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            system=self.system,
            messages=[{
                "role": "user",
                "content": f"Earlier sentences (context only):\n{ctx}\n\nTranslate this sentence:\n{en}",
            }],
        )
        return msg.content[0].text.strip()


LLM_TIERS = {
    # tier: (model id, minimum unified memory in GB)
    "large": ("mlx-community/gemma-3-27b-it-qat-4bit", 48),
    "medium": ("mlx-community/gemma-3-12b-it-qat-4bit", 24),
    "small": ("mlx-community/gemma-3-4b-it-qat-4bit", 0),
}


def memory_gb() -> float:
    import subprocess
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except Exception:
        return 16.0


DEFAULT_TIER = "small"   # --llm-tier auto: Gemma 3 4B (fast, 6-7 GB). medium/large only when asked for explicitly.


def resolve_tier(tier: str | None) -> str:
    return DEFAULT_TIER if tier in (None, "auto") else tier


def pick_tier(mem_gb: float | None = None) -> str:
    """Largest tier this Mac's memory could hold (informational; auto no longer uses it)."""
    mem = memory_gb() if mem_gb is None else mem_gb
    for tier, (_, need) in LLM_TIERS.items():
        if mem >= need:
            return tier
    return "small"


LLM_SYSTEM = """You are the live Spanish interpreter at an English-language evangelical church service (a sermon).
Translate the English sentence into natural, warm, spoken Latin American Spanish; it will be read aloud by a voice.
Rules:
- Address the congregation consistently with "usted" / "ustedes" (never tú, never vosotros). Bible quotes too: keep the
  Reina-Valera 1960 wording but with ustedes forms ("les dará", not "os dará").
- Bible book names and well-known verses as in the Reina-Valera 1960 (Génesis, Mateo, Hechos, Romanos, Apocalipsis...).
  The Holy Spirit as "another advocate/helper/comforter" is "otro Consolador".
- Dates: BC -> "a.C.", AD -> "d.C.".
- Keep every number exactly (chapters, verses, years, amounts); write chapter and verse numbers as digits.
- Keep personal and place names (biblical names in their usual Spanish form: Jesús, Pedro, Belén).
- Translate the meaning, not word by word. Old or poetic words get their natural Spanish sense (cattle "lowing" =
  "mugiendo"). The filler "You see," = "Miren," (only when the English says "you see" or "look"). Call-and-response
  "Everybody say X" = "Todos digan: X" (only when the English says "say"; the congregation's echo "X" is just "X").
  "Make it happen" = "hacer que suceda".
- Never add anything that is not in the sentence (no names, places or explanations).
- Translate only the words given. If the English is an unfinished fragment (e.g. "It's the", "and in the form of a"),
  translate just that fragment, even if it stays incomplete; never complete it, pad it or invent the missing words.
- Never add profanity, slurs or crude words. If the English contains one, soften it or leave it out.
- The English is an automatic transcript and may have small errors; render the speaker's evident meaning.
- Earlier sentences are context only: never translate or repeat them.
- Output ONLY the Spanish translation of the new sentence: one line, no quotes, notes, labels or explanations."""

MARK = "\u0000VARIABLE\u0000"


CONCISE = ("\n\n(The Spanish voice is running behind: give a shorter, condensed translation that keeps the full "
           "meaning; drop filler words and repetitions.)")


CONTEXT_CHARS = 400  # earlier-sentence context for the LLM, at most this many characters (its end is kept)


def sentence_ends(s: str) -> int:
    """How many sentences end in `s` (a run like "?!" counts once); at least 1, so a fragment counts as one."""
    import re
    return max(1, len(re.findall(r"[.!?…]+(?=\s|$|[\"'”»)])", s.strip())))


_SAY = re.compile(r"\b(?:say|says|said|saying|shout|repeat|tell)\b", re.I)
_LOOK = re.compile(r"\b(?:see|look|looking|listen|hey|watch|behold)\b", re.I)
_TODOS = re.compile(r"^\s*Todos\s+digan\s*:\s*", re.I)
_MIREN_HEAD = re.compile(r"^\s*¡?Miren\s*[,.:!]+\s*", re.I)
_MIREN_TAIL = re.compile(r",\s*miren\s*([.!?…]*)\s*$", re.I)


def _clause_key(c: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", c.lower()).split())


def _repeats(clauses: list[str]) -> bool:
    """The last comma clause (two words or more) is the previous one again, or its ending."""
    if len(clauses) < 2:
        return False
    last, prev = _clause_key(clauses[-1]), _clause_key(clauses[-2])
    return len(last.split()) >= 2 and (prev == last or prev.endswith(" " + last))


def tidy_llm(es: str, en: str) -> str:
    """Remove things the small model adds by itself (Nov 29 live test):
    * a "Todos digan:" call-and-response opener when the English has no "say" (the echo "That's on me." came
      out as 'Todos digan: Es mi responsabilidad.'), with the quotes it put around the rest;
    * a "Miren," filler at the start or end when the English has no see/look/listen/hey ("So I encourage you to
      do that." -> "Miren, les animo a hacer eso."); a lone "Miren," becomes "" so the pipeline retries;
    * a trailing comma clause that repeats the one before it when the English does not repeat
      ("That's on you." -> "Si eso es de usted, es de usted.");
    * an answer far longer than the English (a lone "Right." came back as an earlier sentence): "" too."""
    s = es.strip()
    if not s:
        return s
    if len(s.split()) > 2 * len(en.split()) + 4:
        return ""  # far longer than the English ("Right." -> a whole earlier sentence): retried without context
    if not _SAY.search(en):
        m = _TODOS.match(s)
        if m:
            s = s[m.end():].strip()
            if len(s) >= 2 and s[0] in "\"“«" and s[-1] in "\"”»":
                s = s[1:-1].strip()
            elif len(s) >= 3 and s[0] in "\"“«" and s[-2] in "\"”»" and s[-1] in ".!?":
                s = s[1:-2].strip() + s[-1]
            s = s[:1].upper() + s[1:]
    if not _LOOK.search(en):
        m = _MIREN_HEAD.match(s)
        if m:
            s = s[m.end():].strip()
            s = s[:1].upper() + s[1:]
        s = _MIREN_TAIL.sub(lambda m: m.group(1) or ".", s)
    if not any(c.isalnum() for c in s):
        return ""
    body, end = re.match(r"^(.*?)([.!?…]*)$", s, re.S).groups()
    parts = re.split(r",\s+", body)
    if _repeats(parts) and not _repeats(re.split(r",\s+", en.strip().rstrip(".!?…"))):
        s = ", ".join(parts[:-1]) + (end or ".")
    return s


class LLMTranslator:
    concise = False   # set by the pipeline while the voice is far behind
    """Offline translation with a local instruction model through mlx-lm.

    The model stays loaded. The fixed instructions (+ glossary) are pre-computed once into a KV cache; each
    sentence only processes its own context + sentence tokens, then the cache is trimmed back to the prefix.
    """

    def __init__(self, tier: str = "auto", model_id: str | None = None, glossary_path: str | None = None,
                 max_tokens: int = 160):
        from pathlib import Path
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models import cache as kv

        self.tier = resolve_tier(tier)
        self.model_id = model_id or LLM_TIERS[self.tier][0]
        log.info("Loading %s (%s tier, %.0f GB unified memory) ...", self.model_id, self.tier, memory_gb())
        self.mx, self.kv = mx, kv
        self.model, self.tok = load(self.model_id)
        self.max_tokens = max_tokens
        system = LLM_SYSTEM
        if glossary_path and Path(glossary_path).exists():
            system += ("\nGlossary - always use these renderings (English = Spanish):\n"
                       + Path(glossary_path).read_text(encoding="utf-8").strip())
        text = self.tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + MARK}],
                                            tokenize=False, add_generation_prompt=True)
        self.prefix_text, self.suffix_tmpl = text.split(MARK)
        self.prefix = self.tok.encode(self.prefix_text, add_special_tokens=False)
        if self.tok.bos_token and not self.prefix_text.startswith(self.tok.bos_token):
            self.prefix = [self.tok.bos_token_id] + self.prefix
        self.cache = None
        self._prefill()
        self.prompt_tokens = 0
        self("Good morning, church.", [])  # warm-up (compiles kernels)
        log.info("LLM translator ready (prefix %d tokens cached)", len(self.prefix))

    def _prefill(self):
        self.cache = self.kv.make_prompt_cache(self.model)
        self.model(self.mx.array(self.prefix)[None], cache=self.cache)
        self.mx.eval([c.state for c in self.cache])
        self.cached_len = len(self.prefix)

    def _restore(self):
        """Trim the cache back to the instructions; re-prefill if the cache can't be trimmed (sliding window wrapped)."""
        extra = self.cache[0].offset - self.cached_len
        if extra > 0:
            if self.kv.can_trim_prompt_cache(self.cache):
                self.kv.trim_prompt_cache(self.cache, extra)
            else:
                self._prefill()

    def __call__(self, en: str, history: list[str]) -> str:
        from mlx_lm.generate import generate_step
        ctx = "\n".join(history[-2:]) if history else "(start of the sermon)"
        if len(ctx) > CONTEXT_CHARS:  # a merged backlog makes a long context: keep its end, from a word start
            ctx = "..." + ctx[-CONTEXT_CHARS:].split(" ", 1)[-1]
        user = f"Earlier sentences (context only):\n{ctx}\n\nNew sentence to translate:\n{en}"
        if self.concise:
            user += CONCISE
        toks = self.tok.encode(user + self.suffix_tmpl, add_special_tokens=False)
        self.prompt_tokens = len(toks)
        out = []
        eos = set(self.tok.eos_token_ids) if hasattr(self.tok, "eos_token_ids") else {self.tok.eos_token_id}
        # enough room for a long or merged input; stop at a line break only once every English sentence has its
        # Spanish (a merged backlog may come back one sentence per line)
        limit = max(self.max_tokens, 2 * len(self.tok.encode(en, add_special_tokens=False)) + 32)
        ends = sentence_ends(en)
        try:
            for tok, _ in generate_step(self.mx.array(toks), self.model, prompt_cache=self.cache,
                                        max_tokens=limit):
                t = int(tok)
                if t in eos:
                    break
                out.append(t)
                if t == self.nl_id() and out[:-1] and sentence_ends(self.tok.decode(out)) >= ends:
                    break  # one line only, once the whole input is translated
        finally:
            self._restore()
        return tidy_llm(clean_output(self.tok.decode(out)), en)

    _nl = None

    def nl_id(self):
        if self._nl is None:
            ids = self.tok.encode("\n", add_special_tokens=False)
            self._nl = ids[-1] if len(ids) == 1 else -1
        return self._nl


def clean_output(s: str) -> str:
    import re
    # Keep a translation the model wrapped over several lines (no words lost), but stop at a blank line or at a
    # line that starts a note, a label, an alternative, a list item or an explanation.
    lines = [ln.strip() for ln in s.strip().split("\n")]
    # a label alone on the first line ("Spanish translation:", then maybe a blank line): the answer is below it
    if len(lines) > 1 and re.fullmatch(r"(?:Spanish translation|Translation to Spanish|Traducción al español|Spanish"
                                       r"|Español|Traducción|Translation|Here is the translation"
                                       r"|Aquí está la traducción)\s*:", lines[0], re.I):
        lines = lines[1:]
        while len(lines) > 1 and not lines[0]:
            lines.pop(0)
    keep = lines[:1]
    for ln in lines[1:]:
        if not ln or re.match(r"[(\[]|[-–•*]|(?:Nota|Note|N\. ?del ?T\.|Explicación|Explanation|Translation"
                              r"|Traducción|Alternativ\w*|Literal\w*|This|Here|O bien|Or)\b", ln, re.I):
            break
        keep.append(ln)
    s = " ".join(keep)
    s = re.sub(r"^(?:Spanish translation|Translation to Spanish|Traducción al español|Spanish|Español|Traducción"
               r"|Translation)\s*:\s*", "", s, flags=re.I)
    s = re.sub(r"^(?:(?:Sure|Claro|Of course|Por supuesto)[!,.]?\s*)?(?:Here is|Here's|Aquí está|Aquí tienes|La)"
               r"(?: the| la)?(?: Spanish)? (?:translation|traducción)(?: al español| in Spanish)?(?: es)?\s*:\s*",
               "", s, flags=re.I)  # chatter in front of the answer ("Here is the translation: ...")
    # a trailing translator's note from the model, any case, in ( ) or [ ]: "(Nota: ...)", "[N. del T.: ...]"
    s = re.sub(r"\s*[(\[](?:Nota|Note|N\. ?del ?T\.)\s*:[^)\]]*[)\]]\s*$", "", s, flags=re.I)
    s = re.sub(r"\*+", "", s)
    s = re.sub(r"^[-–•]\s+", "", s.strip())  # a list bullet in front of the answer, not a dialogue dash
    pairs = {'"': '"', "'": "'", "«": "»", "“": "”"}  # one pair of quotes around the whole answer only
    if len(s) > 1 and s[0] in pairs and s[-1] == pairs[s[0]] and s[0] not in s[1:-1] and s[-1] not in s[1:-1]:
        s = s[1:-1].strip()
    return s


def fix_opus_dates(s: str) -> str:
    """Opus-MT writes '4 A.C.' / '57 D.C.'; the app's style is 'a.C.' and 'd.C.' like the LLM prompt asks."""
    import re
    s = re.sub(r"(\d)\s*[Aa]\.\s?C\.", r"\1 a.C.", s)   # only after a year, so "Washington D.C." stays
    s = re.sub(r"(\d)\s*[Dd]\.\s?C\.", r"\1 d.C.", s)
    return s


def make_translator(kind: str, glossary: str | None = None, tier: str = "auto", model: str | None = None):
    if kind == "claude":
        return ClaudeTranslator(glossary_path=glossary)
    if kind == "llm":
        return LLMTranslator(tier=tier, model_id=model, glossary_path=glossary)
    return OpusTranslator()
