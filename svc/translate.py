"""English -> Spanish translation.

``OpusTranslator`` is fully offline (Helsinki-NLP Opus-MT).
``ClaudeTranslator`` is optional: it sends each sentence to the Claude API,
which handles sermon language, idioms and Scripture better, and costs
pennies per service rather than a subscription. It needs ANTHROPIC_API_KEY.
"""
import logging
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
        batch = self.tok([en], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with self.torch.no_grad():
            out = self.model.generate(**batch, num_beams=self.beams, max_new_tokens=256)
        return self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()


SYSTEM = """You are a live simultaneous interpreter at an English-language church service.
Translate into natural, warm, spoken Latin American Spanish that will be read aloud by a voice.
Rules:
- Output ONLY the Spanish translation of the sentence given. No notes, no quotes, no markdown.
- Earlier sentences are provided for context only; never translate or repeat them.
- Use familiar Spanish Bible names and terms (Reina-Valera style) for Scripture and doctrine.
- Keep it short and speakable; avoid stacked clauses.
- Translate 'BC' as 'a.C.' and 'AD' as 'd.C.'.
- The transcript is automatic and may contain small errors; interpret the speaker's evident meaning.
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


def make_translator(kind: str, glossary: str | None = None):
    if kind == "claude":
        return ClaudeTranslator(glossary_path=glossary)
    return OpusTranslator()
