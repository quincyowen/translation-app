"""Opus-MT translator splits a merged backlog into sentences and translates them as one batch, in order.
Fake tokenizer and model; no models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import contextlib, types
from svc.translate import OpusTranslator


class Tok:
    def __call__(self, texts, **kw):
        self.texts = list(texts)
        return {"texts": list(texts)}

    def batch_decode(self, out, skip_special_tokens=True):
        return out


class Model:
    def generate(self, texts=None, **kw):
        return ["ES(" + x + ")" for x in texts]


t = object.__new__(OpusTranslator)
t.tok, t.model, t.beams = Tok(), Model(), 3
t.torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
assert t("One. Two? Three!", []) == "ES(One.) ES(Two?) ES(Three!)"
assert t.tok.texts == ["One.", "Two?", "Three!"]
assert t("Hello, church.", []) == "ES(Hello, church.)"
assert t("Mr. Smith came. Then Dr. Lee spoke.", []) == "ES(Mr. Smith came.) ES(Then Dr. Lee spoke.)"
assert t("C. S. Lewis wrote it. Amen.", []).count("ES(") == 2
assert t("In 4 B.C. Jesus was born.", []).count("ES(") == 1
print("opus split ok")
