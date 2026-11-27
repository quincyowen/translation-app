"""LLM translator stop rules with a fake model (one token per character): a merged backlog is never cut at the
first line break, and long input gets more tokens. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import types
sys.modules["mlx_lm"] = types.ModuleType("mlx_lm")
fake_gen = types.ModuleType("mlx_lm.generate")
sys.modules["mlx_lm.generate"] = fake_gen
from svc.translate import LLMTranslator, sentence_ends


class Tok:
    eos_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def make(answer):
    seen = {}

    def generate_step(prompt, model, prompt_cache=None, max_tokens=0):
        seen["max_tokens"] = max_tokens
        for ch in answer[:max_tokens]:
            yield ord(ch), None
        yield 0, None

    fake_gen.generate_step = generate_step
    t = object.__new__(LLMTranslator)
    t.tok, t.model, t.cache, t.max_tokens, t.suffix_tmpl = Tok(), None, None, 160, ""
    t.mx = types.SimpleNamespace(array=lambda x: x)
    t._restore = lambda: None
    return t, seen


assert sentence_ends("Hola.") == 1
assert sentence_ends("Uno. Dos! Tres?") == 3
assert sentence_ends("sin punto") == 1
assert sentence_ends('Dijo: "Ven." Y vino.') == 2

# three merged sentences, answered one per line: all three are kept, the note after them is not
t, seen = make("Uno.\nDos.\nTres.\nNota: x")
assert t("One. Two. Three.", []) == "Uno. Dos. Tres."
# a single sentence still stops at its first line break
t, seen = make("Hola.\nNota: a literal rendering of the greeting")
assert t("Hello.", []) == "Hola."
assert seen["max_tokens"] == 160
# a long input gets more than the 160-token default, so its Spanish is not cut
long_en = "word " * 120
t, seen = make("palabra " * 100 + "fin.")
assert seen.get("max_tokens") is None
assert t(long_en, []).endswith("fin.")
assert seen["max_tokens"] >= 2 * len(long_en)
print("llm stop ok")
