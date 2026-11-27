"""LLM translator context: long earlier-sentence context is capped (its end kept), short context unchanged.
Fake model, one token per character; no models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import types
sys.modules["mlx_lm"] = types.ModuleType("mlx_lm")
fake_gen = types.ModuleType("mlx_lm.generate")
sys.modules["mlx_lm.generate"] = fake_gen
from svc.translate import LLMTranslator


class Tok:
    eos_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def make(answer):
    seen = {}

    def generate_step(prompt, model, prompt_cache=None, max_tokens=0):
        seen["prompt"] = "".join(chr(i) for i in prompt)
        for ch in answer[:max_tokens]:
            yield ord(ch), None
        yield 0, None

    fake_gen.generate_step = generate_step
    t = object.__new__(LLMTranslator)
    t.tok, t.model, t.cache, t.max_tokens, t.suffix_tmpl = Tok(), None, None, 160, ""
    t.mx = types.SimpleNamespace(array=lambda x: x)
    t._restore = lambda: None
    return t, seen


t, seen = make("Hola.")
old = "OLDSTART " + "word " * 300
assert t("Hello.", [old, "Recent sentence."]) == "Hola."
assert "Recent sentence." in seen["prompt"] and "OLDSTART" not in seen["prompt"]
assert "..." in seen["prompt"]
t("Hello.", ["Short one.", "Two."])
assert "Short one.\nTwo." in seen["prompt"]
t("Hello.", [])
assert "(start of the sermon)" in seen["prompt"]
print("llm context ok")
