"""Fixes from the Nov 29 live test ('Blind Side part 2' clip). No models needed.

    .venv/bin/python tests/test_live_1129.py
"""
import asyncio, pathlib, sys, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_session_pipeline as tsp  # installs fake mlx / parakeet_mlx modules  # noqa: E402
sys.modules.setdefault("mlx_lm.generate", types.ModuleType("mlx_lm.generate"))
from svc.segmenter import fragment_breaks, split_spans  # noqa: E402
from svc.content_filter import ContentFilter  # noqa: E402
from svc.hub import Hub  # noqa: E402
from svc.translate import LLMTranslator, tidy_llm  # noqa: E402

# 1. The opening run-on (216 characters, no punctuation) was cut at the last space before 220 characters, so
#    "I've ever been to." went out alone and came back as "He visto jamás.". Now it is cut before a clause word.
OPENING = ("together with other people because you know like man I tell you what I don't want to hear people say that "
           "church wasn't friendly that church wasn't community because this is like the friendliest most community "
           "church I've ever been")  # what the recognizer had when the 220-character cut was made
out, cut = split_spans(OPENING)
pieces = [p for p, _, _ in out]
assert len(OPENING) > 220 and pieces == [
    "together with other people because you know like man I tell you what I don't want to hear people "
    "say that church wasn't friendly that church wasn't community"], pieces
assert all(OPENING[a:b] == p for p, a, b in out)
assert OPENING[cut:] == "because this is like the friendliest most community church I've ever been", OPENING[cut:]
# a comma is still preferred, and a run with neither falls back to a space
out, _ = split_spans("word " * 30 + "and then, " + "more " * 30)
assert out[0][0].endswith("then,"), out
out, _ = split_spans("x " * 150)
assert len(out[0][0]) <= 220 and out[0][0].endswith("x"), out
print("run-on split before a clause word ok")

# 2. A held fragment the speaker abandoned ("When are you moving to the") was glued to the next sentence
#    ("... moving to the Because there are people who ..."). Now it is sent on its own.
assert fragment_breaks("He picked up the phone and said, When are you moving to the", "Because there are people.")
assert fragment_breaks("I went to the", "We prayed.")
assert not fragment_breaks("It's the", "tension of it's already.")          # lower case: same sentence
assert not fragment_breaks("We are moving to the", "Bahamas next year.")    # a name continues it
assert not fragment_breaks("And he said,", "When are you coming?")          # a quote after "said," continues
assert not fragment_breaks("", "Because.") and not fragment_breaks("to the", "")
ABANDONED = [(2.5, "When"), (2.8, "are"), (3.1, "you"), (3.4, "moving"), (3.7, "to"), (4.0, "the"),
             (12.5, "Because"), (12.8, "we"), (13.1, "pray."), (13.6, "Amen.")]
got = tsp.run_gated(ABANDONED, [(2.0, 5.0), (12.0, 14.5)], 18)
assert [en for en, _, _ in got] == ["When are you moving to the", "Because we pray.", "Amen."], got
got = tsp.run_gated(tsp.PAUSE, [(2.0, 5.0), (12.0, 14.0)], 18)  # the Nov 18 case still joins
assert [en for en, _, _ in got] == ["So we live in this tension.", "It's the tension of it's already."], got
print("abandoned fragment sent alone ok")

# 3. Filter false positives: "vergüenza" (shame) was masked as "v********"; Scripture words stay clean.
f = ContentFilter()
for clean in ("Me da vergüenza admitirlo.", "Estaba avergonzado.", "Es un sinvergüenza.",
              "Las zorras tienen guaridas, y las aves del cielo nidos.", "before the cock crow twice",
              "Peter wept when the cock crowed.", "It is hard for thee to kick against the pricks."):
    assert f.mask(clean) == clean and f.omit(clean) == clean, (clean, f.mask(clean))
for dirty in ("Eres una zorra.", "What a cock.", "Don't be a prick.", "Those pricks.", "Es un vergudo."):
    assert f.has(dirty), dirty
print("filter vergüenza / Scripture words ok")

# 4. Shutdown: publishing after the server loop closed raised "Event loop is closed" inside the translator,
#    and the last sentence never reached the session files. Now publishing is skipped quietly.
hub = Hub(22050)
hub.loop = asyncio.new_event_loop()
hub.loop.close()
hub.publish_json({"type": "caption", "en": "x", "es": "x"})
hub.publish_audio(b"\0\0")
hub.loop = None
hub.publish_json({"type": "caption"})
print("publish after shutdown ok")

# 5. Things the small model added by itself.
LIVE = [
    ("That's on me.", "Todos digan: Es mi responsabilidad.", "Es mi responsabilidad."),
    ("These should be people who care about you.", 'Todos digan: "Estas deben ser personas que les importen."',
     "Estas deben ser personas que les importen."),
    ("we started to make it happen.", 'Todos digan: "Empezamos a hacer que suceda".', "Empezamos a hacer que suceda."),
    ("So I encourage you to do that.", "Miren, les animo a hacer eso.", "Les animo a hacer eso."),
    ("I kid you not.", "Miren, no les miento.", "No les miento."),
    ("Come on.", "Vamos, miren.", "Vamos."),
    ("Right.", "Miren,", ""),
    ("Right.", "Miren, yo estaba construyendo un nombre para quién?", ""),
    ("That's on you.", "Si eso es de usted, es de usted.", "Si eso es de usted."),
    ("This is what we did.", "Esto es lo que hicimos, lo que hicimos.", "Esto es lo que hicimos."),
    # kept: the English asks for it, or repeats itself
    ("Everybody say, That's on me.", "Todos digan: Es mi responsabilidad.", "Todos digan: Es mi responsabilidad."),
    ("You see, God loves you.", "Miren, Dios les ama.", "Miren, Dios les ama."),
    ("Hey, we're going to continue.", "Miren, vamos a continuar.", "Miren, vamos a continuar."),
    ("We did it, we did it.", "Lo hicimos, lo hicimos.", "Lo hicimos, lo hicimos."),
    ("Holy, holy, holy.", "Santo, santo, santo.", "Santo, santo, santo."),
    ("In order to be friends, in order to have friends, be friendly.",
     "Para ser amigos, para tener amigos, sean amables.", "Para ser amigos, para tener amigos, sean amables."),
    ("Amen.", "Amén.", "Amén."),
    ("Everybody shout, Amen!", "Todos digan: ¡Amén!", "Todos digan: ¡Amén!"),
    ("Hello.", "", ""),
]
for en, es, want in LIVE:
    assert tidy_llm(es, en) == want, (en, es, tidy_llm(es, en))


class Tok:
    eos_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def llm(answer):
    def generate_step(prompt, model, prompt_cache=None, max_tokens=0):
        for ch in answer[:max_tokens]:
            yield ord(ch), None
        yield 0, None
    sys.modules["mlx_lm.generate"].generate_step = generate_step
    t = object.__new__(LLMTranslator)
    t.tok, t.model, t.cache, t.max_tokens, t.suffix_tmpl = Tok(), None, None, 160, ""
    t.mx = types.SimpleNamespace(array=lambda x: x)
    t._restore = lambda: None
    return t


assert llm("Todos digan: Es mi responsabilidad.")("That's on me.", ["Everybody say, That's on me."]) == \
    "Es mi responsabilidad."
assert llm("Si eso es de usted, es de usted.")("That's on you.", []) == "Si eso es de usted."
assert llm("Todos digan: Amén.")("Everybody say, Amen.", []) == "Todos digan: Amén."
print("llm output tidy ok")
