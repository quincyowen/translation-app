"""Explicit-content filter: whole words, both languages, church vocabulary left alone."""
import pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.content_filter import ContentFilter

f = ContentFilter()

# English: masked in captions, word-boundary only
assert f.mask("What the fuck is this?") == "What the f*** is this?"
assert f.mask("That's BULLSHIT.") == "That's B*******."
assert f.mask("Son of a bitch!") == "S** ** * *****!"
assert f.mask("He said damn it twice") == "He said d*** ** twice"
# Scripture / sermon words untouched; no substring hits
for clean in ["The fires of hell and damnation", "Balaam's ass spoke", "Scunthorpe", "a passage on assessment",
              "Dickens wrote it", "Hancock", "cocktail", "the cockerel crowed", "Shittim wood"]:
    assert f.mask(clean) == clean, clean
# allow-list can be replaced
assert ContentFilter(allow=set()).has("Shittim wood")

# Spanish: accent-insensitive, masked and omitted
assert f.mask("¡Qué mierda!") == "¡Qué m*****!"
assert f.mask("ese cabrón") == "ese c*****"
assert f.omit("¡Qué mierda, hermanos!") == "¡Qué, hermanos!"
assert f.omit("No sea pendejo.") == "No sea."
assert f.omit("Mierda, se cayó.") == "se cayó."
for clean in ["El infierno y la condenación", "El asno de Balaam", "Rahab la ramera", "Vamos a coger el autobús",
              "computadora", "disputa", "reputación", "Cristo te ama", "conocer"]:
    assert f.mask(clean) == clean, clean
    assert not f.has(clean), clean
assert f.has("PUTA")
assert f.mask("una semana jodidamente dura") == "una semana j********** dura"

# extra word file
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
    t.write("# local additions\nfrick\n")
f3 = ContentFilter(extra_file=t.name)
assert f3.mask("oh frick") == "oh f****"
print("content filter ok")
