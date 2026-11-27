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
# a unit that was only an explicit word speaks nothing (no bare "!" or "." for the voice)
for only in ["Damn!", "¡Mierda!", "Hijo de puta.", "Fuck.", ""]:
    assert f.omit(only) == "", (only, f.omit(only))
# captions still show the masked word
assert f.mask("Damn!") == "D***!"
assert f.mask("Hijo de puta.") == "H*** ** ****."
# more whole-word / case / accent checks
assert f.has("CABRÓN") and f.mask("CABRÓN") == "C*****"
assert f.mask("FUCKING hell") == "F****** hell" and f.omit("FUCKING hell") == "hell"
assert f.mask("Mierda mierda") == "M***** m*****"
assert f.omit("holy shit!") == "holy!"
assert f.omit("¿Qué carajo?") == "¿Qué?"
assert f.omit("Es, mierda, verdad.") == "Es, verdad."
for clean in ["pisto", "a cocky man", "damnation", "bastard"]:
    assert not f.has(clean) and f.omit(clean) == clean, clean
# self-censored spellings are caught too
assert f.mask("f*ck this") == "f*** this" and f.omit("f*ck this") == "this"
assert f.mask("sh*t happens") == "s*** happens" and f.omit("sh*t happens") == "happens"
assert f.mask("you b*tch") == "you b****"
assert f.has("a**hole") and f.has("f*cking")
assert f.mask("what the f**k") == "what the f***"
for clean in ["shiitake", "b*tween"]:
    assert not f.has(clean), clean

# more explicit words; church words and names stay clean
for bad in ["you dipshit", "apeshit", "chickenshit", "jackass", "douchebag", "asshat", "comemierda", "¡Puñeta!", "mamagüevo"]:
    assert f.has(bad), bad
assert f.mask("you dipshit") == "you d******"
assert f.mask("¡Puñeta!") == "¡P*****!"
for clean in ["la hostia consagrada", "Jackson", "Cassius", "Massachusetts", "jack", "Douglas"]:
    assert not f.has(clean), clean

# self-censored Spanish spellings are caught too
assert f.mask("¡Qué m*erda!") == "¡Qué m*****!" and f.omit("¡Qué m*erda!") == "¡Qué!"
assert f.mask("esa p*ta") == "esa p***"
assert f.omit("ese p*nche perro") == "ese perro"
assert f.has("pend*jo") and f.has("m**rda")
for clean in ["disputa", "p*rque"]:
    assert not f.has(clean), clean
# a missing extra-words file is ignored, the built-in list still works
assert ContentFilter(extra_file="/nonexistent/words.txt").has("fuck")
# NoFilter passes text through untouched
from svc.content_filter import NoFilter
nf = NoFilter()
assert nf.has("fuck") is False and nf.mask("fuck") == "fuck" and nf.omit("fuck") == "fuck"
# more Spanish crude words; ordinary and Bible words with the same letters stay clean
f = ContentFilter()
for bad in ["el culo", "una cagada", "me cago en todo", "qué pelotudo", "boludo", "ese joto", "cojudo"]:
    assert f.has(bad), bad
assert f.mask("una cagada") == "una c*****"
for clean in ["ridículo", "vehículo", "Jotam", "pollo", "joven", "cultos"]:
    assert not f.has(clean), clean
# chat abbreviations and "!" spellings
f = ContentFilter()
for bad in ["wtf", "WTF is this", "stfu", "sh!t", "b!tches", "hdp", "ptm", "ctm"]:
    assert f.has(bad), bad
assert f.mask("sh!t") == "s*!*" and f.omit("es un sh!t total") == "es un total"
for clean in ["stuff", "ship", "Hechos", "what the", "hd"]:
    assert not f.has(clean), clean
# digit and symbol spellings
f = ContentFilter()
for bad in ["fck", "fcking", "f-ck", "sh1t", "b1tches", "a$$", "a$$hole", "$hit"]:
    assert f.has(bad), bad
assert f.omit("es una f-cking mentira") == "es una mentira"
for clean in ["shift", "bitcoin", "pass", "assist", "$5", "a$"]:
    assert not f.has(clean), clean
# Bible and everyday words that end in "-culo" or contain a short abbreviation stay clean (whole-word matching)
for clean in ["versículo", "oráculo", "círculo", "artículo", "minúsculo", "Hechos", "ptmo", "actm", "swtf"]:
    assert not f.has(clean), clean
# sexual slang; ordinary and Bible words with the same letters stay clean
f = ContentFilter()
for bad in ["tits", "boobs", "a blowjob", "dildos", "horny", "tetas", "una mamada", "follar", "follando", "cachonda",
            "chupapollas", "pinga"]:
    assert f.has(bad), bad
for clean in ["Tito", "título", "titular", "follaje", "tetrarca", "hornos", "mamá", "Boaz", "ping"]:
    assert not f.has(clean), clean
# brackets or quotes left empty by a removed word are dropped from the voice text
f = ContentFilter()
assert f.omit("el burro (jackass) corrió.") == "el burro corrió."
assert f.omit("Dijo «mierda» y se fue.") == "Dijo y se fue."
assert f.omit("Él [carajo] dijo.") == "Él dijo."
assert f.omit("Leamos (Juan 3:16).") == "Leamos (Juan 3:16)."
print("content filter ok")
