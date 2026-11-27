"""LLM tier choice by unified memory (no model load)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.translate import pick_tier, resolve_tier, clean_output, LLM_TIERS
assert pick_tier(64) == "large" and pick_tier(48) == "large"
assert pick_tier(36) == "medium" and pick_tier(24) == "medium"
assert pick_tier(16) == "small" and pick_tier(8) == "small"
assert resolve_tier("auto") == "small" and resolve_tier(None) == "small"
assert resolve_tier("medium") == "medium" and resolve_tier("large") == "large"
assert LLM_TIERS["small"][0] == "mlx-community/gemma-3-4b-it-qat-4bit"
assert clean_output('Español: "Hola, hermanos."\nNota: ...') == "Hola, hermanos."
print("tiers ok")

# Prompt rule (Nov 18 pause test: "It's the" became an invented sentence about the Holy Spirit).
from svc.translate import LLM_SYSTEM, SYSTEM
for prompt in (LLM_SYSTEM, SYSTEM):
    low = prompt.lower()
    assert "translate only the words given" in low, prompt
    assert "fragment" in low and "never complete" in low and "pad" in low and "invent" in low, prompt
print("prompt fragment rule ok")

# Opus-MT date style (lighter translator): "4 A.C." -> "4 a.C.", but "Washington D.C." is left alone.
from svc.translate import fix_opus_dates
assert fix_opus_dates("alrededor del 4 A.C., y del 57 D. C.") == "alrededor del 4 a.C., y del 57 d.C."
assert fix_opus_dates("Washington D.C.") == "Washington D.C."
print("opus dates ok")

# longer labels in front of the answer are removed; ordinary colons stay
assert clean_output("Traducción al español: Hola, hermanos.") == "Hola, hermanos."
assert clean_output("Spanish translation: Hola") == "Hola"
assert clean_output("TRANSLATION TO SPANISH: «Hola»") == "Hola"
assert clean_output("Español: Paz") == "Paz"
assert clean_output("Hola: amigos") == "Hola: amigos"
print("clean_output labels ok")

# a list bullet in front of the answer is removed; dialogue dashes and negative numbers stay
assert clean_output("- Hola, hermanos.") == "Hola, hermanos."
assert clean_output("• Paz") == "Paz"
assert clean_output("– Gracia") == "Gracia"
assert clean_output("* Amén") == "Amén"
assert clean_output("—Hola —dijo él.") == "—Hola —dijo él."
assert clean_output("-5 grados") == "-5 grados"
print("clean_output bullets ok")

# chatter in front of the answer and a trailing note are removed; normal text stays
assert clean_output("Here is the translation: Hola") == "Hola"
assert clean_output("Aquí está la traducción: Hola") == "Hola"
assert clean_output("Aquí tienes la traducción: Hola") == "Hola"
assert clean_output("Sure! Here's the Spanish translation: Hola") == "Hola"
assert clean_output("La traducción es: Hola") == "Hola"
assert clean_output("Hola, hermanos. (Nota: literal)") == "Hola, hermanos."
assert clean_output("Hola (Note: x)") == "Hola"
assert clean_output("La traducción de la Biblia es buena.") == "La traducción de la Biblia es buena."
assert clean_output("Aquí está: la casa") == "Aquí está: la casa"
assert clean_output("Hola (Juan 3:16)") == "Hola (Juan 3:16)"
print("clean_output chatter ok")

# translator's notes in any case and in square brackets are removed too; Bible references stay
assert clean_output("Hola (nota: algo)") == "Hola"
assert clean_output("Hola [Nota: literal]") == "Hola"
assert clean_output("Amén (N. del T.: literal)") == "Amén"
assert clean_output("Amén [n. del t.: x]") == "Amén"
assert clean_output("Hola (Juan 3:16)") == "Hola (Juan 3:16)"
assert clean_output("Leamos [Salmo 23]") == "Leamos [Salmo 23]"
print("clean_output notes ok")

# a translation wrapped over two lines is kept whole; notes and explanations after it are still dropped
assert clean_output("Hermanos, hoy hablamos\nde la gracia de Dios.") == "Hermanos, hoy hablamos de la gracia de Dios."
assert clean_output("Hola, hermanos.\n\nThis uses the formal form.") == "Hola, hermanos."
assert clean_output("Hola.\nNota: formal") == "Hola."
assert clean_output("Hola.\n(Literal: hi)") == "Hola."
assert clean_output("Hola.\nAlternativa: Buenas.") == "Hola."
assert clean_output("Hola.\nThis is formal.") == "Hola."
assert clean_output("Hola.\n- Buenas.") == "Hola."
assert clean_output("Traducción: Dios es\nfiel.") == "Dios es fiel."
print("clean_output wrapped lines ok")

# outer quotes are removed only when one pair wraps the whole answer
assert clean_output('"Ven" y "va"') == '"Ven" y "va"'
assert clean_output('“Gracia” y “paz”') == '“Gracia” y “paz”'
assert clean_output("'Ven' y 'va'") == "'Ven' y 'va'"
assert clean_output('«Hola, hermanos.»') == "Hola, hermanos."
assert clean_output('"Hola, hermanos."') == "Hola, hermanos."
assert clean_output('“Dios es fiel.”') == "Dios es fiel."
print("clean_output quotes ok")

# a label alone on the first line, with or without a blank line after it
assert clean_output("Spanish translation:\n\nHola, hermanos.") == "Hola, hermanos."
assert clean_output("Traducción:\nHola") == "Hola"
assert clean_output("Here is the translation:\n\nDios es fiel.\n\nNote: formal") == "Dios es fiel."
assert clean_output("Jesús dijo:\n«Vengan»") == "Jesús dijo: «Vengan»"
print("clean_output label line ok")
