"""Spanish times for the voice: an hour with a.m./p.m. and no minutes is spoken in full. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.numbers_es import numbers_to_words as f

assert f("Eran las 3 p. m. cuando llegó") == "Eran las tres de la tarde cuando llegó", f("Eran las 3 p. m. cuando llegó")
assert f("A las 7 a.m. oramos.") == "A las siete de la mañana oramos.", f("A las 7 a.m. oramos.")
assert f("Nos vemos a las 8 p.m. Traigan su Biblia.") == "Nos vemos a las ocho de la noche. Traigan su Biblia."
assert f("a la 1 p. m., luego") == "a la una de la tarde, luego", f("a la 1 p. m., luego")
assert f("a las 9:00 a.m.") == "a las nueve en punto de la mañana"
assert f("Vengan a mí") == "Vengan a mí"
print("times ok")
