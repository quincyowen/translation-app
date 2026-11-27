"""Dates and simple fractions are read as words by the voice. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.numbers_es import numbers_to_words as f

assert f("el 25/12/2025") == "el veinticinco de diciembre de dos mil veinticinco", f("el 25/12/2025")
assert f("el 1/1/2026") == "el primero de enero de dos mil veintiséis", f("el 1/1/2026")
assert f("el 12/25/2025") == "el veinticinco de diciembre de dos mil veinticinco", f("el 12/25/2025")
assert f("1/2") == "un medio", f("1/2")
assert f("Comió 3/4.") == "Comió tres cuartos.", f("Comió 3/4.")
assert f("2/3") == "dos tercios", f("2/3")
assert f("Juan 3/16") == "Juan tres/dieciséis", f("Juan 3/16")
print("dates ok")
