"""Bible book abbreviations before chapter:verse are spoken as the full name. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.numbers_es import numbers_to_words as f

assert f("Jn. 3:16") == "Juan tres, dieciséis", f("Jn. 3:16")
assert f("1 Co 13:4") == "Primera de Corintios trece, cuatro", f("1 Co 13:4")
assert f("Sal. 23:1") == "Salmo veintitrés, uno", f("Sal. 23:1")
assert f("Heb 11:1") == "Hebreos once, uno", f("Heb 11:1")
assert f("Ro 8:28-30") == "Romanos ocho, veintiocho al treinta", f("Ro 8:28-30")
assert f("1 Pe 1:3") == "Primera de Pedro uno, tres", f("1 Pe 1:3")
assert f("He visto 3 casas") == "He visto tres casas", f("He visto 3 casas")
assert f("Pr. Juan") == "Pr. Juan"
print("book abbreviations ok")
