"""Roman numerals after siglo/capítulo are spoken as numbers. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.numbers_es import numbers_to_words as f

assert f("el siglo XXI") == "el siglo veintiuno", f("el siglo XXI")
assert f("en el siglo I.") == "en el siglo primero.", f("en el siglo I.")
assert f("Capítulo IV de Juan") == "Capítulo cuatro de Juan", f("Capítulo IV de Juan")
assert f("los siglos XIX y XX") == "los siglos diecinueve y XX", f("los siglos XIX y XX")
assert f("capítulo XL") == "capítulo cuarenta", f("capítulo XL")
assert f("el siglo pasado") == "el siglo pasado"
assert f("Juan Pablo II") == "Juan Pablo II"
print("roman ok")
