"""Numbers spelled out in Spanish for the voice only (no models needed)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.numbers_es import int_to_words, numbers_to_words as f

CARDINALS = {0: "cero", 1: "uno", 16: "dieciséis", 21: "veintiuno", 22: "veintidós", 31: "treinta y uno",
             100: "cien", 101: "ciento uno", 500: "quinientos", 999: "novecientos noventa y nueve", 1000: "mil",
             1990: "mil novecientos noventa", 2025: "dos mil veinticinco", 21000: "veintiún mil",
             31000: "treinta y un mil", 101000: "ciento un mil", 1000000: "un millón",
             1500000: "un millón quinientos mil", 21000000: "veintiún millones", 2000000000: "dos mil millones"}
for n, w in CARDINALS.items():
    assert int_to_words(n) == w, (n, int_to_words(n))

CASES = [
    ("En 2025 celebramos.", "En dos mil veinticinco celebramos."),
    ("hace 2,025 años", "hace dos mil veinticinco años"),          # the LLM keeps the English separator
    ("1.500.000 personas", "un millón quinientos mil personas"),
    ("Juan 3:16 dice", "Juan tres, dieciséis dice"),
    ("Romanos 8:28-30.", "Romanos ocho, veintiocho al treinta."),
    ("Hechos 1:8.", "Hechos uno, ocho."),
    ("1 Corintios 13:4", "Primera de Corintios trece, cuatro"),
    ("2 Reyes 2:11", "Segundo de Reyes dos, once"),
    ("capítulo 4, versículo 20", "capítulo cuatro, versículo veinte"),
    ("a las 10:30", "a las diez y media"),
    ("a las 9:00 a.m.", "a las nueve en punto de la mañana"),
    ("a las 7:45 p.m.", "a las siete y cuarenta y cinco de la noche"),
    ("el 25% de", "el veinticinco por ciento de"),
    ("un 3.5 % más", "un tres punto cinco por ciento más"),
    ("3,5 litros", "tres coma cinco litros"),
    ("0.05", "cero punto cero cinco"),
    ("el 1er día, la 2da vez, el 3.º lugar, quedó 1.º.", "el primer día, la segunda vez, el tercer lugar, quedó primero."),
    ("Cuesta $1,500.50 o $1", "Cuesta mil quinientos dólares con cincuenta centavos o un dólar"),
    ("Somos 120.", "Somos ciento veinte."),
    ("Sin números aquí.", "Sin números aquí."),
]
for src, want in CASES:
    got = f(src)
    assert got == want, (src, got, want)

# Wired into the voice text only: tts.speakable spells numbers out (after a.C./d.C.), the caption text is untouched.
from svc.tts import speakable
src = "Jesús nació hacia el 4 a.C.; Juan 3:16 se escribió en 2025."
assert speakable(src) == "Jesús nació hacia el cuatro antes de Cristo; Juan tres, dieciséis se escribió en dos mil veinticinco.", speakable(src)
assert "2025" in src

# minus signs are spoken; ranges and verse spans are unchanged
assert f("-5 grados") == "menos cinco grados", f("-5 grados")
assert f("a −10 grados") == "a menos diez grados", f("a −10 grados")
assert f("temperatura de -2,5") == "temperatura de menos dos coma cinco", f("temperatura de -2,5")
assert f("3-4 veces") == "tres-cuatro veces", f("3-4 veces")
assert f("Romanos 8:28-30.") == "Romanos ocho, veintiocho al treinta."

# degrees are spoken; small ordinals written with ° still work
assert f("Hace 25° afuera") == "Hace veinticinco grados afuera", f("Hace 25° afuera")
assert f("a 30 °C") == "a treinta grados", f("a 30 °C")
assert f("-5°C") == "menos cinco grados", f("-5°C")
assert f("98.6 °F") == "noventa y ocho punto seis grados Fahrenheit", f("98.6 °F")
assert f("Calor de 40°C.") == "Calor de cuarenta grados.", f("Calor de 40°C.")
assert f("el 1.° lugar") == "el primer lugar", f("el 1.° lugar")
assert f("el 2° piso") == "el segundo piso", f("el 2° piso")

# a degree sign after a small number is a temperature unless an article comes right before it
assert f("Hace 5° afuera") == "Hace cinco grados afuera", f("Hace 5° afuera")
assert f("a 3° bajo cero") == "a tres grados bajo cero", f("a 3° bajo cero")
assert f("Subió 2°.") == "Subió dos grados.", f("Subió 2°.")
assert f("el 2° piso") == "el segundo piso", f("el 2° piso")
assert f("del 1.° día") == "del primer día", f("del 1.° día")

# feminine ordinals after a feminine article; "primero"/"tercero" (not primer/tercer) before "de"
assert f("la 3° vez") == "la tercera vez", f("la 3° vez")
assert f("la 1.º vez") == "la primera vez", f("la 1.º vez")
assert f("el 1° de enero") == "el primero de enero", f("el 1° de enero")
assert f("el 1.º de mayo") == "el primero de mayo", f("el 1.º de mayo")
assert f("el 1er día") == "el primer día", f("el 1er día")
assert f("el 3.º lugar") == "el tercer lugar", f("el 3.º lugar")

# "24/7" and capitals glued to a number
assert f("24/7") == "veinticuatro siete", f("24/7")
assert f("abierto 24/7.") == "abierto veinticuatro siete.", f("abierto 24/7.")
assert f("el CO2 del aire") == "el CO dos del aire", f("el CO2 del aire")
assert f("un MP3") == "un MP tres", f("un MP3")
assert f("COVID-19") == "COVID-diecinueve", f("COVID-19")
assert f("1 Juan 1:9") == "Primera de Juan uno, nueve", f("1 Juan 1:9")

# "de" after millón/millones before dólares
assert f("$5.000.000") == "cinco millones de dólares", f("$5.000.000")
assert f("$1,000,000") == "un millón de dólares", f("$1,000,000")
assert f("$2.500.000") == "dos millones quinientos mil dólares", f("$2.500.000")
assert f("$5") == "cinco dólares", f("$5")

print("numbers_es ok:", len(CARDINALS), "cardinals,", len(CASES), "phrases")
