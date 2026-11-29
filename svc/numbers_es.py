"""Spell numbers out as Spanish words for the voice (Kokoro/espeak reads "2025" awkwardly).

Only the spoken text goes through this (tts.speakable); captions and transcripts keep the digits.

    numbers_to_words("En 2025, Juan 3:16 a las 10:30, el 25%.")
    -> "En dos mil veinticinco, Juan tres, dieciséis a las diez y media, el veinticinco por ciento."

Covers integers (with 1,234 / 1.234 thousands separators), years, decimals (3.5 / 3,5), percents,
times (10:30 after "a las"/"la", or with a.m./p.m.), Bible references (Juan 3:16, 3:16-18, 1 Corintios 13:4),
simple ordinals (1.º, 1er, 2da, 3ro ...) and $ amounts. No external dependency.
"""
import re

_UNITS = ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis "
          "diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco "
          "veintiséis veintisiete veintiocho veintinueve").split()
_TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
_HUNDREDS = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
             6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}


def _below_1000(n: int) -> str:
    if n < 30:
        return _UNITS[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS[t] + (" y " + _UNITS[u] if u else "")
    if n == 100:
        return "cien"
    h, r = divmod(n, 100)
    return _HUNDREDS[h] + (" " + _below_1000(r) if r else "")


def _apocope(words: str) -> str:
    """'uno' before mil/millón(es) -> 'un' (veintiún mil, treinta y un millones)."""
    if words.endswith("veintiuno"):
        return words[:-len("veintiuno")] + "veintiún"
    if words == "uno" or words.endswith(" uno"):
        return words[:-1]
    return words


def int_to_words(n: int) -> str:
    """Spanish cardinal for any integer (masculine/neutral form)."""
    if n < 0:
        return "menos " + int_to_words(-n)
    if n < 1000:
        return _below_1000(n)
    for size, one, many in ((10**12, "un billón", "billones"), (10**6, "un millón", "millones")):
        if n >= size:
            q, r = divmod(n, size)
            head = one if q == 1 else _apocope(int_to_words(q)) + " " + many
            return head + (" " + int_to_words(r) if r else "")
    q, r = divmod(n, 1000)
    head = "mil" if q == 1 else _apocope(int_to_words(q)) + " mil"
    return head + (" " + _below_1000(r) if r else "")


def digits_to_words(s: str) -> str:
    """Decimal digits after the point, read as a number ("5" -> cinco, "25" -> veinticinco), leading zeros one by one."""
    zeros = len(s) - len(s.lstrip("0"))
    rest = s[zeros:]
    return " ".join(["cero"] * zeros + ([int_to_words(int(rest))] if rest else []))


_ORD = {1: ("primero", "primera", "primer"), 2: ("segundo", "segunda"), 3: ("tercero", "tercera", "tercer"),
        4: ("cuarto", "cuarta"), 5: ("quinto", "quinta"), 6: ("sexto", "sexta"), 7: ("séptimo", "séptima"),
        8: ("octavo", "octava"), 9: ("noveno", "novena"), 10: ("décimo", "décima")}

# Numbered books: "1 Corintios" -> "Primera de Corintios"; "2 Reyes" -> "Segundo de Reyes".
_BOOKS_F = "Corintios|Tesalonicenses|Timoteo|Pedro|Juan"
_BOOKS_M = "Samuel|Reyes|Crónicas|Cronicas|Macabeos"
# Spanish Bible book abbreviations; expanded only right before chapter:verse ("Jn. 3:16", "1 Co 13:4").
_BOOK_ABBR = {"Gn": "Génesis", "Gén": "Génesis", "Éx": "Éxodo", "Ex": "Éxodo", "Lv": "Levítico", "Nm": "Números",
              "Dt": "Deuteronomio", "Jos": "Josué", "Sal": "Salmo", "Pr": "Proverbios", "Prov": "Proverbios",
              "Is": "Isaías", "Jer": "Jeremías", "Mt": "Mateo", "Mr": "Marcos", "Mc": "Marcos", "Lc": "Lucas",
              "Jn": "Juan", "Hch": "Hechos", "Ro": "Romanos", "Rom": "Romanos", "Co": "Corintios", "Gá": "Gálatas",
              "Gl": "Gálatas", "Ef": "Efesios", "Fil": "Filipenses", "Col": "Colosenses", "Ts": "Tesalonicenses",
              "Ti": "Timoteo", "Tim": "Timoteo", "He": "Hebreos", "Heb": "Hebreos", "Stg": "Santiago", "Pe": "Pedro",
              "Ap": "Apocalipsis", "Mat": "Mateo", "Mar": "Marcos", "Luc": "Lucas", "Apoc": "Apocalipsis",
              "Gal": "Gálatas"}
_BOOK_ABBR_RX = re.compile(r"(?:\b|(?<=\b[1-3]))(" + "|".join(sorted(_BOOK_ABBR, key=len, reverse=True))
                           + r")\.?(?=\s+\d{1,3}:\d)")  # also glued to its number: "2Co 5:17"

_NUM = r"(?:\d{1,3}(?:[,.]\d{3})+(?!\d)|\d+)"   # 1,234 / 1.234 / 2025 (no space groups: "en 2025 300 personas")


def _int(s: str) -> int:
    return int(re.sub(r"[,.]", "", s))


def _hour(h: int) -> str:
    return "una" if h in (1, 13) else int_to_words(h % 12 if h > 12 else h)


def _time(h: int, m: int) -> str:
    hh = _hour(h)
    if m == 0:
        return hh + " en punto"
    if m == 15:
        return hh + " y cuarto"
    if m == 30:
        return hh + " y media"
    return hh + " y " + int_to_words(m)


_MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
           "noviembre", "diciembre"]
_FRAC = {2: ("un medio", "medios"), 3: ("un tercio", "tercios"), 4: ("un cuarto", "cuartos")}


def _date(m) -> str:
    """'25/12/2025' -> '25 de diciembre de 2025' (digits are spelled out later); US order when it must be."""
    d, mo = int(m[1]), int(m[2])
    if mo > 12 and d <= 12:
        d, mo = mo, d
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return m[0]
    return ("primero" if d == 1 else str(d)) + " de " + _MONTHS[mo - 1] + " de " + m[3]


def _frac(m) -> str:
    n, d = int(m[1]), int(m[2])
    one, many = _FRAC[d]
    return one if n == 1 else int_to_words(n) + " " + many


def numbers_to_words(text: str) -> str:
    t = text
    def book(m):  # "Jn. 3:16" -> "Juan 3:16", "2Co 5:17" -> "2 Corintios 5:17" (before the numbered books)
        return (" " if m.start() and m.string[m.start() - 1].isdigit() else "") + _BOOK_ABBR[m[1]]
    t = _BOOK_ABBR_RX.sub(book, t)
    # Numbered Bible books.
    t = re.sub(rf"\b([1-3])\s+({_BOOKS_F})\b", lambda m: _ORD[int(m[1])][1].capitalize() + " de " + m[2], t)
    t = re.sub(rf"\b([1-3])\s+({_BOOKS_M})\b", lambda m: _ORD[int(m[1])][0].capitalize() + " de " + m[2], t)
    # Times: with a.m./p.m., or after "a las" / "las" / "la" / "a la".
    def tm(m):
        h, mi, ap = int(m[1]), int(m[2]), (m[3] or "").lower().replace(" ", "").replace(".", "")
        s = _time(h, mi)
        if ap == "am":
            s += " de la mañana"
        elif ap == "pm":
            s += " de la noche" if h >= 7 and h < 12 else " de la tarde"
        return s
    t = re.sub(r"\b(\d{1,2}):([0-5]\d)\s*([ap]\.?\s?m\.?)(?=\s|$|[,;!?)])", tm, t, flags=re.I)
    t = re.sub(r"(?<=\b[Ll]as )(\d{1,2}):([0-5]\d)()\b", tm, t)
    t = re.sub(r"(?<=\b[Ll]a )(\d{1,2}):([0-5]\d)()\b", tm, t)
    # An hour with a.m./p.m. but no minutes ("3 p. m.", "7 a.m."): "tres de la tarde", "siete de la mañana".
    def tmh(m):
        h = int(m[1])
        s = _hour(h) + (" de la mañana" if m[2].lower() == "a" else " de la noche" if 7 <= h < 12 else " de la tarde")
        ends = m[0].endswith(".") and re.match(r"\s*(?:$|[A-ZÁÉÍÓÚÑ¿¡])", m.string[m.end():])
        return s + ("." if ends else "")  # keep the full stop when the sentence ends right after
    t = re.sub(r"\b(\d{1,2})\s?([ap])\.?\s?m\.?(?=\s|$|[,;!?)])", tmh, t, flags=re.I)
    # Bible references chapter:verse(-verse | ,verse): "3:16" -> "tres, dieciséis"; "3:16-18" -> "... al dieciocho".
    def ref(m):
        s = int_to_words(int(m[1])) + ", " + int_to_words(int(m[2]))
        if m[3]:
            s += (" al " if m[3] in "-–" else " y ") + int_to_words(int(m[4]))
        return s
    t = re.sub(r"\b(\d{1,3}):(\d{1,3})(?:\s*([-–,])\s*(\d{1,3})(?![\d:]))?\b", ref, t)
    # Degrees with a scale: "30 °C" / "-5°C" -> "30 grados" (digits spelled out below); "98.6 °F" -> "... Fahrenheit".
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s?°\s?([CF])\b", lambda m: m[1] + (" grados" if m[2] == "C" else " grados Fahrenheit"), t)
    # Ordinals: 1.º 1º 1.ª 1ª 1er 1ra 2do 2da 3ro 3er 4to 5ta ...
    def ordn(m):
        n, suf = int(m[1]), m[2].lower().lstrip(".")
        before = m.string[:m.start()]
        if "°" in suf and not re.search(r"\b(?:el|la|los|las|del|al|su|sus|mi|mis|nuestro|nuestra)\s+$", before, re.I):
            return int_to_words(n) + " grados"  # "Hace 5° afuera": a degree sign with no article before it
        if n not in _ORD:
            return int_to_words(n) + (" grados" if "°" in suf else "")  # "25°" is a temperature or angle
        forms = _ORD[n]
        if re.search(r"\b(?:la|las|una|esta|nuestra)\s+$", before, re.I):
            return forms[1]  # a feminine article before it: "la 3° vez" -> "la tercera vez"
        if suf in ("ª", "a", "ra", "da", "ta", "va", "na", "ma"):
            return forms[1]
        # primer/tercer before a noun ("el 1er día", "el 3.º lugar"), primero/tercero otherwise
        if len(forms) == 3 and (suf == "er" or re.match(r"\s+(?!(?:de|del|y|o)\b)[a-záéíóúñ]", m.string[m.end():])):
            return forms[2]
        return forms[0]
    t = re.sub(r"\b(\d{1,2})(\.?[ºª°]|er|ra|ro|do|da|to|ta|vo|va|no|na|mo|ma)(?![\wáéíóú])", ordn, t)
    # Dates d/m/yyyy and simple fractions ("3/4" -> "tres cuartos"); other slashes stay.
    t = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b", _date, t)
    t = re.sub(r"(?<![\d/])([1-9])/([2-4])(?![\d/])", _frac, t)
    # Percents and dollars.
    t = re.sub(rf"(\d+(?:[.,]\d+)?|{_NUM})\s?%", lambda m: _num(m[1]) + " por ciento", t)
    def usd(m):
        whole = int_to_words(_int(m[1]))
        s = "un dólar" if whole == "uno" else _apocope(whole) + " dólares"
        if whole.endswith(("millón", "millones")):
            s = whole + " de dólares"  # "cinco millones de dólares"
        if m[2] and int(m[2]):
            s += " con " + int_to_words(int(m[2].ljust(2, "0"))) + " centavos"
        return s
    t = re.sub(rf"(?:US)?\$\s?({_NUM})(?:[.,](\d{{1,2}})(?!\d))?", usd, t)
    # A minus sign right before a number that is not part of a range ("-5 grados", not "3-4"): "menos".
    t = re.sub(r"(?<![\w.,:])[-−](?=\d)", "menos ", t)
    # Roman numerals after "siglo" / "capítulo" ("siglo XXI", "capítulo IV"): spoken as numbers.
    def roman(m):
        vals, n, prev = {"I": 1, "V": 5, "X": 10, "L": 50}, 0, 0
        for ch in reversed(m[2]):
            v = vals[ch]
            n, prev = (n - v, prev) if v < prev else (n + v, v)
        first = n == 1 and m[1].lower().startswith("siglo")
        return m[1] + " " + ("primero" if first else int_to_words(n))
    t = re.sub(r"\b([Ss]iglos?|[Cc]apítulos?)\s+([IVXL]+)\b", roman, t)
    # "24/7" is said "veinticuatro siete"; capitals glued to a number get a space ("CO2" -> "CO dos", not "COdos").
    t = re.sub(r"\b24/7\b", "veinticuatro siete", t)
    t = re.sub(r"(?<=[A-Z])(?=\d)", " ", t)
    # Remaining numbers: decimals, then integers (with thousands separators).
    t = re.sub(rf"(?<![\d,.])({_NUM}(?:[.,]\d+)?)(?![\d])", lambda m: _num(m[1]), t)
    return t


def _num(s: str) -> str:
    """'2025' / '2,025' / '1.500.000' / '3.5' / '3,5' -> words."""
    m = re.fullmatch(rf"({_NUM})([.,])(\d+)", s)
    if m and not re.fullmatch(r"\d{1,3}(?:[,.]\d{3})+", s):
        return int_to_words(_int(m[1])) + (" punto " if m[2] == "." else " coma ") + digits_to_words(m[3])
    if re.fullmatch(_NUM, s):
        return int_to_words(_int(s))
    return s
