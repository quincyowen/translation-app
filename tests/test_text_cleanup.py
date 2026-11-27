"""Voice-text helpers: sentence split keeps every character, Kokoro line split, speakable, clean_output.
No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.tts import split_sentences, split_for_kokoro, speakable
from svc.translate import clean_output

# split_sentences: closing quotes/brackets stay with their sentence
assert split_sentences('Dijo: «Amén.» Luego oramos. ¿Listos? ¡Sí!') == ['Dijo: «Amén.»', 'Luego oramos.', '¿Listos?', '¡Sí!']
assert split_sentences('Él dijo: "Ven." Y fue.') == ['Él dijo: "Ven."', 'Y fue.']
assert split_sentences('(Ver Juan 3.) Sigamos.') == ['(Ver Juan 3.)', 'Sigamos.']
assert split_sentences('Esperen… Ya viene.') == ['Esperen…', 'Ya viene.']
assert split_sentences('') == []
# nothing but whitespace is lost
src = 'Dijo: «Amén.» Luego "oramos." (Fin.) ¿Sí?'
assert "".join(split_sentences(src)).replace(" ", "") == src.replace(" ", "")

# split_for_kokoro: one sentence per line; long sentences split at a comma or space, no words lost
assert split_for_kokoro("Uno. Dos; tres: cuatro? Cinco!") == "Uno.\nDos;\ntres:\ncuatro?\nCinco!"
long = ("Hermanos, hoy vamos a hablar de la gracia de Dios, que es más grande que nuestro pecado, más profunda "
        "que nuestro dolor, y más fuerte que cualquier cadena que nos ate en esta vida.")
lines = split_for_kokoro(long, max_chars=60).split("\n")
assert all(len(x) <= 60 for x in lines), lines
assert " ".join(lines) == long
assert split_for_kokoro("a" * 200, max_chars=60) == "a" * 200   # no space to cut at: kept whole, never truncated

# speakable: a.C./d.C. and numbers spelled out, markup characters removed, spaces collapsed
assert speakable("En el año 70 d.C. cayó Jerusalén.") == "En el año setenta después de Cristo cayó Jerusalén."
assert speakable("**Hola** [hermanos]   #iglesia") == "Hola hermanos iglesia"

# clean_output: labels, markdown stars and wrapping quotes removed
assert clean_output("Traducción: «Dios es amor.»") == "Dios es amor."
assert clean_output("  Translation: **Gracia** y paz  ") == "Gracia y paz"
assert clean_output('"') == '"'

# HTML-style tags are dropped whole; a lone < or > is not a tag and no words are lost
assert speakable("Dios <i>es</i> amor") == "Dios es amor"
assert speakable("Hola <br/> hermanos") == "Hola hermanos"
assert speakable("<b>Gracia</b> y paz") == "Gracia y paz"
assert speakable("a < b y c > d") == "a b y c d"

# "&" is read as "y"
assert speakable("Pedro & Juan") == "Pedro y Juan"
assert speakable("Pedro &amp; Juan") == "Pedro y Juan"
assert speakable("A&B") == "A y B"
assert speakable("Hermanos &  hermanas") == "Hermanos y hermanas"

# v. / vv. / cap. / pág. before a number are spoken in full
assert speakable("Juan 3, v. 16") == "Juan tres, versículo dieciséis"
assert speakable("cap. 3, v. 4") == "capítulo tres, versículo cuatro"
assert speakable("vv. 16-18").startswith("versículos dieciséis")
assert speakable("pág. 12") == "página doce"
assert speakable("Ver v. 5.") == "Ver versículo cinco."
assert speakable("el v. de") == "el v. de"

# units after a number and "N.º" are spoken in full
assert speakable("Caminó 5 km.") == "Caminó cinco kilómetros."
assert speakable("1 km") == "un kilómetro"
assert speakable("1 hr") == "una hora"
assert speakable("3 hrs y 20 min") == "tres horas y veinte minutos"
assert speakable("10 kg") == "diez kilos"
assert speakable("N.º 5") == "número cinco"
assert speakable("No. 5") == "número cinco"
assert speakable("Kilómetros") == "Kilómetros"
assert speakable("No sé") == "No sé"

# titles and common abbreviations are spoken in full; a sentence-ending "etc." keeps its full stop
assert speakable("El Sr. Pérez y la Sra. López") == "El señor Pérez y la señora López"
assert speakable("La Dra. Ruiz y el Dr. Gómez") == "La doctora Ruiz y el doctor Gómez"
assert speakable("Hno. Juan y Hna. Marta") == "hermano Juan y hermana Marta"
assert speakable("Sto. Tomás y Sta. María") == "Santo Tomás y Santa María"
assert speakable("Srta. Ana") == "señorita Ana"
assert speakable("Amor, paz, etc. Luego oramos.") == "Amor, paz, etcétera. Luego oramos."
assert speakable("Amor, paz, etc., y gozo") == "Amor, paz, etcétera, y gozo"
assert speakable("Vivo en EE. UU.") == "Vivo en Estados Unidos."
assert speakable("frutos, p. ej. Amor") == "frutos, por ejemplo Amor"
print("text cleanup ok")
