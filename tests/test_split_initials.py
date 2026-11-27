"""Sentence splits for the voice never break after a lone letter and a full stop. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.tts import split_sentences, split_for_kokoro

assert split_sentences("Eran las tres p. m. cuando llegó. Luego salió.") == ["Eran las tres p. m. cuando llegó.", "Luego salió."]
assert split_sentences("Lo dijo C. S. Lewis. Amén.") == ["Lo dijo C. S. Lewis.", "Amén."]
assert split_sentences("Uno. Dos.") == ["Uno.", "Dos."]
assert split_sentences("Dijo: «Ven.» Y vino.") == ["Dijo: «Ven.»", "Y vino."]
assert split_for_kokoro("A las tres p. m. oramos. Luego cantamos.") == "A las tres p. m. oramos.\nLuego cantamos."
src = "J. R. dijo: sí. Fin."
assert " ".join(split_sentences(src)) == src
print("split initials ok")
