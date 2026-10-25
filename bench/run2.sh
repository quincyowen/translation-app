#!/bin/zsh
cd "${0:A:h}/.."
CLIP=${CLIP:-$HOME/Movies/My_Clip_7.mp4}
rm -rf sessions/bench/*medium_voxtral bench/medium_voxtral.*
.venv/bin/python main.py --file "$CLIP" --exit-when-done --port 8091 --session-dir sessions/bench --session-name medium_voxtral \
  --bench-json bench/medium_voxtral.json --translator llm --llm-tier medium --tts voxtral > bench/medium_voxtral.log 2>&1; echo "voxtral exit $?"
EN=$(ls -d sessions/bench/*_medium_kokoro)/transcript_en.txt
.venv/bin/python tests/translate_check.py "$EN" opus small medium --probes > bench/compare.txt 2> bench/compare.err; echo "compare exit $?"
.venv/bin/python - > bench/samples.log 2>&1 <<'PY'
import wave, time
from svc import tts
TEXT = ("Miren, el reino de nuestro Dios está cerca. Arrepiéntanse y crean en las buenas noticias. "
        "En Juan, capítulo 14, versículo 16, Jesús dice: Yo rogaré al Padre, y él les dará otro Consolador, "
        "para que esté con ustedes para siempre. Esto sucedió alrededor del año 30 d.C.")
for name, make in [("kokoro_ef_dora", lambda: tts.KokoroTTS("ef_dora")), ("kokoro_em_alex", lambda: tts.KokoroTTS("em_alex")),
                   ("voxtral_es_female", lambda: tts.VoxtralTTS("es_female")), ("voxtral_es_male", lambda: tts.VoxtralTTS("es_male")),
                   ("say_paulina", lambda: tts.SayTTS("Paulina"))]:
    eng = make(); t = time.time(); pcm = eng(TEXT); dt = time.time() - t
    with wave.open(f"samples/{name}.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(tts.SAMPLE_RATE); w.writeframes(pcm)
    print(f"{name}: {dt:.2f}s to make {len(pcm)/2/tts.SAMPLE_RATE:.1f}s of audio")
PY
echo "samples exit $?"
