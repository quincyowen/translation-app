"""Pipeline threads: translation overlaps the voice, captions are filtered, voice omits explicit words,
raw text reaches the session, short sentences and backlogs are merged. No models needed."""
import pathlib, sys, threading, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.content_filter import ContentFilter
from svc.pipeline import Pipeline

events = []


def translate(en, hist):
    events.append(("tr-start", en, time.monotonic())); time.sleep(0.2)
    events.append(("tr-end", en, time.monotonic()))
    return {"One two three four five.": "Uno dos tres cuatro cinco, mierda.",
            "Six.": "Seis."}.get(en, "ES:" + en)


class Speak:
    merge_short = True
    def __init__(self): self.texts = []
    def __call__(self, t):
        events.append(("tts-start", t, time.monotonic())); time.sleep(0.3)
        events.append(("tts-end", t, time.monotonic())); self.texts.append(t)
        return b"\x00\x01" * 2205


class Hub:
    def __init__(self): self.json = []; self.audio = 0
    def publish_json(self, o): self.json.append(o)
    def publish_audio(self, p): self.audio += 1


class Sess:
    def __init__(self): self.rows = []
    def add_segment(self, en, es, ts, te, pcm, en_raw=None, es_raw=None): self.rows.append((en, es, pcm, en_raw, es_raw))


hub, sess, sp = Hub(), Sess(), Speak()
stop = threading.Event()
p = Pipeline(translate, sp, hub, sess, cfilter=ContentFilter(), short_wait=0.5).start(stop)
p.put("One two three four five.", 0, 1)
time.sleep(0.25)
p.put("What the shit is seven eight nine ten?", 1, 2)   # translated while the first is being spoken
p.put("Six.", 2, 3)
time.sleep(2.0)

# overlap: second translation started before first TTS ended
tts1_end = next(t for e, x, t in events if e == "tts-end")
tr2_start = [t for e, x, t in events if e == "tr-start"][1]
assert tr2_start < tts1_end, "translation should overlap the voice"
# captions filtered; voice omits
assert hub.json[0]["es"] == "Uno dos tres cuatro cinco, m*****.", hub.json[0]
assert hub.json[1]["en"] == "What the s*** is seven eight nine ten?", hub.json[1]
assert sp.texts[0] == "Uno dos tres cuatro cinco.", sp.texts
assert all("mierda" not in t for t in sp.texts)
# session: filtered default + raw copies, one wav chunk per spoken unit
assert sess.rows[0][1].endswith("m*****.") and sess.rows[0][4].endswith("mierda.")
assert sess.rows[1][3] == "What the shit is seven eight nine ten?"
assert len(sess.rows) == 3
# "Seis." (short) was merged with what was queued or spoken alone after waiting
assert "Seis." in " ".join(sp.texts)

# backlog: 4 sentences at once -> fewer translate calls than sentences
events.clear()
for k in range(4):
    p.put(f"Sentence number {k} is here.", k, k + 1)
time.sleep(2.5)
calls = [x for e, x, t in events if e == "tr-start"]
assert len(calls) < 4, calls
assert len(sess.rows) == 3 + len(calls)  # merged sentences become one segment
stop.set()
print("pipeline ok", len(calls), "translate calls for 4 queued sentences")
