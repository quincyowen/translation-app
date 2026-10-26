"""Server side of "two voices at once": the pipeline must synthesize and send Spanish audio strictly one unit at a
time, in sentence order, each unit exactly once, and the session's spanish_voice.wav timeline must never overlap
(even when sentences start before the previous Spanish audio has finished)."""
import csv, pathlib, sys, tempfile, threading, time, wave
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.pipeline import Pipeline
from svc.session import Session

RATE = 22050
active, max_active, sent = 0, 0, []
lock = threading.Lock()


def translate(en, hist):
    time.sleep(0.05 + 0.1 * (len(en) % 3))
    return "ES " + en


class Speak:
    merge_short = True
    def __call__(self, text):
        global active, max_active
        with lock:
            active += 1; max_active = max(max_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        # 1.5 s of audio per sentence, tagged so we can see which sentences each unit contains
        return b"\x01\x00" * int(RATE * 1.5 * text.count("Sentence "))


class Hub:
    def publish_json(self, o): pass
    def publish_audio(self, pcm): sent.append((time.monotonic(), len(pcm)))


with tempfile.TemporaryDirectory() as d:
    sess = Session(d, "t")
    stop = threading.Event()
    p = Pipeline(translate, Speak(), Hub(), sess, short_wait=0.1).start(stop)
    # 12 sentences, each starting 0.5 s after the previous (English faster than the 1.5 s Spanish voice), in bursts
    for k in range(12):
        p.put(f"Sentence {k} " + "x" * k + ".", 0.5 * k, 0.5 * k + 0.4)
        if k % 4 == 3:
            time.sleep(0.05)
    t0 = time.monotonic()
    while not p.idle() and time.monotonic() - t0 < 10:
        time.sleep(0.05)
    time.sleep(0.5)
    stop.set()
    sess.close()

    assert max_active == 1, f"{max_active} voices synthesized at once"
    total_sentences = sum(n // 2 // int(RATE * 1.5) for _, n in sent)
    assert total_sentences == 12, f"audio for {total_sentences} sentences sent (expected each exactly once)"
    assert [t for t, _ in sent] == sorted(t for t, _ in sent)

    rows = list(csv.DictReader(open(next(pathlib.Path(d).glob("*_t")) / "segments.csv")))
    assert len(rows) == len(sent)   # sentences merged by the backlog logic become one row
    w = wave.open(str(next(pathlib.Path(d).glob("*_t")) / "spanish_voice.wav"))
    frames = w.getnframes()
    # voice starts (where the segment carried audio) are strictly increasing and spaced by at least that audio's length
    def secs(tc):
        h, m, s = tc.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
    starts = [secs(r["spanish_voice_start"]) for r in rows if r["spanish_voice_start"]]
    lens = [n / 2 / RATE for _, n in sent]
    assert len(starts) == len(lens)
    assert all(b >= a + la - 1e-3 for a, b, la in zip(starts, starts[1:], lens)), (starts, lens)
    assert frames / RATE >= starts[-1] + lens[-1] - 1e-3
    print(f"audio sequence ok: {len(sent)} units for 12 sentences, max 1 voice at a time, wav {frames / RATE:.1f}s, "
          f"voice starts {['%.1f' % s for s in starts]}")
