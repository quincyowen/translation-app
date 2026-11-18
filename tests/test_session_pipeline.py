"""End-to-end check of gate -> ASR loop -> timecodes -> session files, using a fake
speech recognizer (no Mac, models, or audio hardware needed)."""
import csv, dataclasses, queue, sys, tempfile, threading, time, types, wave, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# ---- fake mlx / parakeet_mlx ----------------------------------------------
SCRIPT = [(2.5, "Good"), (2.9, "morning"), (3.3, "church."),
          (4.5, "Today"), (4.9, "we"), (5.3, "open"), (5.7, "Romans.")]


@dataclasses.dataclass
class Tok:
    text: str
    start: float
    duration: float


class FakeStream:
    """Mimics parakeet-mlx streaming. Each (at, word) appears once `at` seconds of audio have
    been heard; the word was spoken over the 0.3 s before that. Like the real library, it
    re-decodes only a sliding draft window (here 2 s) and reports times from the start of the
    window a token was decoded in. `revise(t, words)` lets a test rewrite recent words."""
    FRAME = 0.08; drop_size = 25  # encoder frames (2 s)
    fed = 0  # samples handed to any recognizer stream (class-wide)

    def __init__(self, script, revise=None, origin=0.0):
        # `script` times are on the app's audio clock; a stream opened at `origin` (the ASR
        # only runs while the speech gate is open) hears them `origin` seconds earlier.
        script = [(at - origin, w) for at, w in script if at - origin > 0]
        self.n = 0; self.t = 0.0; self.script = script; self.revise = revise
        self.audio_buffer = []; self.finalized_tokens = []; self.draft_tokens = []
        self.win = 0.0  # absolute start of the current draft window
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def add_audio(self, arr):
        self.n += len(arr); self.t = self.n / 16000
        FakeStream.fed += len(arr)
        words = [(at, w) for at, w in self.script if at <= self.t]
        if self.revise:
            words = self.revise(self.t, words)
        toks = [Tok(w if w in ".,?!" else " " + w, at - 0.3, 0.25) for at, w in words]
        prev, self.win = self.win, max(0, self.n // 1280 - self.drop_size) * self.FRAME
        done = len(self.finalized_tokens)
        self.finalized_tokens += [Tok(x.text, x.start - prev, x.duration) for x in toks[done:] if x.start < self.win]
        n = len(self.finalized_tokens)
        self.draft_tokens = [Tok(x.text, x.start - self.win, x.duration) for x in toks[n:]]


class FakeModel:
    script, revise, asr = SCRIPT, None, None
    preprocessor_config = types.SimpleNamespace(hop_length=160, sample_rate=16000)
    encoder_config = types.SimpleNamespace(subsampling_factor=8)
    def transcribe_stream(self, **kw):
        return FakeStream(self.script, self.revise, FakeModel.asr.stream_t0 if FakeModel.asr else 0.0)

mlx = types.ModuleType("mlx"); core = types.ModuleType("mlx.core"); core.array = lambda x: x
mlx.core = core
pk = types.ModuleType("parakeet_mlx"); pk.from_pretrained = lambda _id: FakeModel()
sys.modules.update({"mlx": mlx, "mlx.core": core, "parakeet_mlx": pk})

from svc.asr import StreamingASR
from svc.control import Control
from svc.session import Session


def test_full_run():
    tmp = tempfile.mkdtemp()
    ctl = Control(gate_db=-44, hold_s=1.5)
    sess = Session(tmp, "test")

    def on_sentence(en, ts, te):
        sess.add_segment(en, "ES: " + en, ts, te, b"\x01\x00" * 2205)  # 0.1 s of "voice"

    asr = StreamingASR(on_sentence, control=ctl, session=sess)
    FakeModel.asr = asr
    q = queue.Queue(); stop = threading.Event()

    # 0-2 s quiet (worship), 2-6 s speech-level audio, 6-10 s quiet
    rng = np.random.default_rng(0)
    for i in range(0, 160000, 1600):
        t = i / 16000
        loud = 2.0 <= t < 6.0
        q.put((rng.normal(0, 0.1 if loud else 0.0, 1600)).astype(np.float32))

    th = threading.Thread(target=asr.run, args=(q, stop)); th.start()
    while not q.empty() and th.is_alive(): time.sleep(0.05)
    time.sleep(0.6); stop.set(); th.join(); sess.close(); FakeModel.asr = None

    d = sess.dir
    en = (d / "transcript_en.txt").read_text().splitlines()
    es = (d / "transcript_es.txt").read_text().splitlines()
    assert en == ["Good morning church.", "Today we open Romans."], en
    assert es == ["ES: " + x for x in en]

    rows = list(csv.DictReader(open(d / "segments.csv")))
    assert [r["line"] for r in rows] == ["1", "2"]
    s1 = float(rows[0]["start"].split(":")[2]); e1 = float(rows[0]["end"].split(":")[2])
    assert 2.0 <= s1 <= 3.1 and 3.0 <= e1 <= 4.1, (s1, e1)      # roughly when it was spoken
    s2 = float(rows[1]["start"].split(":")[2])
    assert 4.0 <= s2 <= 5.2, s2
    assert rows[0]["span"] == rows[1]["span"] == "1"            # one continuous speech span
    assert "," not in rows[0]["start"] and "T" in rows[0]["start_wall"]

    gate = list(csv.DictReader(open(d / "gate_log.csv")))
    kinds = [g["event"] for g in gate]
    assert kinds == ["open", "close"], kinds
    assert 1.5 <= float(gate[0]["seconds"]) <= 2.5              # opened as speech began
    assert 7.0 <= float(gate[1]["seconds"]) <= 8.5              # closed after the hold time

    srt = (d / "captions_en.srt").read_text()
    assert "1\n00:00:0" in srt and " --> " in srt and "Good morning church." in srt

    with wave.open(str(d / "speaking_mics.wav")) as w:
        assert w.getframerate() == 16000 and abs(w.getnframes() / 16000 - 10) < 0.5
    with wave.open(str(d / "spanish_voice.wav")) as w:
        assert w.getframerate() == 22050 and w.getnframes() > 4400
    print("session pipeline ok:", rows[0]["start"], "->", rows[0]["end"], "|", rows[1]["start"])


def test_revised_words_are_not_lost():
    """The recognizer rewrites recent words ("three." -> "3.", shorter). Nothing may be
    dropped or repeated, which happened when sentences were tracked by character position."""
    script = [(1.0, "Today"), (1.3, "we"), (1.6, "read"), (2.0, "chapter"), (2.4, "three."),
              (3.0, "For"), (3.3, "God"), (3.6, "so"), (3.9, "loved"), (4.2, "the"), (4.5, "world.")]
    def revise(t, words):
        out = []
        for at, w in words:
            if w == "three." and t >= 3.5:
                out += [(at, "3"), (2.75, ".")]  # shorter, and its period re-timed past the cut
            else:
                out.append((at, w))
        return out
    FakeModel.script, FakeModel.revise = script, staticmethod(revise)
    try:
        got = []
        # Small chunks, so the first sentence is sent before the recognizer revises it.
        asr = StreamingASR(lambda en, ts, te: got.append((en, ts, te)), chunk_s=0.4)
        q = queue.Queue(); stop = threading.Event()
        for i in range(0, 16000 * 8, 1600):
            q.put(np.full(1600, 0.1 if i < 16000 * 5 else 0.0, np.float32))
        th = threading.Thread(target=asr.run, args=(q, stop)); th.start()
        while not q.empty() and th.is_alive(): time.sleep(0.05)
        time.sleep(0.6); stop.set(); th.join()
    finally:
        FakeModel.script, FakeModel.revise = SCRIPT, None
    assert [en for en, _, _ in got] == ["Today we read chapter three.", "For God so loved the world."], got
    (_, s1, e1), (_, s2, e2) = got
    assert abs(s1 - 0.7) < 0.01 and abs(e1 - 2.35) < 0.01, (s1, e1)   # straight from word timestamps
    assert abs(s2 - 2.7) < 0.01 and abs(e2 - 4.45) < 0.01, (s2, e2)
    print("ok test_revised_words_are_not_lost")


def test_gate_closed_skips_recognizer_and_reopen_keeps_timecodes():
    """While the gate is closed the recognizer gets no audio; a stream reopened later still
    reports sentence times on the app clock."""
    script = [(2.5, "Good"), (2.9, "morning."), (12.5, "Let's"), (12.9, "pray.")]
    FakeModel.script = script
    try:
        ctl = Control(gate_db=-44, hold_s=1.5)
        got = []
        asr = StreamingASR(lambda en, ts, te: got.append((en, ts, te)), control=ctl)
        FakeModel.asr = asr; FakeStream.fed = 0
        q = queue.Queue(); stop = threading.Event(); rng = np.random.default_rng(1)
        for i in range(0, 16000 * 18, 1600):
            t = i / 16000
            loud = 2.0 <= t < 4.0 or 12.0 <= t < 14.0
            q.put(rng.normal(0, 0.1 if loud else 0.0, 1600).astype(np.float32))
        th = threading.Thread(target=asr.run, args=(q, stop)); th.start()
        while not q.empty() and th.is_alive(): time.sleep(0.05)
        time.sleep(0.6); stop.set(); th.join()
    finally:
        FakeModel.script, FakeModel.asr = SCRIPT, None
    assert [en for en, _, _ in got] == ["Good morning.", "Let's pray."], got
    assert 2.0 <= got[0][1] <= 2.4 and 12.0 <= got[1][1] <= 12.4, got     # app-clock start times
    fed_s = FakeStream.fed / 16000
    assert fed_s < 10, fed_s   # 18 s of audio, gate open only ~2 x 3.5 s
    print(f"ok gate skip: recognizer heard {fed_s:.1f} s of 18 s; starts {got[0][1]:.2f}, {got[1][1]:.2f}")


if __name__ == "__main__":
    test_full_run()
    test_revised_words_are_not_lost()
    test_gate_closed_skips_recognizer_and_reopen_keeps_timecodes()
