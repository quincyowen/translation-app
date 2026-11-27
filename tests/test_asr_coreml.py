"""The Neural Engine recognizer path (`--asr coreml`) without the Swift helper or models: a fake
helper stands in for native/stasr. Checks that the stateless window mapping keeps every word
once (long unfinished sentences included), that timecodes stay on the app clock with the gate,
pre-roll and held fragments, and that a missing helper falls back to parakeet-mlx.

    .venv/bin/python tests/test_asr_coreml.py
    STASR_TEST=1 .venv/bin/python tests/test_asr_coreml.py   # also talk to the real built helper
"""
import os, pathlib, queue, sys, threading, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import test_session_pipeline as tsp  # installs fake mlx / parakeet_mlx modules  # noqa: E402
from svc import asr_coreml  # noqa: E402
from svc.asr import StreamingASR  # noqa: E402
from svc.control import Control  # noqa: E402

SR = 16000
STEP = 1e-5  # the fake audio carries its own app-clock time: sample = base level + t * STEP
BASES = (0.1, 0.005, 0.0)


def make_audio(total_s, loud_spans=None, floor=0.0):
    t = np.arange(int(total_s * SR)) / SR
    loud = np.ones_like(t, bool) if loud_spans is None else np.zeros_like(t, bool)
    for a, b in loud_spans or []:
        loud |= (t >= a) & (t < b)
    return (np.where(loud, 0.1, floor) + t * STEP).astype(np.float32)


def time_of(v):
    base = next(b for b in BASES if v >= b - 1e-7)
    return (float(v) - base) / STEP


class FakeHelper:
    """Like `stasr serve`: transcribes one window from scratch, times from the window's start.
    A word (at, w) is spoken over [at - 0.3, at - 0.05]; it is heard only if the whole word is
    inside the window."""
    info = {"load_s": 0.0}

    def __init__(self, script, mutate=None):
        self.script, self.calls, self.mutate = script, 0, mutate

    def transcribe(self, audio):
        self.calls += 1
        t0 = time_of(audio[0])
        t1 = t0 + len(audio) / SR
        toks = []
        for at, w in self.script:
            s = at - 0.3
            if s >= t0 - 1e-6 and at - 0.05 <= t1 + 1e-6:
                toks.append(asr_coreml.Token(w if w in ".,?!" else " " + w, s - t0, 0.25))
        if self.mutate:
            toks = self.mutate(self.calls, toks)
        return toks, 1.0

    def restart(self):
        pass

    def close(self):
        pass


def run(script, total_s, loud_spans=None, floor=0.0, gate=True, mutate=None, **kw):
    """Speech-level audio inside `loud_spans` (default: until just after the last word). The
    speech gate is used only when spans are given and `gate` is set."""
    gated = gate and loud_spans is not None
    if loud_spans is None:
        loud_spans = [(0.0, max(at for at, _ in script) + 0.3)]
    helper = FakeHelper(script, mutate)
    orig = asr_coreml.CoreMLHelper
    asr_coreml.CoreMLHelper = lambda *a, **k: helper
    try:
        ctl = Control(gate_db=-44, hold_s=1.5) if gated else None
        got = []
        asr = StreamingASR(lambda en, ts, te: got.append((en, ts, te)), control=ctl, backend="coreml", **kw)
        audio = make_audio(total_s, loud_spans, floor)
        q, stop = queue.Queue(), threading.Event()
        for i in range(0, len(audio), 1600):
            q.put(audio[i:i + 1600])
        th = threading.Thread(target=asr.run, args=(q, stop)); th.start()
        while not q.empty() and th.is_alive(): time.sleep(0.05)
        time.sleep(1.5); stop.set(); th.join()
    finally:
        asr_coreml.CoreMLHelper = orig
    assert asr.backend == "coreml"
    return got, helper


def test_sentences_and_timecodes():
    got, helper = run(tsp.SCRIPT, 9)
    assert [en for en, _, _ in got] == ["Good morning church.", "Today we open Romans."], got
    assert abs(got[0][1] - 2.2) < 0.1 and abs(got[1][1] - 4.2) < 0.1, got
    assert helper.calls >= 5
    print("ok coreml sentences:", got)


def test_long_unfinished_sentence_keeps_its_start():
    """One 24 s sentence with a 5 s window: words leave the window long before the period."""
    script = [(1.0 + 0.6 * i, f"w{i}") for i in range(40)] + [(1.0 + 0.6 * 39 + 0.2, ".")]
    got, _ = run(script, 30, window_s=5.0)
    text = " ".join(en for en, _, _ in got)
    assert text == " ".join(f"w{i}" for i in range(40)) + ".", text
    assert abs(got[0][1] - 0.7) < 0.1, got
    print("ok long sentence:", len(text.split()), "words, start", got[0][1])


def test_gate_hold_join_and_pre_roll():
    got, _ = run(tsp.PAUSE, 18, loud_spans=[(2.0, 5.0), (12.0, 14.0)])
    assert [en for en, _, _ in got] == ["So we live in this tension.", "It's the tension of it's already."], got
    assert 4.0 <= got[1][1] <= 4.5 and 12.5 <= got[1][2] <= 13.5, got
    script = [(2.5, "Good"), (2.9, "morning."), (11.9, "Tension"), (12.5, "is"), (12.9, "real.")]
    got, _ = run(script, 18, loud_spans=[(2.0, 4.0), (12.0, 14.0)], pre_roll_s=0.5)
    assert [en for en, _, _ in got] == ["Good morning.", "Tension is real."], got
    assert abs(got[1][1] - 11.6) < 0.15, got
    print("ok coreml gate/hold/pre-roll:", got[1])


def test_one_off_misreading_is_not_sent():
    """Local agreement: a word the recognizer gets wrong in a single update (the second-newest
    word of update 4, read correctly before and after) never reaches the translator, and neither does a
    period that appears in only one update."""
    script = [(1.0 + 0.4 * i, f"w{i}") for i in range(20)] + [(9.2, ".")]
    def mutate(call, toks):
        if call == 4 and len(toks) > 1:  # wrong word + premature period, with a word after it
            toks[-2] = asr_coreml.Token(" WRONG.", toks[-2].start, toks[-2].duration)
        return toks
    got, _ = run(script, 14, mutate=mutate)
    text = " ".join(en for en, _, _ in got)
    assert text == " ".join(f"w{i}" for i in range(20)) + ".", got
    print("ok local agreement:", len(got), "sentence")


def test_missing_helper_falls_back_to_mlx():
    asr = StreamingASR(lambda *a: None, backend="coreml", coreml_helper="/nonexistent/stasr")
    asr._open_backend()
    assert asr.backend == "mlx"
    print("ok fallback to mlx")


def test_real_helper():
    if os.environ.get("STASR_TEST") != "1" or not asr_coreml.DEFAULT_HELPER.exists():
        print("skip real helper (set STASR_TEST=1 after native/stasr/build.sh)")
        return
    h = asr_coreml.CoreMLHelper()
    try:
        toks, ms = h.transcribe(np.zeros(SR * 3, np.float32))
        assert toks == [] and ms > 0, (toks, ms)
        toks, _ = h.transcribe(np.zeros(SR // 4, np.float32))  # shorter than a second: padded
        print("ok real helper: silence ->", toks, f"{ms:.0f} ms")
    finally:
        h.close()


if __name__ == "__main__":
    test_sentences_and_timecodes()
    test_long_unfinished_sentence_keeps_its_start()
    test_gate_hold_join_and_pre_roll()
    test_one_off_misreading_is_not_sent()
    test_missing_helper_falls_back_to_mlx()
    test_real_helper()

# Update interval: coreml defaults to 0.6 s (two agreeing updates come sooner), mlx stays 1.2 s, and a coreml
# request that falls back to mlx gets the mlx interval (resolved in run() once the backend is final).
from svc.asr import StreamingASR, default_chunk_s
assert default_chunk_s("coreml") == 0.6 and default_chunk_s("mlx") == 1.2
assert StreamingASR(lambda *a: None, backend="coreml").chunk_n == int(0.6 * 16000)
assert StreamingASR(lambda *a: None).chunk_n == int(1.2 * 16000)
assert StreamingASR(lambda *a: None, chunk_s=0.4, backend="coreml").chunk_n == int(0.4 * 16000)
print("chunk defaults ok")


def test_hung_helper_times_out():
    """A helper that stops answering raises HelperError (so the stream restarts it) instead of hanging."""
    import os, stat, tempfile, time as _t
    from svc.asr_coreml import CoreMLHelper, HelperError
    with tempfile.TemporaryDirectory() as d:
        fake = os.path.join(d, "stasr")
        open(fake, "w").write("#!/bin/sh\necho '{\"ready\": true}'\nsleep 30\n")
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        h = CoreMLHelper(helper=fake, ready_timeout=5)
        h.answer_timeout = 1.0
        t0 = _t.monotonic()
        try:
            h.transcribe(np.zeros(16000, np.float32))
            raise AssertionError("no timeout")
        except HelperError as e:
            assert _t.monotonic() - t0 < 3, e
        h.close()
    print("ok hung helper times out")


test_hung_helper_times_out()
