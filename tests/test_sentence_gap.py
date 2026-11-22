"""Natural pause between Spanish sentences (Melina: the 4B sample ran sentences together).
Checks: merged sentences inside one unit are joined by the gap and trim_silence does not remove it; a unit that
starts right after the previous one gets leading silence; no gap is added while the voice is far behind; the
gap shrinks with backlog. No models needed."""
import pathlib, sys, threading, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc import tts
from svc.pipeline import Pipeline

RATE = tts.SAMPLE_RATE


def silences(pcm, rate=RATE, min_s=0.15):
    """Lengths (s) of silent runs (10 ms frames below -45 dBFS) inside the audio, edges excluded."""
    x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    hop = rate // 100
    n = len(x) // hop
    loud = 20 * np.log10(np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9) > -45
    runs, k = [], 0
    first, last = int(np.argmax(loud)), n - 1 - int(np.argmax(loud[::-1]))
    for i in range(first, last + 1):
        if loud[i]:
            if k * 0.01 >= min_s:
                runs.append(round(k * 0.01, 2))
            k = 0
        else:
            k += 1
    return runs


class FakeKokoro(tts._MlxAudioTTS):
    """Each sentence = 0.5 s tone with 0.6 s of silence before/after (like a TTS's own padding); several sentences
    in one call are separated by 0.6 s of silence, which trim_silence shortens to 0.3 s."""
    def __init__(self):
        self.kwargs, self.gain, self.sample_rate, self.calls = {}, 1.0, 24000, []

    def _chunks(self, text, **kw):
        self.calls.append(text)
        r = self.sample_rate
        tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(0.5 * r)) / r).astype(np.float32)
        sil = np.zeros(int(0.6 * r), np.float32)
        n = len(tts.split_sentences(text))
        yield np.concatenate([sil] + [np.concatenate([tone, sil]) for _ in range(n)]), r


def test_gap_inside_a_merged_unit():
    k = FakeKokoro()
    text = "Miren, el reino está cerca. Arrepiéntanse y crean. ¿Lo creen? ¡Amén!"
    with_gap = silences(k(text, gap=0.4))
    assert len(with_gap) == 3 and all(0.4 <= s <= 0.52 for s in with_gap), with_gap   # 0.4 + trim pads
    assert len(k.calls) == 4, k.calls          # one synthesis per sentence
    no_gap = silences(k(text, gap=0.0))
    assert all(s <= 0.32 for s in no_gap), no_gap   # old behaviour: pauses squeezed to <= 0.3 s
    print("ok gap inside unit:", with_gap, "vs", no_gap)


class Speak:
    merge_short = False
    adjustable_speed = True
    sentence_gaps = True
    def __init__(self): self.gaps = []
    def __call__(self, text, speed=1.0, gap=0.0):
        self.gaps.append(gap)
        return (np.full(int(RATE * 1.0), 3000, "<i2")).tobytes()   # 1 s of "voice", no silence


class Hub:
    def __init__(self): self.audio = []
    def publish_json(self, o): pass
    def publish_audio(self, p): self.audio.append(p)


def lead_silence(pcm):
    x = np.frombuffer(pcm, "<i2")
    return int(np.argmax(x != 0)) / RATE


def test_units_back_to_back_get_a_gap_and_none_when_behind():
    hub, sp = Hub(), Speak()
    stop = threading.Event()
    p = Pipeline(lambda en, h: "ES " + en, sp, hub, short_wait=0.0, sentence_gap=0.4).start(stop)
    p.put("Uno.", 0, 1)
    time.sleep(0.4)
    p.put("Dos.", 1, 2)        # first unit is still playing (1 s): second starts right after it
    time.sleep(0.4)
    assert len(hub.audio) == 2, len(hub.audio)
    assert lead_silence(hub.audio[0]) == 0.0                     # nothing before the very first unit
    assert abs(lead_silence(hub.audio[1]) - 0.4) < 0.02, lead_silence(hub.audio[1])
    time.sleep(2.5)                                               # voice idle longer than the gap
    p.put("Tres.", 2, 3)
    time.sleep(0.4)
    assert lead_silence(hub.audio[2]) == 0.0, lead_silence(hub.audio[2])
    p.play_end = time.monotonic() + 10                            # 10 s behind: no gap at all
    p.put("Cuatro.", 3, 4)
    time.sleep(0.4)
    stop.set()
    assert lead_silence(hub.audio[3]) == 0.0 and sp.gaps[-1] == 0.0, (lead_silence(hub.audio[3]), sp.gaps)
    assert p.gap_for(0) == 0.4 and p.gap_for(4.0) == 0.2 and p.gap_for(6.0) == 0.0
    off = Pipeline(None, None, sentence_gap=0.0)
    assert off.gap_for(0) == 0.0
    print("ok gaps between units:", [round(lead_silence(a), 2) for a in hub.audio], "tts gaps", sp.gaps)


if __name__ == "__main__":
    test_gap_inside_a_merged_unit()
    test_units_back_to_back_get_a_gap_and_none_when_behind()
