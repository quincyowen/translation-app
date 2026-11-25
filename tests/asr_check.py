"""Measure live ASR quality on a recording: runs StreamingASR as fast as it can, compares its
sentences to an offline full-context Parakeet transcript of the same audio, and reports word
differences, timecode error and speed (seconds of work per second of audio).

    .venv/bin/python tests/asr_check.py sermon.mp4 [--chunk 1.2] [--asr coreml] [--save live.txt]

The whole file is queued at once, so "ASR is falling behind" warnings are expected here.
"""
import argparse, difflib, pathlib, queue, re, subprocess, sys, threading, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.asr import SAMPLE_RATE, StreamingASR


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower().replace(",", ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--chunk", type=float, default=None, help="default: 1.2 mlx, 0.6 coreml")
    p.add_argument("--asr", choices=["mlx", "coreml"], default="mlx")
    p.add_argument("--window", type=float, default=14.0, help="coreml window seconds")
    p.add_argument("--save", help="write the live sentences (start<TAB>text) to this file")
    a = p.parse_args()
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", a.audio, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
                         capture_output=True, check=True).stdout
    audio = np.concatenate([np.frombuffer(pcm, np.float32), np.zeros(3 * SAMPLE_RATE, np.float32)])

    import tempfile, wave
    from parakeet_mlx import from_pretrained
    model = from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        with wave.open(f.name, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        reference = [(s.start, s.text.strip()) for s in
                     model.transcribe(f.name, chunk_duration=120, overlap_duration=15).sentences]
    del model

    got = []
    asr = StreamingASR(lambda t, s, e: got.append((s, t)), chunk_s=a.chunk, backend=a.asr, window_s=a.window)
    q, stop = queue.Queue(), threading.Event()
    for i in range(0, len(audio), 1600):
        q.put(audio[i:i + 1600])
    th = threading.Thread(target=asr.run, args=(q, stop)); th.start()
    while asr.audio_t == 0 and th.is_alive():
        time.sleep(0.05)  # model loading
    t0 = time.time()
    while not q.empty() and th.is_alive():
        time.sleep(0.1)
    work = time.time() - t0
    time.sleep(1); stop.set(); th.join()

    R = [w for _, t in reference for w in words(t)]
    L = [w for _, t in got for w in words(t)]
    sm = difflib.SequenceMatcher(None, R, L, autojunk=False)
    diff = [(op, R[i1:i2], L[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
    err = sum(max(len(r), len(l)) for _, r, l in diff)
    offs = np.array([min((abs(s - r0), s - r0) for s, _ in got)[1] for r0, _ in reference]) if got else np.zeros(1)
    print(f"{len(got)} live sentences ({len(reference)} reference), {len(L)} words ({len(R)} reference)")
    print(f"word differences: {err} = {100 * err / max(len(R), 1):.1f}%")
    print(f"sentence start vs reference: median {np.median(offs):+.2f} s, 90% within {np.percentile(abs(offs), 90):.2f} s")
    print(f"recognizer: {asr.backend}")
    if a.save:
        pathlib.Path(a.save).write_text("".join(f"{s:.2f}\t{t}\n" for s, t in got))
    print(f"speed: {work / (len(audio) / SAMPLE_RATE):.2f} s of work per s of audio (must stay well under 1.0)")
    for op, r, l in diff:
        print(f"  {op:7s} reference: {' '.join(r)!r:45} live: {' '.join(l)!r}")


if __name__ == "__main__":
    main()
