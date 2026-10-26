"""Adaptive voice pacing keeps the Spanish close to live on a 205 s sermon without dropping or cutting anything.
Simulated clock; uses the real Pacer and the Pipeline's backlog rule (units play back to back, to the end)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.pipeline import Pacer


def run(spanish_ratio, pacer, n=47, clip=205.0, proc=1.5):
    play_end, max_backlog, t = 0.0, 0.0, 0.0
    span = clip / n
    for k in range(n):
        now = (k + 1) * span + proc                  # sentence finished + translate/voice time
        speed = pacer.update(max(0.0, play_end - now)) if pacer else 1.0
        dur = span * spanish_ratio / speed           # Kokoro length scales with 1/speed
        play_end = max(now, play_end) + dur
        max_backlog = max(max_backlog, play_end - now - dur)   # wait before this unit starts
    return max_backlog, play_end - (clip + proc)


# measured: Kokoro Spanish ~1.18x the English time at speed 1.0 (241.7 s voice for the 205 s clip)
fixed, tail_fixed = run(1.18, None)
paced, tail_paced = run(1.18, Pacer(1.0, 1.25))
print(f"fixed speed: max wait {fixed:.1f}s, ends {tail_fixed:.1f}s late | paced: max wait {paced:.1f}s, ends {tail_paced:.1f}s late")
assert fixed > 20          # what Judson heard: lag grew past the old 6 s cap
assert paced < 6, paced    # adaptive pacing keeps it bounded
# even 1.3x longer Spanish stays bounded (speed saturates at 1.25 -> slow drift only)
worst, _ = run(1.3, Pacer(1.0, 1.25))
assert worst < 15, worst
# speed changes gradually and returns to base when caught up
p = Pacer(1.0, 1.25)
seq = [p.update(b) for b in [0, 10, 10, 10, 10, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
assert max(b - a for a, b in zip(seq, seq[1:])) <= 0.05 + 1e-9 and max(seq) <= 1.25 and seq[-1] == 1.0, seq
print("pacing ok")
