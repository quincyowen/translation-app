"""Spanish text-to-speech using the Mac's built-in `say` (offline, no extra install).

This is the quick-start voice. Piper, MOSS-TTS-Nano or NVIDIA Magpie can replace
it later by providing another object with the same `__call__(text) -> bytes`.
Output is raw 16-bit mono PCM at SAMPLE_RATE.
"""
import subprocess
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 22050


class SayTTS:
    def __init__(self, voice: str = "Paulina", rate_wpm: int | None = 185):
        self.voice = voice
        self.rate = rate_wpm

    def __call__(self, text: str) -> bytes:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.wav"
            cmd = ["say", "-v", self.voice]
            if self.rate:
                cmd += ["-r", str(self.rate)]
            cmd += ["--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", "-o", str(out), "-f", "-"]
            subprocess.run(cmd, input=text.encode("utf-8"), check=True)
            with wave.open(str(out), "rb") as w:
                return w.readframes(w.getnframes())


def list_spanish_voices() -> str:
    res = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    return "\n".join(l for l in res.stdout.splitlines() if " es_" in l)
