"""Audio input (English in) and output (Spanish out) through any Mac audio device.

With Dante Virtual Soundcard or Dante Via on the Mac, the Dante channels show
up as ordinary devices/channels, so the same code covers:
  - English in:  a Dante receive channel (the board's program mix)
  - Spanish out: a Dante transmit channel -> Listen Wi-Fi channel 2
"""
import logging
import queue
import subprocess
import threading
import time

import numpy as np
import sounddevice as sd

log = logging.getLogger("audio")
ASR_RATE = 16000


def list_devices() -> str:
    return str(sd.query_devices())


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Cheap mono resampler: block-average for whole-number decimation, else linear."""
    x = np.asarray(x, dtype=np.float32)
    if src == dst:
        return x.copy()
    if src % dst == 0:
        f = src // dst
        n = len(x) // f * f
        return x[:n].reshape(-1, f).mean(axis=1)
    idx = np.linspace(0, len(x) - 1, max(int(len(x) * dst / src), 1))
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def start_input(audio_q: "queue.Queue[np.ndarray]", device=None, channels=(1,)) -> sd.InputStream:
    """Capture one or more channels (1-based, e.g. preacher + MC mics), mixed to mono
    at 16 kHz, from a device at its native rate."""
    channels = [channels] if isinstance(channels, int) else list(channels)
    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    log.info("Input device rate %d Hz, mixing channels %s", rate, channels)
    cols = [c - 1 for c in channels]

    def cb(indata, frames, t, status):
        if status:
            log.warning("input: %s", status)
        mono = np.clip(indata[:, cols].sum(axis=1), -1.0, 1.0)
        audio_q.put(_resample(mono, rate, ASR_RATE))

    stream = sd.InputStream(
        device=device, samplerate=rate, channels=max(channels),
        dtype="float32", blocksize=rate // 10, callback=cb,
    )
    stream.start()
    return stream


def feed_file(path: str, audio_q: "queue.Queue[np.ndarray]", stop: threading.Event) -> None:
    """Test mode: decode a file with ffmpeg and feed it at real-time speed."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(ASR_RATE), "-"],
        capture_output=True, check=True,
    )
    # A few seconds of silence after the clip, as a live input would keep sending,
    # so the pause detector flushes the last sentence.
    audio = np.concatenate([np.frombuffer(proc.stdout, dtype=np.float32), np.zeros(3 * ASR_RATE, np.float32)])
    block = 1600
    for i in range(0, len(audio), block):
        if stop.is_set():
            return
        audio_q.put(audio[i:i + block])
        time.sleep(block / ASR_RATE)
    log.info("Test file finished")


class DeviceOutput:
    """Plays 16-bit mono PCM to one chosen channel of an output device."""

    def __init__(self, sample_rate: int, device=None, channel: int = 1):
        self.channel = channel
        self.sample_rate = sample_rate  # rate of the PCM we are given
        self.rate = int(sd.query_devices(device, "output")["default_samplerate"])
        log.info("Output device rate %d Hz, sending Spanish to channel %d", self.rate, channel)
        self.q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._leftover = np.zeros(0, dtype=np.float32)
        self.stream = sd.OutputStream(
            device=device, samplerate=self.rate, channels=max(channel, 1),
            dtype="float32", callback=self._cb,
        )
        self.stream.start()

    def _cb(self, outdata, frames, t, status):
        outdata[:] = 0
        buf = self._leftover
        while len(buf) < frames:
            try:
                buf = np.concatenate([buf, self.q.get_nowait()])
            except queue.Empty:
                break
        n = min(frames, len(buf))
        outdata[:n, self.channel - 1] = buf[:n]
        self._leftover = buf[n:]

    def play(self, pcm: bytes) -> None:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self.q.put(_resample(x, self.sample_rate, self.rate))
