"""Shared state for the speech gate and the operator control page.

The gate listens to the *speaking-mic* feed (preacher + MC mics on their own
Dante channel). If those mics are quiet, nothing is translated, so worship
never gets interpreted. Modes:

  auto - translate while the speaking mics are above the threshold (+ hold time)
  on   - always translate (ignore the gate)
  off  - never translate (mute the interpreter)
"""
import math
import time

MODES = ("auto", "on", "off")


class Control:
    def __init__(self, gate_db: float = -44.0, hold_s: float = 1.5, pin: str | None = None):
        self.mode = "auto"
        self.gate_db = gate_db
        self.hold_s = hold_s
        self.pin = pin
        self.level_db = -120.0
        self.active = False
        self.session = None  # set by main so the operator page can drop marks
        self._last_loud = -1e9

    def update_level(self, rms: float, now: float | None = None) -> bool:
        """Feed the latest speaking-mic level; returns True if audio should reach the ASR."""
        now = time.monotonic() if now is None else now
        self.level_db = 20 * math.log10(max(rms, 1e-6))
        if self.mode == "on":
            active = True
        elif self.mode == "off":
            active = False
        else:
            if self.level_db >= self.gate_db:
                self._last_loud = now
            active = (now - self._last_loud) < self.hold_s
        self.active = active
        return active

    def state(self) -> dict:
        return {
            "mode": self.mode,
            "gate_db": round(self.gate_db, 1),
            "level_db": round(self.level_db, 1),
            "active": self.active,
            "pin_required": bool(self.pin),
        }

    def set_mode(self, mode) -> bool:
        """Switch to 'auto', 'on' or 'off'. Anything else is ignored and returns False."""
        if mode not in MODES:
            return False
        self.mode = mode
        return True

    def set_gate_db(self, value) -> bool:
        """Set the gate threshold from the operator page, kept between -80 and 0 dB. A value that is not a
        finite number (text, None, True/False, NaN, infinity) is ignored and returns False."""
        if isinstance(value, bool):
            return False
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(v):
            return False
        self.gate_db = max(-80.0, min(0.0, v))
        return True
