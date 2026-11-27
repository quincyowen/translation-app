import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.control import Control

LOUD, QUIET = 0.1, 0.0005   # about -20 dB and -66 dB


def test_auto_opens_on_speech_and_holds_then_closes():
    c = Control(gate_db=-44, hold_s=1.5)
    assert c.update_level(QUIET, now=0) is False       # worship / muted mics
    assert c.update_level(LOUD, now=1) is True         # preacher speaks
    assert c.update_level(QUIET, now=2) is True        # brief pause stays open
    assert c.update_level(QUIET, now=3) is False       # held long enough, closes


def test_modes():
    c = Control()
    c.mode = "on";  assert c.update_level(QUIET, now=0) is True
    c.mode = "off"; assert c.update_level(LOUD, now=1) is False


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
# llm-idle proof run 4
