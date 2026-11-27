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


def test_set_mode_accepts_only_known_modes():
    c = Control()
    assert c.mode == "auto"
    assert c.set_mode("on") is True and c.mode == "on"
    assert c.set_mode("off") is True and c.mode == "off"
    for bad in ["loud", "AUTO", "", None, 3]:
        assert c.set_mode(bad) is False, bad
        assert c.mode == "off"
    assert c.set_mode("auto") is True and c.mode == "auto"
    assert c.state()["mode"] == "auto"


def test_set_gate_db_clamps_and_ignores_bad_values():
    c = Control()
    assert c.set_gate_db(-30) is True and c.gate_db == -30.0
    assert c.set_gate_db("-12.5") is True and c.gate_db == -12.5
    assert c.set_gate_db(-100) is True and c.gate_db == -80.0
    assert c.set_gate_db(5) is True and c.gate_db == 0.0
    for bad in ["abc", None, True, float("nan"), float("inf"), [1]]:
        assert c.set_gate_db(bad) is False, bad
        assert c.gate_db == 0.0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
