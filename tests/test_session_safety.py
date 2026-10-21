import pathlib, sys, tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.session import Session


def test_mirror_and_failsafe():
    local, mirror = tempfile.mkdtemp(), tempfile.mkdtemp()
    s = Session(local, "t", copy_to=mirror)
    s.add_segment("Hello.", "Hola.", 1.0, 2.0, b"\x00\x00" * 100)
    s.close()
    txt = list(pathlib.Path(mirror).glob("*/transcript_en.txt"))
    assert txt and txt[0].read_text() == "Hello.\n"
    assert list(pathlib.Path(mirror).glob("*/spanish_voice.wav"))
    assert list(pathlib.Path(mirror).glob("*/speaking_mics.wav"))
    # files are closed now (like a dropped network share): writes must be swallowed, not raised
    s.write_mic(np.zeros(10, dtype=np.float32)); s.add_segment("x", "y", 0, 1, None); s.mark("m")
    s.gate_event(True, 1.0)


def test_unreachable_copy_target_does_not_break_recording():
    local = tempfile.mkdtemp()
    blocker = pathlib.Path(tempfile.mkdtemp()) / "afile"; blocker.write_text("x")
    s = Session(local, "t", copy_to=str(blocker / "nas"))   # can't be created
    s.add_segment("Hi.", "Hola.", 0, 1, None)
    s.close()
    assert (s.dir / "transcript_es.txt").read_text() == "Hola.\n"


if __name__ == "__main__":
    test_mirror_and_failsafe(); test_unreachable_copy_target_does_not_break_recording(); print("ok")
