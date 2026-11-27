"""Session file helpers: timecodes for segments.csv/captions and one-line transcript text. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.session import tc, _one_line

assert tc(0) == "00:00:00.000"
assert tc(3661.5) == "01:01:01.500"
assert tc(7322.042, ",") == "02:02:02,042"     # SRT captions use a comma
assert tc(59.9996, ",") == "00:01:00,000"      # rounds to the nearest millisecond
assert tc(-2) == "00:00:00.000"                # never negative
assert _one_line(" a\n b\tc ") == "a b c"     # newlines/tabs never split a transcript line
assert _one_line("a\r\nb") == "a b"
assert _one_line("") == ""
print("session helpers ok")