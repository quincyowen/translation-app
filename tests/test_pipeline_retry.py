"""Pipeline retries a failed or empty translation once (without context), so a passing glitch drops nothing.
No models needed."""
import pathlib, sys, threading, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.pipeline import Pipeline

calls = []


def translate(en, hist):
    calls.append((en, list(hist)))
    n = sum(1 for e, _ in calls if e == en)
    if en == "Boom." and n == 1:
        raise RuntimeError("out of memory")
    if en == "Empty." and n == 1:
        return ""
    return "ES:" + en


class Hub:
    def __init__(self):
        self.json = []

    def publish_json(self, o):
        self.json.append(o)

    def publish_audio(self, p):
        pass


hub = Hub()
stop = threading.Event()
p = Pipeline(translate, None, hub, merge_at=99).start(stop)
for i, en in enumerate(["Hello.", "Boom.", "Empty."]):
    p.put(en, i, i + 1)
deadline = time.monotonic() + 10
while len(hub.json) < 3 and time.monotonic() < deadline:
    time.sleep(0.05)
stop.set()
es = [o["es"] for o in hub.json if o.get("type") == "caption"]
assert es == ["ES:Hello.", "ES:Boom.", "ES:Empty."], es
assert sum(1 for e, _ in calls if e == "Boom.") == 2
assert [h for e, h in calls if e == "Empty."][-1] == []   # the second try has no context
print("pipeline retry ok")
