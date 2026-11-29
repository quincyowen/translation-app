"""The name Dick next to another capitalized word is not masked; the slang still is. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.content_filter import ContentFilter

f = ContentFilter()
for name in ["Dick Johnson preached.", "We read Moby Dick today.", "Philip K. Dick wrote it.", "Pastor Dick Smith"]:
    assert not f.has(name), name
assert f.mask("Moby Dick") == "Moby Dick"
for bad in ["don't be a dick", "what a dick.", "Dick move, man.", "you dickhead", "DICK", "Dick!", "dicks"]:
    assert f.has(bad), bad
print("filter names ok")
