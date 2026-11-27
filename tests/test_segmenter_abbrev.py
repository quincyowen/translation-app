"""The English segmenter does not end a sentence after a title, an initial or before a lower-case word; nothing is
lost. No models needed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.segmenter import split_spans


def pieces(t, final=False):
    return [p for p, _, _ in split_spans(t, final)[0]]


assert pieces("Mr. Smith went to Washington. He said hi. And") == ["Mr. Smith went to Washington.", "He said hi."]
assert pieces("Dr. Lee and St. Paul. OK") == ["Dr. Lee and St. Paul."]
assert pieces("He was born in 4 B.C. and died young. Then") == ["He was born in 4 B.C. and died young."]
assert pieces("At 3 p.m. we pray. Then") == ["At 3 p.m. we pray."]
assert pieces("C. S. Lewis wrote it. Amen", True) == ["C. S. Lewis wrote it.", "Amen"]
assert pieces("Wait... What? Yes!", True) == ["Wait...", "What?", "Yes!"]
assert pieces("We read John 3. Then we pray. And") == ["We read John 3.", "Then we pray."]
src = "Mr. and Mrs. Smith came at 3 p.m. today. Rev. Jones prayed. Amen."
out, cut = split_spans(src, True)
assert " ".join(p for p, _, _ in out) == src and cut == len(src)
print("segmenter abbreviations ok")
