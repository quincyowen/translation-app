import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.segmenter import Segmenter


def grow(seg, text, **kw):
    return seg.update(text, **kw)


def test_holds_last_sentence_until_next_starts():
    s = Segmenter()
    assert grow(s, "Good morning church.") == []
    assert grow(s, "Good morning church. Today we") == ["Good morning church."]
    assert grow(s, "Good morning church. Today we open Romans chapter eight.") == []
    assert grow(s, "Good morning church. Today we open Romans chapter eight.", final=True) == [
        "Today we open Romans chapter eight."
    ]


def test_pause_flushes_unpunctuated_tail():
    s = Segmenter()
    assert grow(s, "Let us pray", final=True) == ["Let us pray"]
    assert grow(s, "Let us pray and then more", final=True) == ["and then more"]


def test_long_runon_is_split():
    s = Segmenter(max_chars=80)
    text = "and the Lord said to him, go and do likewise, because the mercy you have received is the mercy you must give away to others today"
    out = grow(s, text)
    assert out and all(len(x) <= 80 for x in out)
    out += grow(s, text, final=True)
    assert " ".join(out).replace("  ", " ") == text


def test_multiple_sentences_at_once():
    s = Segmenter()
    out = grow(s, "One. Two! Three? Four")
    assert out == ["One.", "Two!", "Three?"]
    assert grow(s, "One. Two! Three? Four", final=True) == ["Four"]


def test_spans_point_back_into_text():
    s = Segmenter()
    text = "Good morning church. Today we open Romans."
    out = s.update_spans(text)
    assert [p for p, _, _ in out] == ["Good morning church."]
    p, a, b = out[0]
    assert text[a:b] == p
    out2 = s.update_spans(text, final=True)
    p, a, b = out2[0]
    assert p == "Today we open Romans." and text[a:b] == p


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
