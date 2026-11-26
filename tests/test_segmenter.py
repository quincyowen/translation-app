import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svc.segmenter import Segmenter, split_spans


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


def test_closing_quote_stays_with_sentence():
    s = Segmenter()
    assert grow(s, 'He said \"Amen.\" Then we sang.') == ['He said \"Amen.\"']


def test_ellipsis_ends_a_sentence():
    s = Segmenter()
    assert grow(s, "Wait... I see it") == ["Wait..."]


def test_empty_and_blank_input():
    s = Segmenter()
    assert grow(s, "", final=True) == []
    assert grow(s, "   ", final=True) == []


def test_reset_starts_over():
    s = Segmenter()
    assert grow(s, "One. Two") == ["One."]
    assert s.done == 5
    s.reset()
    assert s.done == 0
    assert grow(s, "One. Two") == ["One."]


def test_long_word_without_spaces_is_not_lost():
    out, cut = split_spans("x" * 50, final=False, max_chars=20)
    assert cut == 42
    assert [p for p, _, _ in out] == ["x" * 21, "x" * 21]
    out2, cut2 = split_spans("x" * 50, final=True, max_chars=20)
    assert cut2 == 50 and "".join(p for p, _, _ in out2) == "x" * 50


def test_char_by_char_growth_loses_nothing():
    text = ("In the beginning God created the heavens and the earth. And the earth was without form, and void; "
            "and darkness was upon the face of the deep. And the Spirit of God moved upon the face of the waters")
    s = Segmenter(max_chars=60)
    out = []
    for i in range(1, len(text) + 1):
        out += grow(s, text[:i])
    out += grow(s, text, final=True)
    assert out == [
        "In the beginning God created the heavens and the earth.",
        "And the earth was without form,",
        "and void; and darkness was upon the face of the deep.",
        "And the Spirit of God moved upon the face of the waters",
    ]
    assert " ".join(out) == text


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
