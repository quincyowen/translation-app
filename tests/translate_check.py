"""Translate an English transcript (one sentence per line) with one or more translators, offline, and print
side-by-side Spanish with per-sentence times. Used to compare tiers against the Opus-MT misses in CLAUDE.md.

    python tests/translate_check.py sessions/<run>/transcript_en.txt opus small medium [large]
Extra probe sentences (AD/BC, usted, explicit words) are appended with --probes.
"""
import json, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
PROBES = [
    "Jesus was born around 4 BC, and Paul wrote Romans around 57 AD.",
    "I want you to open your Bibles and turn to your neighbor and tell them God loves you.",
    "Come to me, all you who are weary and burdened, and I will give you rest.",
    "That was a damn hard week, and honestly it was bullshit.",
    "Everybody say amen.",
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, kinds = args[0], args[1:] or ["small"]
    lines = [l.strip() for l in open(src, encoding="utf-8") if l.strip()]
    if "--probes" in sys.argv:
        lines += PROBES
    from svc.translate import make_translator
    from svc.content_filter import ContentFilter
    f = ContentFilter()
    out = {"en": lines}
    for k in kinds:
        tr = make_translator("opus") if k == "opus" else make_translator("llm", tier=k)
        res, times, hist = [], [], []
        for en in lines:
            t = time.monotonic(); es = tr(en, hist[-2:]); times.append(time.monotonic() - t); hist.append(en)
            res.append(f.mask(es))
        out[k] = res; out[k + "_s"] = times
        try:
            import mlx.core as mx
            out[k + "_peak_gb"] = mx.get_peak_memory() / 2**30; mx.reset_peak_memory()
        except Exception:
            pass
        print(f"{k}: mean {sum(times)/len(times):.2f}s max {max(times):.2f}s", file=sys.stderr)
        del tr
        import gc; gc.collect()
        try:
            import mlx.core as mx; mx.clear_cache()
        except Exception:
            pass
    for i, en in enumerate(lines):
        print(f"\n[{i+1}] EN: {en}")
        for k in kinds:
            print(f"  {k:6} {out[k+'_s'][i]:.2f}s  {out[k][i]}")
    if "--json" in sys.argv:
        json.dump(out, open(pathlib.Path(src).with_suffix(".compare.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
