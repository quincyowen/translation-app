"""Summarize bench/*.json written by `main.py --bench-json` (see bench/run.sh)."""
import glob, json, statistics as st, sys, pathlib
rows = []
for p in sorted(glob.glob(str(pathlib.Path(__file__).parent / "*.json"))):
    d = json.load(open(p)); u = d["units"]
    tr = [t for x in u for t in x["translate"]]; tts = [x["tts"] for x in u if x["tts"]]
    tot = [t for x in u for t in x["total"]]
    rtf = sum(x["tts"] for x in u) / max(1e-9, sum(x["audio_s"] for x in u))
    rows.append((pathlib.Path(p).stem, len(tr), st.mean(tr), max(tr), st.mean(tts) if tts else 0, max(tts) if tts else 0,
                 rtf, st.mean(tot), max(tot), d.get("mlx_peak_gb") or 0, d["max_rss_gb"]))
print("max voice backlog (s) / max speed per run:", {pathlib.Path(p).stem: (round(max([x.get("wait", 0) for x in json.load(open(p))["units"]] or [0]), 1), max([x.get("speed", 1) for x in json.load(open(p))["units"]] or [1])) for p in sorted(glob.glob(str(pathlib.Path(__file__).parent / "*.json")))})
print("| run | sentences | translate mean / max s | voice mean / max s | voice RTF | EN-final -> voice done mean / max s | MLX peak GB | RSS GB |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]:.2f} / {r[3]:.2f} | {r[4]:.2f} / {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} / {r[8]:.2f} | {r[9]:.1f} | {r[10]:.1f} |")
