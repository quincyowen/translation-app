# Benchmarks: Judson's 3.4 min sermon clip (~/Movies/My_Clip_7.mp4), MacBook Pro M1 Max 32 GB, 2026-10-24

Run with `bench/run.sh` (real-time `--file`, ASR + translator + voice all live), summarize with `python bench/summarize.py`.
"EN final -> voice done" = from the finished English sentence until its Spanish audio is ready (includes queue wait). Voice RTF = synthesis time / audio length.

| run | sentences | translate mean / max s | voice mean / max s | voice RTF | EN-final -> voice done mean / max s | MLX peak GB | RSS GB |
|---|---|---|---|---|---|---|---|
| medium_kokoro | 47 | 1.21 / 3.46 | 0.32 / 1.34 | 0.06 | 1.64 / 4.32 | 11.3 | 6.3 |
| medium_voxtral | 44 | 2.23 / 4.87 | 11.87 / 18.02 | 0.71 | 20.62 / 38.58 | 13.3 | 8.0 |
| opus_kokoro | 47 | 0.35 / 0.69 | 0.22 / 0.57 | 0.04 | 0.59 / 1.21 | 4.2 | 1.9 |
| small_kokoro | 47 | 0.45 / 1.58 | 0.28 / 1.75 | 0.05 | 0.76 / 3.33 | 6.6 | 4.1 |

medium_voxtral: Voxtral cannot keep up live next to Parakeet + Gemma 12B on this Mac (RTF 0.71 under load, 0.4 alone); the backlog merger kept it from running away, but latency reached 20-38 s. Use it for recorded/dubbed output, not live.
