# Service Translator: project context for Claude Code

Owner: Judson Bartels, Sound.Church (Owatonna, MN) and Quincy Owen Solutions (AVL / network integration).
He is a professional audio/AVL/network engineer (Dante, Symetrix DSP, UniFi). Skip AVL basics; be precise and practical.
This project was started in a claude.ai session; this file is the handoff. Read `docs/SESSION_LOG.md` for the decision history.

## Goal
Automated live **English → Spanish interpreter for in-house services**. It replaces a volunteer human interpreter and avoids
paid subscription services. The Spanish voice must reach congregants two ways:
1. The existing Dante → Symetrix DSP → Listen Wi-Fi **channel 2** path (primary).
2. A browser page on phones over the building Wi-Fi (secondary; easy for brand-new volunteers and listeners).

It also records each service: clean English and Spanish transcripts with timecodes kept **adjacent, never inline**
(separate files), for post-production use.

Longer-term idea (not started): a broader production-comms app in the spirit of ProdCom (prodcom.io): multichannel live
transcription, keyword → MIDI/OSC triggers, channel sharing, HTTP/WebSocket API. ProdCom is commercial and its footer lists
US Patent 12,200,027, which has **not** been reviewed. Everything here is for internal use; check the patent before any
distribution or sale.

## Environment (all stated by Judson)
- Dev machine: MacBook Pro **M1 Max**. Production machine TBD (will move later). Dante Virtual Soundcard (DVS) is installed on the
  MacBook for testing; a license will be bought for the production machine.
- Listen assisted-listening Wi-Fi system, 2 channels, fed through an **Audinate Avio** analog Dante adapter on both channels.
  Channel 1 = English (hearing impaired, boosted signal in earbuds). Channel 2 = Spanish (previously a live human interpreter).
- **Symetrix DSP** does the auto-ducking: with no interpreter signal, English plays at full strength (worship); when the
  interpreter speaks, English ducks and Spanish is mixed over it. The human interpreter was a DSP input.
  **Route this app's Spanish output into that DSP translator input**, not straight to the Avio. (Corrected during the session.)
- Speaking mics are **Shure SLXD** on Dante, completely silent when switched off (no analog or RF noise). Judson will send the
  preacher and MC mics as their own Dante channel(s) to the Mac. The app transcribes those channels only and uses their level as
  the "someone is preaching" gate. Worship = mics off = nothing translated. Judson programs the DSP himself.
- Transcripts will be saved to a **synced folder connected to a Synology NAS** (looks local to the app).
- Network is UniFi; the phone listener page needs client isolation turned off on the SSID used.
- Judson wants the phone listener to be a plain web page (nothing to install).

## Architecture
```
speaking-mic Dante ch (via DVS) -> audio_io.start_input (mix channels, resample to 16 kHz mono)
   -> asr.StreamingASR (parakeet-mlx streaming, or `--asr coreml`: Parakeet on the Neural Engine via native/stasr; gate zeroes audio when mics are quiet; sentences cut by word timestamps)
   -> pipeline.Pipeline: [translate thread] LLMTranslator (Gemma 3, mlx-lm; default) | Opus | Claude
        -> content_filter (mask for captions/transcripts, omit for voice)
      -> [voice thread] tts.KokoroTTS (default) | VoxtralTTS | SayTTS  -> PCM int16 mono 22050 Hz
        |-> audio_io.DeviceOutput (DVS tx channel -> Symetrix translator input)
        |-> hub.Hub (aiohttp): WebSocket /ws pushes captions (JSON) + audio (binary PCM) to phones
        '-> session.Session: transcripts, timecodes, gate log, wavs on disk
```

| File | Role |
|---|---|
| `main.py` | CLI entry, wires threads: ASR thread, pipeline (translate + voice threads), aiohttp server |
| `svc/pipeline.py` | translate N+1 while voicing N; backlog merging (3+ EN waiting → one call; queued ES spoken together; Kokoro waits 0.35 s to join a <4-word sentence) |
| `svc/content_filter.py` | EN+ES explicit word lists, whole word, accent-folded; `mask` (captions, files) / `omit` (voice) |
| `svc/asr.py` | Parakeet streaming loop (context 128/128, runs only while the gate is open: flush on close, fresh stream with `stream_t0` on open, fed `--asr-preroll` 0.5 s of pre-gate audio from a ring buffer; unfinished pieces at a gate close / pause are held and joined to the next speech, `--hold-fragment` 8 s timeout), speech gate, audio clock, sentence timing; `StreamClock` fixes token times |
| `svc/asr_coreml.py` | `--asr coreml`: `CoreMLHelper` (runs `native/stasr serve`, pipe protocol: uint32 sample count + float32 16 kHz window in, one JSON line of tokens out), `CoreMLStream` (same `add()`/`tokens` surface as `StreamClock`: re-transcribes the newest `--asr-window` 14 s every update, freezes words about to leave the window, local agreement = a word is handed out only when two consecutive updates agree, `flush()` on gate close / pause), `prepare()` for `--asr-prepare` |
| `native/stasr/` | Swift helper (FluidAudio 0.18.3 pinned in Package.resolved, Parakeet v3 Core ML, int8-v2 encoder, CPU+Neural Engine): `stasr prepare` downloads + compiles, `stasr serve` is offline-only. `build.sh`; build output `.build/` is git-ignored |
| `svc/segmenter.py` | Text → finished sentences with char positions (`split_spans`; `Segmenter` for append-only text) |
| `svc/numbers_es.py` | Spells numbers out in Spanish for the voice only (`tts.speakable`): integers/years, 1,234 separators, decimals, %, $, times after "a las"/a.m./p.m., Bible refs (Juan 3:16, 8:28-30, 1 Corintios), simple ordinals; no dependency (num2words not installed) |
| `svc/control.py` | Gate state (auto / on / off, threshold dBFS, hold time) |
| `svc/translate.py` | `LLMTranslator` (mlx-lm Gemma 3; auto = small 4B, medium/large only via `--llm-tier`, cached prompt prefix trimmed back after each sentence), `OpusTranslator`, `ClaudeTranslator` |
| `svc/tts.py` | `KokoroTTS` / `VoxtralTTS` (mlx-audio, 24 kHz → 22.05 kHz polyphase), `SayTTS`; `make_tts` falls back to say (`__call__(text) -> int16 mono PCM bytes`) |
| `svc/audio_io.py` | sounddevice input/output at native device rate with resampling; `--file` test feeder (needs ffmpeg) |
| `svc/hub.py` | Web server: `/` listener page, `/ws`, `/control` operator page, `/api/state`, `POST /api/control` (PIN via `X-Pin`) |
| `svc/session.py` | Per-service recording to `sessions/<date_time>/`; failure-safe; optional mirror folder |
| `static/index.html` | Phone listener: AudioWorklet ring buffer → MediaStreamDestination → `<audio>.srcObject`, `navigator.audioSession.type="playback"`, Media Session, visibilitychange / statechange recovery, reconnect with backoff + 25 s watchdog (hub pings every 10 s); legacy AudioBuffer path if no worklet |
| `static/listener-core.js` | Pure JS shared with the Node test: streaming resampler, ring buffer (6 s lag cap), backoff, worklet source |
| `static/control.html` | Operator page: live meter, threshold slider, Auto/On/Off, "Mark stream start" |
| `tests/` | See below |

Session outputs: `transcript_en.txt`, `transcript_es.txt` (line N matches; filtered), `transcript_en_raw.txt`, `transcript_es_raw.txt` (unfiltered), `segments.csv` (start, end, wall clock, speech span,
Spanish voice start, EN, ES), `captions_en.srt` / `captions_es.srt`, `gate_log.csv` (open/close + operator marks),
`speaking_mics.wav` (16 kHz), `spanish_voice.wav` (22.05 kHz, same timeline). Time zero = first audio received.

Typical run:
```
python main.py --input-device "Dante Virtual Soundcard" --input-channel 1,2 \
               --output-device "Dante Virtual Soundcard" --output-channel 2 \
               --control-pin 1234 --session-dir "<synced folder>"
```
Defaults: `--translator llm --llm-tier auto` (= small) `--tts kokoro --voice ef_dora --asr-context 128,128`, MLX cache capped by tier (`--mlx-cache-gb`), filter on. `--glossary` works for llm and claude. `--file clip.mp3` to test without live audio.
`--also-save-to <folder>` mirrors text each minute and everything at the end.

## Status: what is and is not verified
**2026-10-24, branch `offline-quality`:** offline LLM translator, Kokoro/Voxtral voices, two-thread pipeline, explicit
filter, new phone audio path. Results in `bench/RESULTS.md` (M1 Max 32 GB, sermon clip `~/Movies/My_Clip_7.mp4`, live `--file`):
medium (Gemma 3 12B) + Kokoro: translate 1.2 s mean / 3.5 max, voice 0.3 s, finished English → Spanish audio ready 1.6 s mean
(4.3 max), 11 GB MLX peak, no backlog. small (4B): 0.45 s, 0.8 s total, 6.6 GB. Opus + Kokoro: 0.6 s total.
Voxtral live next to the 12B: RTF 0.71, latency 20-38 s → not for live use on this Mac.
Translation (tests/translate_check.py, compare in bench/compare.txt): 12B fixes every Opus miss: "las vacas estaban mugiendo",
"otro Consolador", ustedes throughout (RV quotes in ustedes form), a.C./d.C., "Todos digan: amén", "aún no la han revelado".
Remaining 12B slips: "Les pediré al Padre" (should be "Yo rogaré"), occasional added "Miren,". 4B is good but makes
content slips (once rendered "Juan 14" as "capítulo once" and added "otro Consolador" to Matthew 28 before the
"keep every number" rule); use it only when memory forces it. Opus produced "jodidamente" for "damn" (now filtered); the
LLMs softened profanity themselves. The 27B tier has not been run (needs ≥ 48 GB).
Kokoro Spanish goes through espeak-ng (misaki EspeakG2P); its voices download from `prince-canuma/Kokoro-82M` on first use.
Voxtral needs `mistral-common >= 1.12`. MLX runs ASR, LLM and TTS in three threads concurrently without problems so far.
Phone page over plain http://<mac-ip> is NOT a secure context, so AudioWorklet (and wakeLock) are unavailable there and
phones use the 'buffer' path (ListenerCore.Scheduler: one gapless AudioBufferSource timeline into the same <audio>
MediaStream). 2026-10-25 fix: the old buffer path reset its start time when >6 s behind while earlier chunks were still
scheduled, so two sentences played at once (Judson heard "two voices" on iPhone). Kokoro Spanish runs longer than the
English (241 s of voice for the 205 s clip), so phones drift behind and hit the 6 s cap; consider --tts-speed 1.1.
2026-10-25 (2): phrases were cut off on iPhone: the 6 s catch-up in the buffer path stopped the PLAYING unit and dropped the
queued one whenever a new unit arrived >6 s behind (Kokoro Spanish ~1.18x the English, so lag reached 25-33 s). Now:
units always play to the end; the client only cancels whole not-started units past 20 s; reconnect keeps the queue;
the server paces the voice (pipeline.Pacer: base --tts-speed 1.05 rising to --max-speed 1.25 with backlog, LLM asked
for shorter renderings past --condense-at 8 s) and trims leading/trailing silence and pauses >0.3 s inside a unit.
After trimming it adds --sentence-gap 0.4 s of silence at every sentence boundary (between merged sentences, and
before a unit that starts right after the previous one), shrinking to 0 at 2-6 s of backlog (Melina, 2026-11-21: 4B ran
sentences together).
Measured on the clip: max wait 11.7 s, 0 skips, 199.8 s of voice for 205 s of English.
Phone page: tested only in headless desktop Chrome (worklet path, `<audio>` playing the MediaStream, reconnect, recovery
after suspend). Real iOS lock screen / Android background still to be checked.

Tests (`tests/test_asr_coreml.py`: Core ML path with a fake helper, `STASR_TEST=1` also hits the built helper; run each file with `.venv/bin/python`; `node tests/test_listener_core.js`; optional `tests/browser_check.py` needs playwright): `tests/test_content_filter.py`, `tests/test_pipeline.py`, `tests/test_tiers.py`, `tests/test_numbers_es.py`, `tests/test_segmenter.py`, `tests/test_control.py`, `tests/smoke_server.py`
(web hub, PIN, control endpoints), `tests/test_session_pipeline.py` (gate → ASR loop → timecodes → all session files, plus
recognizer word revisions, gate skip/reopen, fragment hold+join / timeout / end-of-input flush and pre-roll, using a fake windowed recognizer), `tests/test_session_safety.py` (mirror copy, recording failures never raise).
`tests/asr_check.py <recording>` measures live ASR against an offline transcript (word differences, timecodes, speed); run it
after any change to `asr.py` and on the production Mac.

**Verified on the dev Mac (M1 Max, macOS 26.6, 2026-10-22):** Python 3.12 venv via `uv` (parakeet-mlx 0.5.3, mlx 0.32.4,
torch 2.14.1, transformers 5.20.2); all tests pass. `--file` end to end with Parakeet streaming, Opus-MT and `say` (Paulina):
Listener page and `/api/state` respond. SIGTERM shuts down cleanly with valid wav files.

Real sermon test (Judson's 3.4 min clip, board-mix quality), compared against an offline full-context Parakeet transcript:
live English differs on **2.2% of words**; sentence start timecodes median 0.00 s, 90% within 0.44 s; no ASR backlog in real time;
**about 1.5 s mean (2.0 s max) per sentence** from finished English to Spanish voice (translate about 0.4 s). Scripture
references and names translate well (Hechos, Apocalipsis, Mateo, Belén, el Cordero).

How parakeet-mlx 0.5.3 streaming actually behaves (read before touching `asr.py`):
- Each `add_audio` re-decodes a **draft window** of the last `context_size[1]` = 256 encoder frames (80 ms each, about 20 s);
  tokens sliding out of it become `finalized_tokens`. Draft words are **revised** ("three" → "3", re-timed periods, stretched
  last words) and the draft occasionally drops its last several seconds for a few updates.
- Token times are **relative to the window they were decoded in**, not the stream (a 16 s test clip hid this). `StreamClock`
  converts them: draft times + current window start; newly finalized times + the previous window start.
- Cost per update is roughly constant (the whole window is re-encoded), so update size sets the speed: 0.4 s updates ran at
  about real time on the M1 Max; **1.2 s updates (`--asr-chunk`, default) run about 3× faster than real time** with no accuracy
  loss. Shorter windows ((256,128), (256,64)) are cheaper but 16–28% word differences: keep 256.
- `asr.py` therefore cuts sentences by *time*: words starting before the last cut (−0.1 s) are dropped as already sent, plus a
  repeated last word or bare punctuation just after the cut. Gate and pause detection run per 0.1 s block; the recognizer every
  `chunk_s`. Remaining live errors are mostly the recognizer's own (e.g. "Revelation 22, verse 20 says" revised to "He says").
- `--file` appends 3 s of silence so the last sentence flushes.

Opus-MT on the sermon: readable but literal. Misses: "already but not yet" garbled; "cows were lowing" → "se estaban hundiendo";
"another advocate" → "otro abogado" (RV: "Consolador"); "film developed" → "desarrollada"; tú / usted / vosotros mixed; AD/BC
inconsistent ("dC" vs "antes de Cristo"). The Claude translator is meant to fix exactly these; not yet tested (no API key set).

**Not yet run on real hardware:** sounddevice and Dante I/O, DVS device names and rates (DVS was not running), phone audio
playback (iOS and Android), ClaudeTranslator, a full-length service (stream recycling at 5 min).

## Check next on the Mac
0. Phone listener on a real iPhone (lock screen, silent switch, Control Center player) and Android; Kokoro voice choice
   (`samples/*.wav`); 27B tier on a 48 GB+ Mac; a glossary file for Sound Church terms.
1. ClaudeTranslator on the same sermon (needs `ANTHROPIC_API_KEY`): compare against the Opus-MT misses above.
2. A 60–90 minute run: memory, backlog, stream recycling.
3. Possible ASR upgrade if live accuracy matters more: re-transcribe a sliding window with full attention and only send words two
   consecutive passes agree on ("local agreement", as in whisper_streaming), instead of parakeet-mlx's local-attention streaming.
4. End-to-end latency per sentence (log prints translate and total seconds). Gate hold (1.5 s) plus silence flush (1.2 s) delay the last sentence of a burst.
5. Spanish voice quality: Kokoro is now the default; compare `samples/*.wav`.
6. `ClaudeTranslator` default model string `claude-haiku-5-5` and the system prompt: verify the model ID and quality on real sermon text.
7. Gate threshold (default −44 dBFS) against real SLXD levels; hold time.
8. Phone listener on iPhone and Android over the Listen/UniFi Wi-Fi: lag skipping (`MAX_LAG` 6 s), reconnects, battery.
9. Synology Drive behaviour with the two growing `.wav` files (alternative: local `--session-dir` plus `--also-save-to` the synced folder).
10. (Done) Translation and voice now run in separate threads with backlog merging.

## Open items and ideas
- Speaker labels (preacher vs MC) from which mic channel was active. Asked, **not yet answered**.
- One-click start script / launchd service with the Dante devices, channels, PIN and save folder filled in. Offered, not answered.
- Better local TTS and translation; glossary for church terms (the prompt already maps BC → a.C. and AD → d.C.).
- Optional ASR upgrade for exact word timing in post (re-transcribe `speaking_mics.wav`).
- Production hardware choice; run as a service; monitoring.
- Possibly expose gate and translation state over OSC / HTTP for Companion or the DSP.
- Possible later: dubbed Spanish stream for online viewers using `spanish_voice.wav`.

## Working with Judson
- Statements he makes about his gear and setup are ground truth; do not re-raise cautions he has already answered with facts.
- Verify product, spec and availability questions on the web instead of guessing, and include direct links when recommending a tool.
- Prefer ending replies with information or an open question rather than an imperative sign-off.
- English text he publishes uses AD / BC (never CE / BCE).

## Key links
- Open-source church translator this was modelled on: https://github.com/LandmarkAdministrator/translator (Debian + GPU; not Apple Silicon)
- parakeet-mlx: https://github.com/senstella/parakeet-mlx
- Alternative TTS: https://huggingface.co/blog/nvidia/magpie-tts-multilingual-voice-agents , https://huggingface.co/theoracleguy/MOSS-TTS-Nano-100M
- Browser-based listener prior art: https://github.com/mssever/audio_transformer
- Paid API alternative (not used): https://soniox.com/speech-translation/spanish
- ProdCom FAQ (context for the larger app idea): https://prodcom.io/faq

**2026-11-18 performance pass** (measurements in Grok Bot KB `projects/translation-app-performance.md`): ASR context
256/256 -> 128/128 (ASR RTF 0.35 -> 0.19 on M1 Max, ~1% word diff); recognizer idle while the gate is closed; auto tier
= small (medium 1.54 s vs small 0.44 s per sentence, footprint 17.6 vs 11.7 GB); `mx.set_cache_limit` by tier +
`mx.clear_cache()` after loads/warm-ups.

**2026-11-19 Neural Engine recognizer (`--asr coreml`, default still mlx)** (M1 Max, `My_Clip_7.mp4` 3.4 min):
asr_check word difference vs offline reference 2.2% (mlx 1.7%), 51 sentences vs 46 (mlx) / 44 (reference): the Core ML
model breaks sentences more often (periods where mlx puts commas, e.g. "Spirit of truth. That is ..."); speed 0.15-0.17 s
of work per s of audio (mlx 0.18) but **no GPU time**. Without local agreement a one-off misreading in a single update was
translated ("know's" for "know what cows"); agreement fixes most of these but adds ~1.2 s (`--asr-no-confirm` turns it off;
a misreading can still slip through on a pause flush). Full app run (small LLM + Kokoro): process GPU time 45.7 s -> 21.8 s,
footprint 8.0 -> 6.75 GB (+ ~0.1 GB in the stasr process), MLX peak 6.9 -> 5.1 GB, translate 0.43 vs 0.42 s, EN final -> voice
ready 0.70 vs 0.73 s; English reaches the translator ~1.4 s later than with mlx (agreement). Helper: load 0.4 s once
compiled (`--asr-prepare` ~30 s first time), 0.17 s per 14 s window. Use `AsrModels.load(from:)`, not `loadLocal`
(loadLocal was ~2x slower per update). Stall check (24 min of sermon audio at real-time pace, coreml recognizer only): 1197 updates, mean 0.21 s (median 0.19 s), p99 0.56 s, 9 updates over 1 s (max 3.1 s, in bursts at ~8.6, 14.3, 17.7 and 20.6 min), 45 over 0.3 s; it never fell behind overall (1436.6 s wall for 1435.4 s audio); helper memory 76-94 MB. Cause (2026-11-21): Neural Engine contention with Apple Intelligence - the Nov 19 stall bursts line up with summarizationkit/generativeexperiencesd activity, and running Apple's on-device model (FoundationModels) during a run reproduces 2.7-3.3 s updates on demand. stasr now runs at user-interactive QoS with a latency-critical activity (`--qos default` to compare): under continuous on-device-model load max update 9.5 -> 3.3 s; it can't be removed from our side, so turn Apple Intelligence (or notification summaries) off on the service Mac; svc/asr_coreml.py logs "Neural Engine busy" when it happens. Confirmation (16 min real-time, normal use): 3 stalls (2.5-3.0 s), all during Apple Intelligence activity in the system log, mean 0.21 s (no added lag). A stall only delays the sentences in flight.
Next: try it on a 16 GB base M1/M2; consider defaulting to coreml there.

**2026-11-18 pause fixes** (after the pause test: gate close after "It's the" -> the 4B model invented a sentence about the
Holy Spirit; the fresh stream lost the start of "tension"): unfinished fragments are held at a gate close or pause and joined
to the next speech (`ends_sentence()`, `--hold-fragment` 8 s safety flush, flushed when input stops); 0.5 s pre-roll ring
buffer fed to each new stream (`--asr-preroll`, `stream_t0` moved back so timecodes stay right); prompt rule (LLM and Claude):
translate only the words given, never complete, pad or invent words for an unfinished fragment.
