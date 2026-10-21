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
   -> asr.StreamingASR (parakeet-mlx streaming; gate zeroes audio when mics are quiet; Segmenter makes sentences)
   -> translate (OpusTranslator offline | ClaudeTranslator via API, optional)
   -> tts.SayTTS (macOS `say`, Spanish voice)  -> PCM int16 mono 22050 Hz
        |-> audio_io.DeviceOutput (DVS tx channel -> Symetrix translator input)
        |-> hub.Hub (aiohttp): WebSocket /ws pushes captions (JSON) + audio (binary PCM) to phones
        '-> session.Session: transcripts, timecodes, gate log, wavs on disk
```

| File | Role |
|---|---|
| `main.py` | CLI entry, wires threads: ASR thread, pipeline thread, aiohttp server |
| `svc/asr.py` | Parakeet streaming loop, speech gate, audio clock, sentence timing |
| `svc/segmenter.py` | Growing transcript → finished sentences (`update_spans` also returns char positions) |
| `svc/control.py` | Gate state (auto / on / off, threshold dBFS, hold time) |
| `svc/translate.py` | `OpusTranslator` (Helsinki-NLP, offline) and `ClaudeTranslator` (needs ANTHROPIC_API_KEY, glossary file) |
| `svc/tts.py` | `SayTTS`; swap-in point for Piper / MOSS-TTS-Nano / NVIDIA Magpie (`__call__(text) -> int16 mono PCM bytes`) |
| `svc/audio_io.py` | sounddevice input/output at native device rate with resampling; `--file` test feeder (needs ffmpeg) |
| `svc/hub.py` | Web server: `/` listener page, `/ws`, `/control` operator page, `/api/state`, `POST /api/control` (PIN via `X-Pin`) |
| `svc/session.py` | Per-service recording to `sessions/<date_time>/`; failure-safe; optional mirror folder |
| `static/index.html` | Phone listener page (Web Audio, iOS silent-switch workaround, captions) |
| `static/control.html` | Operator page: live meter, threshold slider, Auto/On/Off, "Mark stream start" |
| `tests/` | See below |

Session outputs: `transcript_en.txt`, `transcript_es.txt` (line N matches), `segments.csv` (start, end, wall clock, speech span,
Spanish voice start, EN, ES), `captions_en.srt` / `captions_es.srt`, `gate_log.csv` (open/close + operator marks),
`speaking_mics.wav` (16 kHz), `spanish_voice.wav` (22.05 kHz, same timeline). Time zero = first audio received.

Typical run:
```
python main.py --input-device "Dante Virtual Soundcard" --input-channel 1,2 \
               --output-device "Dante Virtual Soundcard" --output-channel 2 \
               --control-pin 1234 --session-dir "<synced folder>"
```
`--translator claude --glossary glossary.txt` for better sermon translation (pay per use). `--file clip.mp3` to test without live audio.
`--also-save-to <folder>` mirrors text each minute and everything at the end.

## Status: what is and is not verified
Written in a Linux cloud sandbox with **no Mac, MLX, audio hardware or Dante**. Passing there (run each file with `python3`):
`tests/test_segmenter.py`, `tests/test_control.py`, `tests/smoke_server.py` (web hub, PIN, control endpoints),
`tests/test_session_pipeline.py` (gate → ASR loop → timecodes → all session files, using a fake recognizer),
`tests/test_session_safety.py` (mirror copy, recording failures never raise).

**Never run on real hardware:** parakeet-mlx streaming, Opus-MT, `say`, sounddevice and Dante I/O, DVS device names and rates,
phone audio playback (iOS and Android), ClaudeTranslator. Expect bugs there; the first Mac session is the real test.

## Check first on the Mac
1. `pip install -r requirements.txt` (Python 3.11+ arm64, `brew install ffmpeg`). Run `--file` with a sermon clip.
2. parakeet-mlx streaming API as used: `model.transcribe_stream(context_size=(256,256))` as a context manager, `.add_audio(mx.array 1-D float32 at 16 kHz)`,
   `.result.text`. Confirm the signature on the installed version.
3. **Token timestamps in streaming mode.** Judson wants accurate timecodes. The installed code suggests token `start`/`end` may be
   relative to the current encoder window rather than the stream start (not fully verified). If they are absolute, use them in
   `asr.py` instead of the current "when the text first appeared" estimate (about ±1 s).
4. End-to-end latency per sentence (log prints translate and total seconds). Gate hold (1.5 s) plus silence flush (1.2 s) delay the last sentence of a burst.
5. Spanish voice quality: `python main.py --list-voices`; download an Enhanced/Premium es_MX or es_419 voice.
6. `ClaudeTranslator` default model string `claude-haiku-5-5` and the system prompt: verify the model ID and quality on real sermon text.
7. Gate threshold (default −44 dBFS) against real SLXD levels; hold time.
8. Phone listener on iPhone and Android over the Listen/UniFi Wi-Fi: lag skipping (`MAX_LAG` 6 s), reconnects, battery.
9. Synology Drive behaviour with the two growing `.wav` files (alternative: local `--session-dir` plus `--also-save-to` the synced folder).
10. TTS runs synchronously in the pipeline thread; if a backlog builds, consider dropping or merging queued sentences.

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
