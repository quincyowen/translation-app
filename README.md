# Service Translator (English → Spanish, live, in-house)

Listens to the English service audio, translates it, speaks Spanish, and sends it to:

1. **Dante → Listen Wi-Fi channel 2** (your existing hearing-assist setup), and/or
2. **A browser page** on phones (`http://<mac-ip>:8080`), no app needed.

Everything runs on the Mac, offline (the optional Claude translator is the only thing that uses the internet).
Default chain: Parakeet → local Gemma 3 translator (sized to the Mac's memory) → explicit-content filter →
Kokoro Spanish voice.

```
English audio in → Parakeet (streaming ASR) → sentences → Gemma 3 (mlx-lm) → filter → Kokoro voice
                                                              ├→ Dante/audio device channel
                                                              └→ phones via web page + captions
```

## Setup (M1 Max)

```bash
brew install ffmpeg uv
cd service-translator
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python main.py --list-devices
python main.py --list-voices      # Spanish voices installed on this Mac
```

### Optional: speech recognition on the Neural Engine (`--asr coreml`)
Runs the same Parakeet v3 recognizer on the Mac's Neural Engine instead of the GPU, leaving the GPU to the
translator and the voice (matters most on base M1/M2 Macs). Needs Xcode or the Command Line Tools (Swift 6):
```bash
native/stasr/build.sh            # builds the helper once (a few minutes; output in native/stasr/.build, not in git)
python main.py --asr-prepare     # downloads the Core ML models once and pre-compiles them (~30 s - 2 min)
python main.py --asr coreml ...  # use it; falls back to the normal GPU recognizer if the helper or models are missing
```
`--asr-window 14` (seconds re-read per update), `--asr-models <folder>`, `--asr-no-confirm` (about 1.2 s less lag,
less accurate sentence breaks). The default stays `--asr mlx` for now.

Models download on first use (Gemma, Kokoro) into `~/.cache/huggingface`. For macOS `say` voices only:
better voices: System Settings → Accessibility → Spoken Content → System Voice → Manage Voices
→ download a Spanish (Mexico/Latin America) **Enhanced/Premium** voice, then pass its name to `--voice`.

## Try it without live audio

```bash
python main.py --file sermon-clip.mp3          # plays in real time, translates, serves the web page
```
Open `http://localhost:8080` on the Mac (or a phone on the same Wi-Fi) and tap the button.

## Live use with Dante

Install Dante Virtual Soundcard (or Dante Via) on the Mac, then in Dante Controller:
- send the **speaking mics only** (preacher + MC) from the DSP on their own Dante channel(s),
  subscribed to the Mac's DVS receive channels. These feed the translator *and* tell it when
  someone is preaching (so worship is never translated).
- subscribe the DSP's **translator input** to the Mac's DVS transmit channel. The DSP keeps doing the
  auto-ducking and the English/Spanish mix exactly as it does for a human interpreter.

```bash
python main.py \
  --input-device "Dante Virtual Soundcard" --input-channel 1,2 \
  --output-device "Dante Virtual Soundcard" --output-channel 2 \
  --control-pin 1234
```
`--input-channel 1,2` mixes several speaking mics. Use `--list-devices` for exact device names.
Leave out `--output-device` to use only the web page.

## Operator page: `http://<mac-ip>:8080/control`

Live level meter, a speaking/idle indicator, a threshold slider (orange line), and three modes:
**Auto** (translate only while the speaking mics are active), **Always on**, **Off** (mute).
Set the threshold just above room noise and below normal speaking level. `--gate-hold` (default 1.5 s)
keeps the gate open through short pauses. Change the PIN with `--control-pin`; the listener
page at `/` stays separate.

## Translation and voice (offline)

`--translator llm` (default) runs Gemma 3 locally through mlx-lm. `--llm-tier auto` (default) always uses
**small** (fastest, fits 16 GB Macs); medium and large are used only when chosen explicitly with `--llm-tier`:

| tier | model | used when | measured on M1 Max (3.4 min sermon) |
|---|---|---|---|
| large | `mlx-community/gemma-3-27b-it-qat-4bit` | `--llm-tier large` (needs ≥ 48 GB) | not yet run (this Mac has 32 GB) |
| medium | `mlx-community/gemma-3-12b-it-qat-4bit` | `--llm-tier medium` (needs ≥ 24 GB) | 1.2 s / sentence, 11 GB peak with ASR + voice |
| small | `mlx-community/gemma-3-4b-it-qat-4bit` | default (`auto`) | 0.45 s / sentence, 6.6 GB peak |

The model stays loaded; the instructions (usted/ustedes, RV1960 wording and book names, a.C./d.C., names
kept, no profanity, + `--glossary`) are pre-computed once into a KV cache, and each sentence is sent with the
previous two as context. First run downloads the model to the Hugging Face cache (2.5 / 8 / 16 GB).
`--translator opus` is the old small, literal model; `--llm-model <id>` tries any other mlx-community model.

Voices (`--tts`): **kokoro** (default; `--voice ef_dora` female or `em_alex` male, `--tts-speed`), about 20× faster
than real time; **voxtral** (`es_female` / `es_male`, most natural, but ~3 GB and too slow to run live next to
the 12B translator on an M1 Max; licence is non-commercial); **say** (macOS voices, `--voice Paulina`).
If an mlx-audio voice fails to load the app falls back to `say`. `python main.py --list-voices` lists them all.
Voice samples to compare: `samples/*.wav` (made by `bench/run2.sh`).

Sentence N+1 is translated while N is spoken. If sentences pile up (slow Mac), waiting ones are translated
and spoken together instead of falling further behind.

## Explicit-content filter

On by default. English and Spanish word lists, whole-word, accent-insensitive (`svc/content_filter.py`).
Captions and the default transcript files show `f***`; the voice simply leaves the word out; the translator is
also told never to add profanity. Scripture words are not filtered (hell, damnation, ass = donkey, ramera,
Shittim). `--filter-words extra.txt` adds words; `--no-filter` turns it off. Unfiltered text is kept only in
`transcript_en_raw.txt` / `transcript_es_raw.txt` in the session folder.

## Claude translator (optional, pay-per-use)

```bash
export ANTHROPIC_API_KEY=...
python main.py --translator claude --glossary glossary.txt
```
`glossary.txt` is free text, one preferred rendering per line (e.g. `Sound.Church = Sound.Church`, `the gospel = el evangelio`).
The default `--translator opus` is fully offline but more literal.

## Service recordings for post-production

Every run saves a folder, `sessions/<date_time>/`. Time zero is the first audio the app received.
Timecodes are kept **next to** the text, never inside it:

| File | What it is |
|---|---|
| `transcript_en.txt` | clean English, one segment per line, no timecodes |
| `transcript_es.txt` | clean Spanish; line N is the same segment as line N of the English |
| `transcript_en_raw.txt`, `transcript_es_raw.txt` | the same lines without the explicit-content filter |
| `segments.csv` | line, start, end, wall-clock start, speech span, Spanish voice start, English, Spanish |
| `captions_en.srt`, `captions_es.srt` | the same segments as standard caption files |
| `gate_log.csv` | each time the speaking mics opened/closed the gate, plus operator marks |
| `speaking_mics.wav` | the speaking-mic audio as the app heard it (16 kHz mono) |
| `spanish_voice.wav` | the generated Spanish voice on the same timeline |

- **Where it saves:** `sessions/` next to `main.py` by default. `--session-dir "/Volumes/SoundChurch/Transcripts"`
  saves straight to any folder the Mac can see (a mounted NAS share, an external drive, a synced folder).
  `--also-save-to <folder>` keeps a second copy: text files every minute, everything (including audio) when
  the service ends. Safest setup is local first plus a copy to the share. Recording problems (full disk, a
  share that drops) are logged once and never interrupt the translation; if `--session-dir` can't be used at
  startup it falls back to `./sessions`.
- Press **Mark stream start** on `/control` when the stream/recording starts; it logs that moment in
  `gate_log.csv` so you can line the transcript up with the video.
- Live timecodes come from the recognizer's word timestamps and are accurate to about ±0.3 s.
  For exact word-level timing in post, re-transcribe `speaking_mics.wav` with a slower, more accurate model.
- Stop with Ctrl-C (or `kill`, or a launchd stop) so the audio files are finalized; don't `kill -9`. `--no-record` turns recording off.

## Tuning
- `--asr-chunk 1.2`: seconds of audio per recognizer update. If the log warns "ASR is falling behind" (slower Mac), raise it.
- `--silence-rms 0.004`: raise if room noise keeps it from noticing pauses; lower for quiet mixes.
- Console shows `translate`, `voice` and `total` seconds per sentence and how many EN / ES items are waiting.
- The small tier is the default everywhere; `--llm-tier medium` translates better but is ~3.5x slower and needs ~6 GB more.
- `--asr-context 128,128` (default): recognizer window, ~half the work of `256,256`. The recognizer only runs while
  the speech gate is open (flushed when it closes), so worship/announcement time costs almost nothing.
- `--asr-preroll 0.5` (default): seconds of audio from just before the gate opens that the recognizer hears first, so
  the first word after a pause isn't clipped (`0` = off). Timecodes stay on the app clock.
- `--hold-fragment 8` (default): when the gate closes or the speaker pauses mid-sentence ("It's the ..."), the unfinished
  words are not translated on their own (the small model would invent an ending); they are joined to the next speech.
  Sent alone after this many seconds with no new words, or when the input stops. `0` = old behaviour.
- Numbers in the Spanish voice are spelled out (`svc/numbers_es.py`): "2025" -> "dos mil veinticinco", "Juan 3:16" ->
  "Juan tres, dieciséis", "a las 10:30" -> "a las diez y media", "25%" -> "veinticinco por ciento". Captions and transcripts keep digits.
- `--mlx-cache-gb`: cap on MLX's freed-buffer cache (default small 1.5, medium 2, large 3; `-1` = no cap).
- Phone Wi-Fi must allow device-to-device access to the Mac (turn off client isolation on that SSID).

## Credits
Speech recognition uses NVIDIA Parakeet TDT 0.6B v3 (CC-BY-4.0), converted for Apple devices by the mlx-community (MLX)
and FluidInference (Core ML); the Neural Engine helper uses FluidAudio (Apache 2.0). Details: `THIRD_PARTY_NOTICES.md`.

## Status
Tested on the dev Mac (M1 Max) with a recorded sermon: Parakeet → Gemma 3 → Kokoro runs live with no backlog
(see `bench/RESULTS.md`). The phone page's lock-screen audio path is tested in desktop Chrome
(`tests/browser_check.py`) but still needs a check on a real iPhone and Android phone. Dante I/O not yet run.
