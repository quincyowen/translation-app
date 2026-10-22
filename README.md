# Service Translator (English → Spanish, live, in-house)

Listens to the English service audio, translates it, speaks Spanish, and sends it to:

1. **Dante → Listen Wi-Fi channel 2** (your existing hearing-assist setup), and/or
2. **A browser page** on phones (`http://<mac-ip>:8080`), no app needed.

Everything runs on the Mac except the optional Claude translator.

```
English audio in → Parakeet (streaming ASR) → sentences → Spanish text → macOS Spanish voice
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

Better voices: System Settings → Accessibility → Spoken Content → System Voice → Manage Voices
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

## Better translation (optional, pay-per-use)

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
- Console shows `translate` and `total` seconds per sentence; watch `sentences waiting` for backlog.
- Phone Wi-Fi must allow device-to-device access to the Mac (turn off client isolation on that SSID).

## Status
Written and unit-tested here (sentence segmentation, web hub). The ASR, translation, voice and
Dante audio paths need a first run on the Mac with real audio, so expect some tuning there.

Later swaps: Piper / MOSS-TTS-Nano / Magpie for the voice (same `text → PCM` shape in `svc/tts.py`).
