# Session log: how we got here (condensed)

1. **Starting question.** Judson asked whether he could vibe-code his own version of ProdCom (prodcom.io): a Mac/iOS app doing
   multichannel live transcription, translation, keyword → MIDI/OSC automation, channel sharing and an HTTP/WebSocket API. Answer: a prototype is
   feasible with Swift/SwiftUI + CoreAudio + on-device speech models + OSC/MIDI libraries; the hard parts are many-channel live
   accuracy and production reliability. Footer of the ProdCom site lists US Patent 12,200,027, not reviewed.
2. **Real need.** In-house live **English → Spanish** for services, using existing hardware, avoiding subscriptions. The larger
   production-comms app is a later possibility; the translator is the immediate need.
3. **Prior art.** LandmarkAdministrator/translator (Whisper/Parakeet → Opus-MT → Piper, church use, offline) is Debian + AMD/NVIDIA GPU, so it
   does not run on an M1 Max. We rebuilt the idea for Apple Silicon: parakeet-mlx streaming ASR, Opus-MT or Claude API for translation, macOS `say` for voice.
4. **Development target.** MacBook Pro M1 Max now; a different machine for production later.
5. **Delivery.** Judson already has a Dante-connected Listen assisted-listening Wi-Fi with 2 channels (English / Spanish). A browser
   page for phones was also welcome as the simpler workflow for new people. Both are implemented.
6. **Dante details.** DVS on the Mac (48 kHz), so audio code opens devices at their native rate and resamples.
7. **Ducking correction.** Initially the Spanish output was routed straight to the Avio channel 2. Judson explained the Symetrix DSP does the
   auto-ducking and mixing, with the human interpreter on a translator input. Corrected: app output → DSP translator input.
8. **Preaching vs worship.** Plan: send the SLXD speaking mics (preacher + MC) as separate Dante channel(s); the app transcribes only those and uses their
   level as a speech gate. Added a gate (auto / on / off, threshold, hold) and an operator page `/control` with a PIN. SLXD mics are digital and
   silent when off, so no noise-floor tuning is expected.
9. **Transcripts.** Judson wants typed transcripts of the whole service in English and Spanish, with timecodes **adjacent to, not inline with** the text,
   for post-production. Added `Session` outputs (txt, csv, srt, gate log, wavs) and a "Mark stream start" button. Live timecodes are about ±1 s.
10. **Where files go.** Default `sessions/` next to `main.py`; `--session-dir` for any folder the Mac sees; `--also-save-to` for a second copy.
    Judson will use a synced folder tied to a Synology NAS. Recording failures can never stop the translation.
11. **Handoff.** Judson asked to continue in Claude Code; this repo plus `CLAUDE.md` is that handoff.

## Questions asked but still unanswered
- Should transcripts carry a speaker label (preacher vs MC) based on the active mic channel?
- Want a one-click start script with devices, channels, PIN and folder prefilled?
- Which synced-folder path will be used, and does Synology Drive cope with the growing wav files?
- Does the Listen system need anything besides the DSP translator input to carry the Spanish?

## Not done / deliberately left out
- Nothing has been run on Judson's hardware.
- No git repository was created and nothing was committed.
- The ProdCom-style larger app has no code yet.
