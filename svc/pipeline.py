"""Sentence pipeline: translate -> filter -> captions -> voice -> outputs, in two worker threads.

    sentence_q -> [translator thread] -> voice_q -> [voice thread] -> hub audio / Dante / session

Sentence N+1 is translated while N is being synthesized (and played), so a slow translation never stalls the
voice and vice versa. Backlog control:
* translator: when 3+ English sentences are waiting, the waiting ones are translated together (one call);
* voice: Spanish waiting in the queue is spoken in one go, and with voices that like longer input (Kokoro),
  a very short sentence waits up to ``short_wait`` s for the next one and is spoken with it.

Catch-up without ever cutting a phrase: listeners play every unit to the end, back to back, so the only way to stay
near live is to produce less audio. ``Pacer`` tracks how much Spanish is queued but not yet played
(``backlog`` = when the last unit will finish at real-time playback, minus now) and raises the voice speed gradually
(up to ``max_speed``, default 1.25) while behind, easing back to the base speed once caught up. Past
``condense_at`` seconds of backlog the LLM translator is asked for a shorter rendering. The TTS also trims
leading/trailing silence and shortens long pauses inside each unit.

Sentence gap: when Spanish runs back to back (queued or merged sentences), it sounds rushed. Every sentence
boundary gets ``sentence_gap`` s of silence (default 0.4): between sentences inside a unit (the TTS joins
separately trimmed sentences with it) and before a unit that starts right after the previous one (leading
silence, only as much as the voice has not already been idle). The gap shrinks linearly to 0 between
``gap_low`` and ``gap_high`` s of backlog, so it never adds lag while the voice is behind.
"""
import logging
import queue
import threading
import time

from .content_filter import NoFilter

log = logging.getLogger("pipeline")


def _drain(q, limit):
    items = []
    while len(items) < limit:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


class Pacer:
    """Voice speed from backlog: base speed at <= low s behind, max_speed at >= high s, changing by at most
    `step` per unit so the voice never jumps audibly."""

    def __init__(self, base: float = 1.0, max_speed: float = 1.25, low: float = 1.0, high: float = 6.0,
                 step: float = 0.05):
        self.base, self.max, self.low, self.high, self.step = base, max(base, max_speed), low, high, step
        self.speed = base

    def update(self, backlog: float) -> float:
        frac = min(1.0, max(0.0, (backlog - self.low) / (self.high - self.low)))
        target = self.base + (self.max - self.base) * frac
        if target > self.speed:
            self.speed = min(target, self.speed + self.step)
        else:
            self.speed = max(target, self.speed - self.step / 2)
        return round(self.speed, 3)


class Pipeline:
    def __init__(self, translate, speak=None, hub=None, session=None, control=None, out=None, cfilter=None,
                 short_words: int = 4, short_wait: float = 0.35, merge_at: int = 3,
                 base_speed: float = 1.0, max_speed: float = 1.25, condense_at: float = 8.0, rate: int = 22050,
                 sentence_gap: float = 0.4, gap_low: float = 2.0, gap_high: float = 6.0):
        self.translate, self.speak, self.hub, self.session = translate, speak, hub, session
        self.ctl, self.out = control, out
        self.f = cfilter or NoFilter()
        self.short_words, self.short_wait, self.merge_at = short_words, short_wait, merge_at
        self.sentence_q: "queue.Queue[tuple[str, float, float]]" = queue.Queue()
        self.voice_q: "queue.Queue[dict]" = queue.Queue()
        self.history: list[str] = []
        self.stats: list[dict] = []   # one per spoken unit (benchmarks)
        self.done = threading.Event()
        self.pacer = Pacer(base_speed, max_speed)
        self.condense_at = condense_at
        self.rate = rate
        self.play_end = 0.0          # monotonic time the last sent unit finishes at real-time playback
        self.sentence_gap, self.gap_low, self.gap_high = max(0.0, sentence_gap), gap_low, gap_high
        # For the operator page (health()): last caption and when it was sent, when the current translation began.
        self.last_en, self.last_es, self.last_caption_t, self.busy_since = "", "", None, None

    def gap_for(self, backlog: float) -> float:
        """Silence between sentences: full `sentence_gap` up to gap_low s behind, 0 from gap_high s."""
        frac = min(1.0, max(0.0, (backlog - self.gap_low) / max(1e-6, self.gap_high - self.gap_low)))
        return round(self.sentence_gap * (1.0 - frac), 3)

    def backlog(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        return max(0.0, self.play_end - now)

    def put(self, en, ts, te):
        self.sentence_q.put((en, ts, te, time.monotonic()))

    def start(self, stop: threading.Event):
        self.stop = stop
        self.threads = [threading.Thread(target=self._translator, daemon=True, name="translate"),
                        threading.Thread(target=self._voice, daemon=True, name="voice")]
        for t in self.threads:
            t.start()
        return self

    def health(self, now: float | None = None) -> dict:
        """What the operator page shows: is Spanish still coming out, and how far behind is it."""
        now = time.monotonic() if now is None else now
        return {
            "last_en": self.last_en, "last_es": self.last_es,
            "caption_age_s": None if self.last_caption_t is None else round(now - self.last_caption_t, 1),
            "translating_s": None if self.busy_since is None else round(now - self.busy_since, 1),
            "waiting_en": self.sentence_q.qsize(), "waiting_es": self.voice_q.qsize(),
            "voice_behind_s": round(self.backlog(now), 1),
        }

    def catch_up(self) -> int:
        """Operator's "catch up": drop English and Spanish still waiting, so the next sentence the speaker
        says is the next one translated. Audio already sent to phones plays to its end. Returns how many
        items were dropped."""
        dropped = _drain(self.sentence_q, 10_000) + _drain(self.voice_q, 10_000)
        if dropped:
            log.warning("Operator catch-up: dropped %d waiting sentence(s)", len(dropped))
        return len(dropped)

    def idle(self) -> bool:
        return self.sentence_q.empty() and self.voice_q.empty() and not getattr(self, "_busy", False)

    # ---- translator thread --------------------------------------------
    def _translate_retry(self, en: str) -> str:
        """Translate; after an error or an empty answer try once more without the earlier sentences as context,
        so a passing glitch (or a confusing context) does not drop the sentence."""
        try:
            es = self.translate(en, self.history[-2:])
        except Exception:
            log.exception("Translation failed, trying once more: %s", en)
            es = ""
        if not (es or "").strip() and any(c.isalnum() for c in en):
            log.warning("Empty translation, trying once more without context: %s", en)
            es = self.translate(en, [])
        return es or ""

    def _translator(self):
        while not self.stop.is_set():
            try:
                first = self.sentence_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy = True
            self.busy_since = time.monotonic()
            try:
                batch = [first]
                if self.sentence_q.qsize() + 1 >= self.merge_at:
                    batch += _drain(self.sentence_q, 2)
                    log.warning("Translation backlog: merging %d sentences", len(batch))
                if self.ctl is not None and self.ctl.mode == "off":
                    for en, *_ in batch:
                        log.info("Mode OFF - dropped: %s", en)
                    continue
                en = " ".join(b[0] for b in batch)
                ts, te, t_in = batch[0][1], batch[-1][2], batch[0][3]
                t0 = time.monotonic()
                if hasattr(self.translate, "concise"):
                    self.translate.concise = self.backlog(t0) > self.condense_at
                es = self._translate_retry(en)
                t_tr = time.monotonic() - t0
                self.history.append(en)
                item = dict(en_raw=en, es_raw=es, en=self.f.mask(en), es=self.f.mask(es), voice=self.f.omit(es),
                            ts=ts, te=te, t_in=t_in, t_translate=t_tr, t_caption=time.monotonic())
                self.last_en, self.last_es, self.last_caption_t = item["en"], item["es"], item["t_caption"]
                if self.hub:
                    self.hub.publish_json({"type": "caption", "en": item["en"], "es": item["es"]})
                self.voice_q.put(item)
            except Exception:
                log.exception("Translation error on: %s", first[0])
            finally:
                self._busy = False
                self.busy_since = None

    # ---- voice thread ---------------------------------------------------
    def _voice(self):
        while not self.stop.is_set():
            try:
                items = [self.voice_q.get(timeout=0.2)]
            except queue.Empty:
                continue
            self._vbusy = True
            try:
                items += _drain(self.voice_q, 3)
                if (self.speak is not None and getattr(self.speak, "merge_short", False)
                        and len(items) == 1 and len(items[0]["voice"].split()) < self.short_words):
                    try:
                        items.append(self.voice_q.get(timeout=self.short_wait))
                    except queue.Empty:
                        pass
                self._emit(items)
            except Exception:
                log.exception("Voice error on: %s", items[0]["es"])
            finally:
                self._vbusy = False

    def _emit(self, items):
        pcm, t_tts, speed = None, 0.0, self.pacer.speed
        wait = self.backlog()   # how long this unit waits behind earlier Spanish before it can start
        gap = self.gap_for(wait)
        text = " ".join(i["voice"] for i in items if i["voice"])
        if self.speak is not None and text:
            t0 = time.monotonic()
            speed = self.pacer.update(wait)
            kw = {}
            if getattr(self.speak, "adjustable_speed", False):
                kw["speed"] = speed
            if getattr(self.speak, "sentence_gaps", False):
                kw["gap"] = gap
            pcm = self.speak(text, **kw)
            t_tts = time.monotonic() - t0
            if pcm:
                now = time.monotonic()
                if self.play_end > 0 and gap > 0:
                    # Leading silence so this unit doesn't start right on the end of the previous one;
                    # only the part of the gap the voice hasn't already been idle for.
                    lead = max(0.0, gap - max(0.0, now - self.play_end))
                    pcm = b"\x00\x00" * int(round(lead * self.rate)) + pcm
                self.play_end = max(now, self.play_end) + len(pcm) / 2 / self.rate
            if pcm:
                if self.hub:
                    self.hub.publish_audio(pcm)
                if self.out:
                    self.out.play(pcm)
        now = time.monotonic()
        for k, i in enumerate(items):
            if self.session:
                self.session.add_segment(i["en"], i["es"], i["ts"], i["te"], pcm if k == 0 else None,
                                         en_raw=i["en_raw"], es_raw=i["es_raw"])
            log.info("EN: %s\nES: %s   [translate %.2fs, voice %.2fs, total %.2fs, waiting: %d EN / %d ES, "
                     "voice backlog %.1fs, speed %.2f, gap %.2fs]",
                     i["en"], i["es"], i["t_translate"], t_tts if k == 0 else 0.0, now - i["t_in"],
                     self.sentence_q.qsize(), self.voice_q.qsize(), self.backlog(now), speed, gap)
        self.stats.append(dict(n=len(items), translate=[i["t_translate"] for i in items], tts=t_tts,
                               audio_s=(len(pcm) / 2 / 22050) if pcm else 0.0,
                               total=[now - i["t_in"] for i in items], chars=len(text),
                               speed=speed, wait=wait, backlog=self.backlog(now), gap=gap))
