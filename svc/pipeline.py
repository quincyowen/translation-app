"""Sentence pipeline: translate -> filter -> captions -> voice -> outputs, in two worker threads.

    sentence_q -> [translator thread] -> voice_q -> [voice thread] -> hub audio / Dante / session

Sentence N+1 is translated while N is being synthesized (and played), so a slow translation never stalls the
voice and vice versa. Backlog control:
* translator: when 3+ English sentences are waiting, the waiting ones are translated together (one call);
* voice: Spanish waiting in the queue is spoken in one go, and with voices that like longer input (Kokoro),
  a very short sentence waits up to ``short_wait`` s for the next one and is spoken with it.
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


class Pipeline:
    def __init__(self, translate, speak=None, hub=None, session=None, control=None, out=None, cfilter=None,
                 short_words: int = 4, short_wait: float = 0.35, merge_at: int = 3):
        self.translate, self.speak, self.hub, self.session = translate, speak, hub, session
        self.ctl, self.out = control, out
        self.f = cfilter or NoFilter()
        self.short_words, self.short_wait, self.merge_at = short_words, short_wait, merge_at
        self.sentence_q: "queue.Queue[tuple[str, float, float]]" = queue.Queue()
        self.voice_q: "queue.Queue[dict]" = queue.Queue()
        self.history: list[str] = []
        self.stats: list[dict] = []   # one per spoken unit (benchmarks)
        self.done = threading.Event()

    def put(self, en, ts, te):
        self.sentence_q.put((en, ts, te, time.monotonic()))

    def start(self, stop: threading.Event):
        self.stop = stop
        self.threads = [threading.Thread(target=self._translator, daemon=True, name="translate"),
                        threading.Thread(target=self._voice, daemon=True, name="voice")]
        for t in self.threads:
            t.start()
        return self

    def idle(self) -> bool:
        return self.sentence_q.empty() and self.voice_q.empty() and not getattr(self, "_busy", False)

    # ---- translator thread --------------------------------------------
    def _translator(self):
        while not self.stop.is_set():
            try:
                first = self.sentence_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy = True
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
                es = self.translate(en, self.history[-2:])
                t_tr = time.monotonic() - t0
                self.history.append(en)
                item = dict(en_raw=en, es_raw=es, en=self.f.mask(en), es=self.f.mask(es), voice=self.f.omit(es),
                            ts=ts, te=te, t_in=t_in, t_translate=t_tr, t_caption=time.monotonic())
                if self.hub:
                    self.hub.publish_json({"type": "caption", "en": item["en"], "es": item["es"]})
                self.voice_q.put(item)
            except Exception:
                log.exception("Translation error on: %s", first[0])
            finally:
                self._busy = False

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
        pcm, t_tts = None, 0.0
        text = " ".join(i["voice"] for i in items if i["voice"])
        if self.speak is not None and text:
            t0 = time.monotonic()
            pcm = self.speak(text)
            t_tts = time.monotonic() - t0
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
            log.info("EN: %s\nES: %s   [translate %.2fs, voice %.2fs, total %.2fs, waiting: %d EN / %d ES]",
                     i["en"], i["es"], i["t_translate"], t_tts if k == 0 else 0.0, now - i["t_in"],
                     self.sentence_q.qsize(), self.voice_q.qsize())
        self.stats.append(dict(n=len(items), translate=[i["t_translate"] for i in items], tts=t_tts,
                               audio_s=(len(pcm) / 2 / 22050) if pcm else 0.0,
                               total=[now - i["t_in"] for i in items], chars=len(text)))
