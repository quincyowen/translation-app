// Listener core: pure logic shared by index.html and the Node test (tests/test_listener_core.mjs).
// No DOM access here.
(function (root) {
  'use strict';

  // Linear-interpolating streaming resampler (keeps phase across chunks, so no clicks at chunk edges).
  class Resampler {
    constructor(src, dst) { this.set(src, dst); }
    set(src, dst) { this.src = src; this.dst = dst; this.step = src / dst; this.pos = 0; this.prev = 0; }
    // in: Float32Array at src rate -> Float32Array at dst rate
    process(input) {
      if (this.src === this.dst) return input;
      const n = input.length, out = [];
      let pos = this.pos;               // position relative to input[0]; -1 <= pos < 0 means between prev and input[0]
      while (pos < n - 1 + 1e-9) {
        const i = Math.floor(pos), f = pos - i;
        const a = i < 0 ? this.prev : input[i], b = input[i + 1 < n ? i + 1 : n - 1];
        if (i + 1 >= n) break;
        out.push(a + (b - a) * f);
        pos += this.step;
      }
      this.pos = pos - n;               // carry fractional position into the next chunk
      this.prev = n ? input[n - 1] : this.prev;
      return Float32Array.from(out);
    }
  }

  function pcm16ToFloat(buf) {
    const i16 = new Int16Array(buf), f = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 32768;
    return f;
  }

  // Sentence queue used inside the AudioWorklet. Each pushed Float32Array is one whole Spanish unit (sentence).
  // Units always play to the end, back to back. Only if more than maxLag seconds are waiting are whole units that
  // have NOT started yet dropped (oldest first); the one playing is never cut.
  class UnitQueue {
    constructor(rate, maxLag = 20) { this.rate = rate; this.maxLag = maxLag; this.units = []; this.pos = 0; this.skipped = 0; }
    queued() { let n = -this.pos; for (const u of this.units) n += u.length; return Math.max(0, n) / this.rate; }
    push(f) {
      this.units.push(f);
      while (this.units.length > 2 && this.queued() > this.maxLag) { this.units.splice(1, 1); this.skipped++; }
    }
    pull(out) {
      let n = 0;
      while (n < out.length && this.units.length) {
        const u = this.units[0], k = Math.min(out.length - n, u.length - this.pos);
        out.set(u.subarray(this.pos, this.pos + k), n); n += k; this.pos += k;
        if (this.pos >= u.length) { this.units.shift(); this.pos = 0; }
      }
      out.fill(0, n);
      return n;
    }
    clear() { if (this.units.length > 1) { this.skipped += this.units.length - 1; this.units.length = 1; } }  // keep the playing one
  }

  // Reconnect delay: 0.5 s, 1, 2, 4 ... capped at 10 s, with jitter so 200 phones don't reconnect in lockstep.
  function backoff(attempt, rnd = Math.random) {
    const base = Math.min(10000, 500 * Math.pow(2, Math.max(0, attempt)));
    return Math.round(base * (0.75 + 0.5 * rnd()));
  }

  // Source of the AudioWorkletProcessor (loaded through a Blob URL). Ring is inlined.
  const WORKLET_SRC = `
const UnitQueue = ${UnitQueue.toString()};
class SpanishPlayer extends AudioWorkletProcessor {
  constructor() {
    super(); this.ring = new UnitQueue(sampleRate); this.playing = false; this.t = 0;
    this.port.onmessage = e => {
      if (e.data === 'clear') { this.ring.clear(); return; }
      this.ring.push(e.data);
    };
  }
  process(inputs, outputs) {
    const ch = outputs[0][0]; const n = this.ring.pull(ch);
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(ch);
    const playing = n > 0;
    if (playing !== this.playing || (this.t += ch.length) > sampleRate) {
      this.t = 0; this.playing = playing;
      this.port.postMessage({ playing, queued: this.ring.queued(), skipped: this.ring.skipped });
    }
    return true;
  }
}
registerProcessor('spanish-player', SpanishPlayer);
`;

  // Single gapless timeline of AudioBufferSourceNodes, one per Spanish unit, used when AudioWorklet is unavailable
  // (plain-http pages are not a secure context, so phones on http://<mac-ip>:8080 always take this path).
  // Units are only ever appended after the last one and ALWAYS play to the end. The server keeps the backlog small
  // (adaptive voice speed); only if more than maxLag seconds are queued are whole units that have not started yet
  // cancelled. A unit that is playing is never stopped.
  class Scheduler {
    constructor(ctx, out, maxLag = 20, lead = 0.08) {
      this.ctx = ctx; this.out = out; this.maxLag = maxLag; this.lead = lead;
      this.next = 0; this.live = []; this.skips = 0;
    }
    queued() { return Math.max(0, this.next - this.ctx.currentTime); }
    _prune(now) { this.live = this.live.filter(x => x.end > now && !x.cancelled); }
    dropPending() {                       // cancel units that have not started; keep the one playing
      const now = this.ctx.currentTime;
      this._prune(now);
      let end = now;
      for (const x of this.live) {
        if (x.start > now + 0.01) { x.cancelled = true; try { x.src.stop(); } catch (e) {} this.skips++; }
        else end = Math.max(end, x.end);
      }
      this._prune(now);
      this.next = end;
    }
    clear() {                             // user pause: silence everything
      for (const x of this.live) { x.cancelled = true; try { x.src.stop(); } catch (e) {} }
      this.live = []; this.next = 0;
    }
    play(f32, rate) {
      const now = this.ctx.currentTime;
      this._prune(now);
      if (this.next - now > this.maxLag) this.dropPending();
      if (this.next < now + this.lead) this.next = now + this.lead;
      const ab = this.ctx.createBuffer(1, f32.length, rate);
      ab.copyToChannel(f32, 0);
      const src = this.ctx.createBufferSource();
      src.buffer = ab; src.connect(this.out);
      src.start(this.next);
      const item = { src, start: this.next, end: this.next + ab.duration, cancelled: false };
      src.onended = () => { this.live = this.live.filter(x => x !== item); };
      this.live.push(item);
      this.next = item.end;
      return item;
    }
  }

  const api = { Resampler, pcm16ToFloat, UnitQueue, Scheduler, backoff, WORKLET_SRC };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ListenerCore = api;
})(typeof self !== 'undefined' ? self : this);
