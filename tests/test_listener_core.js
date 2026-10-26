// node tests/test_listener_core.js  - desktop checks of the phone listener's audio logic
const assert = require('assert');
const { Resampler, pcm16ToFloat, Ring, backoff, WORKLET_SRC } = require('../static/listener-core.js');

// 1) resampler: length ratio and continuity across chunks (22050 -> 48000 and -> 44100 and identity)
for (const dst of [48000, 44100, 22050, 16000]) {
  const src = 22050, r = new Resampler(src, dst), one = new Resampler(src, dst);
  const sig = Float32Array.from({ length: src }, (_, i) => Math.sin(2 * Math.PI * 440 * i / src));
  let parts = [], total = 0;
  for (let i = 0; i < sig.length; i += 1000) { const o = r.process(sig.subarray(i, i + 1000)); parts.push(o); total += o.length; }
  const whole = one.process(sig);
  assert(Math.abs(total - whole.length) <= 2, `chunked ${total} vs whole ${whole.length}`);
  assert(Math.abs(total - dst) < dst * 0.002 + 2, `dst=${dst} got ${total}`);
  // no discontinuity: max sample-to-sample jump of the joined output stays within a sine's slope
  const joined = Float32Array.from(parts.flatMap(p => Array.from(p)));
  let maxJump = 0; for (let i = 1; i < joined.length; i++) maxJump = Math.max(maxJump, Math.abs(joined[i] - joined[i - 1]));
  assert(maxJump < 2 * Math.PI * 440 / dst * 1.2 + 1e-3, `jump ${maxJump} at ${dst}`);
}
// 2) PCM conversion
assert.deepStrictEqual(Array.from(pcm16ToFloat(new Int16Array([0, 16384, -32768]).buffer)), [0, 0.5, -1]);
// 3) ring buffer: FIFO, silence fill, lag cap
const ring = new Ring(1000, 6, 0.5);
ring.push(Float32Array.from([1, 2, 3]));
const out = new Float32Array(5); assert.strictEqual(ring.pull(out), 3); assert.deepStrictEqual(Array.from(out), [1, 2, 3, 0, 0]);
ring.push(new Float32Array(7000).fill(0.1));                     // 7 s queued > 6 s max lag
assert(ring.queued() <= 0.5 + 1e-9, `queued ${ring.queued()}`); assert(ring.skipped >= 6500);
ring.clear(); assert.strictEqual(ring.queued(), 0);
// 4) backoff: grows, capped, jittered
assert(backoff(0, () => 0.5) === 500 && backoff(3, () => 0.5) === 4000 && backoff(20, () => 0.5) === 10000);
// 5) worklet source evaluates and registers a processor
let registered = null;
new Function('AudioWorkletProcessor', 'registerProcessor', 'sampleRate', WORKLET_SRC)(
  class { constructor() { this.port = { postMessage() {} }; } }, (n, c) => { registered = [n, c]; }, 48000);
assert.strictEqual(registered[0], 'spanish-player');
const P = registered[1], p = new P(); p.port.onmessage({ data: new Float32Array(256).fill(0.25) });
const o = [[new Float32Array(128), new Float32Array(128)]]; p.process([], o);
assert(o[0][0][0] === 0.25 && o[0][1][127] === 0.25);
console.log('listener core ok');

// 6) Scheduler (plain-http phones): one gapless timeline, never two chunks at once - regression for
//    "two Spanish voices at once" (old code reset the start time past 6 s of lag while earlier chunks still played)
{
  const { Scheduler } = require('../static/listener-core.js');
  const srcs = [];
  const ctx = { currentTime: 0,
    createBuffer: (ch, n, rate) => ({ duration: n / rate, copyToChannel() {} }),
    createBufferSource: () => { const s = { connect() {}, start(t) { s.t0 = t; }, stop() { s.stopAt = ctx.currentTime; } }; srcs.push(s); return s; } };
  const sch = new Scheduler(ctx, {}, 6, 0.08);
  const sec = n => new Float32Array(Math.round(22050 * n));
  // sentences of 2-8 s arriving faster than they can be spoken, the way a slow phone or a burst after unlock sees them
  for (let k = 0; k < 40; k++) { sch.play(sec(2 + (k % 4) * 2), 22050); ctx.currentTime += 1.3; }
  const items = srcs.map((s, i) => ({ start: s.t0, stopAt: s.stopAt }));
  // reconstruct durations from the scheduler's own bookkeeping
  let prevEnd = -1, overlaps = 0;
  const durs = []; for (let k = 0; k < 40; k++) durs.push(2 + (k % 4) * 2);
  const audible = items.map((x, i) => {
    let end = x.start + durs[i];
    if (x.stopAt !== undefined) end = Math.min(end, Math.max(x.start, x.stopAt));
    return [x.start, end];
  }).filter(([a, b]) => b > a).sort((p, q) => p[0] - q[0]);
  for (const [a, b] of audible) { if (a < prevEnd - 1e-9) overlaps++; prevEnd = Math.max(prevEnd, b); }
  assert.strictEqual(overlaps, 0, 'two chunks audible at the same time');
  assert(sch.skips > 0, 'lag cap should have triggered');
  assert(sch.queued() <= 6 + 8, 'lag stays bounded');
  console.log('scheduler ok: no overlap,', sch.skips, 'lag skips');
}
