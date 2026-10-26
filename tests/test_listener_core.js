// node tests/test_listener_core.js  - desktop checks of the phone listener's audio logic
const assert = require('assert');
const { Resampler, pcm16ToFloat, UnitQueue, backoff, WORKLET_SRC } = require('../static/listener-core.js');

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
// 3) worklet sentence queue: FIFO, silence fill, whole units only; over maxLag drops NOT-started units, never the playing one
const q = new UnitQueue(1000, 20);
q.push(Float32Array.from([1, 2, 3]));
const out = new Float32Array(5); assert.strictEqual(q.pull(out), 3); assert.deepStrictEqual(Array.from(out), [1, 2, 3, 0, 0]);
q.push(new Float32Array(5000).fill(0.1));                       // unit A (playing)
const part = new Float32Array(100); q.pull(part);                 // A has started
for (let k = 0; k < 6; k++) q.push(new Float32Array(5000).fill(0.2 + k / 100));  // 30 s more
assert(q.queued() <= 20 + 5, `queued ${q.queued()}`); assert(q.skipped >= 2);
const rest = new Float32Array(4900); q.pull(rest); assert(rest.every(v => v === Math.fround(0.1)), 'playing unit must finish intact');
q.clear(); assert(q.units.length <= 1);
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

// 6) Scheduler (plain-http phones): one gapless timeline; every unit that starts plays to its end; never two at once.
//    Regressions: "two voices at once" (old timeline reset) and "phrase cut off when the next caption arrives"
//    (old 6 s skip stopped the playing unit and the queued one).
function simulate(arrivals, durs) {
  const { Scheduler } = require('../static/listener-core.js');
  const srcs = [];
  const ctx = { currentTime: 0,
    createBuffer: (ch, n, rate) => ({ duration: n / rate, copyToChannel() {} }),
    createBufferSource: () => { const s = { connect() {}, start(t) { s.t0 = t; }, stop() { s.stopAt = ctx.currentTime; } }; srcs.push(s); return s; } };
  const sch = new Scheduler(ctx, {});
  arrivals.forEach((t, k) => { ctx.currentTime = t; sch.play(new Float32Array(Math.round(22050 * durs[k])), 22050); srcs[k].dur = durs[k]; });
  let truncated = 0, overlaps = 0, prevEnd = -1, maxLag = 0;
  const audible = [];
  for (const s of srcs) {
    if (s.stopAt !== undefined && s.stopAt > s.t0 + 1e-6 && s.stopAt < s.t0 + s.dur - 1e-6) truncated++;
    if (s.stopAt === undefined || s.stopAt >= s.t0 + s.dur) audible.push([s.t0, s.t0 + s.dur]);
  }
  audible.sort((a, b) => a[0] - b[0]);
  for (const [a, b] of audible) { if (a < prevEnd - 1e-9) overlaps++; prevEnd = Math.max(prevEnd, b); }
  arrivals.forEach((t, k) => { maxLag = Math.max(maxLag, srcs[k].t0 - t); });
  return { truncated, overlaps, skips: sch.skips, played: audible.length, maxLag };
}
{
  // recorded case: sentences a little longer than the gaps between them (lag grows past the old 6 s limit)
  const n = 25, arr = [], durs = [];  // ~16 s of drift: client alone must ride it out
  for (let k = 0; k < n; k++) { arr.push(k * 4.4); durs.push(4.4 * 1.15); }
  const r = simulate(arr, durs);
  assert.strictEqual(r.truncated, 0, 'a playing phrase was cut'); assert.strictEqual(r.overlaps, 0);
  assert.strictEqual(r.skips, 0, 'nothing should be skipped below 20 s of lag'); assert.strictEqual(r.played, n);
  // extreme: 40 units arriving far faster than real time -> only whole not-started units are dropped, never cut
  const a2 = [], d2 = []; for (let k = 0; k < 40; k++) { a2.push(k * 1.3); d2.push(2 + (k % 4) * 2); }
  const r2 = simulate(a2, d2);
  assert.strictEqual(r2.truncated, 0); assert.strictEqual(r2.overlaps, 0); assert(r2.skips > 0 && r2.maxLag <= 20 + 8);
  console.log('scheduler ok: no truncation, no overlap; extreme case skipped', r2.skips, 'whole units, max lag', r2.maxLag.toFixed(1), 's');
}
