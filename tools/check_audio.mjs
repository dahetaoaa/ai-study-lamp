// Run: gjs -m tools/check_audio.mjs
// Real AudioEngine with a deterministic WebAudio clock; no browser/audio device required.
import { AudioEngine, FRAME_TTS } from '../frontend/js/audio.js';

function assert(ok, message) { if (!ok) throw new Error(message); }
function near(a, b) { return Math.abs(a - b) < 1e-8; }
const created = [];
class Context {
  constructor(options) { this.options = options; this.currentTime = 0; this.state = 'running'; }
  createGain() { return { gain: { value: 1, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime() {} }, connect() {} }; }
  createBuffer(channels, n, rate) {
    const data = new Float32Array(n);
    return { duration: n / rate, rate, data, getChannelData: () => data };
  }
  createBufferSource() {
    const source = { connect() {}, start(t) { this.startTime = t; }, stop() { this.stopped = true; } };
    created.push(source);
    return source;
  }
}
globalThis.AudioContext = Context;
globalThis.clearTimeout = () => {};
const audio = new AudioEngine({ onPlayback() {} });
audio.setActive(3, 48000);
function packet(seq, samples = 15360) {
  const frame = new ArrayBuffer(4 + samples * 2), view = new DataView(frame);
  view.setUint8(0, FRAME_TTS);
  view.setUint16(2, seq, true);
  if (samples) view.setInt16(4, -16384, true);
  return frame;
}
audio.handleBinary(packet(2));
assert(!audio.ctx, 'Old turn must not create audio context');
audio.handleBinary(packet(3));
assert(audio.ctx.options.sampleRate === 48000, 'Use a native 48kHz playback clock');
assert(near(created[0].startTime, .12), 'First packet has 120ms jitter buffer');
assert(created[0].buffer.rate === 48000 && created[0].buffer.data[0] === -.5, 'PCM16LE decoded at its source rate');
assert(near(audio.nextTime, .44), 'No duplicate speed adjustment in browser');
// Only 10ms left: old code inserted 30ms silence even though no underrun occurred.
audio.ctx.currentTime = .43;
audio.handleBinary(packet(3));
assert(near(created[1].startTime, .44), 'Near-deadline packet must join without inserted silence');
audio.ctx.currentTime = .9;
audio.handleBinary(packet(3));
assert(near(created[2].startTime, 1.02), 'Actual underrun rebuilds the jitter buffer');
const count = created.length;
audio.handleBinary(packet(3, 0));
assert(created.length === count, 'End marker must not schedule a source');
audio.interrupt(4);
assert(created.every(s => s.stopped) && !audio.sources.size, 'Interrupt stops all scheduled audio');
audio.handleBinary(packet(3));
assert(created.length === count, 'Interrupted turn must not resume');
audio.setActive(5, 24000);
audio.handleBinary(packet(5, 2400));
assert(created[count].buffer.rate === 24000 && near(created[count].buffer.duration, .1), '24kHz providers still play at their own rate');
audio.clearQueue();
print('Audio scheduling checks passed');
