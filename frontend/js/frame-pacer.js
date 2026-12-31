/**
 * 视频帧推流节奏控制：同时在途的帧数随实测往返时延调整。
 * - 固定在途帧数时，帧率上限 = 帧数 / 往返时延，经公网中转会明显掉帧；
 * - 时延明显高于近期最小值说明链路在排队，此时收窄窗口，避免画面越积越旧。
 */

const MIN_WINDOW = 2;
const MAX_WINDOW = 8;
const BASE_REFRESH_MS = 30000;

export function createFramePacer({ fps = 10, now = () => performance.now() } = {}) {
  let targetFps = fps;
  let sentAt = [];
  let latency = null;
  let minNow = Infinity;
  let minPrev = Infinity;
  let bucketAt = 0;
  let penalty = 0;
  let goodStreak = 0;
  let lastCutAt = 0;

  const baseMs = () => Math.min(minNow, minPrev);

  function windowSize() {
    const base = baseMs();
    if (!Number.isFinite(base)) return MIN_WINDOW;
    const need = Math.ceil((base * targetFps) / 1000) + 1;
    return Math.max(1, Math.min(MAX_WINDOW, Math.max(MIN_WINDOW, need)) - penalty);
  }

  return {
    windowSize,
    canSend: () => sentAt.length < windowSize(),
    latencyMs: () => latency,
    setFps(value) { targetFps = Math.max(1, value); },
    sent() { sentAt.push(now()); },
    /** 服务端按序逐帧应答，因此与最早发出的一帧配对。 */
    done() {
      const start = sentAt.shift();
      if (start === undefined) return;
      const t = now();
      const ms = t - start;
      latency = latency === null ? ms : latency * 0.8 + ms * 0.2;
      if (!bucketAt || t - bucketAt > BASE_REFRESH_MS) {
        bucketAt = t;
        minPrev = minNow;
        minNow = Infinity;
      }
      minNow = Math.min(minNow, ms);
      const base = baseMs();
      if (ms > base * 1.5 + 60) {
        goodStreak = 0;
        // 每个往返周期最多收窄一次，等上一次调整生效。
        if (t - lastCutAt > ms && windowSize() > 1) {
          penalty += 1;
          lastCutAt = t;
        }
      } else if (penalty > 0 && ++goodStreak >= 10) {
        penalty -= 1;
        goodStreak = 0;
      }
    },
    reset() {
      sentAt = [];
      latency = null;
      minNow = Infinity;
      minPrev = Infinity;
      bucketAt = 0;
      penalty = 0;
      goodStreak = 0;
      lastCutAt = 0;
    },
  };
}
