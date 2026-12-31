/**
 * 主看板后台坐姿监测器：
 * - 调用浏览器前置摄像头，按低占用流水线推流至 /ws/posture?sync=1
 * - 服务端 RTMW3D-x 实时分析并同步至 CompanionMonitor，触发主会话 VoxCPM2 温和语音提醒
 */

import { store } from './util.js';
import { createFramePacer } from './frame-pacer.js';

export const POSTURE_CAM_KEY = 'aixb-posture-cam-id';
const BUILTIN_RE = /facetime|built-?in|内置|integrated/i;
const NOT_FACING_RE = /desk\s*view|桌上视角|virtual|obs\b|高拍|展台|doc(ument)?/i;

/** 选对着人的摄像头：上次选的优先，其次内置前摄；拍作业的相机排在最后，正在拍作业的不用。 */
export function pickPostureCamera(devices, { savedId = '', deskId = '', deskActive = false } = {}) {
  const list = (devices || []).filter((d) => d && d.deviceId && !(deskActive && d.deviceId === deskId));
  const saved = list.find((d) => d.deviceId === savedId);
  if (saved) return saved;
  const score = (d) => (d.deviceId === deskId ? -20 : NOT_FACING_RE.test(d.label) ? -10 : BUILTIN_RE.test(d.label) ? 10 : 0);
  return list.reduce((best, d) => (!best || score(d) > score(best) ? d : best), null);
}

const CAPTURE_MAX_WIDTH = 480;
const JPEG_QUALITY = 0.6;
const TARGET_FPS = 10;

function wsUrl(path) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}${path}`;
}

export function createPostureCompanion({
  videoEl = null,
  onState = () => {},
  onError = () => {},
  isPaused = () => false,
  deskCamera = () => ({}),
  holdSeconds = 5,
} = {}) {
  const canCreate = typeof document !== 'undefined' && typeof document.createElement === 'function';
  const hiddenVideo = canCreate ? document.createElement('video') : null;
  if (hiddenVideo) {
    hiddenVideo.autoplay = true;
    hiddenVideo.playsInline = true;
    hiddenVideo.muted = true;
  }
  const captureCanvas = canCreate ? document.createElement('canvas') : null;
  const captureCtx = captureCanvas && typeof captureCanvas.getContext === 'function'
    ? captureCanvas.getContext('2d')
    : null;

  let stream = null;
  let ws = null;
  let timer = null;
  let running = false;
  let encoding = false;
  const pacer = createFramePacer({ fps: TARGET_FPS });
  let lastSentAt = 0;
  let calibrating = false;
  let calibrated = false;
  let lastMetrics = null;
  let idleSent = false;
  let starting = null;

  function emitState() {
    onState({ running, calibrating, calibrated, metrics: lastMetrics });
  }

  function scheduleNext() {
    if (!running) return;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    const intervalMs = Math.round(1000 / TARGET_FPS);
    const delay = Math.max(0, intervalMs - (performance.now() - lastSentAt));
    timer = window.setTimeout(captureAndSend, delay);
  }

  function captureAndSend() {
    timer = null;
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (isPaused() || document.hidden) {
      // 停止送帧时通知服务端，避免光效停在最后一帧的状态。
      if (!idleSent) {
        idleSent = true;
        ws.send(JSON.stringify({ type: 'idle' }));
      }
      timer = window.setTimeout(captureAndSend, 500);
      return;
    }
    idleSent = false;
    if (encoding || !pacer.canSend()) return;
    if (ws.bufferedAmount > 128 * 1024) {
      timer = window.setTimeout(captureAndSend, 50);
      return;
    }
    const v = videoEl || hiddenVideo;
    if (!v || !captureCanvas || !captureCtx) return;
    const vw = v.videoWidth;
    const vh = v.videoHeight;
    if (!vw || !vh) {
      timer = window.setTimeout(captureAndSend, 80);
      return;
    }

    const scale = Math.min(1, CAPTURE_MAX_WIDTH / vw);
    const cw = Math.max(160, Math.round(vw * scale));
    const ch = Math.max(120, Math.round(vh * scale));
    if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
      captureCanvas.width = cw;
      captureCanvas.height = ch;
    }
    captureCtx.drawImage(v, 0, 0, cw, ch);
    encoding = true;
    lastSentAt = performance.now();
    captureCanvas.toBlob(
      async (blob) => {
        const sock = ws;
        const buf = blob ? await blob.arrayBuffer().catch(() => null) : null;
        if (sock !== ws) return;
        encoding = false;
        if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
        if (buf) {
          ws.send(buf);
          pacer.sent();
        }
        if (pacer.canSend()) scheduleNext();
      },
      'image/jpeg',
      JPEG_QUALITY,
    );
  }

  function stop() {
    running = false;
    encoding = false;
    pacer.reset();
    calibrating = false;
    lastMetrics = null;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (ws) {
      try { ws.close(); } catch {}
      ws = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (videoEl) {
      videoEl.srcObject = null;
      videoEl.hidden = true;
    }
    if (hiddenVideo) hiddenVideo.srcObject = null;
    emitState();
  }

  /** 首次打开后才能读到设备名称，若不是合适的那台再换。 */
  async function chooseCamera(current) {
    let cams = [];
    try { cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput'); } catch { /* 沿用当前 */ }
    if (!cams.length) return current;
    const desk = deskCamera();
    const usedId = current.getVideoTracks()[0]?.getSettings?.().deviceId;
    const pick = pickPostureCamera(cams, { savedId: store.get(POSTURE_CAM_KEY) || '', deskId: desk.deviceId, deskActive: desk.active });
    if (pick && pick.deviceId === usedId) return current;
    current.getTracks().forEach((t) => t.stop());
    if (!pick) throw Object.assign(new Error('摄像头正在拍作业，坐姿识别需要另一台摄像头'), { name: 'NoPostureCamera' });
    return navigator.mediaDevices.getUserMedia({
      video: { deviceId: { exact: pick.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
  }

  /** auto：打开网站时自动启动，没有摄像头就不打扰。 */
  function start({ auto = false } = {}) {
    if (running) return Promise.resolve(true);
    if (!starting) starting = open(auto).finally(() => { starting = null; });
    return starting;
  }

  async function open(auto) {
    if (!navigator.mediaDevices?.getUserMedia) {
      if (!auto) onError('当前环境不支持前置摄像头（请通过 HTTPS 或 localhost 访问）');
      return false;
    }
    try {
      const chains = [
        { facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 } },
        { width: { ideal: 640 }, height: { ideal: 480 } },
        true,
      ];
      let opened = null;
      let lastErr = null;
      for (const video of chains) {
        try {
          opened = await navigator.mediaDevices.getUserMedia({ video, audio: false });
          break;
        } catch (e) {
          lastErr = e;
          if (e?.name === 'NotAllowedError' || e?.name === 'PermissionDeniedError') throw e;
        }
      }
      if (!opened) throw lastErr || new Error('开启坐姿监测失败');
      stream = await chooseCamera(opened);
      const v = videoEl || hiddenVideo;
      if (v) {
        v.srcObject = stream;
        if (videoEl) videoEl.hidden = false;
        await v.play();
      }
      await new Promise((resolve, reject) => {
        const sock = new WebSocket(wsUrl(`/ws/posture?sync=1&hold=${encodeURIComponent(holdSeconds)}`));
        ws = sock;
        let settled = false;
        sock.onopen = () => {
          if (!settled) { settled = true; resolve(); }
        };
        sock.onerror = () => {
          if (!settled) { settled = true; reject(new Error('无法连接坐姿检测服务')); }
        };
        sock.onclose = () => {
          if (running) stop();
        };
        sock.onmessage = (ev) => {
          let msg;
          try { msg = JSON.parse(ev.data); } catch { return; }
          if (msg.type === 'posture.ready') {
            if (!msg.available) {
              onError('后端坐姿模型未就绪');
              stop();
            }
            return;
          }
          if (msg.type === 'posture.error') {
            pacer.done();
            scheduleNext();
            return;
          }
          if (msg.type === 'posture.result') {
            pacer.done();
            calibrating = Boolean(msg.calibrating);
            calibrated = Boolean(msg.baseline?.calibrated);
            lastMetrics = msg.metrics || null;
            emitState();
            scheduleNext();
          }
        };
      });

      running = true;
      pacer.reset();
      encoding = false;
      lastSentAt = 0;
      emitState();
      captureAndSend();
      return true;
    } catch (err) {
      stop();
      const text = err?.name === 'NotAllowedError'
        ? '摄像头权限被拒绝，请在浏览器地址栏及 macOS 系统设置中允许访问'
        : err?.name === 'NotFoundError'
          ? '未检测到可用的摄像头'
          : err?.name === 'NotReadableError'
            ? '摄像头正被其他应用占用，请关闭占用程序后重试'
            : (err?.message || '开启坐姿监测失败');
      if (!(auto && (err?.name === 'NotFoundError' || err?.name === 'NoPostureCamera'))) onError(text);
      return false;
    }
  }

  function calibrate() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify({ type: 'calibrate', duration_s: 1.5 }));
    calibrating = true;
    emitState();
    return true;
  }

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('beforeunload', stop);
  }

  return {
    start,
    stop,
    toggle: () => (running ? (stop(), Promise.resolve(false)) : start()),
    calibrate,
    isRunning: () => running,
  };
}
