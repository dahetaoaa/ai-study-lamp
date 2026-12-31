// 浏览器端 USB 外接摄像头采集（适配 macOS Chrome / Safari / Edge）：
// - 支持枚举并优先自动选中外接 USB 摄像头（避开 Mac 内置 FaceTime / Continuity Camera）
// - 支持热插拔（devicechange）、macOS 设备 ID 轮换按名称回退、画面旋转（0°/90°/180°/270°）
// - 本地零延迟 <video> 预览，同时通过 /ws/camera 推流高清晰帧供后端自动稳帧识别与陪伴监测
// - 手动“抓拍”直接从 <video> 抽取全分辨率帧 POST 至 /api/camera/capture

import { S } from './store.js';
import { store } from './util.js';

const STORAGE_ID = 'aixb-usb-cam-id';
const STORAGE_LABEL = 'aixb-usb-cam-label';
const STORAGE_ROT = 'aixb-usb-cam-rot';

const STREAM_MAX_SIDE = 1920;
const STREAM_JPEG_QUALITY = 0.85;
const STREAM_TARGET_FPS = 5;
const SNAPSHOT_MAX_SIDE = 2560;
const SNAPSHOT_JPEG_QUALITY = 0.92;
const MAX_WS_BUFFERED = 512 * 1024;

const BUILTIN_OR_VIRTUAL_RE =
  /facetime|built-?in|内置|iphone|ipad|continuity|desk\s*view|桌上视角|virtual|obs\b|snap\s*camera|epoccam|camo|ndi|manycam|mmhmm/i;
const EXTERNAL_USB_RE =
  /usb|uvc|doc(ument)?|高拍|展台|logitech|brio|c9\d\d|elgato|ipevo|czur|成者|良田|汉王|海康|大华|ugreen|绿联|anker|insta360|webcam|hd\s*camera|capture/i;

export function usbCameraSupport() {
  if (typeof navigator === 'undefined') return 'unsupported';
  const loc = typeof location !== 'undefined' ? location : null;
  const host = loc?.hostname || '';
  const localHost = host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
  if (typeof window !== 'undefined' && window.isSecureContext === false && !localHost) {
    return 'insecure';
  }
  if (loc && loc.protocol === 'http:' && !localHost) {
    return 'insecure';
  }
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
    return 'unsupported';
  }
  return 'ok';
}

export function isBuiltinOrVirtualLabel(label) {
  return BUILTIN_OR_VIRTUAL_RE.test(String(label || ''));
}

export function cameraPriorityScore(label) {
  const text = String(label || '').trim();
  if (!text) return 0;
  if (BUILTIN_OR_VIRTUAL_RE.test(text)) return -10;
  if (EXTERNAL_USB_RE.test(text)) return 10;
  return 5;
}

export function pickPreferredCamera(devices, savedId = '', savedLabel = '') {
  const list = Array.isArray(devices) ? devices.filter((d) => d && d.deviceId) : [];
  if (!list.length) return null;
  if (savedId) {
    const byId = list.find((d) => d.deviceId === savedId);
    if (byId) return byId;
  }
  if (savedLabel) {
    const byLabel = list.find((d) => d.label && d.label === savedLabel);
    if (byLabel) return byLabel;
  }
  let best = list[0];
  let bestScore = cameraPriorityScore(best.label);
  for (let i = 1; i < list.length; i++) {
    const score = cameraPriorityScore(list[i].label);
    if (score > bestScore) {
      best = list[i];
      bestScore = score;
    }
  }
  return best;
}

export function normalizeRotation(deg) {
  const n = Number(deg) || 0;
  const mod = ((Math.round(n / 90) * 90) % 360 + 360) % 360;
  return mod;
}

export function fitRotatedVideoStyle(containerW, containerH, videoW, videoH, rotation) {
  const rot = normalizeRotation(rotation);
  if (rot === 0 || rot === 180) {
    return {
      left: '0',
      top: '0',
      width: '100%',
      height: '100%',
      transform: rot === 180 ? 'rotate(180deg)' : '',
      objectFit: 'contain',
    };
  }
  if (!containerW || !containerH || !videoW || !videoH) {
    return {
      left: '50%',
      top: '50%',
      width: '100%',
      height: '100%',
      transform: `translate(-50%, -50%) rotate(${rot}deg)`,
      objectFit: 'contain',
    };
  }
  // 旋转 90°/270° 后视觉宽高互换，按容器缩放保证整张纸完整可见、无裁切。
  const scale = Math.min(containerW / videoH, containerH / videoW);
  const w = Math.max(1, Math.round(videoW * scale));
  const h = Math.max(1, Math.round(videoH * scale));
  return {
    left: '50%',
    top: '50%',
    width: `${w}px`,
    height: `${h}px`,
    transform: `translate(-50%, -50%) rotate(${rot}deg)`,
    objectFit: 'fill',
  };
}

export function formatCameraError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return '摄像头权限被拒绝，请在浏览器地址栏及 macOS「系统设置 → 隐私与安全性 → 摄像头」中允许访问';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return '未检测到可用摄像头，请确认 USB 摄像头已插稳并重试';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return '摄像头正被其他应用占用或驱动异常，请关闭占用程序（如 Zoom/微信/Photo Booth）后重试';
  }
  if (name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError') {
    return '当前摄像头不支持请求的分辨率参数，请切换设备后重试';
  }
  if (name === 'AbortError') {
    return '摄像头初始化被中断，请重新插拔 USB 摄像头后重试';
  }
  return err?.message || '打开 USB 摄像头失败';
}

function wsUrl(path) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}${path}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function buildConstraintChain(deviceId) {
  if (deviceId) {
    return [
      { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 15, max: 30 } },
      { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
      { deviceId: { ideal: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
      { deviceId: { ideal: deviceId } },
      true,
    ];
  }
  return [
    { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 15, max: 30 } },
    { width: { ideal: 1280 }, height: { ideal: 720 } },
    true,
  ];
}

async function openMediaStream(deviceId) {
  const chain = buildConstraintChain(deviceId);
  let lastErr = null;
  for (const video of chain) {
    try {
      return await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (err) {
      lastErr = err;
      const name = err?.name || '';
      // 权限拒绝或明确无设备时不再无意义降级重试。
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
        throw err;
      }
      if (name === 'NotFoundError' && !deviceId) {
        throw err;
      }
    }
  }
  throw lastErr || new Error('无法打开摄像头');
}

export function createUsbCamera(app) {
  const canCreate = typeof document !== 'undefined' && typeof document.createElement === 'function';
  const hiddenVideo = canCreate ? document.createElement('video') : null;
  if (hiddenVideo) {
    hiddenVideo.autoplay = true;
    hiddenVideo.playsInline = true;
    hiddenVideo.muted = true;
  }
  const canvas = canCreate ? document.createElement('canvas') : null;
  const ctx = canvas && typeof canvas.getContext === 'function' ? canvas.getContext('2d') : null;

  let active = false;
  let starting = false;
  let capturing = false;
  let stream = null;
  let ws = null;
  let wsState = 'idle';
  let wsRetryTimer = null;
  let wsRetryMs = 600;
  let sendTimer = null;
  let encoding = false;
  let inFlight = 0;
  let lastSentAt = 0;
  let devices = [];
  let deviceId = store.get(STORAGE_ID) || '';
  let deviceLabel = store.get(STORAGE_LABEL) || '';
  let rotation = normalizeRotation(store.get(STORAGE_ROT) || 0);
  let resolution = { width: 0, height: 0 };
  let error = '';
  let generation = 0;

  const listeners = new Set();
  const attached = new Map(); // videoEl -> containerEl

  function snapshot() {
    return {
      active,
      starting,
      capturing,
      devices: devices.slice(),
      deviceId,
      deviceLabel,
      rotation,
      resolution: { ...resolution },
      error,
      wsState,
    };
  }

  function emit() {
    const st = snapshot();
    for (const fn of listeners) {
      try {
        fn(st);
      } catch {
        /* 单个订阅方异常不影响其他视图 */
      }
    }
  }

  function applyVideoLayout(videoEl, containerEl) {
    if (!videoEl || !videoEl.style) return;
    const cw = containerEl?.clientWidth || videoEl.parentElement?.clientWidth || 0;
    const ch = containerEl?.clientHeight || videoEl.parentElement?.clientHeight || 0;
    const vw = videoEl.videoWidth || resolution.width || 0;
    const vh = videoEl.videoHeight || resolution.height || 0;
    const st = fitRotatedVideoStyle(cw, ch, vw, vh, rotation);
    videoEl.style.left = st.left;
    videoEl.style.top = st.top;
    videoEl.style.width = st.width;
    videoEl.style.height = st.height;
    videoEl.style.transform = st.transform;
    videoEl.style.objectFit = st.objectFit;
  }

  function syncAttachedVideos() {
    for (const [videoEl, containerEl] of attached.entries()) {
      if (active && stream) {
        if (videoEl.srcObject !== stream) {
          videoEl.autoplay = true;
          videoEl.playsInline = true;
          videoEl.muted = true;
          videoEl.srcObject = stream;
          const p = videoEl.play?.();
          if (p && typeof p.catch === 'function') p.catch(() => {});
        }
        applyVideoLayout(videoEl, containerEl);
      } else if (videoEl.srcObject) {
        videoEl.srcObject = null;
      }
    }
  }

  async function refreshDevices() {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) return [];
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all
        .filter((d) => d.kind === 'videoinput')
        .map((d, idx) => ({
          deviceId: d.deviceId || '',
          label: d.label || `摄像头 ${idx + 1}`,
          groupId: d.groupId || '',
        }));
      devices = cams;
      if (stream) {
        const track = stream.getVideoTracks()[0];
        const settings = track?.getSettings?.() || {};
        if (settings.deviceId) deviceId = settings.deviceId;
        const matched = cams.find((c) => c.deviceId && c.deviceId === deviceId);
        if (matched?.label) {
          deviceLabel = matched.label;
          store.set(STORAGE_LABEL, deviceLabel);
        } else if (track?.label) {
          deviceLabel = track.label;
          store.set(STORAGE_LABEL, deviceLabel);
        }
      }
      emit();
      return cams;
    } catch {
      return devices;
    }
  }

  function closeWs() {
    if (wsRetryTimer) {
      clearTimeout(wsRetryTimer);
      wsRetryTimer = null;
    }
    if (sendTimer) {
      clearTimeout(sendTimer);
      sendTimer = null;
    }
    inFlight = 0;
    encoding = false;
    if (ws) {
      const sock = ws;
      ws = null;
      sock.onopen = sock.onmessage = sock.onerror = sock.onclose = null;
      try {
        sock.close();
      } catch {
        /* ignore */
      }
    }
    wsState = 'idle';
  }

  function stopTracksOnly() {
    if (stream) {
      for (const track of stream.getTracks()) {
        try {
          track.onended = null;
          track.stop();
        } catch {
          /* ignore */
        }
      }
      stream = null;
    }
    if (hiddenVideo) hiddenVideo.srcObject = null;
    for (const videoEl of attached.keys()) {
      videoEl.srcObject = null;
    }
  }

  function drawFrameToBlob(maxSide, quality) {
    return new Promise((resolve) => {
      if (!active || !hiddenVideo || !canvas || !ctx) {
        resolve(null);
        return;
      }
      const vw = hiddenVideo.videoWidth;
      const vh = hiddenVideo.videoHeight;
      if (!vw || !vh) {
        resolve(null);
        return;
      }
      const swapped = rotation === 90 || rotation === 270;
      const outW0 = swapped ? vh : vw;
      const outH0 = swapped ? vw : vh;
      const scale = Math.min(1, maxSide / Math.max(outW0, outH0));
      const outW = Math.max(2, Math.round(outW0 * scale));
      const outH = Math.max(2, Math.round(outH0 * scale));
      if (canvas.width !== outW || canvas.height !== outH) {
        canvas.width = outW;
        canvas.height = outH;
      }
      ctx.save();
      ctx.clearRect(0, 0, outW, outH);
      ctx.translate(outW / 2, outH / 2);
      if (rotation) ctx.rotate((rotation * Math.PI) / 180);
      const drawW = swapped ? outH : outW;
      const drawH = swapped ? outW : outH;
      ctx.drawImage(hiddenVideo, -drawW / 2, -drawH / 2, drawW, drawH);
      ctx.restore();
      canvas.toBlob((blob) => resolve(blob), 'image/jpeg', quality);
    });
  }

  function scheduleNextFrame() {
    if (!active || S.mock) return;
    if (sendTimer) {
      clearTimeout(sendTimer);
      sendTimer = null;
    }
    const interval = Math.round(1000 / STREAM_TARGET_FPS);
    const delay = Math.max(0, interval - (performance.now() - lastSentAt));
    sendTimer = setTimeout(pushFrame, delay);
  }

  async function pushFrame() {
    sendTimer = null;
    if (!active || S.mock || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (typeof document !== 'undefined' && document.hidden) {
      sendTimer = setTimeout(pushFrame, 500);
      return;
    }
    if (encoding || inFlight >= 1) return;
    if (ws.bufferedAmount > MAX_WS_BUFFERED) {
      sendTimer = setTimeout(pushFrame, 80);
      return;
    }
    if (!hiddenVideo || !hiddenVideo.videoWidth || !hiddenVideo.videoHeight) {
      sendTimer = setTimeout(pushFrame, 80);
      return;
    }
    encoding = true;
    lastSentAt = performance.now();
    const blob = await drawFrameToBlob(STREAM_MAX_SIDE, STREAM_JPEG_QUALITY);
    encoding = false;
    if (!blob || !active || !ws || ws.readyState !== WebSocket.OPEN) {
      if (active) scheduleNextFrame();
      return;
    }
    inFlight += 1;
    try {
      const buf = await blob.arrayBuffer();
      if (active && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(buf);
      } else {
        inFlight = Math.max(0, inFlight - 1);
      }
    } catch {
      inFlight = Math.max(0, inFlight - 1);
      if (active) scheduleNextFrame();
    }
  }

  function connectWs(gen) {
    if (!active || S.mock || gen !== generation) return;
    closeWs();
    wsState = 'connecting';
    emit();
    const sock = new WebSocket(wsUrl('/ws/camera'));
    ws = sock;
    sock.onopen = () => {
      if (gen !== generation || !active) {
        sock.close();
        return;
      }
      wsState = 'open';
      wsRetryMs = 600;
      inFlight = 0;
      encoding = false;
      emit();
      pushFrame();
    };
    sock.onmessage = (ev) => {
      if (gen !== generation) return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.type === 'camera.ack' || msg.type === 'camera.error') {
        inFlight = Math.max(0, inFlight - 1);
        scheduleNextFrame();
      } else if (msg.type === 'camera.superseded') {
        error = '另一个页面已接管摄像头推流';
        app.toast?.(error, 'alert');
        stop({ keepError: true });
      }
    };
    sock.onerror = () => {
      /* onclose 负责重连 */
    };
    sock.onclose = () => {
      if (ws === sock) ws = null;
      inFlight = 0;
      encoding = false;
      if (!active || gen !== generation) return;
      wsState = 'reconnecting';
      emit();
      const wait = wsRetryMs;
      wsRetryMs = Math.min(5000, Math.round(wsRetryMs * 1.6));
      wsRetryTimer = setTimeout(() => connectWs(gen), wait);
    };
  }

  async function waitVideoReady(video) {
    if (!video) return;
    if (video.videoWidth > 0 && video.videoHeight > 0) return;
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        video.removeEventListener('loadedmetadata', finish);
        video.removeEventListener('playing', finish);
        resolve();
      };
      video.addEventListener('loadedmetadata', finish, { once: true });
      video.addEventListener('playing', finish, { once: true });
      setTimeout(finish, 1800);
    });
  }

  async function start(requestedDeviceId = '', { autoSwitchExternal = true } = {}) {
    const sup = usbCameraSupport();
    if (sup !== 'ok') {
      error =
        sup === 'insecure'
          ? 'Mac 浏览器调用 USB 摄像头需要 HTTPS（或 localhost）访问'
          : '当前浏览器不支持 USB 摄像头采集接口';
      app.toast?.(error, 'alert');
      emit();
      return false;
    }

    const gen = ++generation;
    const hadStream = !!stream;
    starting = true;
    error = '';
    emit();

    closeWs();
    stopTracksOnly();
    // macOS AVFoundation/UVC 切换设备时等待短暂停顿，避免旧会话未完全释放导致 NotReadableError。
    if (hadStream) await sleep(80);
    if (gen !== generation) return false;

    try {
      const preList = await refreshDevices();
      const explicit = Boolean(requestedDeviceId);
      const savedId = store.get(STORAGE_ID) || '';
      const savedLabel = store.get(STORAGE_LABEL) || '';
      const preferred = explicit
        ? { deviceId: requestedDeviceId }
        : pickPreferredCamera(preList, savedId, savedLabel);
      let targetId = preferred?.deviceId || '';

      let opened = await openMediaStream(targetId);
      if (gen !== generation) {
        opened.getTracks().forEach((t) => t.stop());
        return false;
      }

      stream = opened;
      const postList = await refreshDevices();

      // 首次授权前 macOS 会隐藏设备名；授权后若打开的是内置 FaceTime 但检测到外接 USB 摄像头，自动切过去。
      if (!explicit && autoSwitchExternal && !savedId && !savedLabel && postList.length > 1) {
        const activeTrack = stream.getVideoTracks()[0];
        const activeLabel = activeTrack?.label || '';
        const activeId = activeTrack?.getSettings?.().deviceId || '';
        const better = pickPreferredCamera(postList, '', '');
        if (
          better &&
          better.deviceId &&
          better.deviceId !== activeId &&
          isBuiltinOrVirtualLabel(activeLabel) &&
          !isBuiltinOrVirtualLabel(better.label)
        ) {
          stopTracksOnly();
          await sleep(80);
          if (gen !== generation) return false;
          stream = await openMediaStream(better.deviceId);
          if (gen !== generation) {
            stream.getTracks().forEach((t) => t.stop());
            stream = null;
            return false;
          }
          await refreshDevices();
        }
      }

      const track = stream.getVideoTracks()[0];
      const settings = track?.getSettings?.() || {};
      deviceId = settings.deviceId || targetId || '';
      deviceLabel = track?.label || devices.find((d) => d.deviceId === deviceId)?.label || 'USB 摄像头';
      if (deviceId) store.set(STORAGE_ID, deviceId);
      if (deviceLabel) store.set(STORAGE_LABEL, deviceLabel);

      if (track) {
        track.onended = () => {
          if (gen !== generation || !active) return;
          error = 'USB 摄像头已断开连接，请检查线缆后重新开启';
          app.toast?.(error, 'alert');
          stop({ keepError: true });
        };
      }

      if (hiddenVideo) {
        hiddenVideo.srcObject = stream;
        await hiddenVideo.play();
        await waitVideoReady(hiddenVideo);
        resolution = {
          width: hiddenVideo.videoWidth || settings.width || 0,
          height: hiddenVideo.videoHeight || settings.height || 0,
        };
      } else {
        resolution = { width: settings.width || 0, height: settings.height || 0 };
      }

      active = true;
      starting = false;
      error = '';
      syncAttachedVideos();
      emit();
      connectWs(gen);
      const resTxt = resolution.width && resolution.height ? ` (${resolution.width}×${resolution.height})` : '';
      app.toast?.(`已启用 ${deviceLabel}${resTxt}`);
      return true;
    } catch (err) {
      if (gen !== generation) return false;
      stopTracksOnly();
      closeWs();
      active = false;
      starting = false;
      error = formatCameraError(err);
      app.toast?.(error, 'alert');
      emit();
      return false;
    }
  }

  function stop({ keepError = false } = {}) {
    generation += 1;
    const wasActive = active;
    active = false;
    starting = false;
    capturing = false;
    if (!keepError) error = '';
    resolution = { width: 0, height: 0 };
    closeWs();
    stopTracksOnly();
    syncAttachedVideos();
    emit();
    if (wasActive && !keepError) app.toast?.('已关闭 USB 摄像头');
  }

  async function toggle() {
    if (active || starting) {
      stop();
      return false;
    }
    return start();
  }

  async function selectDevice(nextId) {
    if (!nextId) return false;
    deviceId = nextId;
    const found = devices.find((d) => d.deviceId === nextId);
    if (found?.label) {
      deviceLabel = found.label;
      store.set(STORAGE_LABEL, deviceLabel);
    }
    store.set(STORAGE_ID, nextId);
    if (active) {
      return start(nextId, { autoSwitchExternal: false });
    }
    emit();
    return true;
  }

  function rotate() {
    rotation = normalizeRotation(rotation + 90);
    store.set(STORAGE_ROT, String(rotation));
    syncAttachedVideos();
    emit();
    return rotation;
  }

  async function captureNow({ target = 'homework', grade = true } = {}) {
    if (!active) return false;
    if (capturing) return false;
    if (S.mock) {
      app.send?.({ type: target === 'notes' ? 'notes.capture' : 'camera.capture', grade });
      return true;
    }
    capturing = true;
    emit();
    try {
      const blob = await drawFrameToBlob(SNAPSHOT_MAX_SIDE, SNAPSHOT_JPEG_QUALITY);
      if (!blob) throw new Error('摄像头画面尚未就绪，请稍候重试');
      const fd = new FormData();
      fd.append('file', blob, 'usb-capture.jpg');
      fd.append('target', target);
      fd.append('grade', grade ? 'true' : 'false');
      const r = await fetch('api/camera/capture', { method: 'POST', body: fd });
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(body.detail || '抓拍识别失败');
      }
      return true;
    } catch (err) {
      app.toast?.(err?.message || '抓拍识别失败', 'alert');
      return false;
    } finally {
      capturing = false;
      emit();
    }
  }

  function attachVideo(videoEl, containerEl = null) {
    if (!videoEl) return;
    attached.set(videoEl, containerEl || videoEl.parentElement || null);
    if (active && stream) {
      if (videoEl.srcObject !== stream) {
        videoEl.autoplay = true;
        videoEl.playsInline = true;
        videoEl.muted = true;
        videoEl.srcObject = stream;
        const p = videoEl.play?.();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
      applyVideoLayout(videoEl, attached.get(videoEl));
    }
  }

  function detachVideo(videoEl) {
    if (!videoEl) return;
    attached.delete(videoEl);
    if (videoEl.srcObject) videoEl.srcObject = null;
  }

  function relayout() {
    for (const [videoEl, containerEl] of attached.entries()) {
      applyVideoLayout(videoEl, containerEl);
    }
  }

  function onChange(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  // 监听 macOS USB 热插拔与页面切回前台
  if (typeof navigator !== 'undefined' && navigator.mediaDevices?.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', () => {
      refreshDevices();
    });
  }
  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && active && ws && ws.readyState === WebSocket.OPEN && !sendTimer) {
        pushFrame();
      }
    });
  }
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('beforeunload', () => stop({ keepError: true }));
  }

  return {
    start,
    stop,
    toggle,
    selectDevice,
    rotate,
    refreshDevices,
    captureNow,
    attachVideo,
    detachVideo,
    relayout,
    onChange,
    state: snapshot,
    isActive: () => active,
    isBusy: () => starting || capturing,
    getStream: () => stream,
    getRotation: () => rotation,
    getError: () => error,
  };
}
