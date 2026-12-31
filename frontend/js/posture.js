/**
 * 上半身坐姿检测独立测试页控制器：
 * - 浏览器 getUserMedia 调用前置摄像头（支持切换设备与镜像）
 * - WebSocket 二进制 JPEG 帧流发送至后端 /ws/posture（背压控制，不堆积延迟）
 * - Canvas 实时绘制上半身骨架、双肩线与面部锚点
 * - 支持一键标准坐姿校准、动态阈值调节、提醒音与本地图片测试
 */

import { createPostureGlow } from "./posture-glow.js";
import { POSTURE_CAM_KEY } from "./posture-companion.js";
import { store } from "./util.js";
import { createFramePacer } from "./frame-pacer.js";

const $ = (id) => document.getElementById(id);
const POPUP_AFTER_S = 5; // 连续不正多久弹窗，与“持续确认”阈值无关
const glow = createPostureGlow();

const videoEl = $("camVideo");
const stillImgEl = $("stillImg");
const canvasEl = $("overlayCanvas");
const ctx = canvasEl.getContext("2d");

const cameraSelect = $("cameraSelect");
const toggleCamBtn = $("toggleCamBtn");
const emptyStartBtn = $("emptyStartBtn");
const calibrateBtn = $("calibrateBtn");
const clearBaseBtn = $("clearBaseBtn");
const uploadBtn = $("uploadBtn");
const uploadInput = $("uploadInput");
const resetBtn = $("resetBtn");

const emptyPrompt = $("emptyPrompt");
const errorText = $("errorText");
const statusBadge = $("statusBadge");
const badgeText = $("badgeText");
const perfTag = $("perfTag");
const engineTag = $("engineTag");

const skeletonToggle = $("skeletonToggle");
const mirrorToggle = $("mirrorToggle");
const soundToggle = $("soundToggle");
const fpsSelect = $("fpsSelect");

const bigStatus = $("bigStatus");
const issueList = $("issueList");
const calibBarWrap = $("calibBarWrap");
const calibBarFill = $("calibBarFill");
const baselineRow = $("baselineRow");

const mPitch = $("mPitch");
const mDist = $("mDist");
const mRoll = $("mRoll");
const mShoulder = $("mShoulder");
const mForwardZ = $("mForwardZ");
const mNeck = $("mNeck");

const statGood = $("statGood");
const statBad = $("statBad");
const statAlerts = $("statAlerts");
const eventList = $("eventList");

const sliders = {
  head_down_pitch_deg: { el: $("slPitch"), out: $("valPitch"), fmt: (v) => `${v}°` },
  too_close_cm: { el: $("slDist"), out: $("valDist"), fmt: (v) => `${v} cm` },
  head_tilt_deg: { el: $("slRoll"), out: $("valRoll"), fmt: (v) => `${v}°` },
  shoulder_tilt_deg: { el: $("slShoulder"), out: $("valShoulder"), fmt: (v) => `${v}°` },
  hold_seconds: { el: $("slHold"), out: $("valHold"), fmt: (v) => `${Number(v).toFixed(1)} s` },
};

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let stream = null;
let ws = null;
let sendTimer = null;
let encoding = false;
let lastSentAt = 0;
let running = false;
let latestResult = null;
let frameTimes = [];
let lastAlertCount = 0;
let lastBeepAt = 0;
let audioCtx = null;
let stillMode = false;

let targetFps = Number(fpsSelect?.value || 20);
const pacer = createFramePacer({ fps: targetFps });
const CAPTURE_MAX_WIDTH = 480;
const JPEG_QUALITY = 0.60;

function formatEngineTag(engine) {
  if (!engine) return "—";
  const model = (engine.pose_model || "").replace(/\.(task|onnx)$/i, "");
  const dev = (engine.device || "cpu").toUpperCase();
  return `${model} · ${dev}`;
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function showError(html) {
  errorText.innerHTML = html;
  errorText.hidden = false;
}

function clearError() {
  errorText.hidden = true;
  errorText.textContent = "";
}

function applyMirror() {
  const mirrored = mirrorToggle.checked && !stillMode;
  videoEl.classList.toggle("mirrored", mirrored);
  stillImgEl.classList.toggle("mirrored", false);
  if (latestResult) drawOverlay(latestResult);
}

function playAlertBeep() {
  if (!soundToggle.checked) return;
  const now = performance.now();
  if (now - lastBeepAt < 6000) return;
  lastBeepAt = now;
  try {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    const t0 = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(520, t0);
    osc.frequency.exponentialRampToValueAtTime(420, t0 + 0.18);
    gain.gain.setValueAtTime(0.001, t0);
    gain.gain.exponentialRampToValueAtTime(0.09, t0 + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.24);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(t0);
    osc.stop(t0 + 0.25);
  } catch {
    // 浏览器音频策略未解锁时静默跳过
  }
}

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

function sendControl(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function pushAllThresholds() {
  const thresholds = {};
  for (const [k, item] of Object.entries(sliders)) {
    thresholds[k] = Number(item.el.value);
  }
  sendControl({ type: "set_thresholds", thresholds });
}

function syncSliders(thresholds) {
  if (!thresholds) return;
  for (const [k, item] of Object.entries(sliders)) {
    if (typeof thresholds[k] === "number") {
      item.el.value = String(thresholds[k]);
      item.out.textContent = item.fmt(thresholds[k]);
    }
  }
}

async function refreshCameraList() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    if (cams.length <= 1) {
      cameraSelect.hidden = true;
      return;
    }
    const currentId = stream?.getVideoTracks()?.[0]?.getSettings?.().deviceId || cameraSelect.value;
    cameraSelect.innerHTML = "";
    cams.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `摄像头 ${idx + 1}`;
      if (d.deviceId === currentId) opt.selected = true;
      cameraSelect.appendChild(opt);
    });
    cameraSelect.hidden = false;
  } catch {
    // 忽略设备枚举异常
  }
}

function openWebSocket() {
  return new Promise((resolve, reject) => {
    if (ws) {
      try {
        ws.close();
      } catch {
        // ignore
      }
      ws = null;
    }
    const sock = new WebSocket(wsUrl("/ws/posture"));
    ws = sock;
    let settled = false;

    sock.onopen = () => {
      if (!settled) {
        settled = true;
        resolve(sock);
      }
    };
    sock.onerror = () => {
      if (!settled) {
        settled = true;
        reject(new Error("无法连接后端坐姿检测服务"));
      }
    };
    sock.onclose = () => {
      if (sock !== ws) return;
      pacer.reset();
      encoding = false;
      if (running) {
        statusBadge.dataset.state = "warning";
        badgeText.textContent = "连接已断开";
      }
    };
    sock.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.type === "posture.ready") {
        if (msg.engine) {
          engineTag.textContent = formatEngineTag(msg.engine);
        }
        if (msg.thresholds) syncSliders(msg.thresholds);
        if (!msg.available) {
          showError("后端坐姿模型未就绪");
        }
        pushAllThresholds();
        return;
      }
      if (msg.type === "posture.error") {
        pacer.done();
        showError(msg.message || "检测异常");
        scheduleNextCapture();
        return;
      }
      if (msg.type === "posture.ack") {
        if (msg.action === "clear_baseline") {
          clearBaseBtn.hidden = true;
          baselineRow.hidden = true;
        }
        return;
      }
      if (msg.type === "posture.result") {
        pacer.done();
        handleResult(msg);
        scheduleNextCapture();
      }
    };
  });
}

function scheduleNextCapture() {
  if (!running) return;
  if (sendTimer) {
    clearTimeout(sendTimer);
    sendTimer = null;
  }
  const intervalMs = Math.max(25, Math.round(1000 / Math.max(1, targetFps)));
  const elapsed = performance.now() - lastSentAt;
  const delay = Math.max(0, intervalMs - elapsed);
  sendTimer = window.setTimeout(captureAndSend, delay);
}

function captureAndSend() {
  sendTimer = null;
  if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (encoding || !pacer.canSend()) return;
  // 防止 WS 浏览器发送缓冲区积压导致延迟雪崩
  if (ws.bufferedAmount > 128 * 1024) {
    sendTimer = window.setTimeout(captureAndSend, 30);
    return;
  }
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) {
    sendTimer = window.setTimeout(captureAndSend, 50);
    return;
  }

  const scale = Math.min(1, CAPTURE_MAX_WIDTH / vw);
  const cw = Math.max(160, Math.round(vw * scale));
  const ch = Math.max(120, Math.round(vh * scale));
  if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
    captureCanvas.width = cw;
    captureCanvas.height = ch;
  }
  captureCtx.drawImage(videoEl, 0, 0, cw, ch);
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
      if (pacer.canSend()) scheduleNextCapture();
    },
    "image/jpeg",
    JPEG_QUALITY,
  );
}

async function startCamera(deviceId = "") {
  clearError();
  stillMode = false;
  stillImgEl.hidden = true;
  videoEl.hidden = false;

  if (!navigator.mediaDevices?.getUserMedia) {
    const httpsHint =
      location.protocol === "http:" && !["localhost", "127.0.0.1"].includes(location.hostname)
        ? `当前为 HTTP 连接，浏览器禁止调用摄像头，请改用 <a href="https://${location.host}${location.pathname}">HTTPS 访问</a>。`
        : "当前浏览器不支持摄像头接口。";
    showError(httpsHint);
    return;
  }

  stopCamera({ keepError: false });

  try {
    const constraintsList = deviceId
      ? [
          { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 960 } },
          { deviceId: { ideal: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
          { deviceId: { ideal: deviceId } },
          true,
        ]
      : [
          { facingMode: { ideal: "user" }, width: { ideal: 1280 }, height: { ideal: 960 } },
          { width: { ideal: 1280 }, height: { ideal: 720 } },
          true,
        ];
    let opened = null;
    let lastErr = null;
    for (const videoConstraint of constraintsList) {
      try {
        opened = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
        break;
      } catch (e) {
        lastErr = e;
        if (e?.name === "NotAllowedError" || e?.name === "PermissionDeniedError" || e?.name === "SecurityError") {
          throw e;
        }
      }
    }
    if (!opened) throw lastErr || new Error("启动摄像头失败");
    stream = opened;
    videoEl.playsInline = true;
    videoEl.muted = true;
    videoEl.srcObject = stream;
    await videoEl.play();
    applyMirror();
    await refreshCameraList();

    await openWebSocket();

    running = true;
    pacer.reset();
    encoding = false;
    lastSentAt = 0;
    frameTimes = [];
    lastAlertCount = 0;
    emptyPrompt.hidden = true;
    statusBadge.hidden = false;
    perfTag.hidden = false;
    calibrateBtn.disabled = false;
    toggleCamBtn.textContent = "停止检测";
    bigStatus.textContent = "检测中";
    bigStatus.dataset.state = "idle";

    captureAndSend();
  } catch (err) {
    stopCamera({ keepError: true });
    const msg =
      err?.name === "NotAllowedError"
        ? "摄像头权限被拒绝，请在浏览器地址栏及 macOS 系统设置中允许访问摄像头。"
        : err?.name === "NotFoundError"
          ? "未找到可用的摄像头设备，请检查 USB 连接。"
          : err?.name === "NotReadableError"
            ? "摄像头正被其他应用占用，请关闭占用程序后重试。"
            : err?.message || "启动摄像头失败";
    showError(msg);
  }
}

function stopCamera({ keepError = false } = {}) {
  running = false;
  pacer.reset();
  encoding = false;
  if (sendTimer) {
    clearTimeout(sendTimer);
    sendTimer = null;
  }
  if (ws) {
    try {
      ws.close();
    } catch {
      // ignore
    }
    ws = null;
  }
  glow.update({ level: "off", label: "" });
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  videoEl.srcObject = null;
  calibrateBtn.disabled = true;
  toggleCamBtn.textContent = "开启摄像头";
  if (!stillMode) {
    emptyPrompt.hidden = false;
    statusBadge.hidden = true;
    perfTag.hidden = true;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    if (!keepError) clearError();
  }
}

function syncCanvasSize() {
  const rect = canvasEl.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvasEl.width !== w || canvasEl.height !== h) {
    canvasEl.width = w;
    canvasEl.height = h;
  }
}

function mapPointToCanvas(nx, ny, mirrored) {
  // 计算 object-fit: cover 下的精确裁切偏移，使骨架与视频严丝合缝对齐
  const cw = canvasEl.width;
  const ch = canvasEl.height;
  const srcW = stillMode ? stillImgEl.naturalWidth : videoEl.videoWidth;
  const srcH = stillMode ? stillImgEl.naturalHeight : videoEl.videoHeight;
  const pxNorm = mirrored ? 1 - nx : nx;
  if (!srcW || !srcH) return [pxNorm * cw, ny * ch];

  const srcRatio = srcW / srcH;
  const boxRatio = cw / ch;
  let drawW = cw;
  let drawH = ch;
  let offX = 0;
  let offY = 0;
  if (srcRatio > boxRatio) {
    drawH = ch;
    drawW = ch * srcRatio;
    offX = (cw - drawW) / 2;
  } else {
    drawW = cw;
    drawH = cw / srcRatio;
    offY = (ch - drawH) / 2;
  }
  return [offX + pxNorm * drawW, offY + ny * drawH];
}

function drawOverlay(res) {
  syncCanvasSize();
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  if (!skeletonToggle.checked || !res?.person_present) return;

  const mirrored = mirrorToggle.checked && !stillMode;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const points = res.skeleton?.points || {};
  const edges = res.skeleton?.edges || [];
  const anchors = res.skeleton?.face_anchors || {};

  const color =
    res.status === "alert"
      ? "#CF7D74"
      : res.status === "warning" || res.status === "calibrating"
        ? "#CDAE74"
        : "#86B297";

  // 1. 绘制上半身骨架连线
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineWidth = 2.5 * dpr;
  ctx.strokeStyle = color;
  for (const [a, b] of edges) {
    const pa = points[a];
    const pb = points[b];
    if (!pa || !pb) continue;
    const [x1, y1] = mapPointToCanvas(pa[0], pa[1], mirrored);
    const [x2, y2] = mapPointToCanvas(pb[0], pb[1], mirrored);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // 2. 绘制双肩水平参考虚线（直观观察高低肩）
  if (points.left_shoulder && points.right_shoulder) {
    const [lx, ly] = mapPointToCanvas(points.left_shoulder[0], points.left_shoulder[1], mirrored);
    const [rx, ry] = mapPointToCanvas(points.right_shoulder[0], points.right_shoulder[1], mirrored);
    const midY = (ly + ry) / 2;
    ctx.save();
    ctx.setLineDash([6 * dpr, 6 * dpr]);
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath();
    ctx.moveTo(Math.min(lx, rx) - 18 * dpr, midY);
    ctx.lineTo(Math.max(lx, rx) + 18 * dpr, midY);
    ctx.stroke();
    ctx.restore();
  }

  // 3. 绘制面部中轴与虹膜连线（直观观察低头、歪头、眼距）
  if (anchors.left_iris && anchors.right_iris) {
    const [lx, ly] = mapPointToCanvas(anchors.left_iris[0], anchors.left_iris[1], mirrored);
    const [rx, ry] = mapPointToCanvas(anchors.right_iris[0], anchors.right_iris[1], mirrored);
    ctx.strokeStyle = "rgba(255,255,255,0.88)";
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(rx, ry);
    ctx.stroke();
  }
  if (anchors.forehead && anchors.chin) {
    const [fx, fy] = mapPointToCanvas(anchors.forehead[0], anchors.forehead[1], mirrored);
    const [cx, cy] = mapPointToCanvas(anchors.chin[0], anchors.chin[1], mirrored);
    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(fx, fy);
    ctx.lineTo(cx, cy);
    ctx.stroke();
  }

  // 4. 绘制上半身关键点圆点
  for (const pt of Object.values(points)) {
    const [x, y] = mapPointToCanvas(pt[0], pt[1], mirrored);
    ctx.beginPath();
    ctx.arc(x, y, 4.2 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.restore();
}

function handleResult(res) {
  latestResult = res;

  // 计算实时吞吐 fps
  const now = performance.now();
  frameTimes.push(now);
  while (frameTimes.length > 0 && now - frameTimes[0] > 2000) frameTimes.shift();
  const fps = frameTimes.length >= 2 ? ((frameTimes.length - 1) / ((now - frameTimes[0]) / 1000)).toFixed(1) : "—";
  perfTag.textContent = stillMode ? `${res.inference_ms} ms` : `推理 ${res.inference_ms} ms · 往返 ${Math.round(pacer.latencyMs() || 0)} ms · ${fps} fps`;

  // 状态标题与视频角标
  const state = res.status || "idle";
  bigStatus.dataset.state = state;
  statusBadge.dataset.state = state;

  const activeLabels = (res.active_issues || []).map((x) => x.label);
  const instantLabels = (res.instant_issues || []).map((x) => x.label);

  if (state === "calibrating") {
    const pct = Math.round((res.calibration_progress || 0) * 100);
    bigStatus.textContent = `校准中 ${pct}%`;
    badgeText.textContent = `保持标准坐姿 ${pct}%`;
    calibBarWrap.hidden = false;
    calibBarFill.style.width = `${pct}%`;
  } else {
    calibBarWrap.hidden = true;
    if (state === "alert" && activeLabels.length) {
      bigStatus.textContent = activeLabels.join(" · ");
      badgeText.textContent = activeLabels.join(" · ");
    } else if (state === "warning" && instantLabels.length) {
      bigStatus.textContent = `${instantLabels[0]}`;
      badgeText.textContent = `${instantLabels.join(" · ")}`;
    } else {
      bigStatus.textContent = res.status_label || "等待检测";
      badgeText.textContent = res.status_label || "等待检测";
    }
  }

  const deviating = !stillMode && res.deviating;
  glow.update({
    level: !deviating ? "off" : res.bad_streak_s >= POPUP_AFTER_S ? "persistent" : "deviating",
    label: (activeLabels.length ? activeLabels : instantLabels).slice(0, 2).join(" · "),
  });

  // 问题标签列表（区分瞬时偏离与已确认不良）
  const activeSet = new Set((res.active_issues || []).map((x) => x.code));
  const instantSet = new Set((res.instant_issues || []).map((x) => x.code));
  issueList.innerHTML = "";
  const shown = res.instant_issues?.length ? res.instant_issues : res.active_issues || [];
  for (const item of shown) {
    const pill = document.createElement("span");
    const confirmed = activeSet.has(item.code);
    pill.className = confirmed ? "issue-pill confirmed" : "issue-pill";
    pill.textContent = item.duration_s > 0 ? `${item.label} ${item.duration_s.toFixed(1)}s` : item.label;
    issueList.appendChild(pill);
  }

  // 校准基线显示
  const base = res.baseline;
  if (base?.calibrated) {
    clearBaseBtn.hidden = false;
    baselineRow.hidden = false;
    const parts = [`已校准 ${base.calibrated_at}`];
    if (base.head_pitch_deg != null) parts.push(`基准俯仰 ${base.head_pitch_deg}°`);
    if (base.approx_distance_cm != null) parts.push(`基准眼距 ${base.approx_distance_cm} cm`);
    baselineRow.textContent = parts.join(" · ");
  } else {
    clearBaseBtn.hidden = true;
    baselineRow.hidden = true;
  }

  // 数值指标与高亮
  const m = res.metrics || {};
  mPitch.textContent = m.head_pitch_deg != null ? `${m.head_pitch_deg > 0 ? "+" : ""}${m.head_pitch_deg}°` : "—";
  if (m.approx_distance_cm != null) {
    mDist.textContent =
      m.distance_ratio != null ? `${m.approx_distance_cm} cm (${m.distance_ratio}×)` : `${m.approx_distance_cm} cm`;
  } else {
    mDist.textContent = "—";
  }
  mRoll.textContent = m.head_roll_deg != null ? `${Math.abs(m.head_roll_deg).toFixed(1)}°` : "—";
  mShoulder.textContent = m.shoulder_tilt_deg != null ? `${Math.abs(m.shoulder_tilt_deg).toFixed(1)}°` : "—";
  mForwardZ.textContent = m.head_forward_z_cm != null ? `${m.head_forward_z_cm > 0 ? "+" : ""}${m.head_forward_z_cm} cm` : "—";
  mNeck.textContent = m.neck_ratio != null ? `${m.neck_ratio.toFixed(2)}` : "—";

  document.querySelectorAll(".metric[data-issue]").forEach((el) => {
    const code = el.dataset.issue;
    el.classList.toggle("bad", activeSet.has(code));
    el.classList.toggle("warn", !activeSet.has(code) && instantSet.has(code));
  });

  // 统计
  const st = res.stats || {};
  statGood.textContent = formatClock(st.good_seconds);
  statBad.textContent = formatClock(st.bad_seconds);
  statAlerts.textContent = String(st.alert_count || 0);
  if ((st.alert_count || 0) > lastAlertCount) {
    lastAlertCount = st.alert_count;
    playAlertBeep();
  }

  // 事件记录
  eventList.innerHTML = "";
  for (const ev of res.events || []) {
    const li = document.createElement("li");
    li.className = `event-item ${ev.kind || ""}`;
    const tsSpan = document.createElement("span");
    tsSpan.className = "event-ts num";
    tsSpan.textContent = ev.ts || "";
    const textSpan = document.createElement("span");
    textSpan.textContent = ev.text || "";
    li.append(tsSpan, textSpan);
    eventList.appendChild(li);
  }

  drawOverlay(res);
}

async function analyzeUploadedFile(file) {
  if (!file) return;
  clearError();
  stopCamera({ keepError: false });
  stillMode = true;
  const objUrl = URL.createObjectURL(file);
  stillImgEl.src = objUrl;
  stillImgEl.hidden = false;
  videoEl.hidden = true;
  emptyPrompt.hidden = true;
  statusBadge.hidden = false;
  perfTag.hidden = false;
  applyMirror();

  await new Promise((resolve) => {
    stillImgEl.onload = resolve;
    stillImgEl.onerror = resolve;
  });

  const fd = new FormData();
  fd.append("file", file);
  try {
    const resp = await fetch("/api/posture/analyze", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "分析失败");
    if (data.engine) {
      engineTag.textContent = formatEngineTag(data.engine);
    }
    handleResult(data);
  } catch (err) {
    showError(err?.message || "图片检测失败");
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

// 绑定交互事件
toggleCamBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera(cameraSelect.value || store.get(POSTURE_CAM_KEY) || "");
});
emptyStartBtn.addEventListener("click", () => startCamera(cameraSelect.value || store.get(POSTURE_CAM_KEY) || ""));
cameraSelect.addEventListener("change", () => {
  store.set(POSTURE_CAM_KEY, cameraSelect.value); // 主页面自动识别时沿用这台
  if (running) startCamera(cameraSelect.value);
});
navigator.mediaDevices?.addEventListener?.("devicechange", () => {
  refreshCameraList();
});
calibrateBtn.addEventListener("click", () => sendControl({ type: "calibrate", duration_s: 1.5 }));
clearBaseBtn.addEventListener("click", () => sendControl({ type: "clear_baseline" }));
resetBtn.addEventListener("click", () => {
  lastAlertCount = 0;
  sendControl({ type: "reset_stats" });
  statGood.textContent = "00:00";
  statBad.textContent = "00:00";
  statAlerts.textContent = "0";
  eventList.innerHTML = "";
});
uploadBtn.addEventListener("click", () => uploadInput.click());
uploadInput.addEventListener("change", () => {
  const file = uploadInput.files?.[0];
  uploadInput.value = "";
  if (file) analyzeUploadedFile(file);
});

skeletonToggle.addEventListener("change", () => {
  if (latestResult) drawOverlay(latestResult);
});
mirrorToggle.addEventListener("change", applyMirror);
fpsSelect?.addEventListener("change", () => {
  targetFps = Number(fpsSelect.value || 15);
  pacer.setFps(targetFps);
  if (running) scheduleNextCapture();
});

for (const item of Object.values(sliders)) {
  item.el.addEventListener("input", () => {
    item.out.textContent = item.fmt(item.el.value);
    pushAllThresholds();
  });
}

window.addEventListener("resize", () => {
  if (latestResult) drawOverlay(latestResult);
});

// 初始化拉取后端引擎信息
fetch("/api/posture/info")
  .then((r) => (r.ok ? r.json() : null))
  .then((info) => {
    if (!info) return;
    if (info.engine) {
      engineTag.textContent = formatEngineTag(info.engine);
    }
    if (info.thresholds) syncSliders(info.thresholds);
    if (!info.available) {
      showError("后端坐姿模型未就绪");
    }
  })
  .catch(() => {});
