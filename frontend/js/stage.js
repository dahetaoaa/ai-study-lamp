// 中栏：实时 MJPEG 与定格抓拍图切换；定格图上用 <svg viewBox="0 0 W H"> 按抓拍原图像素坐标画批改层。
// 图片与 SVG 放在同一个 W×H 像素的 .sheet 容器里，整体用 transform 缩放平移（聚光灯缩放），因此任何缩放下都严格对齐。

import { S, viewStatus, variantsForQuestion } from './store.js';
import { $, esc, clamp, rel, plain, subjectName } from './util.js';
import { focusGeometry, markQuad, quadSize, quadProjector, projectPath, ellipsePoints, checkPoints, validQuad, pathOf } from './overlay-geometry.js';
import { resolveQuestionKnowledge } from './knowledge-link.js';

const NS = 'http://www.w3.org/2000/svg';
const deg = (r) => (r * 180) / Math.PI;
const f1 = (v) => (Math.round(v * 10) / 10).toString();
const ptsStr = (pts) => pts.map((p) => f1(p[0]) + ',' + f1(p[1])).join(' ');

function pageGeo(cap) {
  const W = cap.image_width, H = cap.image_height, pq = cap.page_quad;
  if (pq && pq.length === 4) {
    const [tl, tr] = pq;
    const ang = Math.atan2(tr[1] - tl[1], tr[0] - tl[0]);
    const pw = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
    return { ang, pw, s: clamp(pw * 0.055, 22, 150), W, H, pq };
  }
  return { ang: 0, pw: W, s: clamp(W * 0.03, 22, 150), W, H, pq: null };
}

/** 遮罩严格沿题目quad开孔；镜头框可另含标记，不改变遮罩四边。 */
function spotRect(q, g) {
  return focusGeometry(q, g.s, hasMark(q));
}

function hasMark(q) {
  const v = viewStatus(q);
  return ['right', 'wrong', 'blank', 'uncertain', 'review', 'judging', 'failed'].includes(v);
}
function markSVG(q, g, anim) {
  if (!hasMark(q)) return '';
  const v = viewStatus(q), box = markQuad(q, g.s);
  if (!box) return '';
  const size = quadSize(box), project = quadProjector(box);
  if (!project) return '';
  const stroke = clamp(Math.min(size.w, size.h) * 0.075, 1.2, 12);
  if (v === 'right' || v === 'wrong') {
    const paths = v === 'right'
      ? `<path class="mk-p" pathLength="1" d="${projectPath(box, checkPoints())}"/>`
      : `<path class="mk-p" pathLength="1" d="${projectPath(box, [[0.18, 0.14], [0.82, 0.86]])}"/><path class="mk-p p2" pathLength="1" d="${projectPath(box, [[0.82, 0.14], [0.18, 0.86]])}"/>`;
    return `<g class="mk${anim ? ' anim' : ''}" stroke-width="${f1(stroke)}">${paths}</g>`;
  }
  if (v === 'judging') {
    const outline = projectPath(box, ellipsePoints(), true);
    return `<g class="jdg"><path d="${outline}" fill="none" stroke="rgba(30,30,30,.16)" stroke-width="${f1(stroke)}"/>` +
      `<path class="trace" pathLength="1" d="${outline}" fill="none" stroke="rgba(30,30,30,.6)" stroke-width="${f1(stroke)}" stroke-linecap="round" stroke-dasharray=".28 .72"/></g>`;
  }
  const label = v === 'uncertain' ? '待确认' : v === 'blank' ? '未作答' : v === 'review' ? '点评' : '待重拍';
  const cls = v === 'blank' || v === 'uncertain' ? 'blank' : v === 'review' ? 'review' : 'failed';
  const center = project([0.5, 0.5]), left = project([0, 0.5]), right = project([1, 0.5]);
  const angle = deg(Math.atan2(right[1] - left[1], right[0] - left[0]));
  const fs = Math.min(size.h * 0.5, size.w / (label.length + 0.45));
  const shape = projectPath(box, [[0.02, 0.12], [0.98, 0.12], [0.98, 0.88], [0.02, 0.88]], true);
  return `<g class="pill ${cls}${anim ? ' anim' : ''}"><path class="pill-shape" d="${shape}" stroke-width="${f1(stroke * 0.65)}"/>` +
    `<text x="${f1(center[0])}" y="${f1(center[1])}" font-size="${f1(fs)}" transform="rotate(${f1(angle)} ${f1(center[0])} ${f1(center[1])})">${label}</text></g>`;
}

function errorSVG(q, g, anim) {
  if (viewStatus(q) !== 'wrong' || !validQuad(q.error_quad)) return '';
  const size = quadSize(q.error_quad);
  // Project a closed outline onto the actual answer quadrilateral; no page-wide rotation or hand-drawn drift.
  // error_quad may be a tight ink bbox: a radius >= sqrt(0.5) encloses its corners instead of cutting strokes.
  const outline = projectPath(q.error_quad, ellipsePoints(72, -0.22), true);
  const stroke = clamp(Math.min(size.w, size.h) * 0.07, 1.2, 8);
  // Detailed feedback stays in the right panel. A tooltip preserves it without covering neighboring answers.
  const title = q.error_note ? `<title>${esc(plain(q.error_note))}</title>` : '';
  return `<g class="circ${anim ? ' anim' : ''}">${title}<path pathLength="1" stroke-width="${f1(stroke)}" d="${outline}"/></g>`;
}

function detSVG(cap, g) {
  const pq = cap.page_quad;
  if (!pq || pq.length !== 4) return '';
  const L = g.pw * 0.07, sw = Math.max(3, g.pw * 0.007);
  const W = cap.image_width, H = cap.image_height;
  const inside = (p) => [clamp(p[0], sw, W - sw), clamp(p[1], sw, H - sw)];
  let d = '';
  pq.forEach((p, i) => {
    const prev = pq[(i + 3) % 4], next = pq[(i + 1) % 4];
    const u = [next[0] - p[0], next[1] - p[1]], v = [prev[0] - p[0], prev[1] - p[1]];
    const nu = Math.hypot(...u), nv = Math.hypot(...v);
    const c = inside(p);
    const a = inside([p[0] + (u[0] / nu) * L, p[1] + (u[1] / nu) * L]);
    const b = inside([p[0] + (v[0] / nv) * L, p[1] + (v[1] / nv) * L]);
    d += `M${f1(a[0])} ${f1(a[1])}L${f1(c[0])} ${f1(c[1])}L${f1(b[0])} ${f1(b[1])}`;
  });
  const label = '作业纸 · ' + subjectName(cap.subject) + (cap.page_no ? ' 第' + cap.page_no + '页' : '');
  const fs = g.pw * 0.03;
  const tl = inside([pq[0][0], pq[0][1] + fs * 1.4]);
  return `<g class="det"><path d="${d}" stroke-width="${f1(sw)}"/>` +
    `<g transform="translate(${f1(tl[0] + sw * 2)},${f1(tl[1])}) rotate(${f1(deg(g.ang))})"><rect x="0" y="${f1(-fs * 0.9)}" width="${f1(fs * (label.length * 0.95 + 1))}" height="${f1(fs * 1.8)}" rx="${f1(fs * 0.3)}"/>` +
    `<text x="${f1(fs * 0.5)}" y="0" font-size="${f1(fs)}" dominant-baseline="central">${esc(label)}</text></g></g>`;
}

export function createStage(app) {
  const cam = $('#cam'), live = $('#live'), liveUsb = $('#liveUsb'), sheet = $('#sheet'), still = $('#still'), ovl = $('#ovl');
  const camMsg = $('#camMsg'), badge = $('#camBadge'), badgeT = $('#camBadgeT'), kpPop = $('#stageKpPop');
  const cap = $('#cap'), capT = $('#capT'), capWho = $('#capWho');
  const liveDot = $('#liveDot'), camTitle = $('#camTitle'), btnView = $('#btnView'), btnGrade = $('#btnGrade'), btnCapture = $('#btnCapture');
  const btnUsbCam = $('#btnUsbCam'), usbCamSelect = $('#usbCamSelect'), btnUsbRotate = $('#btnUsbRotate'), btnUsbRefresh = $('#btnUsbRefresh');
  const stab = $('#stab'), stabT = $('#stabT');
  const dismissedPopUids = new Set();
  let lastSheetTf = { tx: 0, ty: 0, s: 1 };
  let lastUsbOptSig = '';

  ovl.innerHTML = '';
  const gHits = document.createElementNS(NS, 'g');
  const dim = document.createElementNS(NS, 'path');
  const qhl = document.createElementNS(NS, 'path');
  const gMarks = document.createElementNS(NS, 'g');
  const gFx = document.createElementNS(NS, 'g');
  dim.setAttribute('class', 'dim');
  dim.setAttribute('fill-rule', 'evenodd');
  qhl.setAttribute('class', 'qhl');
  ovl.append(dim, qhl, gMarks, gFx, gHits);

  let stillErr = false, liveErr = false, shownCap = null, detTimer = 0, capTimer = 0;
  still.addEventListener('error', () => { if (still.getAttribute('src')) { stillErr = true; status(); } });
  still.addEventListener('load', () => { stillErr = false; status(); });
  live.addEventListener('error', () => { if (live.getAttribute('src')) { liveErr = true; status(); } });
  live.addEventListener('load', () => { liveErr = false; status(); });

  const viewed = () => (S.ui.view && S.d.captures[S.ui.view]) || null;

  function syncUsbControls() {
    const usb = app.usbCam;
    if (!usb || !btnUsbCam) return;
    const st = usb.state();
    btnUsbCam.disabled = st.starting;
    btnUsbCam.textContent = st.starting ? '连接中…' : st.active ? '关闭 USB' : 'USB 相机';
    btnUsbCam.classList.toggle('on', st.active);
    btnUsbCam.setAttribute('aria-pressed', String(st.active));
    if (btnUsbRotate) {
      btnUsbRotate.hidden = !st.active;
      btnUsbRotate.textContent = `旋转画面：${st.rotation}°`;
    }
    if (btnUsbRefresh) btnUsbRefresh.hidden = !st.active;
    if (usbCamSelect) {
      const showSelect = st.active && st.devices.length > 0;
      usbCamSelect.hidden = !showSelect;
      if (showSelect) {
        const sig = st.devices.map((d) => `${d.deviceId}:${d.label}`).join('|') + '=>' + st.deviceId;
        if (sig !== lastUsbOptSig) {
          lastUsbOptSig = sig;
          usbCamSelect.innerHTML = st.devices
            .map((d) => `<option value="${esc(d.deviceId)}"${d.deviceId === st.deviceId ? ' selected' : ''}>${esc(d.label)}</option>`)
            .join('');
        }
        if (st.deviceId && usbCamSelect.value !== st.deviceId) usbCamSelect.value = st.deviceId;
      }
    }
  }

  function setLive(on) {
    const usbActive = !!app.usbCam?.isActive();
    if (on && usbActive) {
      if (live.getAttribute('src')) live.setAttribute('src', '');
      live.hidden = true;
      sheet.hidden = true;
      if (liveUsb) {
        liveUsb.hidden = false;
        app.usbCam.attachVideo(liveUsb, cam);
      }
    } else if (on) {
      if (liveUsb) liveUsb.hidden = true;
      sheet.hidden = true;
      live.hidden = false;
      if (live.getAttribute('src') !== app.liveSrc) {
        liveErr = false;
        live.src = app.liveSrc;
      }
    } else {
      // 切到定格图或离开工作台时断开 MJPEG 连接，释放后端名额与浏览器同源连接池。
      if (live.getAttribute('src')) live.setAttribute('src', '');
      live.hidden = true;
      if (liveUsb) liveUsb.hidden = true;
      sheet.hidden = !viewed();
    }
  }

  function render() {
    const c = viewed();
    const activeWorkbench = app.isWorkbenchActive ? app.isWorkbenchActive() : true;
    setLive(!c && activeWorkbench);
    if (c) {
      const W = c.image_width || 1920, H = c.image_height || 1080;
      sheet.style.width = W + 'px';
      sheet.style.height = H + 'px';
      ovl.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const url = rel(c.image_url);
      if (still.getAttribute('src') !== url) {
        stillErr = false;
        still.src = url;
      }
      drawOverlay(c);
      if (shownCap !== c.capture_id) {
        shownCap = c.capture_id;
        reframe(true);
      } else reframe(false);
    } else {
      shownCap = null;
      if (kpPop) kpPop.hidden = true;
    }
    status();
  }

  function wrongAnchorSVG(q, g) {
    if (viewStatus(q) !== 'wrong') return '';
    const box = markQuad(q, g.s);
    if (!box) return '';
    const project = quadProjector(box);
    if (!project) return '';
    const anchor = project([1.08, 0.5]);
    const h = clamp(g.s * 0.44, 18, 34);
    const w = h * 3.85;
    const fs = h * 0.52;
    return `<g class="kp-anchor-svg" data-kp-uid="${esc(q.question_uid)}">` +
      `<rect x="${f1(anchor[0])}" y="${f1(anchor[1] - h / 2)}" width="${f1(w)}" height="${f1(h)}" rx="${f1(h * 0.12)}"/>` +
      `<text x="${f1(anchor[0] + w / 2)}" y="${f1(anchor[1])}" font-size="${f1(fs)}" dominant-baseline="central" text-anchor="middle">知识点·练一题</text>` +
      `</g>`;
  }

  function drawOverlay(c) {
    const g = pageGeo(c);
    const qs = (c.question_uids || []).map((u) => S.d.questions[u]).filter(Boolean);
    let marks = '', hits = '';
    for (const q of qs) {
      const anim = S.ui.animate.has(q.question_uid);
      marks += errorSVG(q, g, anim) + markSVG(q, g, anim);
      if (q.quad) hits += `<polygon class="hit" data-uid="${esc(q.question_uid)}" points="${ptsStr(q.quad)}"><title>${esc('第' + q.no + '题')}</title></polygon>`;
      if (viewStatus(q) === 'wrong') hits += wrongAnchorSVG(q, g);
    }
    qs.forEach((q) => S.ui.animate.delete(q.question_uid));
    gMarks.innerHTML = marks;
    gHits.innerHTML = hits;
    // 聚光灯开孔与选中题quad逐点一致，禁止按整页角度重新构造矩形。
    const sel = S.d.questions[S.d.selected_question_uid];
    const r = sel && sel.capture_id === c.capture_id ? spotRect(sel, g) : null;
    if (r) {
      dim.setAttribute('d', `M0 0H${c.image_width}V${c.image_height}H0Z` + pathOf(r.pts));
      qhl.setAttribute('d', pathOf(r.pts));
      qhl.setAttribute('stroke-width', f1(g.s * 0.035));
    }
    dim.classList.toggle('on', !!r);
    qhl.classList.toggle('on', !!r);
    if (S.ui.det === c.capture_id) {
      S.ui.det = null;
      gFx.innerHTML = detSVG(c, g);
      clearTimeout(detTimer);
      detTimer = setTimeout(() => (gFx.innerHTML = ''), 2000);
    }
  }

  function renderKpPop(c) {
    if (!kpPop) return;
    if (!c) { kpPop.hidden = true; return; }
    // 只在选中错题时弹出，浏览整页时不遮挡试卷
    const sel = S.d.questions[S.d.selected_question_uid];
    let targetQ = null;
    if (sel && sel.capture_id === c.capture_id) {
      if (viewStatus(sel) === 'wrong' && !dismissedPopUids.has(sel.question_uid)) targetQ = sel;
    }
    if (!targetQ) {
      kpPop.hidden = true;
      return;
    }

    const kp = resolveQuestionKnowledge(targetQ, c);
    const vars = variantsForQuestion(targetQ.question_uid, targetQ);
    const errTxt = targetQ.error_note ? plain(targetQ.error_note) : '';

    kpPop.innerHTML = `
      <div class="skp-head">
        <strong class="skp-sec">${esc(kp.sectionTitle)}</strong>
        <button type="button" class="skp-close" data-pop-close="${esc(targetQ.question_uid)}" aria-label="收起">×</button>
      </div>
      ${errTxt ? `<p class="skp-tip">${esc(errTxt)}</p>` : ''}
      <div class="skp-actions">
        <button type="button" class="skp-btn primary" data-pop-practice="${esc(targetQ.question_uid)}">${vars.length ? `变式题 (${vars.length})` : '再练一道'}</button>
        <button type="button" class="skp-btn" data-pop-graph="${esc(targetQ.question_uid)}">知识图谱 →</button>
      </div>
    `;
    kpPop.hidden = false;

    const cw = cam.clientWidth || 720, ch = cam.clientHeight || 540;
    const g = pageGeo(c);
    const sr = spotRect(targetQ, g);
    const { tx, ty, s } = lastSheetTf;
    const popW = Math.min(kpPop.offsetWidth || 316, cw - 24);
    const popH = kpPop.offsetHeight || 148;
    let left = cw - popW - 14;
    let top = 14;
    if (sr && sr.box) {
      const qLeft = tx + sr.box.x * s;
      const qRight = tx + (sr.box.x + sr.box.w) * s;
      const qTop = ty + sr.box.y * s;
      const qBottom = ty + (sr.box.y + sr.box.h) * s;
      if (cw - qRight >= popW + 20) {
        left = qRight + 12;
        top = clamp(qTop, 12, Math.max(12, ch - popH - 12));
      } else if (qLeft >= popW + 20) {
        left = qLeft - popW - 12;
        top = clamp(qTop, 12, Math.max(12, ch - popH - 12));
      } else if (ch - qBottom >= popH + 18) {
        left = clamp(qRight - popW, 12, Math.max(12, cw - popW - 12));
        top = qBottom + 10;
      } else {
        left = clamp(qRight - popW, 12, Math.max(12, cw - popW - 12));
        top = clamp(qTop - popH - 10, 12, Math.max(12, ch - popH - 12));
      }
    }
    kpPop.style.left = `${Math.round(left)}px`;
    kpPop.style.top = `${Math.round(top)}px`;
  }

  function reframe(instant) {
    const c = viewed();
    if (!c) return;
    const cw = cam.clientWidth, ch = cam.clientHeight;
    if (!cw || !ch) return;
    const W = c.image_width || 1920, H = c.image_height || 1080;
    const g = pageGeo(c);
    const sel = S.d.questions[S.d.selected_question_uid];
    const sr = sel && sel.capture_id === c.capture_id ? spotRect(sel, g) : null;
    let r, o;
    if (sr) {
      const m = g.s * 0.5;
      r = { x: sr.box.x - m, y: sr.box.y - m, w: sr.box.w + 2 * m, h: sr.box.h + 2 * m };
      o = { fill: 0.86, fillY: 0.58, max: 2.5 };
    } else if (c.page_quad && c.page_quad.length === 4) {
      const xs = c.page_quad.map((p) => clamp(p[0], 0, W)), ys = c.page_quad.map((p) => clamp(p[1], 0, H));
      const x0 = Math.min(...xs), y0 = Math.min(...ys), x1 = Math.max(...xs), y1 = Math.max(...ys);
      r = { x: x0 - 24, y: y0 - 24, w: x1 - x0 + 48, h: y1 - y0 + 48 };
      o = { fill: 0.96, fillY: 0.96, max: 3 };
    } else {
      r = { x: 0, y: 0, w: W, h: H };
      o = { fill: 1, fillY: 1, max: 1 };
    }
    let s = Math.min((cw * o.fill) / r.w, (ch * o.fillY) / r.h);
    s = Math.min(s, o.max);
    s = Math.max(s, Math.min(cw / W, ch / H));
    const fit = (box, img, center) => (img * s > box ? clamp(box / 2 - center * s, box - img * s, 0) : (box - img * s) / 2);
    const tx = fit(cw, W, r.x + r.w / 2), ty = fit(ch, H, r.y + r.h / 2);
    lastSheetTf = { tx, ty, s };
    if (instant) sheet.classList.add('nt');
    sheet.style.transform = `translate(${tx.toFixed(1)}px,${ty.toFixed(1)}px) scale(${s.toFixed(5)})`;
    if (instant) {
      void sheet.offsetWidth;
      setTimeout(() => sheet.classList.remove('nt'), 30);
    }
    renderKpPop(c);
  }

  function status() {
    syncUsbControls();
    const c = viewed();
    const usbSt = app.usbCam ? app.usbCam.state() : null;
    const usbActive = Boolean(usbSt?.active);
    // 顶栏
    liveDot.classList.toggle('still', !!c);
    if (c) {
      const where = c.paper_id ? `${subjectName(c.subject)} 第${c.page_no}页` : '定格画面';
      camTitle.textContent = where;
      btnView.hidden = false;
      btnView.textContent = '实时画面';
    } else {
      camTitle.textContent = usbActive ? (usbSt.deviceLabel || 'USB 摄像头') : '书桌画面';
      const act = S.d.captures[S.d.active_capture_id];
      btnView.hidden = !act;
      btnView.textContent = '定格画面';
    }
    const act = S.d.captures[S.d.active_capture_id];
    const idle = c && c.capture_id === S.d.active_capture_id && (c.question_uids || []).length > 0 &&
      (c.question_uids || []).every((u) => { const q = S.d.questions[u]; return !q || q.status === 'idle'; });
    btnGrade.hidden = !idle;
    btnCapture.disabled = (S.conn !== 'open' && S.conn !== 'mock') || Boolean(usbSt?.capturing);
    void act;
    // 稳帧进度
    const cs = S.cam;
    const fresh = Date.now() - cs.at < 3000;
    const settling = fresh && cs.stability === 'settling';
    stab.hidden = !settling;
    if (settling) {
      stab.querySelector('.ring').style.setProperty('--p', clamp(cs.progress || 0, 0, 1));
      stabT.textContent = '稳帧 ' + Math.round((cs.progress || 0) * 100) + '%';
    }
    // 画面左上角徽标
    let b = '';
    if (!c && settling) b = '保持纸张静止 · ' + Math.round((cs.progress || 0) * 100) + '%';
    else if (!c && usbActive && usbSt.wsState === 'reconnecting') b = 'USB 推流重连中…';
    else if (!c && fresh && (cs.reason === 'hand_present' || cs.hand_present)) b = '检测到手部遮挡，移开手掌后自动拍照';
    else if (!c && fresh && cs.reason === 'incomplete_page') b = '试卷未完全入镜，请将纸张完整放入画面';
    else if (!c && fresh && cs.reason === 'blurry') b = '画面偏模糊，请放平纸张或调整光线';
    else if (!c && fresh && cs.reason === 'low_content') b = '未检测到清晰文字，请放好试卷';
    else if (!c && fresh && cs.stability === 'captured') b = '已抓拍，正在识别…';
    else if (!c && S.mock) b = '回放模式 · 模拟相机画面';
    badge.hidden = !b;
    if (b) {
      badgeT.textContent = b;
      badge.querySelector('.ring').hidden = !settling;
      badge.querySelector('.ring').style.setProperty('--p', clamp(cs.progress || 0, 0, 1));
    }
    // 画面提示
    let msg = '';
    if (c) {
      if (stillErr) msg = '这张抓拍图已过期（后端只保留最近 20 张），请重新抓拍';
      else if (S.ui.unmatched.has(c.capture_id)) msg = '未能识别到有效题目，请调整纸张位置或光线后重拍';
    } else if (usbActive) {
      msg = '';
    } else if (usbSt?.error) {
      msg = usbSt.error;
    } else if (cs.status === 'no_camera' || cs.reason === 'no_camera') {
      msg = '未检测到台灯相机，可改用右上角“USB 相机”';
    } else if (liveErr) {
      msg = S.conn === 'open' ? '实时画面暂不可用，可改用右上角“USB 相机”' : '实时画面暂不可用，正在等待后端…';
    }
    camMsg.hidden = !msg;
    camMsg.textContent = msg;
    caption();
  }

  function caption() {
    const v = S.voice;
    const show = !!v.partial && (v.speaking || Date.now() - v.captionAt < 3000);
    cap.hidden = !show;
    if (show) {
      capWho.textContent = '小宇';
      if (capT.textContent !== v.partial) capT.textContent = v.partial;
      cap.classList.toggle('partial', v.speaking && !v.partialFinal);
      clearTimeout(capTimer);
      if (!v.speaking) capTimer = setTimeout(caption, 3050 - (Date.now() - v.captionAt));
    }
  }

  // 交互
  ovl.addEventListener('click', (e) => {
    const kpSvg = e.target.closest && e.target.closest('[data-kp-uid]');
    if (kpSvg) {
      const uid = kpSvg.dataset.kpUid;
      dismissedPopUids.delete(uid);
      app.select(uid);
      e.stopPropagation();
      return;
    }
    const hit = e.target.closest && e.target.closest('.hit');
    if (hit) {
      const uid = hit.dataset.uid;
      if (S.d.selected_question_uid !== uid) dismissedPopUids.delete(uid);
      app.select(S.d.selected_question_uid === uid ? null : uid);
      e.stopPropagation();
    }
  });
  kpPop?.addEventListener('click', (e) => {
    const closeBtn = e.target.closest?.('[data-pop-close]');
    if (closeBtn) {
      dismissedPopUids.add(closeBtn.dataset.popClose);
      kpPop.hidden = true;
      return;
    }
    const pracBtn = e.target.closest?.('[data-pop-practice]');
    if (pracBtn) {
      app.practiceWrongQuestion?.(pracBtn.dataset.popPractice);
      return;
    }
    const graphBtn = e.target.closest?.('[data-pop-graph]');
    if (graphBtn) {
      app.openQuestionKnowledge?.(graphBtn.dataset.popGraph);
    }
  });
  sheet.addEventListener('click', (e) => {
    if (!(e.target.closest && e.target.closest('.hit')) && S.d.selected_question_uid) app.select(null);
  });
  btnView.addEventListener('click', () => app.setView(viewed() ? null : S.d.active_capture_id));
  btnGrade.addEventListener('click', () => app.send({ type: 'session.grade_current' }));
  btnCapture.addEventListener('click', () => {
    if (app.usbCam?.isActive()) {
      app.usbCam.captureNow({ target: 'homework', grade: true });
    } else {
      app.send({ type: 'camera.capture', grade: true });
    }
  });
  btnUsbCam?.addEventListener('click', async () => {
    if (!app.usbCam) return;
    if (!app.usbCam.isActive() && viewed()) app.setView(null);
    await app.usbCam.toggle();
    render();
  });
  usbCamSelect?.addEventListener('change', async () => {
    if (!app.usbCam || !usbCamSelect.value) return;
    await app.usbCam.selectDevice(usbCamSelect.value);
    render();
  });
  btnUsbRotate?.addEventListener('click', () => {
    app.usbCam?.rotate();
    syncUsbControls();
  });
  btnUsbRefresh?.addEventListener('click', async () => {
    await app.usbCam?.refreshDevices();
    syncUsbControls();
    app.toast?.('已刷新摄像头列表');
  });
  const btnUpload = $('#btnUpload'), fileInject = $('#fileInject');
  if (btnUpload && fileInject) {
    btnUpload.addEventListener('click', () => fileInject.click());
    fileInject.addEventListener('change', async () => {
      const f = fileInject.files && fileInject.files[0];
      fileInject.value = '';
      if (!f) return;
      const fd = new FormData();
      fd.append('file', f);
      fd.append('grade', 'true');
      btnUpload.disabled = true;
      app.toast('正在上传并执行整页 OCR 与切题…');
      try {
        const r = await fetch('api/debug/inject-image', { method: 'POST', body: fd });
        if (!r.ok) {
          const err = await r.json().catch(() => ({}));
          throw new Error(err.detail || '上传识别失败');
        }
      } catch (e) {
        app.toast(e.message || '上传识别失败', 'alert');
      } finally {
        btnUpload.disabled = false;
      }
    });
  }

  if (window.ResizeObserver) new ResizeObserver(() => { reframe(true); app.usbCam?.relayout(); }).observe(cam);

  return { render, reframe, status, caption };
}
