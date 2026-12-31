// 笔记检查工作台：摄像头实时画面 + 放下自动拍照 + OCR 正文提取 + 固定笔记模板诊断、优化意见与打分。

import { S, notesInOrder } from './store.js';
import { $, esc } from './util.js';

const DEFAULT_TEMPLATE = {
  template_id: 'standard_study_note_v1',
  name: '标准五要素课堂笔记模板',
  max_score: 100,
  description: '围绕标题定位、核心知识、典型例题、易错反思与小结条理五个固定维度，核对笔记完整度并给出可执行优化意见。',
  sections: [
    { key: 'title_meta', name: '标题与知识定位', max_score: 15, requirement: '写明课题/章节标题、日期或单元信息及本节核心主题。' },
    { key: 'core_knowledge', name: '核心概念与公式/规则', max_score: 30, requirement: '准确记录关键定义、定理公式或语法规则及适用条件。' },
    { key: 'worked_examples', name: '典型例题与关键步骤', max_score: 25, requirement: '至少包含 1 道典型例题或例句，写出清晰推导/解题步骤。' },
    { key: 'pitfalls_reflection', name: '易错点与反思批注', max_score: 20, requirement: '标出易错陷阱、常见错误原因或注意事项。' },
    { key: 'summary_structure', name: '小结与条理结构', max_score: 10, requirement: '条目分层清楚，有简短的方法小结或规律提炼。' },
  ],
};

const CHECK_STATUS_LABEL = {
  complete: '完整',
  partial: '欠完整',
  missing: '缺失',
};

const CAM_REASON_TEXT = {
  paused: '自动抓拍已关闭',
  no_camera: '未检测到摄像头，可上传图片',
  camera_stalled: '摄像头画面暂未刷新，请检查设备连接',
  no_paper: '把笔记平放到台灯下，放稳后自动抓拍',
  waiting_paper: '把笔记平放到台灯下，放稳后自动抓拍',
  hand_present: '检测到手部在纸面上，请移开手后自动抓拍',
  moving: '纸张移动中，请保持笔记静止…',
  settling: '画面稳定中，即将自动拍照…',
  blurry: '画面略模糊，请保持纸面平整清晰',
  incomplete_page: '笔记本未完全入镜，请将纸张完整放入画面',
  low_content: '未检测到清晰笔记内容，请调整纸张位置',
  scene_changed: '检测到翻页，请放稳后自动抓拍…',
  ready: '已放稳，正在触发自动抓拍…',
  locked: '本页已检查，翻页后自动抓拍',
  duplicate: '与已检查页面一致，已直接复用结果',
  already_captured: '本页已检查，翻页后自动抓拍',
  unmatched: '请将笔记正对镜头并保持清晰',
  starting: '正在连接台灯摄像头…',
  detector_error: '自动检测异常，可点击“立即抓拍”手动检查',
};

function fmtSec(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return '';
  return (ms / 1000).toFixed(1) + 's';
}

export function createNotesView(app) {
  let active = false;
  let template = DEFAULT_TEMPLATE;
  let templateLoaded = false;
  let viewLive = true; // true = 实时摄像头画面；false = 查看当前选中笔记抓拍图
  let uploading = false;

  async function ensureTemplate() {
    if (templateLoaded) return;
    templateLoaded = true;
    try {
      const r = await fetch('api/notes/template');
      if (r.ok) {
        const data = await r.json();
        if (data && Array.isArray(data.sections) && data.sections.length) {
          template = data;
          if (active) render();
        }
      }
    } catch {
      /* 离线降级使用 DEFAULT_TEMPLATE */
    }
  }

  function currentNote() {
    const map = S.d.notes || {};
    if (S.d.active_note_id && map[S.d.active_note_id]) return map[S.d.active_note_id];
    const list = notesInOrder();
    return list.length ? list[list.length - 1] : null;
  }

  function releaseLiveStream() {
    const img = $('#notesLiveImg');
    if (img && img.getAttribute('src')) img.setAttribute('src', '');
    const usbVideo = $('#notesLiveUsb');
    if (usbVideo) app.usbCam?.detachVideo(usbVideo);
  }

  function setActive(on) {
    active = !!on;
    if (active) {
      ensureTemplate();
      render();
    } else {
      releaseLiveStream();
    }
  }

  function cameraStatusText() {
    if (!S.d.mode?.auto_capture) return CAM_REASON_TEXT.paused;
    const c = S.cam || {};
    const reason = c.reason || c.stability || 'no_paper';
    if (c.stability === 'settling' && typeof c.progress === 'number') {
      return `画面稳定中 ${Math.round(c.progress * 100)}%，即将自动拍照…`;
    }
    return CAM_REASON_TEXT[reason] || '把笔记平放到台灯下，放稳后自动抓拍';
  }

  function updateStatusOnly() {
    if (!active) return;
    const el = $('#notesCamStatus');
    if (el) el.textContent = cameraStatusText();
    const prog = $('#notesStabFill');
    if (prog) {
      const pct = S.cam?.stability === 'settling' ? Math.round((S.cam.progress || 0) * 100) : 0;
      prog.style.width = `${pct}%`;
    }
  }

  function syncMedia() {
    if (!active) {
      releaseLiveStream();
      return;
    }
    const note = currentNote();
    const showLive = viewLive || !note || !note.image_url;
    const liveImg = $('#notesLiveImg');
    const usbVideo = $('#notesLiveUsb');
    const stillImg = $('#notesStillImg');
    const badge = $('#notesStageBadge');
    if (!liveImg || !stillImg) return;

    const usbActive = Boolean(app.usbCam?.isActive());
    if (showLive && usbActive && usbVideo) {
      if (liveImg.getAttribute('src')) liveImg.setAttribute('src', '');
      liveImg.hidden = true;
      stillImg.hidden = true;
      usbVideo.hidden = false;
      app.usbCam.attachVideo(usbVideo, usbVideo.parentElement);
    } else if (showLive) {
      if (usbVideo) {
        usbVideo.hidden = true;
        app.usbCam?.detachVideo(usbVideo);
      }
      stillImg.hidden = true;
      liveImg.hidden = false;
      if (liveImg.getAttribute('src') !== app.liveSrc) {
        liveImg.src = app.liveSrc;
      }
    } else {
      if (liveImg.getAttribute('src')) liveImg.setAttribute('src', '');
      liveImg.hidden = true;
      if (usbVideo) {
        usbVideo.hidden = true;
        app.usbCam?.detachVideo(usbVideo);
      }
      stillImg.hidden = false;
      const src = note.image_url.replace(/^\//, '');
      if (stillImg.getAttribute('src') !== src) stillImg.src = src;
    }

    if (badge) {
      if (!showLive && note && (note.status === 'ocr' || note.status === 'evaluating')) {
        badge.hidden = false;
        badge.textContent = note.status === 'ocr' ? '正在 OCR 提取笔记正文…' : '正在按固定笔记模板诊断打分…';
      } else {
        badge.hidden = true;
      }
    }
  }

  function syncUsbControls() {
    if (!active || !app.usbCam) return;
    const st = app.usbCam.state();
    const btn = $('#notesBtnUsbCam');
    if (btn) {
      btn.disabled = st.starting;
      btn.textContent = st.starting ? '连接中…' : st.active ? '关闭 USB' : 'USB 相机';
      btn.classList.toggle('on', st.active);
      btn.setAttribute('aria-pressed', String(st.active));
    }
    const sel = $('#notesUsbCamSelect');
    if (sel) {
      const show = st.active && st.devices.length > 0;
      sel.hidden = !show;
      if (show) {
        sel.innerHTML = st.devices
          .map((d) => `<option value="${esc(d.deviceId)}"${d.deviceId === st.deviceId ? ' selected' : ''}>${esc(d.label)}</option>`)
          .join('');
        if (st.deviceId) sel.value = st.deviceId;
      }
    }
    const rotBtn = $('#notesBtnUsbRotate');
    if (rotBtn) {
      rotBtn.hidden = !st.active;
      rotBtn.textContent = `旋转 ${st.rotation}°`;
    }
    const capBtn = $('#notesBtnCapture');
    if (capBtn) capBtn.disabled = Boolean(st.capturing);
    syncMedia();
  }

  function renderReport(note) {
    const tplName = note?.template_name || template.name;
    const maxScore = note?.max_score || template.max_score || 100;

    let headHTML = '';
    if (!note) {
      headHTML = `
        <div class="notes-score-card idle">
          <div class="nsc-left">
            <h3 class="nsc-topic" title="${esc(tplName)}">等待放入课堂笔记</h3>
          </div>
        </div>
      `;
    } else if (note.status === 'ocr' || note.status === 'evaluating') {
      const stageText = note.status === 'ocr' ? '正在识别笔记…' : '正在核对打分…';
      headHTML = `
        <div class="notes-score-card busy">
          <div class="nsc-left">
            <h3 class="nsc-topic" title="${esc(tplName)}">${esc(stageText)}</h3>
          </div>
          <div class="nsc-score-box">
            <strong class="num">…</strong>
            <span>/ ${maxScore}</span>
          </div>
        </div>
      `;
    } else if (note.status === 'failed') {
      headHTML = `
        <div class="notes-score-card fail">
          <div class="nsc-left">
            <h3 class="nsc-topic">${esc(note.error_message || '笔记识别或评估失败')}</h3>
            <p class="nsc-sum">调整位置与光线后重新抓拍</p>
          </div>
        </div>
      `;
    } else {
      const score = Number(note.score ?? 0);
      const grade = note.grade || (score >= 90 ? '优秀' : score >= 75 ? '良好' : score >= 60 ? '合格' : '待完善');
      const gCls = score >= 90 ? 'ok' : score >= 75 ? 'good' : score >= 60 ? 'warn' : 'bad';
      const tm = note.timings_ms || {};
      const timingParts = [
        tm.ocr ? `OCR ${fmtSec(tm.ocr)}` : '',
        tm.eval ? `模板评估 ${fmtSec(tm.eval)}` : '',
      ].filter(Boolean).join(' · ');
      headHTML = `
        <div class="notes-score-card done">
          <div class="nsc-left">
            <h3 class="nsc-topic" title="${esc(tplName)}${timingParts ? ' · ' + esc(timingParts) : ''}">${esc(note.detected_topic || '课堂笔记')}</h3>
            <p class="nsc-sum">${esc(note.completeness_summary || '')}</p>
          </div>
          <div class="nsc-score-box ${gCls}">
            <strong class="num">${score}</strong>
            <span>/ ${maxScore} ${esc(grade)}</span>
          </div>
        </div>
      `;
    }

    const checks = Array.isArray(note?.template_checks) && note.template_checks.length
      ? note.template_checks
      : template.sections.map((s) => ({
          key: s.key,
          name: s.name,
          max_score: s.max_score,
          score: null,
          status: 'pending',
          finding: s.requirement,
          suggestion: '',
        }));

    const checksHTML = `
      <div class="notes-blk">
        <div class="notes-tpl-list">
          ${checks.map((c) => {
            const st = c.status || 'pending';
            const stLbl = CHECK_STATUS_LABEL[st] || '';
            const scoreStr = c.score === null || c.score === undefined ? `${c.max_score} 分` : `${c.score} / ${c.max_score}`;
            return `
              <div class="ntpl-row st-${esc(st)}">
                <div class="ntpl-head">
                  <strong class="ntpl-name">${esc(c.name)}</strong>
                  <span class="ntpl-pill st-${esc(st)}">${esc(stLbl)}</span>
                  <span class="ntpl-sc num">${esc(scoreStr)}</span>
                </div>
                <span class="ntpl-bar"><i style="width:${c.score ? Math.round((c.score / Math.max(1, c.max_score)) * 100) : 0}%"></i></span>
                <p class="ntpl-find">${esc(c.finding || '')}</p>
                ${c.suggestion && st !== 'complete' ? `<p class="ntpl-sugg">${esc(c.suggestion)}</p>` : ''}
              </div>
            `;
          }).join('')}
        </div>
      </div>
    `;

    let suggHTML = '';
    if (note && note.status === 'done') {
      const missing = Array.isArray(note.missing_items) ? note.missing_items.filter(Boolean) : [];
      const suggestions = Array.isArray(note.suggestions) ? note.suggestions.filter(Boolean) : [];
      suggHTML = `
        <div class="notes-blk">
          <h3 class="notes-blk-h">优化意见</h3>
          ${missing.length ? `<div class="notes-missing">${missing.map((m) => `<span class="nm-chip">${esc(m)}</span>`).join('')}</div>` : ''}
          <ol class="notes-sugg-list">
            ${suggestions.map((s) => `<li>${esc(s)}</li>`).join('')}
          </ol>
        </div>
      `;
    }

    return headHTML + checksHTML + suggHTML;
  }

  function render() {
    if (!active) return;
    const body = $('#vfBody');
    if (!body) return;
    const note = currentNote();
    const history = notesInOrder();
    const autoOn = S.d.mode?.auto_capture !== false;
    const showLive = viewLive || !note || !note.image_url;

    const historyHTML = history.length
      ? `<div class="notes-hist">
          ${history.map((n, i) => {
            const activeChip = note && n.note_id === note.note_id && !showLive;
            const sc = n.status === 'done' ? `${n.score}分` : n.status === 'failed' ? '失败' : '检查中';
            return `<button type="button" class="nh-btn${activeChip ? ' active' : ''}" data-note-select="${esc(n.note_id)}">${esc((n.ts || `第 ${i + 1} 张`).slice(0, 5))} ${esc(sc)}</button>`;
          }).join('')}
        </div>`
      : '';

    const usbSt = app.usbCam ? app.usbCam.state() : null;
    const usbActive = Boolean(usbSt?.active);
    const usbOptions = (usbSt?.devices || [])
      .map((d) => `<option value="${esc(d.deviceId)}"${d.deviceId === usbSt.deviceId ? ' selected' : ''}>${esc(d.label)}</option>`)
      .join('');

    body.innerHTML = `
      <div class="notes-ws">
        <div class="notes-bar">
          <button type="button" class="mini${autoOn ? ' on' : ''}" id="notesBtnAuto" aria-pressed="${autoOn}">自动抓拍：${autoOn ? '开' : '关'}</button>
          <span class="notes-cam-status" id="notesCamStatus" role="status">${esc(cameraStatusText())}</span>
          <span class="sp"></span>
          <select class="mini cam-select" id="notesUsbCamSelect" aria-label="选择 USB 摄像头"${usbActive && usbSt?.devices?.length ? '' : ' hidden'}>${usbOptions}</select>
          <button type="button" class="mini" id="notesBtnUsbRotate"${usbActive ? '' : ' hidden'}>旋转 ${usbSt?.rotation || 0}°</button>
          <button type="button" class="mini${usbActive ? ' on' : ''}" id="notesBtnUsbCam" aria-pressed="${usbActive}"${usbSt?.starting ? ' disabled' : ''}>${usbSt?.starting ? '连接中…' : usbActive ? '关闭 USB' : 'USB 相机'}</button>
          ${note ? `<button type="button" class="mini" id="notesBtnToggleView">${showLive ? '查看抓拍图' : '切回实时画面'}</button>` : ''}
          <input type="file" id="notesFileUpload" accept="image/jpeg,image/png,image/webp" hidden>
          <button type="button" class="mini" id="notesBtnUpload"${uploading ? ' disabled' : ''}>${uploading ? '上传中…' : '上传笔记'}</button>
          <button type="button" class="mini on" id="notesBtnCapture"${usbSt?.capturing ? ' disabled' : ''}>立即抓拍</button>
        </div>
        <div class="notes-stab-bar"><i id="notesStabFill" style="width:0%"></i></div>

        <div class="notes-grid">
          <div class="notes-col-left">
            <div class="notes-stage">
              <div class="notes-stage-head">
                <span class="notes-dot${showLive ? ' is-live' : ''}"></span>
                <span id="notesStageTitle">${showLive ? (usbActive ? esc(usbSt.deviceLabel || 'USB 摄像头') : '实时画面') : `抓拍 ${esc(note?.ts || '')}`}</span>
              </div>
              <div class="notes-media">
                <img id="notesLiveImg" alt="台灯实时画面" decoding="async" hidden>
                <video id="notesLiveUsb" class="notes-live-usb" autoplay playsinline muted hidden></video>
                <img id="notesStillImg" alt="笔记抓拍图" decoding="async" hidden>
                <div class="notes-stage-badge" id="notesStageBadge" hidden></div>
              </div>
            </div>
            ${historyHTML}
          </div>

          <div class="notes-col-right">
            ${renderReport(note)}
          </div>
        </div>
      </div>
    `;

    bindEvents(body);
    updateStatusOnly();
    syncMedia();
  }

  function bindEvents(root) {
    const btnAuto = root.querySelector('#notesBtnAuto');
    btnAuto?.addEventListener('click', () => {
      const next = !(S.d.mode?.auto_capture !== false);
      S.d.mode = { ...S.d.mode, auto_capture: next, capture_target: 'notes' };
      app.send({ type: 'session.set_mode', auto_capture: next, capture_target: 'notes' });
      render();
    });

    const btnToggle = root.querySelector('#notesBtnToggleView');
    btnToggle?.addEventListener('click', () => {
      viewLive = !viewLive;
      render();
    });

    const btnCap = root.querySelector('#notesBtnCapture');
    btnCap?.addEventListener('click', () => {
      if (app.usbCam?.isActive()) {
        app.usbCam.captureNow({ target: 'notes' });
      } else {
        viewLive = false;
        app.send({ type: 'notes.capture' });
      }
    });

    const btnUsb = root.querySelector('#notesBtnUsbCam');
    btnUsb?.addEventListener('click', async () => {
      if (!app.usbCam) return;
      if (!app.usbCam.isActive()) viewLive = true;
      await app.usbCam.toggle();
      render();
    });

    const selUsb = root.querySelector('#notesUsbCamSelect');
    selUsb?.addEventListener('change', async () => {
      if (!app.usbCam || !selUsb.value) return;
      await app.usbCam.selectDevice(selUsb.value);
      render();
    });

    const btnRot = root.querySelector('#notesBtnUsbRotate');
    btnRot?.addEventListener('click', () => {
      app.usbCam?.rotate();
      syncUsbControls();
    });

    const fileInput = root.querySelector('#notesFileUpload');
    const btnUpload = root.querySelector('#notesBtnUpload');
    btnUpload?.addEventListener('click', () => fileInput?.click());
    fileInput?.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      fileInput.value = '';
      if (!file) return;
      uploading = true;
      render();
      try {
        const fd = new FormData();
        fd.append('file', file);
        const r = await fetch('api/notes/upload', { method: 'POST', body: fd });
        if (!r.ok) {
          const err = await r.json().catch(() => ({}));
          app.toast?.(err.detail || '上传笔记失败', 'alert');
        } else {
          viewLive = false;
        }
      } catch {
        app.toast?.('上传笔记失败，请检查网络连接', 'alert');
      } finally {
        uploading = false;
        render();
      }
    });

    root.querySelectorAll('[data-note-select]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nid = btn.dataset.noteSelect;
        if (!nid) return;
        viewLive = false;
        S.d.active_note_id = nid;
        app.send({ type: 'notes.select', note_id: nid });
        render();
      });
    });
  }

  function onEvent(ev) {
    if (ev.type === 'note.captured' || ev.type === 'note.reused') {
      viewLive = false;
      if (ev.type === 'note.reused' && ev.source === 'manual') {
        app.toast?.('相同笔记页面，已复用已有检查结果');
      }
    }
    if (active) render();
  }

  return {
    setActive,
    render,
    onEvent,
    onCameraState: updateStatusOnly,
    onUsbCameraChange: syncUsbControls,
    isActive: () => active,
  };
}
