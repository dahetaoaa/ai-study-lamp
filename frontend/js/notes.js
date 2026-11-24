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
  paused: '自动抓拍已暂停 · 可点击“立即抓拍”手动拍照',
  no_camera: '未检测到本地摄像头 · 可点击“上传笔记”导入图片检查',
  camera_stalled: '摄像头画面暂未刷新，请检查设备连接',
  no_paper: '请将笔记本平铺在台灯下，放稳后自动拍照检查',
  hand_present: '检测到手部在纸面上，请移开手后自动抓拍',
  moving: '纸张移动中，请保持笔记静止…',
  settling: '画面稳定中，即将自动拍照…',
  blurry: '画面略模糊，请保持纸面平整清晰',
  ready: '已放稳，正在触发自动抓拍…',
  locked: '已锁定当前页 · 翻页或补充笔记后会自动重新抓拍',
  duplicate: '与已检查页面一致，已直接复用结果',
  already_captured: '当前页已检查 · 翻页后自动抓拍新笔记',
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
    return CAM_REASON_TEXT[reason] || '请将笔记本平铺在台灯下，放稳后自动拍照检查';
  }

  function updateStatusOnly() {
    if (!active) return;
    const el = $('#notesCamStatus');
    if (el) el.textContent = cameraStatusText();
    const prog = $('#notesStabFill');
    if (prog) {
      const pct = S.cam?.stability === 'settling' ? Math.round((S.cam.progress || 0) * 100) : S.cam?.stability === 'locked' ? 100 : 0;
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
    const stillImg = $('#notesStillImg');
    const badge = $('#notesStageBadge');
    if (!liveImg || !stillImg) return;

    if (showLive) {
      stillImg.hidden = true;
      liveImg.hidden = false;
      if (liveImg.getAttribute('src') !== app.liveSrc) {
        liveImg.src = app.liveSrc;
      }
    } else {
      if (liveImg.getAttribute('src')) liveImg.setAttribute('src', '');
      liveImg.hidden = true;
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

  function renderReport(note) {
    const tplName = note?.template_name || template.name;
    const maxScore = note?.max_score || template.max_score || 100;

    let headHTML = '';
    if (!note) {
      headHTML = `
        <div class="notes-score-card idle">
          <div class="nsc-left">
            <span class="nsc-eyebrow">预设模板 · ${esc(tplName)}</span>
            <h3 class="nsc-topic">等待放入课堂笔记</h3>
            <p class="nsc-sum">把笔记本平铺在台灯下保持静止，系统会自动抓拍、OCR 提取正文，并严格对照下方 5 项固定模板检查完整度与打分。</p>
          </div>
          <div class="nsc-score-box">
            <strong class="num">--</strong>
            <span>满分 ${maxScore}</span>
          </div>
        </div>
      `;
    } else if (note.status === 'ocr' || note.status === 'evaluating') {
      const stageText = note.status === 'ocr' ? '步骤 1/2 · 正在识别笔记正文…' : '步骤 2/2 · 正在对照预设笔记模板评估打分…';
      headHTML = `
        <div class="notes-score-card busy">
          <div class="nsc-left">
            <span class="nsc-eyebrow">${esc(tplName)} · ${esc(note.ts || '')}</span>
            <h3 class="nsc-topic">${esc(stageText)}</h3>
            <p class="nsc-sum">${note.status === 'ocr' ? '正在进行纸面校正与手写/印刷文字提取，请稍候。' : '正文已提取，Qwen 正在逐项核对笔记完整度并生成优化意见。'}</p>
          </div>
          <div class="nsc-score-box">
            <strong class="num">…</strong>
            <span>评估中</span>
          </div>
        </div>
      `;
    } else if (note.status === 'failed') {
      headHTML = `
        <div class="notes-score-card fail">
          <div class="nsc-left">
            <span class="nsc-eyebrow">${esc(tplName)} · 检查失败</span>
            <h3 class="nsc-topic">${esc(note.error_message || '笔记识别或评估失败')}</h3>
            <p class="nsc-sum">请调整笔记本位置与光线，点击上方“立即抓拍”重试。</p>
          </div>
          <div class="nsc-score-box">
            <strong class="num">!</strong>
            <span>待重试</span>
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
            <span class="nsc-eyebrow">${esc(tplName)}${timingParts ? ' · ' + esc(timingParts) : ''}</span>
            <h3 class="nsc-topic">${esc(note.detected_topic || '课堂笔记')}</h3>
            <p class="nsc-sum">${esc(note.completeness_summary || '')}</p>
          </div>
          <div class="nsc-score-box ${gCls}">
            <strong class="num">${score}</strong>
            <span>/ ${maxScore} · ${esc(grade)}</span>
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
        <div class="notes-blk-h">
          <span>固定笔记模板完整度核对（5 项）</span>
          <span class="muted">满分 ${maxScore} 分</span>
        </div>
        <div class="notes-tpl-list">
          ${checks.map((c, idx) => {
            const st = c.status || 'pending';
            const stLbl = CHECK_STATUS_LABEL[st] || '待检查';
            const scoreStr = c.score === null || c.score === undefined ? `满分 ${c.max_score}` : `${c.score} / ${c.max_score}`;
            return `
              <div class="ntpl-row st-${esc(st)}">
                <div class="ntpl-head">
                  <span class="ntpl-no num">0${idx + 1}</span>
                  <strong class="ntpl-name">${esc(c.name)}</strong>
                  <span class="ntpl-pill st-${esc(st)}">${esc(stLbl)}</span>
                  <span class="ntpl-sc num">${esc(scoreStr)}</span>
                </div>
                <p class="ntpl-find">${esc(c.finding || '')}</p>
                ${c.suggestion && st !== 'complete' ? `<p class="ntpl-sugg">建议：${esc(c.suggestion)}</p>` : ''}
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
          <div class="notes-blk-h">
            <span>优化意见</span>
            ${missing.length ? `<span class="muted">待补 ${missing.length} 项</span>` : '<span class="muted">要素齐全</span>'}
          </div>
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
          <span class="nh-lbl">本次检查（${history.length}）</span>
          ${history.map((n, i) => {
            const activeChip = note && n.note_id === note.note_id && !showLive;
            const sc = n.status === 'done' ? `${n.score}分` : n.status === 'failed' ? '失败' : '检查中';
            return `<button type="button" class="nh-btn${activeChip ? ' active' : ''}" data-note-select="${esc(n.note_id)}">#${i + 1} ${esc(n.ts || '')} · ${esc(sc)}</button>`;
          }).join('')}
        </div>`
      : '';

    const ocrBody = !note
      ? '<p class="muted">抓拍笔记后，这里会实时显示 OCR 提取出的笔记正文。</p>'
      : note.status === 'ocr'
        ? '<p class="muted">正在调用 OCR 提取笔记正文…</p>'
        : note.ocr_text
          ? `<pre class="notes-ocr-pre">${esc(note.ocr_text)}</pre>`
          : '<p class="muted">未提取到有效文字，请保持画面清晰后重试。</p>';

    body.innerHTML = `
      <div class="notes-ws">
        <div class="notes-bar">
          <button type="button" class="mini${autoOn ? ' on' : ''}" id="notesBtnAuto" aria-pressed="${autoOn}">自动抓拍：${autoOn ? '开' : '关'}</button>
          <span class="notes-cam-status" id="notesCamStatus" role="status">${esc(cameraStatusText())}</span>
          <span class="sp"></span>
          ${note ? `<button type="button" class="mini" id="notesBtnToggleView">${showLive ? '查看抓拍图' : '切回实时画面'}</button>` : ''}
          <input type="file" id="notesFileUpload" accept="image/jpeg,image/png,image/webp" hidden>
          <button type="button" class="mini" id="notesBtnUpload"${uploading ? ' disabled' : ''}>${uploading ? '上传中…' : '上传笔记'}</button>
          <button type="button" class="mini on" id="notesBtnCapture">立即抓拍</button>
        </div>
        <div class="notes-stab-bar"><i id="notesStabFill" style="width:0%"></i></div>

        <div class="notes-grid">
          <div class="notes-col-left">
            <div class="notes-stage">
              <div class="notes-stage-head">
                <span class="notes-dot${showLive ? ' live' : ''}"></span>
                <span>${showLive ? '台灯摄像头 · 实时画面' : `笔记定格抓拍 · ${esc(note?.ts || '')}`}</span>
                <span class="sp"></span>
                <span class="muted">${showLive ? '放下笔记保持静止即自动拍照' : esc(note?.source === 'auto' ? '自动抓拍' : note?.source === 'upload' ? '图片上传' : '手动抓拍')}</span>
              </div>
              <div class="notes-media">
                <img id="notesLiveImg" alt="台灯实时画面" decoding="async" hidden>
                <img id="notesStillImg" alt="笔记抓拍图" decoding="async" hidden>
                <div class="notes-stage-badge" id="notesStageBadge" hidden></div>
              </div>
            </div>
            ${historyHTML}
            <div class="notes-blk">
              <div class="notes-blk-h">
                <span>OCR 提取正文</span>
                <span class="muted">${esc(note?.ocr_source || 'PaddleOCR-VL / VLM')}</span>
              </div>
              <div class="notes-ocr-body">${ocrBody}</div>
            </div>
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
      viewLive = false;
      app.send({ type: 'notes.capture' });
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
    isActive: () => active,
  };
}
