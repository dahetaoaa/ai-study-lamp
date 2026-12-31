// 会话状态：S.d 与后端 session.snapshot 结构完全一致（由 applyServerEvent 增量维护，逐行对齐 backend/app/state.py::_apply）；
// S.ui / S.cam / S.voice 为纯前端状态。

const COMPANION_LABELS = {
  studying: '专注学习中',
  idle_pen: '停笔思考中',
  phone_detected: '检测到手机',
  posture_alert: '坐姿不良',
  away: '暂时离座',
  no_camera: '未接入摄像头',
  paused: '陪伴监测已暂停',
};

export function defaultCompanion() {
  return {
    enabled: true,
    voice_enabled: true,
    status: 'studying',
    status_label: '专注学习中',
    seated_seconds: 0,
    focused_seconds: 0,
    idle_seconds: 0,
    away_seconds: 0,
    phone_present: false,
    phone_streak: 0,
    phone_alert_count: 0,
    posture_active: false,
    posture_status: 'off',
    posture_label: '',
    posture_level: 'off',
    posture_issues: [],
    posture_alert_count: 0,
    posture_distance_cm: null,
    posture_pitch_deg: null,
    posture_calibrated: false,
    last_alert_text: '',
    last_alert_at: null,
    detector_backend: 'local_vlm',
    privacy_note: '端侧本地识别 · 画面不出设备',
  };
}

export function formatCompanionClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  if (s >= 3600) {
    const h = Math.floor(s / 3600);
    const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const r = String(s % 60).padStart(2, '0');
    return `${h}:${m}:${r}`;
  }
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function formatCompanionView(comp, { mock = false, fallbackElapsedSec = 0 } = {}) {
  const c = { ...defaultCompanion(), ...(comp || {}) };
  const enabled = c.enabled !== false;
  const voiceEnabled = c.voice_enabled !== false;
  const postureActive = Boolean(enabled && c.posture_active);
  const postureAlert = Boolean(
    enabled && !c.phone_present && (c.status === 'posture_alert' || (postureActive && c.posture_status === 'alert'))
  );
  const status = !enabled
    ? 'paused'
    : c.phone_present
      ? 'phone_detected'
      : postureAlert
        ? 'posture_alert'
        : (c.status || 'studying');
  let statusLabel = (c.status === status && c.status_label)
    ? c.status_label
    : (COMPANION_LABELS[status] || '专注学习中');
  if (status === 'posture_alert' && c.posture_label) {
    statusLabel = c.posture_label;
  } else if (postureActive && c.posture_status === 'calibrating' && status !== 'phone_detected') {
    statusLabel = '坐姿校准中';
  }

  let dotTone = 'ok';
  if (status === 'phone_detected' || status === 'posture_alert') dotTone = 'danger';
  else if (
    status === 'idle_pen'
    || status === 'away'
    || (postureActive && (c.posture_status === 'warning' || c.posture_status === 'calibrating'))
  ) dotTone = 'warn';
  else if (status === 'no_camera' || status === 'paused') dotTone = 'off';

  const seatedSec = (mock && !c.seated_seconds && enabled)
    ? Math.max(0, Math.floor(fallbackElapsedSec))
    : Math.max(0, Math.floor(Number(c.seated_seconds) || 0));
  const focusedSec = (mock && !c.focused_seconds && enabled)
    ? Math.max(0, Math.floor(fallbackElapsedSec))
    : Math.max(0, Math.floor(Number(c.focused_seconds) || 0));
  const phoneAlertCount = Math.max(0, Math.floor(Number(c.phone_alert_count) || 0));
  const postureAlertCount = Math.max(0, Math.floor(Number(c.posture_alert_count) || 0));
  const phonePresent = Boolean(enabled && (c.phone_present || status === 'phone_detected'));

  const chips = [{ cls: enabled ? 'privacy' : 'off', text: '端侧本地监测 · 画面不出设备' }];
  if (phoneAlertCount > 0) {
    chips.push({ cls: phonePresent ? 'danger' : 'warn', text: `手机提醒 ${phoneAlertCount} 次` });
  } else if (status === 'idle_pen') {
    const idleMin = Math.max(1, Math.floor((Number(c.idle_seconds) || 0) / 60));
    chips.push({ cls: 'warn', text: `停笔满 ${idleMin} 分钟` });
  } else if (status === 'away') {
    chips.push({ cls: 'warn', text: '离座暂停计时' });
  }
  if (postureAlertCount > 0) {
    chips.push({ cls: postureAlert ? 'danger' : 'warn', text: `坐姿提醒 ${postureAlertCount} 次` });
  }

  const defaultBanner = postureAlert
    ? (voiceEnabled ? `检测到${c.posture_label || '坐姿不良'} · 已先语音提醒小宇` : `检测到${c.posture_label || '坐姿不良'}`)
    : (voiceEnabled ? '检测到桌上有手机 · 已先语音提醒小宇' : '检测到桌上有手机');

  return {
    enabled,
    voiceEnabled,
    status,
    statusLabel,
    dotTone,
    seatedSeconds: seatedSec,
    seatedClock: formatCompanionClock(seatedSec),
    focusedSeconds: focusedSec,
    focusedMinutes: Math.floor(focusedSec / 60),
    phonePresent,
    phoneAlertCount,
    postureActive,
    postureAlert,
    postureAlertCount,
    postureCalibrated: Boolean(c.posture_calibrated),
    alertActive: phonePresent || postureAlert,
    bannerText: c.last_alert_text || defaultBanner,
    chips,
  };
}

export function emptyData() {
  return {
    type: 'session.snapshot',
    mode: { auto_capture: true, auto_grade: true, voice_mode: 'vad', capture_target: 'homework', voice_target: 'chat' },
    turn_seq: 0,
    active_capture_id: null,
    selected_question_uid: null,
    captures: {},
    questions: {},
    variants: {},
    notes: {},
    active_note_id: null,
    mistakes_review: { items: [], due_count: 0, active_count: 0, mastered_count: 0, freshness_pct: 100 },
    companion: defaultCompanion(),
    vocab: { active: false, status: 'idle', mode: 'shadow', source: 'en_9_u5', mistakes: [], mistakes_count: 0 },
    threads: { all: [] },
    events: [],
    study_started_at: Date.now() / 1000,
  };
}

const omit = (obj, ...keys) => {
  const o = {};
  for (const k in obj) if (!keys.includes(k)) o[k] = obj[k];
  return o;
};

/** 把一条服务端事件合并进会话数据 d（与后端 Session._apply 同语义；mock 服务端也复用它）。 */
export function applyServerEvent(d, ev) {
  const typ = ev.type;
  if (typ === 'recording.state') {
    d.recording = omit(ev, 'type');
  } else if (typ === 'capture.reused') {
    d.active_capture_id = ev.capture_id;
    d.selected_question_uid = null;
  } else if (typ === 'capture.taken') {
    d.active_capture_id = ev.capture_id;
    d.selected_question_uid = null;
    d.captures[ev.capture_id] = omit(ev, 'type');
  } else if (typ === 'page.matched') {
    const cap = d.captures[ev.capture_id] || (d.captures[ev.capture_id] = { capture_id: ev.capture_id });
    Object.assign(cap, omit(ev, 'type', 'questions'));
    cap.question_uids = ev.questions.map((q) => q.question_uid);
    for (const q of ev.questions) d.questions[q.question_uid] = { ...q, explain_text: '', board_steps: [] };
  } else if (typ.startsWith('question.') && 'question_uid' in ev) {
    const q = d.questions[ev.question_uid];
    if (!q || q.capture_id !== ev.capture_id) return;
    if (typ === 'question.explain_delta') q.explain_text = (q.explain_text || '') + ev.delta;
    else if (typ === 'question.explain_done') Object.assign(q, { explain_text: ev.full_text, board_steps: ev.board_steps });
    else Object.assign(q, omit(ev, 'type'));
  } else if (typ === 'page.grade_done') {
    if (d.captures[ev.capture_id]) d.captures[ev.capture_id].grade_result = ev;
  } else if (typ === 'timeline.event') {
    d.events.push(omit(ev, 'type'));
    d.events = d.events.slice(-200);
  } else if (typ === 'chat.user_message' || typ === 'asr.final' || typ === 'chat.message_start') {
    const key = ev.scope === 'question' ? ev.question_uid : ev.scope === 'assistant' ? 'assistant' : 'all';
    const msg = { ...ev, role: ev.role || 'user', text: ev.text || '', interrupted: false, is_barge_in: ev.is_barge_in || false };
    (d.threads[key] || (d.threads[key] = [])).push(msg);
    d.threads[key] = d.threads[key].slice(-100);
  } else if (typ === 'chat.delta' || typ === 'chat.message_done') {
    for (const messages of Object.values(d.threads)) {
      for (let i = messages.length - 1; i >= 0; i--) {
        const msg = messages[i];
        if (msg.msg_id === ev.msg_id) {
          if (typ === 'chat.delta') msg.text += ev.delta;
          else Object.assign(msg, { text: ev.full_text, interrupted: ev.interrupted, board_steps: ev.board_steps ?? null });
          return;
        }
      }
    }
  } else if (typ === 'voice.interrupted') {
    d.turn_seq = ev.new_turn_seq;
  } else if (typ === 'note.captured') {
    d.notes = d.notes || {};
    d.active_note_id = ev.note_id;
    d.notes[ev.note_id] = omit(ev, 'type');
  } else if (typ === 'note.reused') {
    d.active_note_id = ev.note_id;
  } else if (typ === 'note.ocr_done' || typ === 'note.evaluated' || typ === 'note.failed') {
    d.notes = d.notes || {};
    if (d.notes[ev.note_id]) Object.assign(d.notes[ev.note_id], omit(ev, 'type'));
  } else if (typ === 'vocab.state') {
    d.vocab = omit(ev, 'type');
  } else if (typ === 'vocab.speak') {
    if (typeof ev.turn_seq === 'number') d.turn_seq = ev.turn_seq;
  } else if (typ === 'mistakes.updated') {
    d.mistakes_review = omit(ev, 'type');
  } else if (typ === 'variant.created' || typ === 'variant.updated') {
    d.variants = d.variants || {};
    const payload = ev.variant && typeof ev.variant === 'object' ? { ...ev.variant } : omit(ev, 'type');
    const vid = payload.variant_id || ev.variant_id;
    if (vid) {
      d.variants[vid] = d.variants[vid] ? { ...d.variants[vid], ...payload } : payload;
    }
  } else if (typ === 'companion.state') {
    d.companion = { ...defaultCompanion(), ...(d.companion || {}), ...omit(ev, 'type') };
  } else if (typ === 'companion.alert') {
    const comp = d.companion || (d.companion = defaultCompanion());
    if (ev.kind === 'posture') {
      if (typeof ev.count === 'number') comp.posture_alert_count = ev.count;
      if (Array.isArray(ev.issues)) comp.posture_issues = ev.issues;
      comp.posture_active = true;
      comp.posture_status = 'alert';
      if (ev.label) comp.posture_label = ev.label;
      if (!comp.phone_present) {
        comp.status = 'posture_alert';
        comp.status_label = ev.label || COMPANION_LABELS.posture_alert;
      }
    } else {
      if (typeof ev.count === 'number') comp.phone_alert_count = ev.count;
      if (ev.kind === 'phone') {
        comp.phone_present = true;
        comp.status = 'phone_detected';
        comp.status_label = COMPANION_LABELS.phone_detected;
      }
    }
    if (ev.message) comp.last_alert_text = ev.message;
    if (ev.ts) comp.last_alert_at = ev.ts;
  }
}

export const S = {
  d: emptyData(),
  gotSnapshot: false,
  conn: 'connecting', // connecting | open | closed | mock
  mock: false,
  ui: {
    view: null, // 中栏显示的抓拍 capture_id；null = 实时画面
    nav: 'hw',
    pane: 'cam',
    failed: new Set(), // 云端/识别失败而保持 idle 的题
    explainDone: new Set(),
    explainAt: new Map(), // uid -> 最近一次 explain_delta 时间
    streamingMsgs: new Set(),
    pending: [], // 乐观显示的文字提问 {client_msg_id, key, text}
    animate: new Set(), // 下一次绘制需要播放笔迹动画的题
    fresh: new Set(), // 左栏新出现的题
    collapsed: new Set(), // 左栏已收起的题大类/分组 key
    det: null, // 刚匹配的 capture_id（画角框动画）
    unmatched: new Map(), // capture_id -> reason
  },
  cam: { status: null, stability: 'idle', progress: 0, motion_score: 0, at: 0 },
  voice: {
    speaking: false, partial: '', partialFinal: false, captionAt: 0,
    duck: false, playing: false, activeSeq: 0,
    micOn: false, holding: false,
  },
};

/** 讲解失败与判题失败分开；已确定的结果不进入失败集合。 */
export function applyQuestionError(q, ev) {
  if (!q || ev.code === 'EXPLANATION_FAILED') return false;
  if (q.status === 'judging') q.status = 'idle';
  S.ui.failed.add(q.question_uid);
  return true;
}

export const thread = (key) => S.d.threads[key] || [];
export const capOf = (uid) => S.d.captures[S.d.questions[uid]?.capture_id];

/** 计分口径与后端 engine.grade 一致：写作与听力不计。 */
export function scored(q) {
  return q && q.qtype !== 'writing' && q.qtype !== 'listening';
}

/** 题目在界面上的显示状态（后端 status + qtype + 失败标记）。 */
export function viewStatus(q) {
  if (!q) return 'none';
  if (q.qtype === 'listening') return 'listen';
  if (q.qtype === 'writing' && q.status === 'blank') return q.is_blank ? 'blank' : 'review';
  if (q.status === 'idle' && S.ui.failed.has(q.question_uid)) return 'failed';
  return q.status || 'idle';
}

export function questionGroupStats(qs) {
  const list = (qs || []).filter(Boolean);
  const sc = list.filter(scored);
  const st = { total: sc.length, right: 0, wrong: 0, blank: 0, uncertain: 0, judging: 0, idle: 0, failed: 0, review: 0, all: list.length };
  for (const q of list) {
    const v = viewStatus(q);
    if (v === 'review') st.review++;
    else if (!scored(q)) continue;
    else if (v in st) st[v]++;
  }
  st.done = st.right + st.wrong + st.blank + st.uncertain;
  return st;
}

export function captureStats(cap) {
  const qs = (cap?.question_uids || []).map((u) => S.d.questions[u]).filter(Boolean);
  return questionGroupStats(qs);
}

/** 推断题目所属题大类（优先使用后端下发的 section，缺省时按学科/题型/短文/标签归类）。 */
export function questionCategory(q, cap) {
  if (!q) return '其他题型';
  const explicit = String(q.section || '').trim();
  if (explicit) return explicit;

  const qtype = String(q.qtype || q.type || '').toLowerCase();
  const subj = String(cap?.subject || q.subject || '').toLowerCase();
  const pid = String(q.passage_id || '');
  const tag = String(q.tag || '');

  if (qtype === 'listening') return '听力理解';
  if (qtype === 'writing') return '书面表达';

  const isEn = subj === 'en' || /^(?:P_cloze|P_read|P_fill)/.test(pid) ||
    /(?:完形填空|阅读理解|阅读还原|任务型阅读|情景交际|看图写|短文填空|综合填空|课文原句翻译)/.test(tag);
  if (isEn) {
    if (pid.startsWith('P_cloze') || tag.includes('完形填空')) return '完形填空';
    if (pid === 'P_readE' || tag.includes('任务型阅读') || tag.includes('阅读还原')) return '任务型阅读';
    if (pid.startsWith('P_read') || tag.includes('阅读理解')) return '阅读理解';
    if (tag.includes('情景交际')) return '情景交际';
    if (tag.includes('看图写')) return '看图写句';
    if (pid.startsWith('P_fill') || tag.includes('短文填空') || tag.includes('综合填空')) return '短文填空';
    if (tag.includes('翻译')) return '翻译句子';
    if (qtype === 'choice') return '单项选择';
    if (qtype === 'fill') return '填空题';
    if (qtype === 'text') return '简答题';
  }

  if (qtype === 'choice') return '选择题';
  if (qtype === 'fill') return '填空题';
  if (qtype === 'math' || qtype === 'solution') return '解答题';
  if (qtype === 'text') return '简答题';
  return '其他题型';
}

export function capturesInOrder() {
  return Object.values(S.d.captures);
}

export function notesInOrder() {
  return Object.values(S.d.notes || {});
}

export function latestEvaluatedNote() {
  const done = notesInOrder().filter((n) => n && n.status === 'done' && typeof n.score === 'number');
  return done.length ? done[done.length - 1] : null;
}

export function variantsForQuestion(uid, q = null) {
  if (!uid && !q) return [];
  const question = q || (uid ? S.d.questions?.[uid] : null);
  const targetUid = uid || question?.question_uid || '';
  const baseUid = String(targetUid).split('@')[0];
  const directVid = question?.variant_id || (String(question?.bank_question_id || '').startsWith('var_') ? question.bank_question_id : '');
  return Object.values(S.d.variants || {}).filter((v) => {
    if (!v || !v.variant_id) return false;
    if (directVid && v.variant_id === directVid) return true;
    if (targetUid && v.source_question_uid === targetUid) return true;
    if (baseUid && v.source_question_uid && String(v.source_question_uid).split('@')[0] === baseUid) return true;
    return false;
  });
}
