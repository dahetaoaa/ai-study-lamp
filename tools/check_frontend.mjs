// Run with: gjs -m tools/check_frontend.mjs
// Module loading and state regression checks only; not a browser/visual test.
// GJS already exposes window as a read-only alias of the global object.
globalThis.matchMedia = () => ({ matches: false });
globalThis.fetch = undefined; // Unit tests must never hit a live backend.
const report = globalThis.print || console.log;

const { S, emptyData, applyServerEvent, applyQuestionError, captureStats, viewStatus, questionCategory, latestEvaluatedNote, formatCompanionView, variantsForQuestion } = await import('../frontend/js/store.js');
const { createPanel } = await import('../frontend/js/panel.js');
const { createSidebar, hwCategoryGroups } = await import('../frontend/js/sidebar.js');
const { createNotesView } = await import('../frontend/js/notes.js');
const { createVocabView } = await import('../frontend/js/vocab.js');
const { createMistakesView, extractChoiceLetter, isChoiceMistake } = await import('../frontend/js/mistakes.js');
const { renderCompanionDom, createHomeAndGraph } = await import('../frontend/js/home.js');
const { resolveQuestionKnowledge } = await import('../frontend/js/knowledge-link.js');
const { pickPreferredCamera, fitRotatedVideoStyle, normalizeRotation, formatCameraError, createUsbCamera } = await import('../frontend/js/usb-camera.js');
const { assistantState, assistantCaption } = await import('../frontend/js/assistant.js');
const { postureGlowState, posturePopup } = await import('../frontend/js/posture-glow.js');
await import('../frontend/js/stage.js');
await import('../frontend/js/capture-controls.js');

let checks = 0;
function assert(condition, message) {
  checks++;
  if (!condition) throw new Error(message);
}
S.d = emptyData();
S.d.selected_question_uid = 'old';
applyServerEvent(S.d, { type: 'capture.taken', capture_id: 'current' });
assert(S.d.selected_question_uid === null, 'Capture must clear old selection');
applyServerEvent(S.d, {
  type: 'page.matched', capture_id: 'current', questions: [
    { question_uid: 'q1', capture_id: 'current', qtype: 'choice', status: 'judging' },
    { question_uid: 'q2', capture_id: 'current', qtype: 'choice', status: 'right' },
  ],
});
applyServerEvent(S.d, {
  type: 'question.verdict', capture_id: 'current', question_uid: 'q1',
  status: 'uncertain', source: 'cloud_llm', model_answer: null,
});
assert(viewStatus(S.d.questions.q1) === 'uncertain', 'Uncertain state must survive merge');
const stats = captureStats(S.d.captures.current);
assert(stats.uncertain === 1 && stats.wrong === 0 && stats.right === 1, 'Uncertain must not count as wrong');
assert(stats.done === 2, 'Uncertain is a completed response, not still judging');
applyServerEvent(S.d, {
  type: 'question.explain_done', capture_id: 'current', question_uid: 'q1',
  full_text: '请补充题目条件', board_steps: [],
});
assert(S.d.questions.q1.status === 'uncertain', 'Explanation must not overwrite status');
const countBeforeReuse = Object.keys(S.d.questions).length;
S.d.selected_question_uid = 'q1';
applyServerEvent(S.d, { type: 'capture.reused', capture_id: 'current' });
assert(Object.keys(S.d.questions).length === countBeforeReuse, 'Reuse must not add questions');
assert(S.d.selected_question_uid === null && S.d.active_capture_id === 'current', 'Reuse must select existing capture');
applyServerEvent(S.d, { type: 'recording.state', active: true, id: 'rec_012345678901', enabled: true });
assert(S.d.recording.active, 'Recording state must survive event merge');
// Explain-first 正文应在 verdict 前可见，后续判分不能擦除它。
const q1 = S.d.questions.q1;
q1.status = 'judging';
q1.explain_text = '';
S.d.selected_question_uid = 'q1';
applyServerEvent(S.d, {type: 'question.explain_delta', capture_id: 'current', question_uid: 'q1', delta: '正在实时求解'});
assert(q1.explain_text === '正在实时求解' && q1.status === 'judging', 'Pre-verdict delta preserves judging state');
// 最小 DOM 桩执行真实 panel.render，不只测试 store。
const elements = new Map();
function element(key) {
  if (!elements.has(key)) elements.set(key, {
    innerHTML: '', textContent: '', style: {}, dataset: {}, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    classList: {toggle() {}, contains() { return false; }},
    setAttribute() {}, getAttribute() { return ''; }, addEventListener() {},
    querySelector() { return element(key + '/child'); },
    querySelectorAll() { return []; },
  });
  return elements.get(key);
}
const docListeners = [];
globalThis.document = {querySelector: element, querySelectorAll: () => [], addEventListener(type, fn) { docListeners.push({type, fn}); }};
const panel = createPanel({micSupport: () => 'ok'});
panel.render();
assert(element('#pBody').innerHTML.includes('正在实时求解'), 'Panel renders live text while judging');
applyServerEvent(S.d, {type: 'question.verdict', capture_id: 'current', question_uid: 'q1', status: 'right', source: 'bank'});
assert(q1.explain_text === '正在实时求解', 'Verdict must not clear earlier explanation');
assert(!applyQuestionError(q1, {code: 'EXPLANATION_FAILED'}), 'Explanation errors are not grading failures');
assert(q1.status === 'right' && !S.ui.failed.has('q1'), 'Bank verdict survives explanation error');
panel.render();
assert(element('#pBody').innerHTML.includes('题库秒判'), 'Panel labels bank verdict');
q1.status = 'judging';
assert(applyQuestionError(q1, {code: 'MODEL_RESPONSE_ERROR'}), 'Actual grading failures are recorded');
assert(q1.status === 'idle' && S.ui.failed.has('q1'), 'Actual grading failure allows retry');
q1.status = 'wrong';
q1.step_diagnosis = {orig_expr: 'x', orig_roots: '1,2', next_expr: 'y', next_roots: {}, lost_roots: 3, summary: '保留诊断说明'};
panel.render();
assert(element('#pBody').innerHTML.includes('保留诊断说明'), 'Malformed model root lists must not crash panel');

// 侧边栏按题大类分组与收起/展开回归测试
S.d = emptyData();
S.ui.collapsed.clear();
S.ui.nav = 'hw';
applyServerEvent(S.d, { type: 'capture.taken', capture_id: 'cap_m1', ts: '20:00:01' });
applyServerEvent(S.d, {
  type: 'page.matched', capture_id: 'cap_m1', subject: 'math', page_no: 1, paper_id: 'm1',
  questions: [
    { question_uid: 'm_q1', capture_id: 'cap_m1', no: '1', qtype: 'choice', section: '选择题', stem: '方程定义', status: 'right' },
    { question_uid: 'm_q2', capture_id: 'cap_m1', no: '2', qtype: 'fill', section: '填空题', stem: '顶点坐标', status: 'wrong', tag: '二次函数' },
    { question_uid: 'm_q3', capture_id: 'cap_m1', no: '3', qtype: 'math', stem: '求抛物线解析式', status: 'idle' },
  ],
});
assert(questionCategory(S.d.questions.m_q3, S.d.captures.cap_m1) === '解答题', 'Fallback math category resolves to 解答题');
const { groups } = hwCategoryGroups();
assert(groups.length === 3 && groups.map((g) => g.title).join(',') === '选择题,填空题,解答题', 'Questions grouped in canonical category order');
const sidebar = createSidebar({ select() {}, setView() {}, narrow: () => false });
sidebar.render();
const sideHtml = element('#sideBody').innerHTML;
assert(sideHtml.includes('选择题') && sideHtml.includes('填空题') && sideHtml.includes('解答题'), 'Sidebar renders all category headers');
assert(sideHtml.includes('全部收起') && sideHtml.includes('aria-expanded="true"'), 'Groups start expanded with collapse-all toggle');
S.ui.collapsed.add(groups[0].key);
sidebar.render();
assert(element('#sideBody').innerHTML.includes('class="cat-grp collapsed'), 'Collapsed state persists across sidebar render');
assert(sidebar.expandForQuestion('m_q1') === true && !S.ui.collapsed.has(groups[0].key), 'expandForQuestion re-opens collapsed category');
S.ui.nav = 'mistakes';
sidebar.render();
assert(element('#sideBody').innerHTML.includes('错题分类') && element('#sideBody').innerHTML.includes('二次函数'), 'Mistakes tab uses collapsible category groups');

// 笔记检查状态与渲染回归测试
S.d = emptyData();
applyServerEvent(S.d, { type: 'note.captured', note_id: 'note_1', image_url: '/api/notes/note_1.jpg', ts: '21:10:00', source: 'auto', status: 'ocr', ocr_text: '' });
applyServerEvent(S.d, { type: 'note.ocr_done', note_id: 'note_1', ocr_text: '21.2.3 因式分解法', ocr_source: 'ocr_vllm:PaddleOCR-VL-1.6', status: 'evaluating' });
applyServerEvent(S.d, {
  type: 'note.evaluated', note_id: 'note_1', status: 'done', score: 86, max_score: 100, grade: '良好',
  detected_topic: '数学 · 一元二次方程', completeness_summary: '结构清晰，建议补充丢根易错提醒。',
  template_name: '标准五要素课堂笔记模板',
  template_checks: [{ key: 'title_meta', name: '标题与知识定位', max_score: 15, score: 14, status: 'complete', finding: '标题明确', suggestion: '保持' }],
  missing_items: ['丢根提醒'], suggestions: ['红笔补全x=0的检查提醒'],
});
assert(latestEvaluatedNote()?.score === 86, 'Latest evaluated note score tracked');
const notesView = createNotesView({ liveSrc: 'api/camera/stream', send() {}, toast() {} });
notesView.setActive(true);
const notesHtml = element('#vfBody').innerHTML;
assert(notesHtml.includes('86') && notesHtml.includes('标准五要素课堂笔记模板') && !notesHtml.includes('OCR 提取正文'), 'Notes view renders score and preset template with full-height camera (no OCR box)');
notesView.setActive(false);

// 单词背诵闯关状态与渲染回归测试
S.d = emptyData();
applyServerEvent(S.d, {
  type: 'vocab.state',
  active: true, mode: 'quiz', source: 'en_9_u5', source_label: '九年级全一册 · Unit 5',
  status: 'retry', total: 12, index: 1, attempts: 1, hearts: 5, max_hearts: 5, xp: 15, streak: 0,
  hint_letter: 'G', last_transcript: 'grass', last_feedback: '不对哦，提示：首字母是 G，再念一次',
  current: {
    word: 'glass', pos: 'n.', meaning: '玻璃', phonetic: '/ɡlɑːs/',
    phrases: [{ en: 'made of glass', zh: '由玻璃制成', masked_en: 'made of ____' }],
  },
  mistakes: [], mistakes_count: 0,
});
const vocabView = createVocabView({ send() {}, toast() {}, micSupport: () => 'ok' });
await vocabView.setActive(true);
const vocabHtml = element('#vfBody').innerHTML;
assert(vocabHtml.includes('玻璃') && vocabHtml.includes('made of ____') && vocabHtml.includes('再试一次'), 'Vocab quiz retry masks phrase and shows hint');
assert(!vocabHtml.includes('made of glass'), 'Vocab quiz hidden state must not spoil unmasked phrase');
vocabView.setActive(false);

// 04 错题复习状态同步、遗忘曲线无纸化快刷（选择题防剧透点选即判 + 主观题核对自评）回归测试
S.d = emptyData();
assert(extractChoiceLetter('B. x²-3=0') === 'B' && extractChoiceLetter('A') === 'A', 'Choice letter extraction handles full option text');
assert(!isChoiceMistake({ qtype: 'fill', options: ['a', 'an', 'the'], model_answer: 'a book' }), 'Word-bank fill item without choice prefixes must not be misclassified as choice');
applyServerEvent(S.d, {
  type: 'mistakes.updated',
  due_count: 2,
  active_count: 2,
  mastered_count: 1,
  freshness_pct: 58,
  items: [
    {
      mistake_id: 'mk_choice_1',
      key: 'math:方程x2-1=0的解是()',
      subject: 'math',
      no: '2',
      qtype: 'choice',
      stem: '方程 x² - 1 = 0 的解是（ ）',
      options: ['A. x₁=1, x₂=-1', 'B. x=1', 'C. x=-1', 'D. x=0'],
      passage: '',
      tag: '平方根解方程',
      student_answer: 'C',
      model_answer: 'A. x₁=1, x₂=-1',
      error_note: '漏掉了负根',
      error_step_desc: '',
      explain_text: '开平方应得正负两个根。',
      board_steps: [{ latex: 'x = \\pm 1', label: '开平方' }],
      wrong_count: 2,
      review_count: 0,
      stage: 0,
      is_due: true,
      next_review_at: 0,
      mastered: false,
    },
    {
      mistake_id: 'mk_fill_2',
      key: 'en:theringis_ofsilver',
      subject: 'en',
      no: '5',
      qtype: 'fill',
      stem: 'The ring is ____ (make) of silver.',
      options: [],
      passage: 'Traditional crafts in China.',
      tag: '一般现在时的被动语态',
      student_answer: 'make',
      model_answer: 'made',
      error_note: 'be made of 用过去分词',
      error_step_desc: '',
      explain_text: '主语 ring 与 make 为被动关系，填 made。',
      board_steps: [],
      wrong_count: 1,
      review_count: 1,
      stage: 1,
      is_due: true,
      next_review_at: 0,
      mastered: false,
    },
  ],
});
assert(S.d.mistakes_review.due_count === 2 && S.d.mistakes_review.freshness_pct === 58, 'mistakes.updated syncs into session store');
const mistakesView = createMistakesView({ send() {}, toast() {} });
await mistakesView.setActive(true);
const mkArchHtml = element('#vfBody').innerHTML;
assert(mkArchHtml.includes('开始到期快刷（2 题）') && mkArchHtml.includes('平方根解方程') && mkArchHtml.includes('单独重练'), 'Mistakes view renders summary strip and archive list');
assert(mistakesView.startDrill() === true, 'Quick drill starts with due items');
const mkDrillBefore = element('#vfBody').innerHTML;
assert(mkDrillBefore.includes('1 / 2') && mkDrillBefore.includes('第 1 轮复习 · 下次间隔 1 天'), 'Quick drill renders progress and forgetting curve badge');
assert(!mkDrillBefore.includes('当时错答') && !mkDrillBefore.includes('漏掉了负根'), 'Quick drill hides original wrong answer and explanation before answering');
await mistakesView.chooseOption('A');
const mkDrillAfterChoice = element('#vfBody').innerHTML;
assert(mkDrillAfterChoice.includes('本次复习通过') && mkDrillAfterChoice.includes('当时错答') && mkDrillAfterChoice.includes('开平方应得正负两个根'), 'Selecting choice option grades immediately and reveals explanation');
mistakesView.nextDrillCard();
const mkFillBefore = element('#vfBody').innerHTML;
assert(mkFillBefore.includes('2 / 2') && mkFillBefore.includes('查看解析核对') && !mkFillBefore.includes('主语 ring 与 make 为被动关系'), 'Fill drill hides explanation until reveal button clicked');
mistakesView.revealAnswer('made');
const mkFillRevealed = element('#vfBody').innerHTML;
assert(mkFillRevealed.includes('已掌握（推后复习）') && mkFillRevealed.includes('还是不会（重新排期）') && mkFillRevealed.includes('主语 ring 与 make 为被动关系'), 'Reveal displays model answer and self-check buttons');
await mistakesView.submitSelfCheck('correct');
mistakesView.nextDrillCard();
const mkDoneHtml = element('#vfBody').innerHTML;
assert(mkDoneHtml.includes('已完成 2 道错题无纸化复习') && S.d.mistakes_review.due_count === 0, 'Completing drill updates due_count and shows completion card');
mistakesView.setActive(false);

// 端侧桌面陪伴监测（companion.state / companion.alert / 左侧栏实时联动）回归测试
S.d = emptyData();
assert(S.d.companion.status === 'studying' && S.d.companion.phone_alert_count === 0, 'Initial companion state initialized in emptyData');
applyServerEvent(S.d, {
  type: 'companion.state',
  enabled: true,
  voice_enabled: true,
  status: 'studying',
  status_label: '专注学习中',
  seated_seconds: 754,
  focused_seconds: 720,
  idle_seconds: 0,
  away_seconds: 0,
  phone_present: false,
  phone_alert_count: 0,
});
renderCompanionDom(S.d.companion, { mock: false });
assert(element('#railLampStatus').textContent === '专注学习中', 'Rail status label shows studying');
assert(element('#railSeatClock').textContent === '12:34' && element('#studyMin').textContent === '12', 'Rail seated clock and focus minutes reflect real seconds');
assert(element('#railPostureDot').className.includes('ok') && element('#railPhoneBanner').hidden === true, 'Studying shows green dot and hides phone banner');
assert(element('#railPostureTags').innerHTML.includes('端侧本地监测 · 画面不出设备') && !element('#railPostureTags').innerHTML.includes('视距 38 cm'), 'Privacy chip replaces hardcoded posture chip');

applyServerEvent(S.d, {
  type: 'companion.alert',
  kind: 'phone',
  message: '检测到桌上有手机 · 已先语音提醒小宇',
  count: 2,
  ts: '20:35:10',
});
assert(S.d.companion.phone_present === true && S.d.companion.phone_alert_count === 2 && S.d.companion.status === 'phone_detected', 'companion.alert merges phone status and count');
renderCompanionDom(S.d.companion, { mock: false });
assert(element('#railPostureDot').className.includes('danger') && element('#railLampStatus').textContent === '检测到手机', 'Phone alert switches dot to danger and status to 检测到手机');
assert(element('#railPhoneBanner').hidden === false && element('#railPhoneBanner').textContent.includes('已先语音提醒小宇'), 'Phone alert reveals active alert banner');
assert(element('#railPostureTags').innerHTML.includes('手机提醒 2 次'), 'Phone alert count chip rendered');

applyServerEvent(S.d, { type: 'companion.state', enabled: false, voice_enabled: false, status: 'paused', status_label: '陪伴监测已暂停', phone_present: false });
const pausedView = formatCompanionView(S.d.companion);
assert(pausedView.dotTone === 'off' && pausedView.status === 'paused', 'Paused state maps to gray off dot');
renderCompanionDom(S.d.companion, { mock: false });
assert(element('#companionVoiceBtn').textContent === '静音' && element('#companionToggleBtn').textContent === '恢复', 'Mute and pause toggle labels update on state change');

// 05 同考点变式题生成、SymPy/双检验算标识、隐藏参考解答防剧透、小票打印弹窗与掌握度闭环回归测试
S.d = emptyData();
S.ui.varSolOpen = new Set();
applyServerEvent(S.d, { type: 'capture.taken', capture_id: 'cap_v1', ts: '21:30:00' });
applyServerEvent(S.d, {
  type: 'page.matched',
  capture_id: 'cap_v1',
  subject: 'math',
  page_no: 1,
  paper_id: 'p_v1',
  questions: [
    {
      question_uid: 'vq_1',
      capture_id: 'cap_v1',
      no: '1',
      qtype: 'fill',
      stem: '解方程：x² = 3x',
      tag: '因式分解法',
      status: 'wrong',
      student_display: 'x=3',
      model_answer: 'x₁=0, x₂=3',
      error_note: '两边同除以 x 漏掉根 x=0',
    },
  ],
});
S.d.selected_question_uid = 'vq_1';
panel.render();
const varEmptyHtml = element('#pBody').innerHTML;
assert(varEmptyHtml.includes('生成同考点变式题') && varEmptyHtml.includes('var-gen-btn primary'), 'Wrong question renders prominent variant generator CTA');

applyServerEvent(S.d, {
  type: 'variant.created',
  variant: {
    variant_id: 'var_test_01',
    source_question_uid: 'vq_1',
    subject: 'math',
    qtype: 'fill',
    stem: '解方程：(x - 2)² = 2(x - 2)',
    options: [],
    answer: '2, 4',
    answer_display: 'x₁ = 2, x₂ = 4',
    solution_steps: ['移项提公因式得 (x-2)(x-4)=0', '故 x₁=2, x₂=4'],
    trap_note: '切勿约去含未知数因式 (x-2)',
    tag: '因式分解法',
    verified: true,
    verified_by: 'sympy',
    verification_detail: 'SymPy 实数根集验算通过：{2, 4}',
    printed: false,
    status: 'pending',
    created_at: 1700000100,
  },
});
assert(variantsForQuestion('vq_1').length === 1, 'variant.created indexes variant under source question');
panel.render();
const varPendingHtml = element('#pBody').innerHTML;
assert(varPendingHtml.includes('SymPy 验算通过') && varPendingHtml.includes('待练习'), 'Variant card renders SymPy verification badge and pending status');
assert(varPendingHtml.includes('打印小票') && varPendingHtml.includes('核对答案') && varPendingHtml.includes('查看参考解答'), 'Variant card renders print, check, and collapsible solution buttons');
assert(!varPendingHtml.includes('x₁ = 2, x₂ = 4') && !varPendingHtml.includes('移项提公因式得'), 'Variant card hides reference answer and steps by default so student tries first');

panel.openReceiptModal(S.d.variants.var_test_01, '');
const rcpHtml = element('#receiptModalBody').innerHTML;
assert(element('#receiptModal').hidden === false && rcpHtml.includes('AI学伴 · 变式练习') && rcpHtml.includes('放回台灯下自动识别批改'), 'Receipt modal opens with monochrome slip header and lamp instructions');
assert(!rcpHtml.includes('x₁ = 2, x₂ = 4') && !rcpHtml.includes('移项提公因式得'), 'Receipt slip never leaks answer or solution steps');
panel.closeReceiptModal();
assert(element('#receiptModal').hidden === true, 'closeReceiptModal hides modal');

panel.toggleVariantSolution('var_test_01');
assert(element('#pBody').innerHTML.includes('x₁ = 2, x₂ = 4') && element('#pBody').innerHTML.includes('移项提公因式得'), 'Expanding 查看参考解答 reveals answer and solution steps');

applyServerEvent(S.d, {
  type: 'variant.updated',
  variant_id: 'var_test_01',
  status: 'right',
  student_answer: '2, 4',
  mastery_before: 41,
  mastery_after: 73,
});
panel.render();
const varRightHtml = element('#pBody').innerHTML;
assert(varRightHtml.includes('已答对 · 掌握度上升') && varRightHtml.includes('41% → 73%'), 'variant.updated updates status pill and renders mastery gain');

// Escape closes the receipt before the app-level deselection shortcut.
panel.openReceiptModal(S.d.variants.var_test_01);
let stopped = false;
for (const { type, fn } of docListeners) {
  if (type === 'keydown' && !stopped) fn({ key: 'Escape', preventDefault() {}, stopImmediatePropagation() { stopped = true; } });
}
assert(stopped && element('#receiptModal').hidden, 'Receipt Escape stops later capture handlers');

S.mock = true;
const checked = await panel.checkVariant('var_test_01', 'x₂=4, x₁=2');
assert(checked.status === 'right', 'Mock math checker handles reordered labelled roots');
S.mock = false;
let finishPrint;
globalThis.fetch = () => new Promise((resolve) => { finishPrint = resolve; });
const pendingPrint = panel.printVariant('var_test_01');
panel.closeReceiptModal(); // Route change while HTTP print is in flight.
finishPrint({ ok: true, json: async () => ({ mode: 'browser_receipt', printed: false, variant: S.d.variants.var_test_01 }) });
await pendingPrint;
assert(element('#receiptModal').hidden, 'Delayed print never reopens receipt after route change');

// A failed save must not advance the forgetting curve, and old drill responses
// must not write into an exited or newly started drill.
S.d = emptyData();
const mistake = { mistake_id: 'mk_async', subject: 'math', qtype: 'choice', stem: 'Choose the answer', options: ['A. one', 'B. two'], model_answer: 'A', stage: 0, next_review_at: 0, is_due: false };
S.d.mistakes_review = { items: [mistake], due_count: 1, active_count: 1, mastered_count: 0, freshness_pct: 25 };
let noticeCount = 0;
const asyncMistakes = createMistakesView({ toast() {}, onMistakesChanged() { noticeCount++; } });
globalThis.fetch = undefined;
await asyncMistakes.setActive(true);
assert(asyncMistakes.startDrill(), 'Due timestamp takes precedence over a stale is_due flag');
globalThis.fetch = async () => ({ ok: false, status: 500 });
assert(await asyncMistakes.chooseOption('A') === null, 'Review HTTP failure is surfaced');
assert(S.d.mistakes_review.items[0].stage === 0, 'Failed review leaves stored stage unchanged');
assert(await asyncMistakes.deleteMistake('mk_async') === false && S.d.mistakes_review.items.length === 1, 'Failed delete preserves the mistake');
let finishReview;
globalThis.fetch = () => new Promise((resolve) => { finishReview = resolve; });
const pendingReview = asyncMistakes.chooseOption('A');
asyncMistakes.exitDrill();
finishReview({ ok: true, json: async () => ({ record: { ...mistake, stage: 1, next_review_at: Date.now() / 1000 + 86400 }, stats: { due_count: 0 } }) });
await pendingReview;
assert(S.d.mistakes_review.items[0].stage === 1 && noticeCount === 1, 'Exited drill safely settles its save and updates rail');
S.mock = true;
globalThis.fetch = () => { throw new Error('Mock must not fetch'); };
assert(await asyncMistakes.deleteMistake('mk_async') && S.d.mistakes_review.items.length === 0, 'Mock delete never changes live server data');
S.mock = false;
globalThis.fetch = undefined;

// 06 错题关联知识点解析 + 三版网状知识图谱样式切换回归测试
const kpMath = resolveQuestionKnowledge({ tag: '直接开平方法解一元二次方程', stem: 'x²-1=0' }, { subject: 'math' });
assert(kpMath.macroId === 'mn_quad_eq' && kpMath.nodeKey === '21.2.1' && kpMath.keyPoints.length >= 1, 'Math wrong question maps to macro hub, section, and key points');
const kpEn = resolveQuestionKnowledge({ tag: '一般现在时的被动语态', stem: 'made of glass' }, { subject: 'en' });
assert(kpEn.macroId === 'gc_passive' && kpEn.nodeKey === 'en_9_u5', 'English wrong question maps to passive voice hub and unit');

globalThis.location = { hash: '#math' };
globalThis.history = { replaceState() {} };
globalThis.requestAnimationFrame = (fn) => fn();
const homeCtrl = createHomeAndGraph({ onRouteChange() {} });
assert(homeCtrl.state.kgStyle === 'radial' && homeCtrl.state.kgTerm === '9a', 'Default knowledge graph style is radial (style 3) and default term is 9a');
await homeCtrl.navigate('math', { macroId: 'mn_quad_eq', nodeKey: '21.2.3', fromQuestionUid: 'vq_1', fromQuestionNo: '1' });
assert(element('#kgCanvas').innerHTML.includes('kg-radial-shell') && element('#kgCanvas').innerHTML.includes('rm-leaf-row') && element('#kgReturnHw').hidden === false, 'Default graph opens in Style 3 radial mindmap with 3-tier leaf points and return-to-homework button');
await homeCtrl.setTerm('7a');
assert(homeCtrl.state.kgTerm === '7a' && element('#kgCanvas').innerHTML.includes('一次方程与不等式') && element('#kgCanvas').innerHTML.includes('3.2'), 'Switching term to 7a updates active macro hub and section progress');
await homeCtrl.setTerm('9b');
assert(homeCtrl.state.kgTerm === '9b' && element('#kgCanvas').innerHTML.includes('相似、三角函数与视图') && element('#kgCanvas').innerHTML.includes('27.2'), 'Switching term to 9b updates active macro hub and section progress');
await homeCtrl.setTerm('9a');
homeCtrl.setStyle('net');
assert(element('#kgCanvas').innerHTML.includes('kg-net-shell') && element('#kgCanvas').innerHTML.includes('21.2.3'), 'Style 1 net still supported programmatically');
homeCtrl.setStyle('lane');
assert(element('#kgCanvas').innerHTML.includes('kg-lane-shell') && element('#kgCanvas').innerHTML.includes('数与代数'), 'Style 2 lane still supported programmatically');
homeCtrl.setStyle('radial');
assert(element('#kgCanvas').innerHTML.includes('kg-radial-shell'), 'Style 3 radial switches back cleanly');

// 07 macOS USB 外接摄像头优选、标签回退、画面旋转适配回归测试
const macDevices = [
  { deviceId: 'ft-1', label: 'FaceTime HD Camera (Built-in)' },
  { deviceId: 'ip-1', label: 'iPhone Camera (Continuity)' },
  { deviceId: 'usb-1', label: 'Logitech Brio 4K USB Camera' },
];
assert(pickPreferredCamera(macDevices)?.deviceId === 'usb-1', 'macOS defaults to external USB camera over FaceTime and Continuity iPhone');
assert(pickPreferredCamera(macDevices, 'stale-id', 'Logitech Brio 4K USB Camera')?.deviceId === 'usb-1', 'Falls back to saved label when macOS Safari rotates deviceId');
assert(pickPreferredCamera(macDevices, 'ft-1', '')?.deviceId === 'ft-1', 'Explicit saved deviceId is honored');
assert(normalizeRotation(450) === 90 && normalizeRotation(-90) === 270, 'Rotation normalizes to 0/90/180/270');
const rotStyle = fitRotatedVideoStyle(800, 600, 1920, 1080, 90);
assert(rotStyle.width === '600px' && rotStyle.height === '338px' && rotStyle.transform.includes('rotate(90deg)'), '90-degree rotated USB video fits cleanly inside container without clipping');
assert(formatCameraError({ name: 'NotAllowedError' }).includes('macOS'), 'Permission error includes macOS guidance');
const usbCtrl = createUsbCamera({ toast() {}, send() {} });
assert(usbCtrl.isActive() === false && usbCtrl.getRotation() === 0, 'USB camera controller initializes cleanly in headless check');

// 全局语音助手：独立线程、状态与字幕
S.d = emptyData();
applyServerEvent(S.d, { type: 'asr.final', msg_id: 'as1', scope: 'assistant', question_uid: null, text: '今天作业怎么样' });
applyServerEvent(S.d, { type: 'chat.message_start', msg_id: 'as2', scope: 'assistant', question_uid: null, role: 'assistant' });
applyServerEvent(S.d, { type: 'chat.delta', msg_id: 'as2', delta: '今天还没有批改记录。' });
assert(S.d.threads.all.length === 0 && S.d.threads.assistant.length === 2, 'Assistant messages stay out of the homework thread');
const quietVoice = { micOn: true, playing: false, pendingTTS: false, speaking: false, partial: '', partialFinal: true };
const shown = assistantCaption(S.d.threads.assistant, quietVoice, new Set());
assert(shown.question === '今天作业怎么样' && shown.answer === '今天还没有批改记录。', 'Caption shows the last exchange');
assert(assistantCaption(S.d.threads.assistant, { ...quietVoice, partial: '错题', partialFinal: false }, new Set()).answer === '', 'Live transcript replaces the previous answer');
const stOf = (voice = {}, rest = {}) => assistantState({ enabled: true, voice: { ...quietVoice, ...voice }, mode: 'vad', conn: 'open', audioRunning: true, streaming: false, micError: '', ...rest });
assert(stOf() === 'listening' && stOf({ speaking: true }) === 'hearing' && stOf({ playing: true }) === 'speaking', 'Assistant follows voice activity');
assert(stOf({}, { audioRunning: false }) === 'blocked' && stOf({ micOn: false }) === 'off', 'Assistant reports why it is not listening');
assert(stOf({ playing: true }, { enabled: false }) === 'off', 'Assistant switch stays off while other speech plays');

// 坐姿摄像头自动选择
const { createFramePacer } = await import('../frontend/js/frame-pacer.js');
{
  let clock = 0;
  const pacer = createFramePacer({ fps: 20, now: () => clock });
  const roundTrip = (ms) => { pacer.sent(); clock += ms; pacer.done(); };
  assert(pacer.windowSize() === 2, 'Pacer starts with a small window');
  roundTrip(300);
  assert(pacer.windowSize() === 7, 'Pacer widens the window on a distant link');
  for (let i = 0; i < 20; i += 1) roundTrip(900);
  assert(pacer.windowSize() === 1, 'Pacer narrows the window when frames queue up');
  pacer.reset();
  roundTrip(10);
  assert(pacer.windowSize() === 2, 'Pacer keeps a small window on a local link');
}
const { pickPostureCamera } = await import('../frontend/js/posture-companion.js');
const cams = [{ deviceId: 'desk', label: 'USB 高拍仪' }, { deviceId: 'web', label: 'HD Webcam' }, { deviceId: 'mac', label: 'FaceTime HD Camera' }];
assert(pickPostureCamera(cams).deviceId === 'mac' && pickPostureCamera(cams.slice(0, 2)).deviceId === 'web', 'Posture prefers a camera facing the student');
assert(pickPostureCamera(cams, { savedId: 'web' }).deviceId === 'web', 'Posture reuses the last chosen camera');
assert(pickPostureCamera([cams[1]], { deskId: 'web', deskActive: true }) === null, 'Posture never takes the active homework camera');

// 坐姿光效：级别与弹窗开合
const badPosture = { enabled: true, posture_active: true, posture_status: 'alert', posture_level: 'persistent', posture_label: '低头' };
assert(postureGlowState(badPosture).level === 'persistent' && postureGlowState(badPosture).label === '低头', 'Glow follows posture level');
assert(postureGlowState({ ...badPosture, enabled: false }).level === 'off' && postureGlowState(null).level === 'off', 'No glow when paused or disconnected');
assert(posturePopup('deviating', false).open === false && posturePopup('persistent', false).open === true, 'Popup waits for persistent bad posture');
assert(posturePopup('persistent', true).open === false && posturePopup('off', true).dismissed === false, 'Dismissal lasts until posture recovers');

report(`Frontend modules loaded; ${checks} state and rendering regression checks passed.`);
