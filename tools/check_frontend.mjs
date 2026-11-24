// Run with: gjs -m tools/check_frontend.mjs
// Module loading and state regression checks only; not a browser/visual test.
// GJS already exposes window as a read-only alias of the global object.
globalThis.matchMedia = () => ({ matches: false });

const { S, emptyData, applyServerEvent, applyQuestionError, captureStats, viewStatus, questionCategory, latestEvaluatedNote } = await import('../frontend/js/store.js');
const { createPanel } = await import('../frontend/js/panel.js');
const { createSidebar, hwCategoryGroups } = await import('../frontend/js/sidebar.js');
const { createNotesView } = await import('../frontend/js/notes.js');
const { createVocabView } = await import('../frontend/js/vocab.js');
await import('../frontend/js/stage.js');
await import('../frontend/js/capture-controls.js');

function assert(condition, message) {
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
globalThis.document = {querySelector: element, querySelectorAll: () => []};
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
assert(notesHtml.includes('21.2.3 因式分解法') && notesHtml.includes('86') && notesHtml.includes('标准五要素课堂笔记模板'), 'Notes view renders OCR text, score and preset template');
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
print('Frontend modules loaded; 31 state and rendering regression checks passed.');
