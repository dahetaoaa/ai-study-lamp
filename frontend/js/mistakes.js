// 04 错题复习工作台：错题持久化同步、艾宾浩斯遗忘曲线排程、无纸化快刷（选择题点选即判 / 主观题核对自评）与错题档案管理。

import { S } from './store.js';
import { $, esc, rich, tex, subjectName } from './util.js';

const STAGE_NEXT_DAYS = { 0: 1, 1: 3, 2: 7, 3: 0 };

export function extractChoiceLetter(raw) {
  const s = String(raw || '').trim();
  if (!s) return '';
  if (/^[A-Ga-g]$/.test(s)) return s.toUpperCase();
  const lead = s.match(/^\s*[\(（\[]?\s*([A-Ga-g])\s*(?:[\)）\]\.、．:：\s-]|$)/);
  if (lead) return lead[1].toUpperCase();
  const cn = s.match(/(?:选|答案(?:为|是)?)\s*([A-Ga-g])(?![A-Za-z])/i);
  if (cn) return cn[1].toUpperCase();
  return '';
}

export function normalizeChoiceOptions(item) {
  const rawOpts = Array.isArray(item?.options) ? item.options.filter((x) => String(x || '').trim()) : [];
  if (rawOpts.length) {
    return rawOpts.map((opt, idx) => {
      const str = String(opt).trim();
      const m = str.match(/^\s*([A-Ga-g])\s*[.、．:：)）]\s*(.*)$/s);
      if (m) {
        return { letter: m[1].toUpperCase(), label: m[2].trim() || str };
      }
      return { letter: String.fromCharCode(65 + idx), label: str };
    });
  }
  if (String(item?.qtype || '').toLowerCase() === 'choice') {
    return ['A', 'B', 'C', 'D'].map((L) => ({ letter: L, label: `选项 ${L}` }));
  }
  return [];
}

export function isChoiceMistake(item) {
  const qtype = String(item?.qtype || '').toLowerCase();
  if (qtype === 'choice') return Boolean(extractChoiceLetter(item?.model_answer));
  return Array.isArray(item?.options) && item.options.length >= 2 && Boolean(extractChoiceLetter(item?.model_answer));
}

export function stageBadgeLabel(stage, mastered = false) {
  const st = Math.max(0, Number(stage) || 0);
  if (mastered || st >= 4) return '已掌握 · 巩固重练';
  const roundNo = st + 1;
  const nextDays = STAGE_NEXT_DAYS[st] ?? 0;
  if (nextDays > 0) return `第 ${roundNo} 轮复习 · 下次间隔 ${nextDays} 天`;
  return `第 ${roundNo} 轮复习 · 答对即标记已掌握`;
}

export function formatScheduleBadge(item, nowSec = Date.now() / 1000) {
  if (!item) return '';
  if (item.mastered || Number(item.stage) >= 4) {
    return '已掌握 · 完成 4 轮巩固';
  }
  const nra = Number(item.next_review_at || 0);
  const due = item.is_due !== undefined ? Boolean(item.is_due) : nra <= nowSec;
  if (due) {
    return `到期复习 · 第 ${(Number(item.stage) || 0) + 1} 轮`;
  }
  const remainSec = Math.max(0, nra - nowSec);
  const remainDays = Math.ceil(remainSec / 86400);
  const dt = new Date(nra * 1000);
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  return `${remainDays} 天后复习（${mm}-${dd}）`;
}

function boardStepsHTML(steps) {
  if (!Array.isArray(steps) || !steps.length) return '';
  return `<div class="mk-board">${steps.map((b, idx) => `
    <div class="mk-board-row">
      <span class="mk-bn num">${idx + 1}</span>
      <span class="mk-bm">${b.latex ? tex(b.latex) : rich(b.text || '')}</span>
      ${b.label ? `<span class="mk-bl">${esc(b.label)}</span>` : ''}
    </div>
  `).join('')}</div>`;
}

function isItemDue(item, nowSec = Date.now() / 1000) {
  if (!item || item.mastered || Number(item.stage) >= 4) return false;
  if (typeof item.is_due === 'boolean') return item.is_due;
  return Number(item.next_review_at || 0) <= nowSec;
}

function localApplyReview(item, result, userAnswer = '') {
  const nowSec = Math.floor(Date.now() / 10) / 100;
  const next = { ...item };
  if (result === 'correct') {
    const newStage = Math.min(4, (Number(next.stage) || 0) + 1);
    next.stage = newStage;
    next.review_count = (Number(next.review_count) || 0) + 1;
    next.last_reviewed_at = nowSec;
    if (newStage >= 4) {
      next.mastered = true;
      next.next_review_at = null;
      next.is_due = false;
    } else {
      const days = { 1: 1, 2: 3, 3: 7 }[newStage] || 7;
      next.mastered = false;
      next.next_review_at = nowSec + days * 86400;
      next.is_due = false;
    }
  } else {
    next.stage = 0;
    next.wrong_count = (Number(next.wrong_count) || 0) + 1;
    next.review_count = (Number(next.review_count) || 0) + 1;
    next.mastered = false;
    next.last_reviewed_at = nowSec;
    next.last_wrong_at = nowSec;
    next.next_review_at = nowSec;
    next.is_due = true;
  }
  if (userAnswer) next.last_review_answer = userAnswer;
  return next;
}

function recomputeLocalSummary(items) {
  const nowSec = Date.now() / 1000;
  const list = Array.isArray(items) ? items : [];
  let dueCount = 0;
  let activeCount = 0;
  let masteredCount = 0;
  let scoreSum = 0;
  for (const r of list) {
    if (r.mastered || Number(r.stage) >= 4) {
      masteredCount++;
      scoreSum += 1.0;
    } else {
      activeCount++;
      const st = Math.max(0, Math.min(3, Number(r.stage) || 0));
      if (isItemDue(r, nowSec)) {
        dueCount++;
        scoreSum += 0.25 + 0.10 * st;
      } else {
        scoreSum += 0.75 + 0.07 * st;
      }
    }
  }
  const freshnessPct = list.length ? Math.max(0, Math.min(100, Math.round((scoreSum * 100) / list.length))) : 100;
  return {
    items: list,
    due_count: dueCount,
    active_count: activeCount,
    mastered_count: masteredCount,
    freshness_pct: freshnessPct,
  };
}

export function createMistakesView(app) {
  let active = false;
  let filterMode = 'all'; // due | all | mastered
  let subjectFilter = 'all'; // all | math | en
  let drill = null;

  function reviewState() {
    const mr = S.d.mistakes_review;
    if (mr && Array.isArray(mr.items)) return mr;
    return { items: [], due_count: 0, active_count: 0, mastered_count: 0, freshness_pct: 100 };
  }

  async function fetchMistakes() {
    if (typeof fetch !== 'function') return;
    try {
      const r = await fetch('api/mistakes?filter=all&subject=all');
      if (r.ok) {
        const data = await r.json();
        const stats = data.overall_stats || data.stats || data;
        S.d.mistakes_review = {
          items: Array.isArray(data.items) ? data.items : [],
          due_count: Number(stats.due_count ?? 0),
          active_count: Number(stats.active_count ?? 0),
          mastered_count: Number(stats.mastered_count ?? 0),
          freshness_pct: Number(stats.freshness_pct ?? 100),
        };
      }
    } catch {
      /* 离线或单测环境回退到 S.d.mistakes_review */
    }
  }

  async function setActive(on) {
    active = !!on;
    if (active) {
      await fetchMistakes();
      render();
    }
  }

  function filteredItems() {
    const nowSec = Date.now() / 1000;
    const all = reviewState().items || [];
    return all.filter((item) => {
      if (subjectFilter !== 'all' && item.subject !== subjectFilter) return false;
      if (filterMode === 'due') return isItemDue(item, nowSec);
      if (filterMode === 'mastered') return Boolean(item.mastered) || Number(item.stage) >= 4;
      return true;
    });
  }

  function dueItemsForSubject(subj = subjectFilter) {
    const nowSec = Date.now() / 1000;
    const all = reviewState().items || [];
    return all.filter((item) => {
      if (subj !== 'all' && item.subject !== subj) return false;
      return isItemDue(item, nowSec);
    });
  }

  function startDrill(customItems = null) {
    const queue = Array.isArray(customItems) && customItems.length
      ? customItems.map((x) => ({ ...x }))
      : dueItemsForSubject(subjectFilter).map((x) => ({ ...x }));
    if (!queue.length) {
      app.toast?.('当前筛选下没有待复习的到期错题');
      return false;
    }
    drill = {
      queue,
      index: 0,
      answered: false,
      revealed: false,
      selectedChoice: '',
      draftAnswer: '',
      lastResult: null,
      updatedRecord: null,
      correctCount: 0,
      wrongCount: 0,
      masteredGain: 0,
      completed: false,
    };
    render();
    return true;
  }

  function exitDrill() {
    drill = null;
    render();
  }

  async function persistReview(mistakeId, result, userAnswer = '') {
    // 先乐观同步本地状态，确保即时响应与离线/测试一致性
    const curState = reviewState();
    const updatedList = (curState.items || []).map((it) =>
      it.mistake_id === mistakeId ? localApplyReview(it, result, userAnswer) : it
    );
    const localSummary = recomputeLocalSummary(updatedList);
    S.d.mistakes_review = localSummary;
    const localRec = updatedList.find((it) => it.mistake_id === mistakeId) || null;

    if (typeof fetch !== 'function') return localRec;
    try {
      const r = await fetch(`api/mistakes/${encodeURIComponent(mistakeId)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ result, user_answer: userAnswer }),
      });
      if (r.ok) {
        const body = await r.json();
        const serverRec = body.record || body.item || localRec;
        const mergedItems = (S.d.mistakes_review?.items || []).map((it) =>
          it.mistake_id === mistakeId ? serverRec : it
        );
        const st = body.stats || body;
        S.d.mistakes_review = {
          items: mergedItems,
          due_count: Number(st.due_count ?? localSummary.due_count),
          active_count: Number(st.active_count ?? localSummary.active_count),
          mastered_count: Number(st.mastered_count ?? localSummary.mastered_count),
          freshness_pct: Number(st.freshness_pct ?? localSummary.freshness_pct),
        };
        return serverRec;
      }
    } catch {
      /* 网络异常保留本地状态 */
    }
    return localRec;
  }

  async function deleteMistake(mistakeId) {
    const curState = reviewState();
    const rest = (curState.items || []).filter((it) => it.mistake_id !== mistakeId);
    S.d.mistakes_review = recomputeLocalSummary(rest);
    if (typeof fetch === 'function') {
      try {
        await fetch(`api/mistakes/${encodeURIComponent(mistakeId)}`, { method: 'DELETE' });
      } catch {
        /* ignore */
      }
    }
    render();
  }

  async function chooseOption(letter) {
    if (!drill || drill.completed || drill.answered) return null;
    const cur = drill.queue[drill.index];
    if (!cur) return null;
    const pick = String(letter || '').trim().toUpperCase();
    if (!pick) return null;
    const target = extractChoiceLetter(cur.model_answer);
    const isCorrect = Boolean(target) && pick === target;
    const result = isCorrect ? 'correct' : 'wrong';

    drill.selectedChoice = pick;
    drill.revealed = true;
    drill.answered = true;
    drill.lastResult = result;
    if (isCorrect) {
      drill.correctCount++;
      if ((Number(cur.stage) || 0) >= 3) drill.masteredGain++;
    } else {
      drill.wrongCount++;
    }
    const updated = await persistReview(cur.mistake_id, result, pick);
    drill.updatedRecord = updated;
    render();
    return updated;
  }

  function revealAnswer(draftText = null) {
    if (!drill || drill.completed) return;
    if (typeof draftText === 'string') drill.draftAnswer = draftText;
    drill.revealed = true;
    render();
  }

  async function submitSelfCheck(result) {
    if (!drill || drill.completed || drill.answered) return null;
    const cur = drill.queue[drill.index];
    if (!cur) return null;
    const norm = result === 'correct' ? 'correct' : 'wrong';
    drill.revealed = true;
    drill.answered = true;
    drill.lastResult = norm;
    if (norm === 'correct') {
      drill.correctCount++;
      if ((Number(cur.stage) || 0) >= 3) drill.masteredGain++;
    } else {
      drill.wrongCount++;
    }
    const updated = await persistReview(cur.mistake_id, norm, drill.draftAnswer);
    drill.updatedRecord = updated;
    render();
    return updated;
  }

  function nextDrillCard() {
    if (!drill || drill.completed) return;
    if (drill.index + 1 >= drill.queue.length) {
      drill.completed = true;
    } else {
      drill.index++;
      drill.answered = false;
      drill.revealed = false;
      drill.selectedChoice = '';
      drill.draftAnswer = '';
      drill.lastResult = null;
      drill.updatedRecord = null;
    }
    render();
  }

  function renderSummaryStrip(mr) {
    const dueSubj = dueItemsForSubject(subjectFilter);
    return `
      <section class="mk-strip" aria-label="错题复习统计与筛选">
        <div class="mk-kpi-grid">
          <div class="mk-kpi-cell">
            <strong class="num${mr.due_count > 0 ? ' alert' : ''}">${mr.due_count || 0}</strong>
            <span>到期复习数</span>
          </div>
          <div class="mk-kpi-cell">
            <strong class="num">${mr.active_count || 0}</strong>
            <span>未掌握总数</span>
          </div>
          <div class="mk-kpi-cell">
            <strong class="num ok">${mr.mastered_count || 0}</strong>
            <span>已掌握数</span>
          </div>
          <div class="mk-kpi-cell">
            <strong class="num">${mr.freshness_pct ?? 100}%</strong>
            <span>记忆保鲜度</span>
          </div>
        </div>

        <div class="mk-toolbar">
          <div class="mk-filter-group" role="tablist" aria-label="状态筛选">
            <button type="button" class="mk-tab${filterMode === 'due' ? ' active' : ''}" data-mk-filter="due">到期（${dueSubj.length}）</button>
            <button type="button" class="mk-tab${filterMode === 'all' ? ' active' : ''}" data-mk-filter="all">全部</button>
            <button type="button" class="mk-tab${filterMode === 'mastered' ? ' active' : ''}" data-mk-filter="mastered">已掌握</button>
          </div>

          <div class="mk-filter-group" role="tablist" aria-label="学科筛选">
            <button type="button" class="mk-tab${subjectFilter === 'all' ? ' active' : ''}" data-mk-subj="all">全部学科</button>
            <button type="button" class="mk-tab${subjectFilter === 'math' ? ' active' : ''}" data-mk-subj="math">数学</button>
            <button type="button" class="mk-tab${subjectFilter === 'en' ? ' active' : ''}" data-mk-subj="en">英语</button>
          </div>

          <span class="sp"></span>

          <button type="button" class="mk-start-btn" id="mkBtnStartDrill"${dueSubj.length ? '' : ' disabled'}>
            开始到期快刷（${dueSubj.length} 题） →
          </button>
        </div>
      </section>
    `;
  }

  function renderExplanationPanel(item, showOriginalWrong = true) {
    const rows = [];
    if (showOriginalWrong && item.student_answer) {
      rows.push(`<div class="mk-ans-row"><span class="mk-ak">当时错答</span><span class="mk-av wrong"><s>${rich(item.student_answer)}</s></span></div>`);
    }
    if (item.model_answer) {
      rows.push(`<div class="mk-ans-row"><span class="mk-ak">标准答案</span><span class="mk-av right">${rich(item.model_answer)}</span></div>`);
    }
    if (item.error_step_desc) {
      rows.push(`<div class="mk-ans-row"><span class="mk-ak">出错步骤</span><span class="mk-av">${rich(item.error_step_desc)}</span></div>`);
    }
    if (item.error_note) {
      rows.push(`<div class="mk-ans-row"><span class="mk-ak">错因批注</span><span class="mk-av note">${rich(item.error_note)}</span></div>`);
    }

    const explainBlock = item.explain_text
      ? `<div class="mk-explain-tx">${rich(item.explain_text)}</div>`
      : '';
    const stepsBlock = boardStepsHTML(item.board_steps);

    return `
      <div class="mk-solution-box">
        <div class="mk-sol-head">答案对照与名师解析</div>
        ${rows.length ? `<div class="mk-ans-list">${rows.join('')}</div>` : ''}
        ${explainBlock}
        ${stepsBlock}
      </div>
    `;
  }

  function renderDrillStage(d) {
    const total = d.queue.length;
    if (d.completed) {
      const mr = reviewState();
      const remainDue = dueItemsForSubject(subjectFilter);
      return `
        <section class="mk-drill-done">
          <div class="mk-done-eyebrow">PAPERLESS QUICK DRILL · 本轮快刷小结</div>
          <h3>已完成 ${total} 道错题无纸化复习</h3>
          <div class="mk-done-kpis">
            <div><strong class="num ok">${d.correctCount}</strong><span>本轮答对 / 已掌握推进</span></div>
            <div><strong class="num${d.wrongCount ? ' alert' : ''}">${d.wrongCount}</strong><span>仍需巩固（重置排期）</span></div>
            <div><strong class="num">${d.masteredGain}</strong><span>新晋完全掌握</span></div>
            <div><strong class="num">${mr.freshness_pct ?? 100}%</strong><span>最新记忆保鲜度</span></div>
          </div>
          <div class="mk-done-actions">
            ${remainDue.length ? `<button type="button" class="mk-start-btn" id="mkBtnDrillRemaining">继续快刷剩余到期题（${remainDue.length}）</button>` : ''}
            <button type="button" class="mk-btn" id="mkBtnExitDrill">返回错题档案列表</button>
          </div>
        </section>
      `;
    }

    const cur = d.queue[d.index];
    const doneSteps = d.answered ? d.index + 1 : d.index;
    const pct = Math.round((doneSteps / Math.max(1, total)) * 100);
    const choiceMode = isChoiceMistake(cur);
    const opts = choiceMode ? normalizeChoiceOptions(cur) : [];
    const correctLetter = choiceMode ? extractChoiceLetter(cur.model_answer) : '';
    const isLast = d.index + 1 >= total;

    const passageHTML = cur.passage
      ? `<details class="mk-passage" open><summary>阅读材料 / 题干背景</summary><div class="mk-passage-tx">${rich(cur.passage)}</div></details>`
      : '';

    let interactionHTML = '';
    if (choiceMode) {
      interactionHTML = `
        <div class="mk-options" role="group" aria-label="选择正确答案">
          ${opts.map((o) => {
            let cls = 'mk-opt-btn';
            if (d.answered) {
              if (o.letter === correctLetter) cls += ' is-correct';
              else if (o.letter === d.selectedChoice) cls += ' is-wrong';
            }
            return `
              <button type="button" class="${cls}" data-mk-choice="${esc(o.letter)}"${d.answered ? ' disabled' : ''}>
                <span class="mk-opt-key num">${esc(o.letter)}</span>
                <span class="mk-opt-tx">${rich(o.label)}</span>
              </button>
            `;
          }).join('')}
        </div>
      `;
    } else if (!d.revealed) {
      interactionHTML = `
        <div class="mk-free-box">
          <textarea id="mkDraftInput" class="mk-draft-in" rows="3" placeholder="可在此默写答案或关键推导步骤（选填），完成后点击下方按钮核对解析…">${esc(d.draftAnswer)}</textarea>
          <div class="mk-free-actions">
            <button type="button" class="mk-start-btn" id="mkBtnReveal">查看解析核对</button>
          </div>
        </div>
      `;
    } else if (d.draftAnswer) {
      interactionHTML = `
        <div class="mk-draft-preview">
          <span class="mk-ak">本次重做作答</span>
          <div class="mk-draft-val">${esc(d.draftAnswer)}</div>
        </div>
      `;
    }

    let feedbackHTML = '';
    if (d.answered) {
      const upd = d.updatedRecord || cur;
      const schedDesc = upd.mastered
        ? '已完成全部 4 轮复习，移入「已掌握」档案'
        : d.lastResult === 'correct'
          ? `已推进至阶段 ${upd.stage}，下次将在 ${{ 1: 1, 2: 3, 3: 7 }[upd.stage] || 1} 天后提醒复习`
          : '已重置为第 1 轮（阶段 0），保持在到期复习队列中重点巩固';
      feedbackHTML = `
        <div class="mk-feedback ${d.lastResult === 'correct' ? 'ok' : 'bad'}">
          <div class="mk-fb-text">
            <strong>${d.lastResult === 'correct' ? '✓ 本次复习通过' : '✕ 仍需继续巩固'}</strong>
            <span>${esc(schedDesc)}</span>
          </div>
          <button type="button" class="mk-start-btn" id="mkBtnNext">${isLast ? '查看本轮小结 →' : '下一题 →'}</button>
        </div>
      `;
    } else if (!choiceMode && d.revealed) {
      feedbackHTML = `
        <div class="mk-selfcheck-bar">
          <span class="mk-sc-tip">对照上方标准答案与解析，如实评估本次掌握情况：</span>
          <div class="mk-sc-btns">
            <button type="button" class="mk-start-btn ok" data-mk-self-check="correct">已掌握（推后复习）</button>
            <button type="button" class="mk-btn danger" data-mk-self-check="wrong">还是不会（重新排期）</button>
          </div>
        </div>
      `;
    }

    return `
      <section class="mk-drill-stage" aria-label="无纸化快刷舞台">
        <div class="mk-drill-hud">
          <button type="button" class="mk-btn" id="mkBtnExitDrill">← 退出快刷</button>
          <div class="mk-prog-wrap">
            <div class="mk-prog-track"><i style="width:${pct}%"></i></div>
            <span class="num mk-prog-num">${d.index + 1} / ${total}</span>
          </div>
          <span class="mk-stage-pill">${esc(stageBadgeLabel(cur.stage, cur.mastered))}</span>
        </div>

        <article class="mk-drill-card">
          <header class="mk-card-head">
            <span class="mk-subj-tag">${esc(subjectName(cur.subject))}${cur.no ? ` · 第 ${esc(cur.no)} 题` : ''}</span>
            ${cur.tag ? `<span class="mk-topic-tag">${esc(cur.tag)}</span>` : ''}
            <span class="sp"></span>
            <span class="muted num">累计错 ${cur.wrong_count || 1} 次</span>
          </header>

          ${passageHTML}
          <div class="mk-stem">${rich(cur.stem || '')}</div>

          ${interactionHTML}
          ${(d.answered || d.revealed) ? renderExplanationPanel(cur, true) : ''}
          ${feedbackHTML}
        </article>
      </section>
    `;
  }

  function renderArchiveList(items) {
    if (!items.length) {
      const emptyHint = filterMode === 'due'
        ? '当前没有到期错题，记忆保鲜良好。可切换到「全部」查看排期中的错题。'
        : filterMode === 'mastered'
          ? '暂无已掌握错题，完成 4 轮遗忘曲线复习后会自动归档到这里。'
          : '错题档案为空。在台灯下批改作业判错的题目会自动持久化收录到这里。';
      return `<div class="mk-empty">${esc(emptyHint)}</div>`;
    }

    const nowSec = Date.now() / 1000;
    return `
      <div class="mk-archive-list">
        ${items.map((item) => {
          const due = isItemDue(item, nowSec);
          const sched = formatScheduleBadge(item, nowSec);
          const optsHTML = Array.isArray(item.options) && item.options.length
            ? `<div class="mk-arch-opts">${item.options.map((o) => `<span>${rich(o)}</span>`).join('')}</div>`
            : '';
          return `
            <article class="mk-arch-card${due ? ' is-due' : item.mastered ? ' is-mastered' : ''}">
              <div class="mk-arch-top">
                <span class="mk-subj-tag">${esc(subjectName(item.subject))}${item.no ? ` · 第 ${esc(item.no)} 题` : ''}</span>
                ${item.tag ? `<span class="mk-topic-tag">${esc(item.tag)}</span>` : ''}
                <span class="mk-wrong-cnt num">错 ${item.wrong_count || 1} 次</span>
                <span class="mk-sched-badge${due ? ' due' : item.mastered ? ' mastered' : ''}">${esc(sched)}</span>
                <span class="sp"></span>
                <button type="button" class="mk-btn sm" data-mk-practice="${esc(item.mistake_id)}">单独重练</button>
                <button type="button" class="mk-btn sm muted-btn" data-mk-delete="${esc(item.mistake_id)}">删除</button>
              </div>

              <div class="mk-arch-stem">${rich(item.stem || '')}</div>
              ${optsHTML}

              <details class="mk-arch-details">
                <summary>查看原错解与标准答案解析</summary>
                ${renderExplanationPanel(item, true)}
              </details>
            </article>
          `;
        }).join('')}
      </div>
    `;
  }

  function render() {
    if (!active) return;
    const body = $('#vfBody');
    if (!body) return;
    const mr = reviewState();

    if (drill) {
      body.innerHTML = `<div class="mk-ws">${renderSummaryStrip(mr)}${renderDrillStage(drill)}</div>`;
    } else {
      const list = filteredItems();
      body.innerHTML = `<div class="mk-ws">${renderSummaryStrip(mr)}${renderArchiveList(list)}</div>`;
    }
    bindEvents(body);
  }

  function bindEvents(root) {
    root.querySelectorAll('[data-mk-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        filterMode = btn.dataset.mkFilter;
        drill = null;
        render();
      });
    });

    root.querySelectorAll('[data-mk-subj]').forEach((btn) => {
      btn.addEventListener('click', () => {
        subjectFilter = btn.dataset.mkSubj;
        drill = null;
        render();
      });
    });

    root.querySelector('#mkBtnStartDrill')?.addEventListener('click', () => startDrill());
    root.querySelector('#mkBtnDrillRemaining')?.addEventListener('click', () => startDrill());
    root.querySelector('#mkBtnExitDrill')?.addEventListener('click', () => exitDrill());
    root.querySelector('#mkBtnNext')?.addEventListener('click', () => nextDrillCard());

    const draftInput = root.querySelector('#mkDraftInput');
    draftInput?.addEventListener('input', () => {
      if (drill) drill.draftAnswer = draftInput.value || '';
    });

    root.querySelector('#mkBtnReveal')?.addEventListener('click', () => {
      const val = root.querySelector('#mkDraftInput')?.value ?? (drill?.draftAnswer || '');
      revealAnswer(val);
    });

    root.querySelectorAll('[data-mk-choice]').forEach((btn) => {
      btn.addEventListener('click', () => {
        chooseOption(btn.dataset.mkChoice);
      });
    });

    root.querySelectorAll('[data-mk-self-check]').forEach((btn) => {
      btn.addEventListener('click', () => {
        submitSelfCheck(btn.dataset.mkSelfCheck);
      });
    });

    root.querySelectorAll('[data-mk-practice]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.mkPractice;
        const target = (reviewState().items || []).find((x) => x.mistake_id === id);
        if (target) startDrill([target]);
      });
    });

    root.querySelectorAll('[data-mk-delete]').forEach((btn) => {
      btn.addEventListener('click', () => {
        deleteMistake(btn.dataset.mkDelete);
      });
    });
  }

  function onEvent() {
    if (active && !drill) render();
  }

  return {
    setActive,
    render,
    onEvent,
    startDrill,
    chooseOption,
    revealAnswer,
    submitSelfCheck,
    nextDrillCard,
    exitDrill,
    deleteMistake,
  };
}
