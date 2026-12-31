// 左栏：按题大类分组展示题目并支持收起/展开（类 Codex Desktop 项目树侧边栏）；错题本同样支持分组折叠；报告用真实会话数据。

import { S, viewStatus, questionGroupStats, questionCategory, capturesInOrder, scored, capOf } from './store.js';
import { $, $$, esc, plain, subjectName, store } from './util.js';

const STAT = {
  none: '待识别',
  idle: '待批改',
  judging: '判定中',
  right: '对',
  wrong: '错',
  blank: '未作答',
  uncertain: '待确认',
  review: '作文点评',
  listen: '听力（不批改）',
  failed: '判题失败',
};

const CATEGORY_ORDER = {
  听力理解: 10,
  选择题: 20,
  单选题: 20,
  单项选择: 20,
  多选题: 25,
  判断题: 28,
  完形填空: 30,
  阅读理解: 40,
  任务型阅读: 45,
  阅读还原: 45,
  填空题: 50,
  短文填空: 52,
  综合填空: 52,
  情景交际: 55,
  看图写句: 58,
  翻译句子: 60,
  简答题: 65,
  计算题: 68,
  解答题: 70,
  证明题: 72,
  应用题: 74,
  书面表达: 80,
};

const COLLAPSED_STORE_KEY = 'aixb-side-collapsed';

function loadCollapsed() {
  const raw = store.get(COLLAPSED_STORE_KEY);
  if (!raw) return;
  try {
    const arr = JSON.parse(raw);
    if (Array.isArray(arr)) {
      S.ui.collapsed.clear();
      for (const k of arr) {
        if (typeof k === 'string' && k) S.ui.collapsed.add(k);
      }
    }
  } catch { /* ignore */ }
}

function saveCollapsed() {
  const list = [...S.ui.collapsed].slice(-60);
  store.set(COLLAPSED_STORE_KEY, JSON.stringify(list));
}

export function hwCategoryGroups() {
  const caps = capturesInOrder();
  const pendingCaps = [];
  const subjects = new Set();
  const subjOrder = new Map();
  const map = new Map();
  let seq = 0;

  for (const c of caps) {
    const qs = (c.question_uids || []).map((u) => S.d.questions[u]).filter(Boolean);
    if (!qs.length) {
      pendingCaps.push(c);
      continue;
    }
    const subj = c.subject || '';
    if (subj) {
      subjects.add(subj);
      if (!subjOrder.has(subj)) subjOrder.set(subj, subjOrder.size);
    }
    for (const q of qs) {
      const cat = questionCategory(q, c);
      const key = `hw:${subj || 'paper'}:${cat}`;
      let g = map.get(key);
      if (!g) {
        g = { key, subject: subj, category: cat, qs: [], capIds: new Set(), order: seq++ };
        map.set(key, g);
      }
      g.qs.push(q);
      g.capIds.add(c.capture_id);
    }
  }

  const multiSubject = subjects.size > 1;
  const groups = [...map.values()];
  groups.sort((a, b) => {
    const sa = subjOrder.has(a.subject) ? subjOrder.get(a.subject) : 99;
    const sb = subjOrder.has(b.subject) ? subjOrder.get(b.subject) : 99;
    if (sa !== sb) return sa - sb;
    const ca = CATEGORY_ORDER[a.category] ?? 90;
    const cb = CATEGORY_ORDER[b.category] ?? 90;
    if (ca !== cb) return ca - cb;
    return a.order - b.order;
  });

  for (const g of groups) {
    g.title = multiSubject && g.subject ? `${subjectName(g.subject)} · ${g.category}` : g.category;
    g.stats = questionGroupStats(g.qs);
  }
  return { caps, pendingCaps, groups };
}

export function createSidebar(app) {
  const body = $('#sideBody');
  loadCollapsed();

  function rowHTML(q) {
    const v = viewStatus(q);
    const fresh = S.ui.fresh.has(q.question_uid);
    const text = v === 'listen' ? '听力（不批改）' : plain(q.short_stem || q.stem || '').replace(/([（(])\s*([)）])/g, '$1\u00a0$2');
    const cap = capOf(q.question_uid);
    const tip = cap?.page_no ? `第${cap.page_no}页 · ${text}` : text;
    const sel = S.d.selected_question_uid === q.question_uid;
    return `<button class="row st-${v}${fresh ? ' fresh' : ''}" type="button" data-uid="${esc(q.question_uid)}" data-cap="${esc(q.capture_id || '')}" aria-pressed="${sel}" ` +
      `aria-label="第${esc(q.no)}题，${STAT[v] || ''}" title="${esc(tip)}"><span class="n">${esc(q.no)}</span>` +
      `<span class="t">${esc(text)}</span><span class="sd"></span></button>`;
  }

  function scoreHTML(st) {
    if (!st.total && !st.review) return '';
    if (st.judging) return `判定中 ${st.done}/${st.total}`;
    if (st.done < st.total) {
      if (st.failed) return `<span class="r">${st.failed}题失败</span> · ${st.done}/${st.total}`;
      return st.done ? `${st.done}/${st.total}` : '待批改';
    }
    let s = `<b>对${st.right}</b> · <span class="${st.wrong ? 'r' : ''}">错${st.wrong}</span>`;
    if (st.uncertain) s += ` · 待确认${st.uncertain}`;
    if (st.blank) s += ` · 空${st.blank}`;
    if (st.review) s += ` · 评${st.review}`;
    return s;
  }

  function groupToolbarHTML(label, groups) {
    if (!groups.length || (!label && groups.length < 2)) return '';
    const allCollapsed = groups.every((g) => S.ui.collapsed.has(g.key));
    const mode = allCollapsed ? 'expand' : 'collapse';
    return `<div class="side-bar"><span>${esc(label)}</span>` +
      `<button class="side-all" type="button" data-toggle-all="${mode}" title="${allCollapsed ? '展开所有分组' : '收起所有分组'}">${allCollapsed ? '全部展开' : '全部收起'}</button></div>`;
  }

  function groupHTML(g, scoreMarkup) {
    const collapsed = S.ui.collapsed.has(g.key);
    const selUid = S.d.selected_question_uid;
    const hasSel = !!selUid && g.qs.some((q) => q.question_uid === selUid);
    const hasViewing = !!S.ui.view && g.qs.some((q) => q.capture_id === S.ui.view);
    const cls = `cat-grp${collapsed ? ' collapsed' : ''}${hasSel ? ' has-sel' : ''}${hasViewing ? ' has-viewing' : ''}`;
    return `<section class="${cls}" data-gkey="${esc(g.key)}">` +
      `<button class="cat-h" type="button" data-gkey="${esc(g.key)}" aria-expanded="${!collapsed}" title="${esc(g.title)}（共 ${g.qs.length} 题，点击${collapsed ? '展开' : '收起'}）">` +
      `<span class="cat-chev" aria-hidden="true"><svg viewBox="0 0 16 16"><path class="ln" d="M6 3.8 10.2 8 6 12.2"/></svg></span>` +
      `<span class="cat-title">${esc(g.title)}</span>` +
      `<span class="cat-cnt num">${g.qs.length}</span>` +
      `<span class="sc">${scoreMarkup}</span>` +
      `</button>` +
      `<div class="cat-items" aria-hidden="${collapsed}"><div class="cat-items-in">${g.qs.map(rowHTML).join('')}</div></div>` +
      `</section>`;
  }

  function pendingCaptureHTML(c) {
    const unmatched = S.ui.unmatched.has(c.capture_id);
    const title = unmatched ? '未识别到题目' : '整页OCR识别中…';
    const full = c.ts ? `${title} · ${c.ts}` : title;
    const viewing = S.ui.view === c.capture_id;
    return `<button class="cap-pending${viewing ? ' viewing' : ''}${unmatched ? ' unmatched' : ''}" type="button" data-cap="${esc(c.capture_id)}" title="${esc(full)}">` +
      `<span class="sd ${unmatched ? 'st-failed' : 'st-judging'}" aria-hidden="true"></span>` +
      `<span class="cp-t">${esc(title)}</span>` +
      `<span class="cp-meta num">${esc(c.ts || '')}</span>` +
      `</button>`;
  }

  function hwHTML() {
    const { caps, pendingCaps, groups } = hwCategoryGroups();
    if (!caps.length) return '<p class="empty">把作业平放到台灯下，放稳后自动抓拍批改</p>';
    const parts = [];
    if (pendingCaps.length) parts.push(`<div class="cap-pending-list">${pendingCaps.map(pendingCaptureHTML).join('')}</div>`);
    if (groups.length) {
      const allQs = groups.flatMap((g) => g.qs).filter((q) => q.qtype !== 'listening');
      if (allQs.length) {
        const rightCnt = allQs.filter((q) => viewStatus(q) === 'right').length;
        const pips = allQs.map((q) => {
          const v = viewStatus(q);
          const sel = S.d.selected_question_uid === q.question_uid;
          return `<button type="button" class="side-pip st-${esc(v)}${sel ? ' sel' : ''}" data-uid="${esc(q.question_uid)}" title="第${esc(q.no)}题">${esc(q.no)}</button>`;
        }).join('');
        parts.push(`<div class="side-pips"><div class="sp-dots">${pips}</div><span class="sp-ratio num">${rightCnt}/${allQs.length}</span></div>`);
      }
      parts.push(groupToolbarHTML('', groups));
      parts.push(groups.map((g) => groupHTML(g, scoreHTML(g.stats))).join(''));
    }
    return parts.join('');
  }

  function mistakesHTML() {
    const wrong = Object.values(S.d.questions).filter((q) => viewStatus(q) === 'wrong');
    if (!wrong.length) return '<p class="empty">还没有错题</p>';
    const map = new Map();
    for (const q of wrong) {
      const k = q.tag || questionCategory(q, capOf(q.question_uid)) || '其他';
      if (!map.has(k)) map.set(k, { key: `mk:${k}`, title: k, qs: [] });
      map.get(k).qs.push(q);
    }
    const groups = [...map.values()];
    return groupToolbarHTML('错题分类', groups) + groups.map((g) => groupHTML(g, `${g.qs.length}题`)).join('');
  }

  function reportHTML() {
    const qs = Object.values(S.d.questions).filter(scored);
    const done = qs.filter((q) => ['right', 'wrong', 'blank'].includes(q.status));
    const right = done.filter((q) => q.status === 'right').length;
    const answered = done.filter((q) => q.status !== 'blank').length;
    const mins = Math.max(0, Math.floor((Date.now() / 1000 - (S.d.study_started_at || Date.now() / 1000)) / 60));
    const card = (v, u, l) => `<div class="card"><div class="v">${v}<small>${u}</small></div><div class="l">${l}</div></div>`;
    let h = '<div class="rep"><div class="cards">' +
      card(mins, '分钟', '学习时长') + card(capturesInOrder().length, '页', '抓拍页数') +
      card(done.length, '题', '已批改') + card(answered ? Math.round((right / answered) * 100) : '—', answered ? '%' : '', '正确率') + '</div>';
    const tags = new Map();
    for (const q of done) {
      if (q.status === 'blank') continue;
      const k = q.tag || '其他';
      const t = tags.get(k) || { n: 0, ok: 0 };
      t.n++;
      if (q.status === 'right') t.ok++;
      tags.set(k, t);
    }
    if (tags.size) {
      h += '<div class="bars">' +
        [...tags].sort((a, b) => a[1].ok / a[1].n - b[1].ok / b[1].n).map(([k, t]) => {
          const v = Math.round((t.ok / t.n) * 100);
          return `<div class="bar-r${v < 60 ? ' weak' : ''}"><span class="nm">${esc(k)}</span><span class="pc">${t.ok}/${t.n}</span><span class="track"><i style="width:${v}%"></i></span></div>`;
        }).join('') + '</div>';
    }
    return h + '</div>';
  }

  function syncToggleAllBtn() {
    const btn = body.querySelector?.('.side-all');
    if (!btn) return;
    const grps = body.querySelectorAll ? Array.from(body.querySelectorAll('.cat-grp')) : [];
    const allCollapsed = grps.length > 0 && grps.every((g) => g.classList.contains('collapsed'));
    btn.dataset.toggleAll = allCollapsed ? 'expand' : 'collapse';
    btn.textContent = allCollapsed ? '全部展开' : '全部收起';
    btn.title = allCollapsed ? '展开所有分组' : '收起所有分组';
  }

  function setGroupCollapsed(grpEl, collapsed) {
    const key = grpEl?.dataset?.gkey;
    if (!key) return;
    if (collapsed) S.ui.collapsed.add(key);
    else S.ui.collapsed.delete(key);
    grpEl.classList.toggle('collapsed', collapsed);
    const hdr = grpEl.querySelector?.('.cat-h');
    if (hdr) hdr.setAttribute('aria-expanded', String(!collapsed));
    const items = grpEl.querySelector?.('.cat-items');
    if (items) items.setAttribute('aria-hidden', String(collapsed));
  }

  function expandForQuestion(uid) {
    const q = uid && S.d.questions[uid];
    if (!q) return false;
    const cap = capOf(uid);
    const hwKey = `hw:${cap?.subject || 'paper'}:${questionCategory(q, cap)}`;
    const mkKey = `mk:${q.tag || questionCategory(q, cap) || '其他'}`;
    let changed = false;
    if (S.ui.collapsed.delete(hwKey)) changed = true;
    if (S.ui.collapsed.delete(mkKey)) changed = true;
    if (changed) saveCollapsed();
    return changed;
  }

  function render() {
    $$('.nav button').forEach((b) => b.setAttribute('aria-current', b.dataset.view === S.ui.nav ? 'page' : 'false'));
    const all = Object.values(S.d.questions).filter((q) => q.qtype !== 'listening');
    $('#cntHw').textContent = all.length || '';
    $('#cntMk').textContent = all.filter((q) => viewStatus(q) === 'wrong').length || '';
    const top = body.scrollTop;
    body.innerHTML = S.ui.nav === 'mistakes' ? mistakesHTML() : S.ui.nav === 'report' ? reportHTML() : hwHTML();
    body.scrollTop = top;
    S.ui.fresh.clear();
  }

  function scrollToCapture(cid) {
    if (!cid || !body.querySelectorAll) return;
    const pending = Array.from(body.querySelectorAll('.cap-pending')).find((el) => el.dataset.cap === cid);
    if (pending) {
      body.scrollTo?.({ top: Math.max(0, pending.offsetTop - 8), behavior: 'smooth' });
      return;
    }
    const row = Array.from(body.querySelectorAll('.row')).find((el) => el.dataset.cap === cid);
    if (!row) return;
    const grp = row.closest?.('.cat-grp');
    if (grp && grp.classList.contains('collapsed')) {
      setGroupCollapsed(grp, false);
      saveCollapsed();
      syncToggleAllBtn();
    }
    const target = grp || row;
    body.scrollTo?.({ top: Math.max(0, target.offsetTop - 8), behavior: 'smooth' });
  }

  body.addEventListener('click', (e) => {
    const toggleAll = e.target?.closest?.('[data-toggle-all]');
    if (toggleAll) {
      const shouldCollapse = toggleAll.dataset.toggleAll === 'collapse';
      const grps = body.querySelectorAll ? Array.from(body.querySelectorAll('.cat-grp')) : [];
      for (const grp of grps) setGroupCollapsed(grp, shouldCollapse);
      saveCollapsed();
      syncToggleAllBtn();
      return;
    }
    const catH = e.target?.closest?.('button.cat-h');
    if (catH) {
      const grp = catH.closest?.('.cat-grp');
      if (grp) {
        const nextCollapsed = !grp.classList.contains('collapsed');
        setGroupCollapsed(grp, nextCollapsed);
        saveCollapsed();
        syncToggleAllBtn();
      }
      return;
    }
    const pip = e.target?.closest?.('.side-pip');
    if (pip) {
      app.select(pip.dataset.uid, { fromList: true });
      return;
    }
    const row = e.target?.closest?.('.row');
    if (row) {
      const uid = row.dataset.uid;
      if (row.classList.contains('st-listen')) return;
      app.select(S.d.selected_question_uid === uid && !app.narrow() ? null : uid, { fromList: true });
      return;
    }
    const pend = e.target?.closest?.('button.cap-pending');
    if (pend) app.setView(pend.dataset.cap, { fromList: true });
  });
  $$('.nav button').forEach((b) => b.addEventListener('click', () => {
    S.ui.nav = b.dataset.view;
    render();
  }));

  return { render, scrollToCapture, expandForQuestion };
}
