// 单词背诵工作台：多邻国风格语音闯关（跟读 / 随机抽背）+ 短语搭配 + 二次容错 + 单词错题本。

import { S } from './store.js';
import { $, esc } from './util.js';

const FALLBACK_WORDS = [
  {
    word_id: 'en_9_u5:glass', word: 'glass', key: 'glass', pos: 'n.', meaning: '玻璃', phonetic: '/ɡlɑːs/',
    unit_id: 'en_9_u5', unit_code: 'Unit 5', book_title: '九年级全一册',
    phrases: [
      { en: 'made of glass', zh: '由玻璃制成', masked_en: 'made of ____' },
      { en: 'a glass of water', zh: '一杯水', masked_en: 'a ____ of water' },
    ],
  },
];

function wordSlotsHTML(word, hintLetter) {
  const letters = String(word || '').split('');
  return `<div class="vc-slots" aria-label="单词字母提示">${letters.map((ch, idx) => {
    if (!/[a-zA-Z]/.test(ch)) return `<span class="vc-slot sep">${esc(ch)}</span>`;
    const show = idx === 0 && hintLetter;
    return `<span class="vc-slot${show ? ' hint' : ''}">${show ? esc(hintLetter) : ''}</span>`;
  }).join('')}</div>`;
}

function heartsHTML(hearts, maxHearts) {
  const max = Math.max(1, Number(maxHearts) || 5);
  const cur = Math.max(0, Math.min(max, Number(hearts) || 0));
  let out = '';
  for (let i = 0; i < max; i++) {
    out += `<span class="vc-heart${i < cur ? ' on' : ''}" aria-hidden="true">♥</span>`;
  }
  return out;
}

export function createVocabView(app) {
  let active = false;
  let catalog = null;
  let selectedUnit = 'en_9_u5';
  let selectedMode = 'shadow'; // shadow | quiz
  let lobbyTab = 'unit'; // unit | mistakes
  let unitCache = new Map();
  let heardLive = '';

  async function ensureCatalog() {
    if (catalog) return catalog;
    try {
      const r = await fetch('api/vocab/catalog');
      if (r.ok) {
        catalog = await r.json();
        if (catalog.default_unit_id && !unitCache.has(selectedUnit)) {
          selectedUnit = catalog.default_unit_id;
        }
        if (Array.isArray(catalog.mistakes)) {
          S.d.vocab = S.d.vocab || {};
          S.d.vocab.mistakes = catalog.mistakes;
          S.d.vocab.mistakes_count = catalog.mistakes_count ?? catalog.mistakes.length;
        }
      }
    } catch {
      /* offline fallback */
    }
    return catalog;
  }

  async function ensureUnitWords(unitId) {
    if (unitCache.has(unitId)) return unitCache.get(unitId);
    try {
      const r = await fetch(`api/vocab/unit/${encodeURIComponent(unitId)}`);
      if (r.ok) {
        const data = await r.json();
        unitCache.set(unitId, data);
        return data;
      }
    } catch {
      /* offline fallback */
    }
    return { unit_id: unitId, label: '九年级全一册 · Unit 5', words: FALLBACK_WORDS };
  }

  async function setActive(on) {
    active = !!on;
    if (active) {
      await ensureCatalog();
      await ensureUnitWords(selectedUnit);
      render();
    }
  }

  function vstate() {
    return S.d.vocab || { active: false, status: 'idle', mode: selectedMode, mistakes: [], mistakes_count: 0 };
  }

  function startChallenge(mode, source) {
    selectedMode = mode === 'quiz' ? 'quiz' : 'shadow';
    heardLive = '';
    app.unlockAudio?.();
    const vmode = S.d.mode?.voice_mode || 'vad';
    if (vmode === 'vad' && !S.voice.micOn && app.micSupport?.() === 'ok') {
      app.startMic?.();
    }
    app.send({
      type: 'vocab.start',
      mode: selectedMode,
      source: source || selectedUnit,
      count: source === 'mistakes' ? 20 : 12,
      speak: true,
    });
  }

  function renderLobby(v) {
    const unitData = unitCache.get(selectedUnit) || { label: '九年级全一册 · Unit 5', words: FALLBACK_WORDS };
    const mistakes = Array.isArray(v.mistakes) ? v.mistakes : [];
    const books = catalog?.books || [];

    const unitOptionsHTML = books.length
      ? books.map((b) => `<optgroup label="${esc(b.title)}">${b.units.map((u) => `<option value="${esc(u.unit_id)}"${u.unit_id === selectedUnit ? ' selected' : ''}>${esc(b.title)} · ${esc(u.code)} ${esc(u.title)} (${u.word_count}词)</option>`).join('')}</optgroup>`).join('')
      : `<option value="en_9_u5" selected>九年级全一册 · Unit 5 (12词)</option>`;

    const wordCardsHTML = (unitData.words || []).map((w, idx) => `
      <div class="vc-lib-card">
        <div class="vc-lib-top">
          <span class="num muted">#${String(idx + 1).padStart(2, '0')}</span>
          <strong class="vc-lib-word">${esc(w.word)}</strong>
          <span class="vc-ph">${esc(w.phonetic || '')}</span>
          <span class="vc-pos">${esc(w.pos || '')}</span>
        </div>
        <div class="vc-lib-mean">${esc(w.meaning || '')}</div>
        <ul class="vc-lib-phrases">
          ${(w.phrases || []).slice(0, 3).map((p) => `<li><b>${esc(p.en)}</b> <span>${esc(p.zh)}</span></li>`).join('')}
        </ul>
      </div>
    `).join('');

    const mistakeCardsHTML = mistakes.length
      ? mistakes.map((m) => `
        <div class="vc-lib-card mistake">
          <div class="vc-lib-top">
            <strong class="vc-lib-word">${esc(m.word)}</strong>
            <span class="vc-ph">${esc(m.phonetic || '')}</span>
            <span class="vc-mk-cnt">错 ${m.wrong_count || 1} 次</span>
            <button type="button" class="mini vc-rm-mk" data-rm-mistake="${esc(m.key || m.word)}">移出</button>
          </div>
          <div class="vc-lib-mean">${esc(m.pos || '')} ${esc(m.meaning || '')}</div>
          ${m.last_heard ? `<div class="vc-mk-heard">上次识别：${esc(m.last_heard)} · ${m.last_mode === 'quiz' ? '随机抽背' : '跟读'}</div>` : ''}
          <ul class="vc-lib-phrases">
            ${(m.phrases || []).slice(0, 3).map((p) => `<li><b>${esc(p.en)}</b> <span>${esc(p.zh)}</span></li>`).join('')}
          </ul>
        </div>
      `).join('')
      : '<div class="vc-empty">单词错题本目前为空。闯关中连续念错两次的单词会自动收录到这里。</div>';

    return `
      <div class="vc-wrap">
        <section class="vc-hero">
          <div class="vc-modes" role="radiogroup" aria-label="选择背诵模式">
            <button type="button" class="vc-mode-card${selectedMode === 'shadow' ? ' active' : ''}" data-vc-mode="shadow">
              <div class="vcm-head"><span class="vcm-no num">01</span><strong>跟读闯关</strong><span class="vcm-tag">听音跟读</span></div>
              <p>展示单词、音标与搭配短语，台灯领读后跟读发音。念对自动下一词；念错先报一次错，再错记入错题本。</p>
            </button>
            <button type="button" class="vc-mode-card${selectedMode === 'quiz' ? ' active' : ''}" data-vc-mode="quiz">
              <div class="vcm-head"><span class="vcm-no num">02</span><strong>随机抽背</strong><span class="vcm-tag">看义说词</span></div>
              <p>随机打乱顺序，只看中文释义和短语挖空提示，开口念出英文。一次错给首字母提示，二次还错亮答案入错题本。</p>
            </button>
          </div>

          <div class="vc-launch-bar">
            <label class="vc-select-wrap">
              <span>选择词库单元</span>
              <select id="vcUnitSelect">${unitOptionsHTML}</select>
            </label>
            <button type="button" class="vc-start-btn" id="vcBtnStart">开始语音闯关（${selectedMode === 'shadow' ? '跟读' : '随机抽背'}） →</button>
            <button type="button" class="vc-mk-start-btn" id="vcBtnStartMistakes"${mistakes.length ? '' : ' disabled'}>错题本专项闯关（${mistakes.length}）</button>
          </div>
        </section>

        <section class="vc-library">
          <div class="vc-tabs">
            <button type="button" class="vc-tab${lobbyTab === 'unit' ? ' active' : ''}" data-vc-tab="unit">当前单元词单（${(unitData.words || []).length} 词）</button>
            <button type="button" class="vc-tab${lobbyTab === 'mistakes' ? ' active' : ''}" data-vc-tab="mistakes">单词错题本（${mistakes.length} 词）</button>
            <span class="sp"></span>
            <span class="muted">全册词库共 ${catalog?.total_words || 608} 词 · 均配高频短语</span>
          </div>
          <div class="vc-lib-grid">${lobbyTab === 'unit' ? wordCardsHTML : mistakeCardsHTML}</div>
        </section>
      </div>
    `;
  }

  function renderStage(v) {
    const cur = v.current;
    if (!cur) return renderLobby(v);
    const total = Math.max(1, Number(v.total) || 1);
    const idx = Math.min(total - 1, Number(v.index) || 0);
    const doneSteps = v.status === 'correct' || v.status === 'revealed' ? idx + 1 : idx;
    const pct = Math.round((doneSteps / total) * 100);
    const isQuiz = v.mode === 'quiz';
    const hiddenWord = isQuiz && (v.status === 'playing' || v.status === 'retry');

    const vmode = S.d.mode?.voice_mode || 'vad';
    const listening = (vmode === 'vad' && S.voice.micOn) || (vmode === 'ptt' && S.voice.holding);
    const speakingNow = S.voice.speaking;
    const aiTalking = S.voice.playing || S.voice.pendingTTS;

    let micLabel = '点击开启麦克风，开口念单词';
    if (vmode === 'ptt') micLabel = S.voice.holding ? '正在听，松开判定…' : '按住说话键念出单词';
    else if (speakingNow) micLabel = S.voice.partial ? `正在识别：${S.voice.partial}` : '正在听你念单词…';
    else if (aiTalking) micLabel = '台灯正在播报，随时可直接开口跟读…';
    else if (listening) micLabel = '免提收音已开 · 直接念出单词即可自动判定';

    let bannerHTML = '';
    if (v.status === 'correct') {
      bannerHTML = `
        <div class="vc-banner ok">
          <div class="vcb-txt"><strong>✓ 念对了</strong><span>${esc(v.last_feedback || '')}</span></div>
          <button type="button" class="mini on" id="vcBtnNext">立即下一词 →</button>
        </div>
      `;
    } else if (v.status === 'retry') {
      bannerHTML = `
        <div class="vc-banner retry">
          <div class="vcb-txt"><strong>! 再试一次（还剩 1 次机会）</strong><span>${esc(v.last_feedback || '')}</span></div>
          <button type="button" class="mini" id="vcBtnReplay2">再听提示</button>
        </div>
      `;
    } else if (v.status === 'revealed') {
      bannerHTML = `
        <div class="vc-banner bad">
          <div class="vcb-txt"><strong>✕ 已显示正确答案并记入单词错题本</strong><span>${esc(v.last_feedback || '')}</span></div>
          <button type="button" class="mini on" id="vcBtnNext">下一词 →</button>
        </div>
      `;
    }

    const phrases = Array.isArray(cur.phrases) ? cur.phrases : [];

    return `
      <div class="vc-wrap playing">
        <div class="vc-hud">
          <button type="button" class="mini" id="vcBtnExit" title="结束本关">← 返回词库</button>
          <div class="vc-prog-wrap">
            <div class="vc-prog-track"><i style="width:${pct}%"></i></div>
            <span class="num vc-prog-num">${idx + 1} / ${total}</span>
          </div>
          <div class="vc-stats">
            ${v.streak >= 2 ? `<span class="vc-chip streak num">${v.streak} 连击</span>` : ''}
            <span class="vc-chip xp num">+${v.xp || 0} XP</span>
            <span class="vc-hearts" title="剩余红心">${heartsHTML(v.hearts, v.max_hearts)}</span>
          </div>
        </div>

        <div class="vc-card st-${esc(v.status)}">
          <div class="vc-card-meta">
            <span class="vc-badge">${isQuiz ? '随机抽背' : '跟读模式'} · ${esc(v.source_label || '')}</span>
            <span class="vc-attempt">${v.status === 'retry' ? '第 2 次尝试（再错将记入错题本）' : `第 ${idx + 1} 关`}</span>
          </div>

          <div class="vc-prompt-area">
            ${hiddenWord
              ? `
                <div class="vc-quiz-cn">
                  <span class="vc-pos-lg">${esc(cur.pos || '')}</span>
                  <strong>${esc(cur.meaning || '')}</strong>
                </div>
                ${wordSlotsHTML(cur.word, v.hint_letter)}
                <button type="button" class="vc-audio-btn" id="vcBtnReplay">🔊 再听一遍中文出题</button>
              `
              : `
                <div class="vc-word-big">${esc(cur.word)}</div>
                <div class="vc-word-sub">
                  ${cur.phonetic ? `<span class="vc-ph-lg">${esc(cur.phonetic)}</span>` : ''}
                  <span class="vc-pos-lg">${esc(cur.pos || '')}</span>
                  <span class="vc-mean-lg">${esc(cur.meaning || '')}</span>
                </div>
                <button type="button" class="vc-audio-btn" id="vcBtnReplay">🔊 听标准读音</button>
              `}
          </div>

          <div class="vc-phrases-box">
            <div class="vc-phrases-h"><span>搭配短语</span><span class="muted">${hiddenWord ? '语境挖空提示' : '点击可听短语读音'}</span></div>
            <div class="vc-phrases-list">
              ${phrases.map((p, i) => `
                <button type="button" class="vc-phrase-item" data-speak-phrase="${i}">
                  <span class="vc-p-en">${esc(hiddenWord ? (p.masked_en || p.en) : p.en)}</span>
                  <span class="vc-p-zh">${esc(p.zh)}</span>
                </button>
              `).join('')}
            </div>
          </div>

          ${bannerHTML}

          <div class="vc-voice-dock">
            <div class="vc-mic-row">
              <button type="button" class="vc-mic-btn${listening ? ' on' : ''}${speakingNow ? ' speaking' : ''}" id="vcBtnMic">
                <span class="vc-mic-ico">🎤</span>
                <span>${vmode === 'ptt' ? (S.voice.holding ? '正在收音…' : '按住开口念') : (listening ? '收音中 · 点击静音' : '点击开启麦克风')}</span>
              </button>
              <div class="vc-mic-meta">
                <div class="vc-mic-status">${esc(micLabel)}</div>
                ${(v.last_transcript || heardLive) ? `<div class="vc-heard">识别到：<b>${esc(heardLive || v.last_transcript)}</b></div>` : ''}
              </div>
              <div class="vc-voice-seg" role="group" aria-label="语音输入方式">
                <button type="button" class="mini${vmode === 'vad' ? ' on' : ''}" data-vc-vmode="vad">免提</button>
                <button type="button" class="mini${vmode === 'ptt' ? ' on' : ''}" data-vc-vmode="ptt">按住说</button>
              </div>
            </div>

            <form class="vc-fallback-row" id="vcTextForm">
              <input type="text" id="vcTextInput" placeholder="无麦克风时也可直接输入英文单词回车判定…" autocomplete="off" spellcheck="false">
              <button type="submit" class="mini">提交判定</button>
              <button type="button" class="mini" id="vcBtnSkip">${v.status === 'correct' || v.status === 'revealed' ? '下一词 →' : '不会 / 看答案'}</button>
            </form>
          </div>
        </div>
      </div>
    `;
  }

  function renderCompleted(v) {
    const total = Math.max(1, Number(v.total) || 1);
    const acc = Math.round(((v.correct_count || 0) / total) * 100);
    const roundMistakes = Array.isArray(v.round_mistakes) ? v.round_mistakes : [];

    return `
      <div class="vc-wrap completed">
        <div class="vc-result-card">
          <span class="nsc-eyebrow">${esc(v.source_label || '')} · ${v.mode === 'quiz' ? '随机抽背' : '跟读闯关'}</span>
          <h2>本关完成</h2>
          <div class="vc-result-kpis">
            <div><strong class="num">${v.correct_count || 0} / ${total}</strong><span>答对单词（${acc}%）</span></div>
            <div><strong class="num">+${v.xp || 0}</strong><span>获得 XP</span></div>
            <div><strong class="num">${v.best_streak || 0}</strong><span>最高连击</span></div>
            <div><strong class="num">${v.hearts || 0} / ${v.max_hearts || 5}</strong><span>剩余红心</span></div>
          </div>

          ${roundMistakes.length ? `
            <div class="vc-result-mistakes">
              <h3>本关记入单词错题本（${roundMistakes.length} 词）</h3>
              <div class="vc-lib-grid">
                ${roundMistakes.map((m) => `
                  <div class="vc-lib-card mistake">
                    <div class="vc-lib-top">
                      <strong class="vc-lib-word">${esc(m.word)}</strong>
                      <span class="vc-ph">${esc(m.phonetic || '')}</span>
                    </div>
                    <div class="vc-lib-mean">${esc(m.pos || '')} ${esc(m.meaning || '')}</div>
                    <ul class="vc-lib-phrases">
                      ${(m.phrases || []).slice(0, 2).map((p) => `<li><b>${esc(p.en)}</b> <span>${esc(p.zh)}</span></li>`).join('')}
                    </ul>
                  </div>
                `).join('')}
              </div>
            </div>
          ` : '<p class="muted">本关全对通关，没有新增错词。</p>'}

          <div class="vc-result-actions">
            ${roundMistakes.length ? `<button type="button" class="vc-start-btn" id="vcBtnRetryMistakes">立刻专项重练错题本（${v.mistakes_count || roundMistakes.length} 词）</button>` : ''}
            <button type="button" class="vc-start-btn${roundMistakes.length ? ' secondary' : ''}" id="vcBtnPlayAgain">再来一关</button>
            <button type="button" class="mini" id="vcBtnBackLobby">返回词库</button>
          </div>
        </div>
      </div>
    `;
  }

  function render() {
    if (!active) return;
    const body = $('#vfBody');
    if (!body) return;
    const v = vstate();
    if (v.status === 'completed') body.innerHTML = renderCompleted(v);
    else if (v.active && v.current) body.innerHTML = renderStage(v);
    else body.innerHTML = renderLobby(v);
    bindEvents(body, v);
  }

  function bindEvents(root, v) {
    root.querySelectorAll('[data-vc-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectedMode = btn.dataset.vcMode;
        render();
      });
    });

    root.querySelectorAll('[data-vc-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        lobbyTab = btn.dataset.vcTab;
        render();
      });
    });

    const unitSel = root.querySelector('#vcUnitSelect');
    unitSel?.addEventListener('change', async () => {
      selectedUnit = unitSel.value;
      await ensureUnitWords(selectedUnit);
      render();
    });

    root.querySelector('#vcBtnStart')?.addEventListener('click', () => startChallenge(selectedMode, selectedUnit));
    root.querySelector('#vcBtnStartMistakes')?.addEventListener('click', () => startChallenge(selectedMode, 'mistakes'));
    root.querySelector('#vcBtnRetryMistakes')?.addEventListener('click', () => startChallenge('quiz', 'mistakes'));
    root.querySelector('#vcBtnPlayAgain')?.addEventListener('click', () => startChallenge(v.mode || selectedMode, v.source || selectedUnit));
    root.querySelector('#vcBtnBackLobby')?.addEventListener('click', () => app.send({ type: 'vocab.stop' }));
    root.querySelector('#vcBtnExit')?.addEventListener('click', () => app.send({ type: 'vocab.stop' }));

    root.querySelectorAll('[data-rm-mistake]').forEach((btn) => {
      btn.addEventListener('click', () => {
        app.send({ type: 'vocab.remove_mistake', word_key: btn.dataset.rmMistake });
      });
    });

    const replay = () => {
      app.unlockAudio?.();
      app.send({ type: 'vocab.speak' });
    };
    root.querySelector('#vcBtnReplay')?.addEventListener('click', replay);
    root.querySelector('#vcBtnReplay2')?.addEventListener('click', replay);

    root.querySelectorAll('[data-speak-phrase]').forEach((btn) => {
      btn.addEventListener('click', () => {
        app.unlockAudio?.();
        app.send({ type: 'vocab.speak', phrase_index: Number(btn.dataset.speakPhrase) });
      });
    });

    root.querySelector('#vcBtnNext')?.addEventListener('click', () => app.send({ type: 'vocab.next', speak: true }));
    root.querySelector('#vcBtnSkip')?.addEventListener('click', () => app.send({ type: 'vocab.skip', speak: true }));

    root.querySelectorAll('[data-vc-vmode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        app.setVoiceMode?.(btn.dataset.vcVmode);
        render();
      });
    });

    const micBtn = root.querySelector('#vcBtnMic');
    if (micBtn) {
      const vmode = S.d.mode?.voice_mode || 'vad';
      if (vmode === 'ptt') {
        const down = (e) => {
          if (e.button !== undefined && e.button > 0) return;
          e.preventDefault();
          try { micBtn.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
          app.pttDown?.();
          render();
        };
        const up = () => {
          if (S.voice.holding) { app.pttUp?.(); render(); }
        };
        micBtn.addEventListener('pointerdown', down);
        ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((ev) => micBtn.addEventListener(ev, up));
      } else {
        micBtn.addEventListener('click', async () => {
          await app.toggleMic?.();
          render();
        });
      }
    }

    const form = root.querySelector('#vcTextForm');
    form?.addEventListener('submit', (e) => {
      e.preventDefault();
      const inp = root.querySelector('#vcTextInput');
      const val = String(inp?.value || '').trim();
      if (!val) return;
      heardLive = val;
      app.unlockAudio?.();
      app.send({ type: 'vocab.answer', text: val, speak: true });
      inp.value = '';
    });
  }

  function onEvent(ev) {
    if (ev.type === 'vocab.heard') {
      heardLive = ev.text || '';
    } else if (ev.type === 'vocab.state') {
      if (ev.last_event === 'next' || ev.last_event === 'started') heardLive = '';
    }
    if (active) render();
  }

  function onVoiceUpdate() {
    if (active && vstate().active) render();
  }

  return {
    setActive,
    render,
    onEvent,
    onVoiceUpdate,
    isActive: () => active,
  };
}
