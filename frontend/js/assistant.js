// 全局语音助手：左侧栏开关与对话字幕。收音、识别、播放由 app.js 的语音链路完成，这里只负责显示与点击。
import { S, thread } from './store.js';
import { $, rich } from './util.js';

const LINGER_MS = 8000;
const LABELS = {
  off: '',
  blocked: '点一下页面',
  offline: '连接中',
  listening: '在听',
  hearing: '正在听',
  thinking: '在想',
  speaking: '正在说',
};

/** 由语音状态推出助手状态（纯函数）。 */
export function assistantState({ enabled, voice, mode, conn, audioRunning, streaming }) {
  if (!enabled || mode !== 'vad' || !voice.micOn) return 'off';
  if (voice.playing) return 'speaking';
  if (streaming || voice.pendingTTS) return 'thinking';
  if (!audioRunning) return 'blocked';
  if (conn !== 'open') return 'offline';
  return voice.speaking ? 'hearing' : 'listening';
}

/** 最近一问一答；一句话定稿前用实时识别文字作为问句。 */
export function assistantCaption(messages, voice, streamingIds) {
  if (voice.partial && !voice.partialFinal) return { question: voice.partial, answer: '' };
  const last = messages[messages.length - 1];
  if (!last) return { question: '', answer: '' };
  if (last.role === 'user') return { question: last.text, answer: '' };
  const prev = messages[messages.length - 2];
  return {
    question: prev && prev.role === 'user' ? prev.text : '',
    answer: last.text || (streamingIds.has(last.msg_id) ? '…' : ''),
  };
}

export function createAssistant(app) {
  const btn = $('#asBtn'), label = $('#asState'), talk = $('#asTalk'), qEl = $('#asQ'), aEl = $('#asA');
  let activeAt = 0;
  let timer = 0;

  const state = () => assistantState({
    enabled: app.assistantOn(),
    voice: S.voice,
    mode: S.d.mode?.voice_mode || 'vad',
    conn: S.conn,
    audioRunning: app.audioRunning(),
    streaming: S.ui.streamingMsgs.size > 0,
  });

  function render() {
    btn.hidden = S.mock;
    if (S.mock) { talk.hidden = true; return; }
    const st = state();
    btn.dataset.state = st;
    label.textContent = LABELS[st];
    btn.setAttribute('aria-checked', String(st !== 'off'));

    // 讲题页和背单词过程有各自的字幕。
    const target = app.voiceTarget();
    const own = st !== 'off' && (target === 'assistant' || (target === 'vocab' && !S.d.vocab?.active));
    const { question, answer } = assistantCaption(thread('assistant'), S.voice, S.ui.streamingMsgs);
    // 刚开口还没有识别文字时，不把上一轮问答重新显示出来。
    const busy = st === 'thinking' || st === 'speaking' || (st === 'hearing' && !S.voice.partialFinal && !!S.voice.partial);
    if (busy) activeAt = Date.now();
    const left = activeAt + LINGER_MS - Date.now();
    talk.hidden = !own || !(question || answer) || left <= 0;
    if (talk.hidden) return;
    qEl.textContent = question;
    aEl.innerHTML = answer ? rich(answer) : '';
    aEl.scrollTop = aEl.scrollHeight;
    clearTimeout(timer);
    if (!busy) timer = setTimeout(render, left + 20);
  }

  btn.addEventListener('click', () => {
    const st = state();
    if (st === 'blocked') app.unlockAudio();
    else app.setAssistant(st === 'off');
  });

  return { render };
}
