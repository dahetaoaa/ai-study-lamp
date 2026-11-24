"""多邻国风格语音背单词状态机：跟读 / 随机抽背、二次容错、自动推进与错题本联动。"""

from __future__ import annotations

import asyncio
import random
import re
from typing import Any
from uuid import uuid4

from app.vocab.bank import VocabBank, VocabMistakeStore, mask_word_in_phrase
from app.vocab.matcher import match_spoken_word


def _short_cn(meaning: str) -> str:
    """提取适合口语播报的简短中文核心释义。"""
    cleaned = re.sub(r"（[^）]*）|\([^)]*\)", "", str(meaning or "")).strip()
    parts = [p.strip() for p in re.split(r"[；;]", cleaned) if p.strip()]
    return "、".join(parts[:2]) if parts else str(meaning or "").strip()


class VocabController:
    def __init__(self, session, voice, *, bank: VocabBank | None = None, mistakes: VocabMistakeStore | None = None):
        self.session = session
        self.voice = voice
        self.bank = bank or VocabBank()
        self.mistakes = mistakes or VocabMistakeStore()
        self._lock = asyncio.Lock()
        self._advance_task: asyncio.Task | None = None
        self._round_id: str | None = None
        self.auto_advance_correct_delay = 0.65
        self.auto_advance_reveal_delay = 2.2
        self._init_state()

    def _init_state(self) -> None:
        self.session.data["vocab"] = self._empty_state()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "round_id": None,
            "active": False,
            "mode": "shadow",  # shadow（跟读） | quiz（随机抽背）
            "source": "en_9_u5",
            "source_label": "九年级全一册 · Unit 5",
            "status": "idle",  # idle | playing | correct | retry | revealed | completed
            "total": 0,
            "index": 0,
            "attempts": 0,
            "hearts": 5,
            "max_hearts": 5,
            "xp": 0,
            "streak": 0,
            "best_streak": 0,
            "correct_count": 0,
            "wrong_count": 0,
            "queue": [],
            "current": None,
            "hint_letter": "",
            "last_transcript": "",
            "last_feedback": "",
            "last_event": "idle",
            "round_mistakes": [],
            "mistakes": self.mistakes.list_mistakes(),
            "mistakes_count": self.mistakes.count(),
        }

    async def close(self) -> None:
        self._cancel_advance()

    def _cancel_advance(self) -> None:
        if self._advance_task and not self._advance_task.done():
            self._advance_task.cancel()
        self._advance_task = None

    def _decorate_word(self, item: dict[str, Any] | None) -> dict[str, Any] | None:
        if not item:
            return None
        w = item["word"]
        phrases = []
        for p in item.get("phrases") or []:
            phrases.append(
                {
                    "en": p["en"],
                    "zh": p["zh"],
                    "masked_en": mask_word_in_phrase(p["en"], w),
                }
            )
        return {**item, "phrases": phrases}

    def current_word(self) -> dict[str, Any] | None:
        v = self.session.data.get("vocab") or {}
        queue = v.get("queue") or []
        idx = int(v.get("index", 0))
        if 0 <= idx < len(queue):
            return queue[idx]
        return None

    def current_asr_context(self) -> str:
        """向 Qwen3-ASR 注入当前目标单词和短语作为上下文偏置，提升英文发音识别率。"""
        cur = self.current_word()
        if not cur:
            return ""
        parts = [cur["word"]]
        for p in (cur.get("phrases") or [])[:3]:
            if p.get("en"):
                parts.append(p["en"])
        return ", ".join(parts)

    def _sync_mistakes_meta(self, v: dict[str, Any]) -> None:
        v["mistakes"] = self.mistakes.list_mistakes()
        v["mistakes_count"] = self.mistakes.count()

    async def _emit_state(self, event: str) -> None:
        v = self.session.data["vocab"]
        v["last_event"] = event
        v["current"] = self._decorate_word(self.current_word()) if v["status"] != "completed" else None
        self._sync_mistakes_meta(v)
        await self.session.emit({"type": "vocab.state", **v})

    async def _speak(self, text: str, *, enabled: bool = True) -> None:
        if not enabled or not text.strip() or not self.voice:
            return
        await self.voice.speak_text(text)

    def _prompt_text(self, word: dict[str, Any], mode: str) -> str:
        if mode == "quiz":
            return f"请说出“{_short_cn(word['meaning'])}”对应的英文单词。"
        return f"请跟读：{word['word']}。"

    async def start(
        self,
        *,
        mode: str = "shadow",
        source: str = "en_9_u5",
        count: int = 12,
        speak: bool = True,
    ) -> dict[str, Any]:
        async with self._lock:
            self._cancel_advance()
            mode = "quiz" if mode == "quiz" else "shadow"
            if source == "mistakes":
                words = self.mistakes.list_mistakes()
                label = "单词错题本专项闯关"
                if not words:
                    await self.session.error("VOCAB_MISTAKES_EMPTY", "单词错题本目前为空，先去单元里背诵单词吧")
                    return self.session.data["vocab"]
            else:
                label, words = self.bank.unit_words(source)
                if not words:
                    await self.session.error("VOCAB_EMPTY", "当前单元暂无单词数据")
                    return self.session.data["vocab"]

            queue = [dict(w) for w in words]
            if mode == "quiz":
                random.shuffle(queue)
            if count and count > 0:
                queue = queue[:count]

            round_id = "vr_" + uuid4().hex[:10]
            self._round_id = round_id
            v = self._empty_state()
            v.update(
                round_id=round_id,
                active=True,
                mode=mode,
                source=source,
                source_label=label,
                status="playing",
                total=len(queue),
                index=0,
                queue=queue,
                last_feedback="请听读音后跟读当前单词" if mode == "shadow" else "请根据中文释义和短语提示说出英文单词",
            )
            self.session.data["vocab"] = v
            await self._emit_state("started")
            first = self.current_word()
            if first and speak:
                await self._speak(self._prompt_text(first, mode), enabled=True)
            return self.session.data["vocab"]

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            self._cancel_advance()
            self._round_id = None
            if self.voice:
                await self.voice.interrupt("vocab_stop")
            self.session.data["vocab"] = self._empty_state()
            await self._emit_state("stopped")
            return self.session.data["vocab"]

    async def speak_current(self, *, phrase_index: int | None = None) -> None:
        v = self.session.data.get("vocab") or {}
        cur = self.current_word()
        if not cur:
            return
        mode = v.get("mode", "shadow")
        status = v.get("status", "idle")
        if phrase_index is not None:
            phrases = cur.get("phrases") or []
            if 0 <= phrase_index < len(phrases):
                if mode == "quiz" and status in ("playing", "retry"):
                    # 抽背隐藏态不剧透英文短语原词，朗读中文提示
                    await self._speak(f"短语提示：{phrases[phrase_index]['zh']}。")
                else:
                    await self._speak(phrases[phrase_index]["en"])
            return
        if mode == "quiz" and status in ("playing", "retry"):
            await self._speak(self._prompt_text(cur, "quiz"))
        else:
            await self._speak(cur["word"])

    def _schedule_advance(self, round_id: str, expected_index: int, delay_s: float, speak: bool) -> None:
        self._cancel_advance()

        async def _runner():
            try:
                # 先等当前语音反馈播放/合成收尾，再留短暂停顿自动切到下一题
                if self.voice and self.voice.task and not self.voice.task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(self.voice.task), timeout=15)
                    except (TimeoutError, asyncio.CancelledError):
                        pass
                await asyncio.sleep(delay_s)
                await self.next_word(speak=speak, expected_round_id=round_id, expected_index=expected_index)
            except asyncio.CancelledError:
                return

        self._advance_task = asyncio.create_task(_runner())

    async def submit_answer(
        self,
        transcript: str,
        *,
        utterance_id: str | None = None,
        speak: bool = True,
    ) -> dict[str, Any]:
        async with self._lock:
            v = self.session.data.get("vocab") or {}
            if not v.get("active") or v.get("status") not in ("playing", "retry"):
                return v
            cur = self.current_word()
            if not cur:
                return v
            self._cancel_advance()

            mode = v.get("mode", "shadow")
            round_id = v.get("round_id")
            idx = int(v.get("index", 0))
            matched, display_heard = match_spoken_word(cur["word"], transcript, mode=mode)
            v["last_transcript"] = str(transcript or "").strip()

            if matched:
                first_try = int(v.get("attempts", 0)) == 0
                xp_gain = 15 if first_try else 8
                v["status"] = "correct"
                v["xp"] = int(v.get("xp", 0)) + xp_gain
                v["correct_count"] = int(v.get("correct_count", 0)) + 1
                v["streak"] = int(v.get("streak", 0)) + 1
                v["best_streak"] = max(int(v.get("best_streak", 0)), v["streak"])
                v["hint_letter"] = ""
                cleared_note = ""
                if v.get("source") == "mistakes":
                    if self.mistakes.remove_mistake(cur["key"]):
                        cleared_note = "，已移出错题本"
                v["last_feedback"] = f"念对了：{cur['word']}（+{xp_gain} XP{cleared_note}），即将进入下一词"
                await self._emit_state("correct")
                tts_msg = f"{v['streak']}连击，{cur['word']}。" if v["streak"] >= 3 else f"对，{cur['word']}。"
                await self._speak(tts_msg, enabled=speak)
                self._schedule_advance(round_id, idx, self.auto_advance_correct_delay, speak)
                return self.session.data["vocab"]

            # 第一次念错：先报一次错，留在本词再试一次
            if int(v.get("attempts", 0)) == 0:
                v["attempts"] = 1
                v["status"] = "retry"
                v["streak"] = 0
                if mode == "shadow":
                    heard_note = f"刚才听成了“{display_heard}”" if display_heard else "刚才没听清"
                    v["last_feedback"] = f"{heard_note}，读音不太对，再跟读一遍：{cur['word']}"
                    tts_msg = f"{heard_note}，再跟读一遍：{cur['word']}。"
                else:
                    first_letter = cur["word"][0].upper()
                    v["hint_letter"] = first_letter
                    heard_note = f"（听成“{display_heard}”）" if display_heard else ""
                    v["last_feedback"] = f"不对哦{heard_note}，提示：首字母是 {first_letter}，再念一次"
                    tts_msg = f"不对哦，提示一下，首字母是 {first_letter}，再试一次。"
                await self._emit_state("retry")
                await self._speak(tts_msg, enabled=speak)
                return self.session.data["vocab"]

            # 第二次还错：显示正确答案，自动计入单词错题本，稍后自动下一个
            v["attempts"] = 2
            v["status"] = "revealed"
            v["streak"] = 0
            v["wrong_count"] = int(v.get("wrong_count", 0)) + 1
            v["hearts"] = max(0, int(v.get("hearts", 5)) - 1)
            v["hint_letter"] = cur["word"][0].upper()
            rec = self.mistakes.record_mistake(cur, heard=display_heard or v["last_transcript"], mode=mode)
            if not any(m.get("key") == rec["key"] for m in v["round_mistakes"]):
                v["round_mistakes"].append(rec)
            v["last_feedback"] = f"正确答案是 {cur['word']}（{cur['meaning']}），已自动加入单词错题本"
            await self._emit_state("revealed")
            await self._speak(f"正确答案是 {cur['word']}，已加入单词错题本。", enabled=speak)
            self._schedule_advance(round_id, idx, self.auto_advance_reveal_delay, speak)
            return self.session.data["vocab"]

    async def reveal_or_skip(self, *, speak: bool = True) -> dict[str, Any]:
        """用户点击“不会/显示答案”或“下一词”：隐藏态直接亮答案记错题本，已结算态立即切下一词。"""
        v = self.session.data.get("vocab") or {}
        if v.get("status") in ("correct", "revealed"):
            return await self.next_word(speak=speak)
        async with self._lock:
            v = self.session.data.get("vocab") or {}
            if not v.get("active") or v.get("status") not in ("playing", "retry"):
                return v
            cur = self.current_word()
            if not cur:
                return v
            self._cancel_advance()
            round_id = v.get("round_id")
            idx = int(v.get("index", 0))
            v["attempts"] = 2
            v["status"] = "revealed"
            v["streak"] = 0
            v["wrong_count"] = int(v.get("wrong_count", 0)) + 1
            v["hearts"] = max(0, int(v.get("hearts", 5)) - 1)
            rec = self.mistakes.record_mistake(cur, heard="跳过", mode=v.get("mode", "shadow"))
            if not any(m.get("key") == rec["key"] for m in v["round_mistakes"]):
                v["round_mistakes"].append(rec)
            v["last_feedback"] = f"正确答案是 {cur['word']}（{cur['meaning']}），已加入单词错题本"
            await self._emit_state("revealed")
            await self._speak(f"正确答案是 {cur['word']}，已加入单词错题本。", enabled=speak)
            self._schedule_advance(round_id, idx, self.auto_advance_reveal_delay, speak)
            return self.session.data["vocab"]

    async def next_word(
        self,
        *,
        speak: bool = True,
        expected_round_id: str | None = None,
        expected_index: int | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            v = self.session.data.get("vocab") or {}
            if not v.get("active"):
                return v
            if expected_round_id is not None and v.get("round_id") != expected_round_id:
                return v
            if expected_index is not None and int(v.get("index", 0)) != expected_index:
                return v
            self._cancel_advance()
            v["index"] = int(v.get("index", 0)) + 1
            v["attempts"] = 0
            v["hint_letter"] = ""
            v["last_transcript"] = ""
            if v["index"] >= len(v.get("queue") or []):
                v["status"] = "completed"
                v["active"] = False
                v["last_feedback"] = f"本关完成！答对 {v['correct_count']}/{v['total']} 词，获得 {v['xp']} XP"
                await self._emit_state("completed")
                await self.session.timeline(
                    "ok",
                    f"单词闯关完成 · {v['source_label']} · 答对 {v['correct_count']}/{v['total']} 词（+{v['xp']} XP）",
                )
                await self._speak(f"本关完成，答对{v['correct_count']}个，获得{v['xp']}经验值。", enabled=speak)
                return self.session.data["vocab"]

            v["status"] = "playing"
            v["last_feedback"] = "请跟读当前单词" if v["mode"] == "shadow" else "请说出对应的英文单词"
            await self._emit_state("next")
            cur = self.current_word()
            if cur and speak:
                await self._speak(self._prompt_text(cur, v["mode"]), enabled=True)
            return self.session.data["vocab"]

    async def remove_mistake(self, word_key: str) -> dict[str, Any]:
        async with self._lock:
            self.mistakes.remove_mistake(word_key)
            await self._emit_state("mistake_removed")
            return self.session.data["vocab"]
