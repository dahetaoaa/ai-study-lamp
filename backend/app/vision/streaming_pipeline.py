"""无模板自由试卷流式并发预热流水线（Chunk 0 早闭合题目的 HWR + 云端判题后台预跑）。"""

from __future__ import annotations

import asyncio
import html
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from time import perf_counter
from typing import Any

import numpy as np

from app.grading.bank import enrich_question_from_bank
from app.grading.hwr_client import merge_freeform_choice_result
from app.grading.judge import explain_with_bank_messages, judge_messages, local_bank_verdict
from app.telemetry import log
from app.vision.freeform_segmenter import (
    ENG_LETTER_RE, EXAM_HEADER_RE, FOOTER_RE, QNUM_RE, SECTION_CONT_RE, SECTION_RE,
    build_freeform_page_from_lines,
)

_PASSAGE_TAG_RE = re.compile(r"^(?:Passage\s*[A-E]|[A-E])$", re.IGNORECASE)
_CJK_RE = re.compile(r"[一-鿿]")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))).strip()


def _has_leading_passage_blocks(blocks: list[dict[str, Any]]) -> bool:
    """在首个显式题号之前检测阅读/完形短文或篇章标记，避免缺失上下文盲判。"""
    ordered = sorted((b for b in blocks if isinstance(b, dict) and b.get("box") and b.get("text")),
                     key=lambda b: (b["box"][1], b["box"][0]))
    en_words, prose_rows, cjk_chars = 0, 0, 0
    for b in ordered:
        txt = html.unescape(str(b["text"])).strip()
        if not txt or FOOTER_RE.search(txt):
            continue
        if QNUM_RE.match(txt):
            break
        if SECTION_RE.match(txt) or SECTION_CONT_RE.match(txt) or EXAM_HEADER_RE.search(txt):
            continue
        if _PASSAGE_TAG_RE.fullmatch(txt):
            return True
        ew = len(ENG_LETTER_RE.findall(txt))
        prose_rows += int(ew >= 4)
        en_words += ew
        cjk_chars += len(_CJK_RE.findall(txt))
    return prose_rows >= 2 or en_words >= 12 or cjk_chars >= 40


@dataclass
class PrefetchHandle:
    qno: str
    question: dict[str, Any]
    crop: dict[str, Any]
    stem_norm: str
    hwr_done: asyncio.Event = field(default_factory=asyncio.Event)
    raw: str = ""
    low: bool = False
    blank: bool = False
    hwr_ms: float = 0.0
    hwr_error: BaseException | None = None
    explain_only: bool = False
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=128))
    task: asyncio.Task | None = None

    async def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


class FreeformPrefetcher:
    """当分块 0 吐出已闭合且位于安全区以上的题目时，后台并发预跑 HWR 与云端 judge/explain 流。"""

    def __init__(self, warped: np.ndarray | None, page_w: int, page_h: int,
                 hwr_client: Any, model_clients: Any, *, similarity_threshold: float = 0.92,
                 question_bank: Any = None) -> None:
        self.warped = warped
        self.page_w = int(page_w or (warped.shape[1] if warped is not None else 0))
        self.page_h = int(page_h or (warped.shape[0] if warped is not None else 0))
        self.hwr_client, self.model_clients, self.similarity_threshold = hwr_client, model_clients, similarity_threshold
        self.question_bank = question_bank
        self._slots: dict[str, PrefetchHandle] = {}
        self._taken: list[PrefetchHandle] = []
        self._attempted: set[str] = set()
        self._seg_tasks: set[asyncio.Task] = set()
        self._seg_lock = asyncio.Lock()
        self._last_sig: tuple[tuple[str, ...], int] | None = None
        self._has_leading_passage = self._closed = self._sealed = False

    def on_partial_blocks(self, chunk_idx: int, blocks: list[dict[str, Any]], safe_y_max: int) -> None:
        if self._closed or self._sealed or self._has_leading_passage or self.warped is None or chunk_idx != 0 or safe_y_max <= 0 or not blocks:
            return
        anchors: list[str] = []
        for b in blocks:
            if m := QNUM_RE.match(str(b.get("text") or "").strip()):
                qno = next((g for g in m.groups()[:3] if g), "")
                if qno and 1 <= int(qno) <= 110 and (not anchors or anchors[-1] != qno):
                    anchors.append(qno)
        sig = (tuple(anchors), int(safe_y_max))
        if len(anchors) < 2 or sig == self._last_sig:
            return
        self._last_sig = sig
        snap = [dict(b) for b in blocks if isinstance(b, dict) and b.get("box") and b.get("text")]
        task = asyncio.create_task(self._process_partial(snap, int(safe_y_max)))
        self._seg_tasks.add(task)
        def finished(done):
            self._seg_tasks.discard(done)
            if not done.cancelled() and done.exception() is not None:
                log.warning("局部切题预热失败：%s", type(done.exception()).__name__)
        task.add_done_callback(finished)

    async def _process_partial(self, blocks: list[dict[str, Any]], safe_y_max: int) -> None:
        async with self._seg_lock:
            if self._closed or self._sealed or self._has_leading_passage or self.warped is None:
                return
            if _has_leading_passage_blocks(blocks):
                self._has_leading_passage = True
                return
            prepped = [{**b, "text": html.unescape(str(b["text"])).strip()} if "&" in str(b.get("text", "")) else b for b in blocks]
            paper, page, crops = await asyncio.to_thread(build_freeform_page_from_lines, prepped, self.warped, self.page_w, self.page_h)
            if self._closed or self._sealed:
                return
            questions = page.get("questions") or []
            if paper.get("passages") or any(q.get("passage_id") for q in questions):
                self._has_leading_passage = True
                return
            for idx in range(len(questions) - 1):
                q = questions[idx]
                qno, bbox = str(q.get("number") or "").strip(), q.get("bbox") or [0, 0, 0, 0]
                if not qno or qno in self._attempted or bbox[1] + bbox[3] > safe_y_max:
                    continue
                self._attempted.add(qno)
                crop = crops.get(q["id"])
                if not crop or crop.get("is_blank"):
                    continue
                if self.question_bank is not None:
                    entry = self.question_bank.lookup(q, subject=paper.get("subject"))
                    if entry is not None:
                        q = enrich_question_from_bank(q, entry)
                handle = PrefetchHandle(qno=qno, question=q, crop=crop, stem_norm=_norm(q.get("stem", "")))
                handle.task = asyncio.create_task(self._run_slot(handle))
                self._slots[qno] = handle

    async def _run_slot(self, handle: PrefetchHandle) -> None:
        q, crop = handle.question, handle.crop
        try:
            started = perf_counter()
            pre_hw = (crop.get("pre_ocr_handwriting") or "").strip()
            if crop.get("blocks"):
                raw, low = await self.hwr_client.recognize(crop["blocks"], q["type"], freeform=True)
                if q["type"] == "choice":
                    raw, low = merge_freeform_choice_result(
                        raw, low, pre_hw, ink_pixels=crop.get("clean_ink_pixels", 0), pre_ocr_confident=crop.get("pre_ocr_confident", False)
                    )
                elif not raw.strip() and pre_hw:
                    raw, low = pre_hw, False
                blank = not raw.strip() and not low
            else:
                raw, low, blank = pre_hw, False, not pre_hw
            handle.raw, handle.low, handle.blank = raw, low, blank
            handle.hwr_ms = round((perf_counter() - started) * 1000, 1)
            bank_instant = local_bank_verdict(q, raw, blank=blank, low_confidence=low) if self.question_bank is not None else None
            handle.explain_only = bank_instant is not None
            handle.hwr_done.set()
            if blank and not low and q["type"] != "writing":
                await handle.queue.put(("done", None))
                return
            q_jpeg = crop.get("question_jpeg") if q.get("has_diagram") else None
            if bank_instant is not None:
                messages = explain_with_bank_messages(q, raw, bank_instant, question_jpeg=q_jpeg)
            else:
                messages = judge_messages(
                    q, raw, blank, low_confidence=low, question_jpeg=q_jpeg,
                    include_bank_answer=bool(self.question_bank is not None and q.get("reference_answer") not in (None, "", [])),
                )
            async for chunk in self.model_clients.stream(messages, prefetch_qno=handle.qno):
                await handle.queue.put(("chunk", chunk))
            await handle.queue.put(("done", None))
        except asyncio.CancelledError as exc:
            # 外部 close/cancel 也必须唤醒尚在等待 HWR 的消费方。
            if not handle.hwr_done.is_set():
                handle.hwr_error = exc
                handle.hwr_done.set()
            while not handle.queue.empty():
                handle.queue.get_nowait()
            handle.queue.put_nowait(("error", exc))
            raise
        except Exception as exc:  # noqa: BLE001 — 延迟到消费侧按既有逻辑报错或回退
            if not handle.hwr_done.is_set():
                handle.hwr_error = exc
                handle.hwr_done.set()
            else:
                await handle.queue.put(("error", exc))

    def take(self, question: dict[str, Any], crop: dict[str, Any]) -> PrefetchHandle | None:
        if self._closed:
            return None
        qno = str(question.get("number") or "").strip()
        handle = self._slots.pop(qno, None)
        if handle is None or (handle.hwr_done.is_set() and handle.hwr_error is not None):
            return None
        self._taken.append(handle)  # 包括弃用槽，close 必须等待其取消完成。
        pq = handle.question
        valid = (
            not question.get("passage") and pq.get("type") == question.get("type")
            and [_norm(o) for o in pq.get("options") or []] == [_norm(o) for o in question.get("options") or []]
            and all(pq.get(k) == question.get(k) for k in ("reference_answer", "bank_question_id", "bank_paper_id"))
            and all(handle.crop.get(k) == crop.get(k) for k in ("pre_ocr_handwriting", "pre_ocr_confident", "question_jpeg"))
            and [b.get("jpeg") for b in handle.crop.get("blocks") or []] == [b.get("jpeg") for b in crop.get("blocks") or []]
            and bool(pq.get("has_diagram", False)) == bool(question.get("has_diagram", False))
            and bool(crop.get("is_blank")) == bool(handle.crop.get("is_blank"))
            and handle.stem_norm == _norm(question.get("stem", ""))
        )
        if not valid:
            log.debug("丢弃预热槽 q=%s（题干或结构变化）", qno)
            if handle.task is not None and not handle.task.done():
                handle.task.cancel()
            return None
        return handle

    async def seal(self) -> None:
        """整页已完成后冻结槽表，阻止局部切题线程在 take 之后补建重复槽。"""
        self._sealed = True
        tasks = list(self._seg_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = list(self._seg_tasks) + [h.task for h in list(self._slots.values()) + self._taken if h.task is not None and not h.task.done()]
        self._slots.clear()
        self._taken.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
