"""内置题目题库检索（基于已入库试卷模板构建内存索引，支持无模板 OCR 单题秒匹配）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any


def _norm_bank_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    # 去掉题号前缀（如 "1.", "21.", "第1题"）
    s = re.sub(r"^\s*(?:第?\d{1,3}\s*[.．、,，题]|[（(]\d{1,3}[）)])\s*", "", s)
    # 合并连续下划线和括号内空格
    s = re.sub(r"[_＿]{2,}", "_", s)
    s = re.sub(r"[（(]\s*[A-Ha-h]?\s*[）)]", "()", s)
    s = re.sub(r"[\s$.,，。:：;；!！?？\"'`‘’“”\-—~]", "", s)
    return s


def _char_bigrams(s: str) -> set[str]:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


@dataclass(frozen=True)
class BankEntry:
    paper_id: str
    subject: str
    question_id: str
    number: str
    qtype: str
    stem: str
    options: list[str] | None
    passage: str
    reference_answer: str | list[str]
    answer_display: str
    tag: str
    analysis: str
    norm_stem: str
    norm_full: str
    bigrams: frozenset[str]


class QuestionBank:
    """将 TemplateLibrary 中的所有题目建内存索引，支持按题干+选项毫秒级模糊匹配。"""

    def __init__(self, entries: list[BankEntry] | None = None):
        self.entries: list[BankEntry] = entries or []
        self._by_subject: dict[str, list[BankEntry]] = {}
        for e in self.entries:
            self._by_subject.setdefault(e.subject, []).append(e)

    @classmethod
    def from_library(cls, library: Any) -> "QuestionBank":
        if not library or not getattr(library, "papers", None):
            return cls([])
        entries: list[BankEntry] = []
        for paper in library.papers.values():
            pid = str(paper.get("paper_id") or "")
            subject = str(paper.get("subject") or "")
            passages = paper.get("passages") or {}
            for page in paper.get("pages") or []:
                for q in page.get("questions") or []:
                    ref = q.get("reference_answer")
                    if ref is None or ref == "" or ref == []:
                        continue
                    stem = str(q.get("stem") or "")
                    opts = q.get("options") if isinstance(q.get("options"), list) else None
                    n_stem = _norm_bank_text(stem)
                    n_opts = _norm_bank_text(" ".join(opts)) if opts else ""
                    n_full = n_stem + n_opts
                    if len(n_full) < 6:
                        continue
                    ans_disp = str(q.get("answer_display") or (ref[0] if isinstance(ref, list) else ref))
                    entries.append(
                        BankEntry(
                            paper_id=pid,
                            subject=subject,
                            question_id=str(q.get("id") or ""),
                            number=str(q.get("number") or ""),
                            qtype=str(q.get("type") or ""),
                            stem=stem,
                            options=opts,
                            passage=str(passages.get(q.get("passage_id"), "") or ""),
                            reference_answer=ref,
                            answer_display=ans_disp,
                            tag=str(q.get("tag") or ""),
                            analysis=str(q.get("analysis") or ""),
                            norm_stem=n_stem,
                            norm_full=n_full,
                            bigrams=frozenset(_char_bigrams(n_full)),
                        )
                    )
        return cls(entries)

    def lookup(
        self,
        question: dict[str, Any],
        *,
        subject: str | None = None,
        min_score: float = 0.72,
    ) -> BankEntry | None:
        """对无模板 OCR 切出的单题执行题库检索；仅当高置信度命中时返回 BankEntry。"""
        if not self.entries:
            return None
        qtype = str(question.get("type") or "")
        if qtype == "listening":
            return None
        stem = str(question.get("stem") or "")
        opts = question.get("options") if isinstance(question.get("options"), list) else None
        n_stem = _norm_bank_text(stem)
        n_opts = _norm_bank_text(" ".join(opts)) if opts else ""
        n_full = n_stem + n_opts
        if len(n_full) < 6:
            return None
        q_bg = _char_bigrams(n_full)
        if not q_bg:
            return None

        pool = self._by_subject.get(subject, self.entries) if subject else self.entries
        qno = str(question.get("number") or "").strip()

        # 第一阶段：2-gram Jaccard / 重叠度粗筛 top-5，单题耗时 < 0.3ms
        scored_cands: list[tuple[float, BankEntry]] = []
        for entry in pool:
            if qtype and entry.qtype and entry.qtype != qtype:
                continue
            inter = len(q_bg & entry.bigrams)
            if inter == 0:
                continue
            denom = min(len(q_bg), len(entry.bigrams))
            overlap = inter / max(1, denom)
            if overlap < 0.38:
                continue
            scored_cands.append((overlap, entry))

        if not scored_cands:
            return None
        scored_cands.sort(key=lambda item: item[0], reverse=True)

        # 第二阶段：SequenceMatcher 精确校验（题干 + 选项综合相似度）
        best_entry: BankEntry | None = None
        best_score = 0.0
        for _, entry in scored_cands[:6]:
            sim_full = SequenceMatcher(None, n_full, entry.norm_full).ratio()
            sim_stem = SequenceMatcher(None, n_stem, entry.norm_stem).ratio() if (n_stem and entry.norm_stem) else 0.0
            score = max(sim_full, sim_stem * 0.96)
            # 若 OCR 只看到跨页题的 A 选项，题干高度一致时额外放宽选项长度差惩罚
            if sim_stem >= 0.85 and len(n_stem) >= 12:
                score = max(score, sim_stem)
            # 题号相同提供轻微优先打破平局，但不作为硬门槛（支持换排版/重编号卷）
            if qno and entry.number == qno:
                score = min(1.0, score + 0.02)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= min_score:
            return best_entry
        return None


def enrich_question_from_bank(question: dict[str, Any], entry: BankEntry) -> dict[str, Any]:
    """用题库标准信息补全无模板题目：注入 reference_answer、answer_display、tag，并在原题缺原文/缺选项时补全。"""
    enriched = {
        **question,
        "reference_answer": entry.reference_answer,
        "answer_display": entry.answer_display,
        "bank_matched": True,
        "bank_question_id": entry.question_id,
    }
    if entry.tag:
        enriched["tag"] = entry.tag
    if entry.analysis:
        enriched["bank_analysis"] = entry.analysis
    # 跨页缺原文（如阅读理解上一页原文）或跨页缺选项（如第 63 题）时用题库补全上下文
    if not enriched.get("passage") and entry.passage:
        enriched["passage"] = entry.passage
    if entry.options and len(enriched.get("options") or []) < len(entry.options):
        enriched["options"] = list(entry.options)
    return enriched
