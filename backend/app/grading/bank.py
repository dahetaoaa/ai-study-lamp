"""内置题目题库检索（基于已入库试卷模板构建内存索引，支持无模板 OCR 单题秒匹配）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any


def _norm_bank_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    # 只移除题号，不把开头小数的整数部分当题号；保留数学符号、标点和变量大小写。
    s = re.sub(r"^\s*(?:第\d{1,3}题|\d{1,3}\s*[.、](?!\d)|\(\d{1,3}\))\s*", "", s)
    s = re.sub(r"[_＿]{2,}", "_", s)
    s = re.sub(r"\s+", " ", s.replace("$", "")).strip()
    # 英文词间/数字间的空格有语义，不能把 now here 与 nowhere 合并。
    return re.sub(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])", "", s)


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
                    if opts and not all(isinstance(o, str) for o in opts):
                        continue
                    n_stem = _norm_bank_text(stem)
                    n_opts = _norm_bank_text(" ".join(opts)) if opts else ""
                    n_full = n_stem + n_opts
                    if len(n_full) < 6:
                        continue
                    display = q.get("answer_display") or ref
                    ans_disp = str(display[0] if isinstance(display, list) else display).strip()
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
        if opts and not all(isinstance(o, str) for o in opts):
            return None
        n_stem = _norm_bank_text(stem)
        n_opts = _norm_bank_text(" ".join(opts)) if opts else ""
        n_full = n_stem + n_opts
        if len(n_full) < 6:
            return None
        # 秒判必须能确认题目身份。相似度无法区分仅一个数字/否定词不同的题，
        # 同题干的阅读题也可能属于另一篇文章；不确定时交给实时判题。
        if len(n_stem) < 6 or min_score > 1:
            return None
        matches = []
        observed_opts = [_norm_bank_text(o) for o in opts or []]
        passage = _norm_bank_text(question.get("passage") or "")
        for entry in self.entries:
            if qtype and entry.qtype != qtype:
                continue
            if entry.norm_stem != n_stem:
                continue
            known_opts = [_norm_bank_text(o) for o in entry.options or []]
            if observed_opts and observed_opts != known_opts[:len(observed_opts)]:
                continue
            if passage and passage != _norm_bank_text(entry.passage):
                continue
            matches.append(entry)
        if not matches:
            return None
        first = matches[0]
        identity = (first.reference_answer, first.options, first.passage)
        if any((e.reference_answer, e.options, e.passage) != identity for e in matches[1:]):
            return None
        return first



def enrich_question_from_bank(question: dict[str, Any], entry: BankEntry) -> dict[str, Any]:
    """用题库标准信息补全无模板题目：注入 reference_answer、answer_display、tag，并在原题缺原文/缺选项时补全。"""
    enriched = {
        **question,
        "reference_answer": entry.reference_answer,
        "answer_display": entry.answer_display,
        "bank_matched": True,
        "bank_question_id": entry.question_id,
        "bank_paper_id": entry.paper_id,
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
