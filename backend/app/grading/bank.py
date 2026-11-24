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


_SECTION_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十]+[部节大]分?\s*[（(][^）)]*[）)]?\s*|"
    r"[一二三四五六七八九十]+[.、．\s]+|"
    r"[\(（][一二三四五六七八九十]+[\)）]\s*|"
    r"(?:I{1,3}|IV|VI{0,3}|IX|X)[.、．\s]+|"
    r"(?:Part|Section)\s+[A-Z0-9]+[.、．:\s]*|"
    r"第[一二三四五六七八九十]+节\s*"
    r")+",
    re.IGNORECASE,
)
_SECTION_TAIL_RE = re.compile(
    r"(?:[\(（]\s*(?:共|每小题|小题|满分|\d+\s*分).*$|"
    r"(?:从每小题|听下面|根据|阅读下面|阅读以下|完成下列|写出一个|选出).*$)"
)
_SECTION_CANONICAL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"听力|听音|听句子|听对话|听短文"), "听力理解"),
    (re.compile(r"完形填空"), "完形填空"),
    (re.compile(r"任务型阅读|阅读还原|七选五|五选五|还原短文|[五七]个选项.*空白"), "任务型阅读"),
    (re.compile(r"阅读理解|阅读单选|阅读短文|阅读判断|阅读以下.*短文"), "阅读理解"),
    (re.compile(r"单项选择|选择填空|语言知识应用"), "单项选择"),
    (re.compile(r"情景交际|补全对话"), "情景交际"),
    (re.compile(r"看图写[句话]|看图造句"), "看图写句"),
    (re.compile(r"短文填空|综合填空|语篇填空|语法填空|盲填"), "短文填空"),
    (re.compile(r"翻译句子|完成句子|句子翻译|汉译英|英译汉"), "翻译句子"),
    (re.compile(r"书面表达|短文写作|作文|写作"), "书面表达"),
    (re.compile(r"多[项选]选择题?|多选题"), "多选题"),
    (re.compile(r"(?<!非)(?:单[项选]选择题?|单选题|选择题)"), "选择题"),
    (re.compile(r"判断题"), "判断题"),
    (re.compile(r"填空题"), "填空题"),
    (re.compile(r"计算题"), "计算题"),
    (re.compile(r"证明题"), "证明题"),
    (re.compile(r"应用题"), "应用题"),
    (re.compile(r"解答题|综合题"), "解答题"),
    (re.compile(r"简答题"), "简答题"),
)


def normalize_section_title(raw_text: str | None) -> str:
    """将试卷大题标题清洗并归一化为简洁的题大类名称（无法识别时返回空字符串）。"""
    text = unicodedata.normalize("NFKC", str(raw_text or "")).strip()
    if not text:
        return ""
    # 卷面总分部（第一部分/第二部分）与纯分值/作答指令行不作为具体题大类
    if re.match(r"^\s*第[一二三四五六七八九十]+部分\b", text):
        return ""
    if re.match(r"^\s*[\(（]?\s*(?:共\s*\d+|每小题|小题\s*\d+|满分|从每小题|选出)", text):
        return ""
    cleaned = _SECTION_PREFIX_RE.sub("", text).strip()
    cleaned = _SECTION_TAIL_RE.sub("", cleaned).strip(" .、．:：;；-—()（）")
    for pattern, canonical in _SECTION_CANONICAL_RULES:
        if pattern.search(cleaned) or pattern.search(text):
            return canonical
    if 2 <= len(cleaned) <= 10 and not re.search(r"[，。！？,.!?]", cleaned):
        return cleaned
    return ""


def infer_question_section(question: dict[str, Any], *, subject: str | None = None) -> str:
    """结合显式 section、学科、题型、短文编号与考点标签推断题大类。"""
    explicit = normalize_section_title(question.get("section"))
    if explicit:
        return explicit

    qtype = str(question.get("type") or question.get("qtype") or "").lower().strip()
    subj = str(subject or question.get("subject") or "").lower().strip()
    pid = str(question.get("passage_id") or "")
    tag = str(question.get("tag") or "")

    if qtype == "listening":
        return "听力理解"
    if qtype == "writing":
        return "书面表达"

    is_en = subj == "en" or pid.startswith(("P_cloze", "P_read", "P_fill")) or any(
        k in tag for k in ("完形填空", "阅读理解", "阅读还原", "任务型阅读", "情景交际", "看图写", "短文填空", "综合填空", "课文原句翻译")
    )
    if is_en:
        if pid.startswith("P_cloze") or "完形填空" in tag:
            return "完形填空"
        if pid == "P_readE" or "任务型阅读" in tag or "阅读还原" in tag:
            return "任务型阅读"
        if pid.startswith("P_read") or "阅读理解" in tag:
            return "阅读理解"
        if "情景交际" in tag:
            return "情景交际"
        if "看图写" in tag:
            return "看图写句"
        if pid.startswith("P_fill") or "短文填空" in tag or "综合填空" in tag:
            return "短文填空"
        if "翻译" in tag:
            return "翻译句子"
        if qtype == "choice":
            return "单项选择"
        if qtype == "fill":
            return "填空题"
        if qtype == "text":
            return "简答题"

    if qtype == "choice":
        return "选择题"
    if qtype == "fill":
        return "填空题"
    if qtype in ("math", "solution"):
        return "解答题"
    if qtype == "text":
        return "简答题"
    return "其他题型"


def _norm_variant_stem(text: str) -> str:
    """对动态注册的变式题题干做上标/下标/LaTeX 符号统一，兼容小票打印后 OCR 回读的格式差异。"""
    s = str(text or "")
    for sup, rep in (("²", "^2"), ("³", "^3"), ("⁴", "^4"), ("₁", "_1"), ("₂", "_2")):
        s = s.replace(sup, rep)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"^\s*(?:第\s*\d{1,3}\s*题|\d{1,3}\s*[.、](?!\d)|\(\d{1,3}\))\s*", "", s)
    s = (
        s.replace("$", "")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\cdot", "*")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("·", "*")
        .replace("−", "-")
    )
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"[_＿]{2,}", "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])", "", s)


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
    section: str = ""
    variant_id: str = ""
    source_question_uid: str = ""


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
                            section=infer_question_section(q, subject=subject),
                        )
                    )
        return cls(entries)

    def register_dynamic(self, entry: BankEntry | dict[str, Any]) -> BankEntry:
        """将实时验算通过的变式题动态注入内存题库，学生放回台灯下即可毫秒识别复批。"""
        if isinstance(entry, BankEntry):
            bank_entry = entry
        elif isinstance(entry, dict):
            vid = str(entry.get("variant_id") or entry.get("question_id") or entry.get("id") or "").strip()
            subject = str(entry.get("subject") or "math").strip().lower()
            qtype = str(entry.get("qtype") or entry.get("type") or "fill").strip().lower()
            stem = str(entry.get("stem") or "").strip()
            opts_raw = entry.get("options")
            opts = [str(o).strip() for o in opts_raw if str(o).strip()] if isinstance(opts_raw, list) else None
            if opts == []:
                opts = None
            ref = entry.get("reference_answer") if entry.get("reference_answer") not in (None, "") else entry.get("answer", "")
            disp = str(entry.get("answer_display") or ref or "").strip()
            steps = entry.get("solution_steps")
            analysis_parts: list[str] = []
            if entry.get("analysis"):
                analysis_parts.append(str(entry["analysis"]).strip())
            elif isinstance(steps, list) and steps:
                analysis_parts.append("；".join(str(s).strip() for s in steps if str(s).strip()))
            if entry.get("trap_note"):
                analysis_parts.append(f"易错提醒：{str(entry['trap_note']).strip()}")
            analysis = "。".join(p for p in analysis_parts if p)

            n_stem = _norm_bank_text(stem)
            n_opts = _norm_bank_text(" ".join(opts)) if opts else ""
            n_full = n_stem + n_opts
            bank_entry = BankEntry(
                paper_id=str(entry.get("paper_id") or "dynamic_variants"),
                subject=subject,
                question_id=vid or "dyn_q",
                number=str(entry.get("number") or "变式"),
                qtype=qtype,
                stem=stem,
                options=opts,
                passage=str(entry.get("passage") or ""),
                reference_answer=ref,
                answer_display=disp,
                tag=str(entry.get("tag") or ""),
                analysis=analysis,
                norm_stem=n_stem,
                norm_full=n_full,
                bigrams=frozenset(_char_bigrams(n_full)),
                section=infer_question_section({"type": qtype, "tag": entry.get("tag") or ""}, subject=subject),
                variant_id=vid,
                source_question_uid=str(entry.get("source_question_uid") or ""),
            )
        else:
            raise TypeError("entry 必须为 BankEntry 或 dict")

        # 同 variant_id 重新注册时覆盖旧记录，防止题库重复冲突
        if bank_entry.variant_id:
            self.entries = [e for e in self.entries if e.variant_id != bank_entry.variant_id]
            for subj_list in self._by_subject.values():
                subj_list[:] = [e for e in subj_list if e.variant_id != bank_entry.variant_id]

        self.entries.append(bank_entry)
        self._by_subject.setdefault(bank_entry.subject, []).append(bank_entry)
        return bank_entry

    def clear_dynamic(self) -> None:
        """清空会话级动态变式题条目，保留静态试卷模板题库。"""
        self.entries = [e for e in self.entries if not e.variant_id]
        for subj_list in self._by_subject.values():
            subj_list[:] = [e for e in subj_list if not e.variant_id]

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
        qtype = str(question.get("type") or question.get("qtype") or "")
        if qtype == "listening":
            return None
        stem = str(question.get("stem") or "")
        opts = question.get("options") if isinstance(question.get("options"), list) else None
        if opts and not all(isinstance(o, str) for o in opts):
            return None
        n_stem = _norm_bank_text(stem)
        n_var_stem = _norm_variant_stem(stem)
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
        observed_var_opts = [_norm_variant_stem(o) for o in opts or []]
        passage = _norm_bank_text(question.get("passage") or "")
        for entry in self.entries:
            if entry.variant_id:
                # 动态变式题：选择题必须对应选择题，非选择题兼容 OCR 归类为 fill/math/solution/text
                if entry.qtype == "choice":
                    if qtype and qtype != "choice":
                        continue
                elif qtype == "choice":
                    continue
                if entry.norm_stem != n_stem and _norm_variant_stem(entry.stem) != n_var_stem:
                    continue
                if observed_opts:
                    known_opts = [_norm_bank_text(o) for o in entry.options or []]
                    known_var_opts = [_norm_variant_stem(o) for o in entry.options or []]
                    if (
                        observed_opts != known_opts[: len(observed_opts)]
                        and observed_var_opts != known_var_opts[: len(observed_var_opts)]
                    ):
                        continue
            else:
                if qtype and entry.qtype != qtype:
                    continue
                if entry.norm_stem != n_stem:
                    continue
                known_opts = [_norm_bank_text(o) for o in entry.options or []]
                if observed_opts and observed_opts != known_opts[: len(observed_opts)]:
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
    if entry.variant_id:
        enriched["variant_id"] = entry.variant_id
    if entry.source_question_uid:
        enriched["variant_source_uid"] = entry.source_question_uid
    if entry.tag:
        enriched["tag"] = entry.tag
    if entry.section and not enriched.get("section"):
        enriched["section"] = entry.section
    if entry.analysis:
        enriched["bank_analysis"] = entry.analysis
    # 跨页缺原文（如阅读理解上一页原文）或跨页缺选项（如第 63 题）时用题库补全上下文
    if not enriched.get("passage") and entry.passage:
        enriched["passage"] = entry.passage
    if entry.options and len(enriched.get("options") or []) < len(entry.options):
        enriched["options"] = list(entry.options)
    return enriched
