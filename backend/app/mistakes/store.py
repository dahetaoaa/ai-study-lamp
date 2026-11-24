"""作业错题本持久化、去重合并与艾宾浩斯遗忘曲线排程。"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

from app.config import ROOT

DEFAULT_MISTAKES_PATH = ROOT / "data/homework_mistakes.json"
DAY_SECONDS = 86400.0


def _now_ts(now: float | None = None) -> float:
    if now is not None:
        return float(now)
    return math.floor(time.time() * 100) / 100.0

# 遗忘曲线阶段间隔（天）：stage 0 立即到期，1 -> +1天，2 -> +3天，3 -> +7天，4+ -> 已掌握
STAGE_INTERVAL_DAYS: dict[int, int] = {
    0: 0,
    1: 1,
    2: 3,
    3: 7,
}

_STEM_NO_RE = re.compile(
    r"^\s*(?:第\s*\d{1,3}\s*题|\d{1,3}\s*[.、．)）](?!\d)|[\(（]\d{1,3}[\)）])\s*"
)


def normalize_subject(subject: str | None, stem: str = "") -> str:
    raw = str(subject or "").strip().lower()
    if raw in ("math", "en"):
        return raw
    if raw.startswith(("math", "数")):
        return "math"
    if raw.startswith(("en", "英")):
        return "en"
    ascii_letters = len(re.findall(r"[A-Za-z]", stem or ""))
    cjk_chars = len(re.findall(r"[一-鿿]", stem or ""))
    if ascii_letters >= 12 and ascii_letters > cjk_chars * 2:
        return "en"
    return "math"


def _norm_key_fragment(text: str) -> str:
    s = str(text or "").replace("²", "^2").replace("³", "^3").replace("⁴", "^4")
    s = unicodedata.normalize("NFKC", s)
    s = _STEM_NO_RE.sub("", s)
    s = re.sub(r"[_＿]{2,}", "_", s)
    s = s.replace("$", "").lower()
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(?<![a-z0-9]) | (?![a-z0-9])", "", s)


def build_mistake_key(
    subject: str | None,
    stem: str = "",
    *,
    question_id: str = "",
    options: list[str] | None = None,
    passage: str = "",
) -> str:
    """生成稳定的错题去重键，同一道题重复批改判错时累加 wrong_count 而非重复入库。"""
    subj = normalize_subject(subject, stem)
    norm_stem = _norm_key_fragment(stem)
    context = ""
    if options:
        context += "|opts:" + "|".join(_norm_key_fragment(str(o)) for o in options)
    if passage:
        context += "|passage:" + _norm_key_fragment(passage)
    if len(norm_stem) >= 6 or context:
        return f"{subj}:{norm_stem}{context}"
    qid = str(question_id or "").split("@", 1)[0].strip().lower()
    if qid:
        return f"{subj}:id:{qid}"
    return f"{subj}:{norm_stem or 'unknown'}"


def is_mistake_due(rec: dict[str, Any], now: float | None = None) -> bool:
    if bool(rec.get("mastered")) or int(rec.get("stage", 0)) >= 4:
        return False
    now_ts = float(now if now is not None else time.time())
    nra = rec.get("next_review_at")
    if nra is None:
        return True
    return float(nra) <= now_ts


def next_interval_days_for_stage(stage: int) -> int:
    """返回当前轮次答对后将推迟的天数（stage 3 答对直接进入 mastered，返回 0）。"""
    st = max(0, int(stage))
    if st == 0:
        return 1
    if st == 1:
        return 3
    if st == 2:
        return 7
    return 0


def compute_freshness_pct(records: list[dict[str, Any]], now: float | None = None) -> int:
    """根据在库错题的遗忘曲线阶段、到期状态与已掌握比例计算真实记忆保鲜度（0-100）。"""
    if not records:
        return 100
    now_ts = float(now if now is not None else time.time())
    scores: list[float] = []
    for rec in records:
        if bool(rec.get("mastered")) or int(rec.get("stage", 0)) >= 4:
            scores.append(1.0)
            continue
        stage = max(0, min(3, int(rec.get("stage", 0))))
        if not is_mistake_due(rec, now_ts):
            scores.append(0.75 + 0.07 * stage)
        else:
            nra_value = rec.get("next_review_at")
            nra = float(nra_value) if nra_value is not None else now_ts
            overdue_days = max(0.0, (now_ts - nra) / DAY_SECONDS)
            base = 0.25 + 0.10 * stage
            decay = min(0.18, overdue_days * 0.04)
            scores.append(max(0.10, base - decay))
    return max(0, min(100, round(sum(scores) * 100 / len(scores))))


class HomeworkMistakeStore:
    """持久化作业错题本（JSON 原子落盘 + 去重统计 + 遗忘曲线排程）。"""

    def __init__(self, path: Path | None = None):
        self.path = path or DEFAULT_MISTAKES_PATH
        self._lock = threading.RLock()
        self._items: dict[str, dict[str, Any]] = {}
        self._by_key: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            self._items = {}
            self._by_key = {}
            if not self.path.is_file():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return
            entries: list[dict[str, Any]] = []
            if isinstance(raw, dict):
                if isinstance(raw.get("items"), list):
                    entries = [x for x in raw["items"] if isinstance(x, dict)]
                else:
                    entries = [x for x in raw.values() if isinstance(x, dict)]
            elif isinstance(raw, list):
                entries = [x for x in raw if isinstance(x, dict)]

            for item in entries:
                mid = str(item.get("mistake_id") or "").strip()
                # Rebuild old stem-only keys while retaining persistent record IDs.
                key = build_mistake_key(
                    item.get("subject"),
                    str(item.get("stem") or ""),
                    question_id=str(item.get("no") or ""),
                    options=item.get("options") if isinstance(item.get("options"), list) else None,
                    passage=str(item.get("passage") or ""),
                )
                if ":id:" in str(item.get("key") or "") and not item.get("options") and not item.get("passage"):
                    key = str(item["key"])
                if not mid:
                    mid = "mk_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
                try:
                    normalized = self._sanitize_record({**item, "mistake_id": mid, "key": key})
                except (TypeError, ValueError, OverflowError):
                    continue
                self._items[mid] = normalized
                self._by_key[key] = mid

    def _sanitize_record(self, raw: dict[str, Any]) -> dict[str, Any]:
        opts_raw = raw.get("options")
        options = [str(o) for o in opts_raw if str(o).strip()] if isinstance(opts_raw, list) else []
        steps_raw = raw.get("board_steps")
        board_steps = [dict(s) for s in steps_raw if isinstance(s, dict)] if isinstance(steps_raw, list) else []
        stage = max(0, min(4, int(raw.get("stage", 0) or 0)))
        mastered = bool(raw.get("mastered")) or stage >= 4
        if mastered:
            stage = max(stage, 4)
        for name in ("last_wrong_at", "last_reviewed_at", "next_review_at"):
            value = raw.get(name)
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError("invalid review timestamp")
        lra = raw.get("last_reviewed_at")
        nra = raw.get("next_review_at")
        rec: dict[str, Any] = {
            "mistake_id": str(raw["mistake_id"]),
            "key": str(raw["key"]),
            "subject": normalize_subject(raw.get("subject"), str(raw.get("stem") or "")),
            "no": str(raw.get("no") or ""),
            "qtype": str(raw.get("qtype") or "text"),
            "stem": str(raw.get("stem") or ""),
            "options": options,
            "passage": str(raw.get("passage") or ""),
            "tag": str(raw.get("tag") or ""),
            "student_answer": str(raw.get("student_answer") or ""),
            "model_answer": str(raw.get("model_answer") or ""),
            "error_note": str(raw.get("error_note") or ""),
            "error_step_desc": str(raw.get("error_step_desc") or ""),
            "explain_text": str(raw.get("explain_text") or ""),
            "board_steps": board_steps,
            "wrong_count": max(1, int(raw.get("wrong_count", 1) or 1)),
            "review_count": max(0, int(raw.get("review_count", 0) or 0)),
            "stage": stage,
            "last_wrong_at": float(raw["last_wrong_at"]) if isinstance(raw.get("last_wrong_at"), (int, float)) else _now_ts(),
            "last_reviewed_at": float(lra) if isinstance(lra, (int, float)) else None,
            "next_review_at": None if mastered else (float(nra) if isinstance(nra, (int, float)) else 0.0),
            "mastered": mastered,
        }
        if raw.get("last_review_answer"):
            rec["last_review_answer"] = str(raw["last_review_answer"])
        return rec

    def _save(self) -> None:
        with self._lock:
            tmp = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp", delete=False) as fp:
                    tmp = Path(fp.name)
                    json.dump(self._items, fp, ensure_ascii=False, indent=2)
                tmp.replace(self.path)
            except OSError:
                # The request failed: keep memory consistent with the last atomic
                # disk commit instead of reporting unsaved progress on reload.
                self._load()
                raise
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    def _decorate(self, rec: dict[str, Any], now_ts: float) -> dict[str, Any]:
        due = is_mistake_due(rec, now_ts)
        return {
            **rec,
            "options": list(rec.get("options") or []),
            "board_steps": [dict(s) for s in (rec.get("board_steps") or [])],
            "is_due": due,
            "next_interval_days": next_interval_days_for_stage(int(rec.get("stage", 0))),
        }

    def _allocate_id(self, key: str) -> str:
        base = "mk_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        if base not in self._items or self._items[base].get("key") == key:
            return base
        idx = 2
        while f"{base}_{idx}" in self._items:
            idx += 1
        return f"{base}_{idx}"

    def record_wrong_question(
        self,
        question: dict[str, Any],
        *,
        subject: str | None = None,
        student_answer: str = "",
        model_answer: str = "",
        error_note: str = "",
        error_step_desc: str = "",
        explain_text: str = "",
        board_steps: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """自动记录批改判错题目；同题二次做错时累加 wrong_count 并重置到第 0 阶段立即复习。"""
        with self._lock:
            now_ts = _now_ts(now)
            stem = str(question.get("stem") or question.get("short_stem") or "").strip()
            subj = normalize_subject(subject or question.get("subject"), stem)
            opts_raw = question.get("options")
            options = [str(o) for o in opts_raw if str(o).strip()] if isinstance(opts_raw, list) else []
            qid = str(
                question.get("id")
                or question.get("template_question_id")
                or question.get("question_uid")
                or question.get("no")
                or question.get("number")
                or ""
            )
            key = build_mistake_key(subj, stem, question_id=qid, options=options, passage=str(question.get("passage") or ""))
            existing_id = self._by_key.get(key)
            existing = self._items.get(existing_id) if existing_id else None

            mid = existing["mistake_id"] if existing else self._allocate_id(key)
            wrong_count = int(existing.get("wrong_count", 0)) + 1 if existing else 1
            review_count = int(existing.get("review_count", 0)) if existing else 0
            last_reviewed_at = existing.get("last_reviewed_at") if existing else None

            no_str = str(question.get("number") if question.get("number") is not None else question.get("no") or "")
            if not no_str and existing:
                no_str = existing.get("no", "")
            qtype = str(question.get("type") or question.get("qtype") or (existing.get("qtype") if existing else "text"))

            model_value = next((value for value in (
                model_answer, question.get("answer_display"), question.get("reference_answer"),
                existing.get("model_answer") if existing else "",
            ) if value not in (None, "", [])), "")
            resolved_model = (" / ".join(str(v) for v in model_value) if isinstance(model_value, list) else str(model_value)).strip()
            resolved_explain = str(
                explain_text
                or question.get("analysis")
                or (existing.get("explain_text") if existing else "")
                or ""
            ).strip()
            resolved_steps = (
                [dict(s) for s in board_steps if isinstance(s, dict)]
                if board_steps
                else (list(existing.get("board_steps") or []) if existing else [])
            )

            rec = self._sanitize_record(
                {
                    "mistake_id": mid,
                    "key": key,
                    "subject": subj,
                    "no": no_str,
                    "qtype": qtype,
                    "stem": stem or (existing.get("stem") if existing else ""),
                    "options": options or (existing.get("options") if existing else []),
                    "passage": str(question.get("passage") or (existing.get("passage") if existing else "") or ""),
                    "tag": str(question.get("tag") or (existing.get("tag") if existing else "") or ""),
                    "student_answer": str(student_answer or (existing.get("student_answer") if existing else "") or ""),
                    "model_answer": resolved_model,
                    "error_note": str(error_note or (existing.get("error_note") if existing else "") or ""),
                    "error_step_desc": str(
                        error_step_desc or (existing.get("error_step_desc") if existing else "") or ""
                    ),
                    "explain_text": resolved_explain,
                    "board_steps": resolved_steps,
                    "wrong_count": wrong_count,
                    "review_count": review_count,
                    "stage": 0,
                    "last_wrong_at": now_ts,
                    "last_reviewed_at": last_reviewed_at,
                    "next_review_at": now_ts,
                    "mastered": False,
                }
            )
            if existing and existing.get("last_review_answer"):
                rec["last_review_answer"] = existing["last_review_answer"]
            self._items[mid] = rec
            self._by_key[key] = mid
            self._save()
            return self._decorate(rec, now_ts)

    def update_explanation(
        self,
        mistake_id: str,
        *,
        explain_text: str = "",
        board_steps: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """流式讲解生成完毕后回填解析与板书步骤，不改变错题次数与复习排期。"""
        with self._lock:
            rec = self._items.get(mistake_id)
            if rec is None:
                return None
            changed = False
            if explain_text and explain_text.strip() and explain_text.strip() != rec.get("explain_text"):
                rec["explain_text"] = explain_text.strip()
                changed = True
            if board_steps:
                clean_steps = [dict(s) for s in board_steps if isinstance(s, dict)]
                if clean_steps and clean_steps != rec.get("board_steps"):
                    rec["board_steps"] = clean_steps
                    changed = True
            if changed:
                self._save()
            now_ts = float(now if now is not None else time.time())
            return self._decorate(rec, now_ts)

    def review_mistake(
        self,
        mistake_id: str,
        result: str,
        *,
        user_answer: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        """根据无纸化复习作答结果推进或重置遗忘曲线阶段。"""
        with self._lock:
            rec = self._items.get(mistake_id)
            if rec is None:
                raise KeyError(mistake_id)
            now_ts = _now_ts(now)
            norm_res = str(result or "").strip().lower()

            if norm_res in ("correct", "right", "ok", "会做了"):
                new_stage = min(4, int(rec.get("stage", 0)) + 1)
                rec["stage"] = new_stage
                rec["review_count"] = int(rec.get("review_count", 0)) + 1
                rec["last_reviewed_at"] = now_ts
                if new_stage >= 4:
                    rec["mastered"] = True
                    rec["next_review_at"] = None
                else:
                    rec["mastered"] = False
                    days = STAGE_INTERVAL_DAYS.get(new_stage, 7)
                    rec["next_review_at"] = round(now_ts + days * DAY_SECONDS, 2)
            elif norm_res in ("wrong", "again", "retry", "仍需巩固"):
                rec["stage"] = 0
                rec["wrong_count"] = int(rec.get("wrong_count", 0)) + 1
                rec["review_count"] = int(rec.get("review_count", 0)) + 1
                rec["mastered"] = False
                rec["last_reviewed_at"] = now_ts
                rec["last_wrong_at"] = now_ts
                rec["next_review_at"] = now_ts
            else:
                raise ValueError(f"无效的复习结果: {result}")

            if str(user_answer or "").strip():
                rec["last_review_answer"] = str(user_answer).strip()

            self._save()
            return self._decorate(rec, now_ts)

    review = review_mistake

    def find_mistake_for_question(
        self,
        question: dict[str, Any],
        *,
        subject: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """按题目去重键查找错题本中对应的错题记录（用于变式题做对后联动推进遗忘曲线复习阶段）。"""
        with self._lock:
            stem = str(question.get("stem") or question.get("short_stem") or "").strip()
            subj = normalize_subject(subject or question.get("subject"), stem)
            opts_raw = question.get("options")
            options = [str(o) for o in opts_raw if str(o).strip()] if isinstance(opts_raw, list) else []
            qid = str(
                question.get("id")
                or question.get("template_question_id")
                or question.get("question_uid")
                or question.get("no")
                or question.get("number")
                or ""
            )
            key = build_mistake_key(subj, stem, question_id=qid, options=options, passage=str(question.get("passage") or ""))
            mid = self._by_key.get(key)
            if not mid or mid not in self._items:
                return None
            now_ts = float(now if now is not None else time.time())
            return self._decorate(self._items[mid], now_ts)

    def get_mistake(self, mistake_id: str, *, now: float | None = None) -> dict[str, Any] | None:
        with self._lock:
            rec = self._items.get(mistake_id)
            if rec is None:
                return None
            now_ts = float(now if now is not None else time.time())
            return self._decorate(rec, now_ts)

    def remove_mistake(self, mistake_id: str) -> bool:
        with self._lock:
            rec = self._items.pop(str(mistake_id or "").strip(), None)
            if rec is None:
                return False
            key = rec.get("key")
            if key and self._by_key.get(key) == rec["mistake_id"]:
                self._by_key.pop(key, None)
            self._save()
            return True

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._by_key.clear()
            self._save()

    def list_mistakes(
        self,
        *,
        filter_mode: str = "all",
        subject: str = "all",
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            now_ts = float(now if now is not None else time.time())
            subj = str(subject or "all").strip().lower()
            mode = str(filter_mode or "all").strip().lower()

            filtered: list[dict[str, Any]] = []
            for rec in self._items.values():
                if subj in ("math", "en") and rec.get("subject") != subj:
                    continue
                due = is_mistake_due(rec, now_ts)
                mastered = bool(rec.get("mastered"))
                if mode == "due" and not due:
                    continue
                if mode == "mastered" and not mastered:
                    continue
                if mode == "active" and mastered:
                    continue
                filtered.append(self._decorate(rec, now_ts))

            def _sort_key(item: dict[str, Any]) -> tuple[int, float, int, float]:
                bucket = 0 if item["is_due"] else (1 if not item["mastered"] else 2)
                nra = float(item["next_review_at"]) if isinstance(item.get("next_review_at"), (int, float)) else 0.0
                return (
                    bucket,
                    nra if bucket == 1 else -float(item.get("last_wrong_at") or 0),
                    -int(item.get("wrong_count", 1)),
                    -float(item.get("last_wrong_at") or 0),
                )

            return sorted(filtered, key=_sort_key)

    def stats(self, *, subject: str = "all", now: float | None = None) -> dict[str, int]:
        with self._lock:
            now_ts = float(now if now is not None else time.time())
            subj = str(subject or "all").strip().lower()
            records = [
                rec
                for rec in self._items.values()
                if subj not in ("math", "en") or rec.get("subject") == subj
            ]
            mastered_count = sum(1 for r in records if bool(r.get("mastered")))
            active_records = [r for r in records if not bool(r.get("mastered"))]
            active_count = len(active_records)
            due_count = sum(1 for r in active_records if is_mistake_due(r, now_ts))
            freshness_pct = compute_freshness_pct(records, now_ts)
            return {
                "due_count": due_count,
                "active_count": active_count,
                "mastered_count": mastered_count,
                "freshness_pct": freshness_pct,
            }

    def summary_payload(self, *, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            now_ts = float(now if now is not None else time.time())
            st = self.stats(subject="all", now=now_ts)
            return {
                "items": self.list_mistakes(filter_mode="all", subject="all", now=now_ts),
                **st,
            }

    def list_payload(
        self,
        *,
        filter_mode: str = "all",
        subject: str = "all",
        now: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
        """在单次锁内返回筛选列表、当前筛选统计及全局摘要，避免多次线程池切换与重复扫描。"""
        with self._lock:
            now_ts = float(now if now is not None else time.time())
            items = self.list_mistakes(filter_mode=filter_mode, subject=subject, now=now_ts)
            stats = self.stats(subject=subject, now=now_ts)
            overall = self.summary_payload(now=now_ts)
            return items, stats, overall
