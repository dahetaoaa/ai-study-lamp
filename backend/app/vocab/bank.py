"""初中英语全套词库加载、短语挂载与单词错题本持久化。"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from app.config import ROOT

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
VOCAB_DIR = Path(__file__).resolve().parent
DEFAULT_MISTAKES_PATH = ROOT / "data/vocab_mistakes.json"

_POS_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9\-']*)\s+(?:(modal\s+v\.|(?:n|v|adj|adv|prep|conj|pron|interj|num|art|aux|pl)\.(?:\s*&\s*(?:n|v|adj|adv|prep|conj|pron|interj|num|art|aux|pl)\.)?)\s*)?(.*)$"
)


def parse_vocab_entry(raw: str) -> tuple[str, str, str]:
    """解析 'glass n. 玻璃' -> ('glass', 'n.', '玻璃')。"""
    text = str(raw or "").strip()
    m = _POS_RE.match(text)
    if m:
        word = m.group(1).strip()
        pos = (m.group(2) or "").strip()
        meaning = (m.group(3) or "").strip() or text
        return word, pos, meaning
    parts = text.split(None, 1)
    return parts[0], "", parts[1] if len(parts) > 1 else text


def mask_word_in_phrase(phrase_en: str, word: str) -> str:
    """在随机抽背模式中将例句/短语里的目标词挖空成 ____ 作为语境提示。"""
    w = re.escape(word.strip())
    if not w:
        return phrase_en
    pattern = re.compile(rf"\b{w}(?:s|es|ed|ing|er|est)?\b", re.IGNORECASE)
    masked = pattern.sub("____", phrase_en)
    if masked != phrase_en:
        return masked
    # 处理去 e 加 ing/ed 或变 y 为 ies/ied 等词干变形
    stem = word.strip()
    if len(stem) >= 4 and stem[-1].lower() in ("e", "y"):
        stem_pat = re.compile(rf"\b{re.escape(stem[:-1])}[a-z]{{1,4}}\b", re.IGNORECASE)
        masked = stem_pat.sub("____", phrase_en)
    return masked


def _load_phrase_map() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for path in sorted(VOCAB_DIR.glob("phrases_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    merged[str(k).strip().lower()] = v
    return merged


def _fallback_phrases(word: str, meaning: str) -> list[dict[str, str]]:
    short_cn = re.split(r"[；;，,（(]", meaning)[0].strip() or meaning
    return [
        {"en": f"learn the word {word}", "zh": f"学习“{short_cn}”这个词"},
        {"en": f"read {word} aloud", "zh": f"大声朗读 {word}"},
    ]


class VocabBank:
    """汇总人教版七上至九全 58 单元 608 词，并挂载音标与高频搭配短语。"""

    def __init__(self):
        self.books: list[dict[str, Any]] = []
        self.units: dict[str, dict[str, Any]] = {}
        self.words_by_key: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        phrase_map = _load_phrase_map()
        books: list[dict[str, Any]] = []
        units: dict[str, dict[str, Any]] = {}
        words_by_key: dict[str, dict[str, Any]] = {}

        for fname in ("raw_en_g7_g8.json", "raw_en_g9.json"):
            fpath = KNOWLEDGE_DIR / fname
            if not fpath.is_file():
                continue
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            for b in raw.get("books", []):
                book_units = []
                for u in b.get("units", []):
                    unit_words = []
                    for entry in u.get("key_vocab", []):
                        word, pos, meaning = parse_vocab_entry(entry)
                        key = word.lower()
                        extra = phrase_map.get(key) or {}
                        phonetic = str(extra.get("phonetic") or "").strip()
                        phrases_raw = extra.get("phrases")
                        phrases = [
                            {"en": str(p["en"]).strip(), "zh": str(p["zh"]).strip()}
                            for p in (phrases_raw if isinstance(phrases_raw, list) else [])
                            if isinstance(p, dict) and p.get("en") and p.get("zh")
                        ]
                        if not phrases:
                            phrases = _fallback_phrases(word, meaning)
                        item = {
                            "word_id": f"{u['unit_id']}:{key}",
                            "word": word,
                            "key": key,
                            "pos": pos,
                            "meaning": meaning,
                            "phonetic": phonetic,
                            "phrases": phrases,
                            "unit_id": u["unit_id"],
                            "unit_code": u.get("code", ""),
                            "unit_title": u.get("title", ""),
                            "book_id": b["book_id"],
                            "book_title": b["title"],
                        }
                        unit_words.append(item)
                        words_by_key[key] = item
                    unit_info = {
                        "unit_id": u["unit_id"],
                        "code": u.get("code", ""),
                        "title": u.get("title", ""),
                        "cn_title": u.get("cn_title", ""),
                        "book_id": b["book_id"],
                        "book_title": b["title"],
                        "words": unit_words,
                    }
                    units[u["unit_id"]] = unit_info
                    book_units.append(
                        {
                            "unit_id": u["unit_id"],
                            "code": u.get("code", ""),
                            "title": u.get("title", ""),
                            "cn_title": u.get("cn_title", ""),
                            "word_count": len(unit_words),
                        }
                    )
                books.append(
                    {
                        "book_id": b["book_id"],
                        "title": b["title"],
                        "units": book_units,
                    }
                )
        self.books = books
        self.units = units
        self.words_by_key = words_by_key

    def unit_words(self, unit_id: str) -> tuple[str, list[dict[str, Any]]]:
        unit = self.units.get(unit_id)
        if not unit:
            unit = self.units.get("en_9_u5") or (next(iter(self.units.values())) if self.units else None)
        if not unit:
            return "默认词单", []
        label = f"{unit['book_title']} · {unit['code']} {unit['title']}".strip()
        return label, [dict(w) for w in unit["words"]]

    def catalog(self) -> dict[str, Any]:
        return {
            "total_words": len(self.words_by_key),
            "default_unit_id": "en_9_u5" if "en_9_u5" in self.units else (next(iter(self.units), "")),
            "books": self.books,
        }


class VocabMistakeStore:
    """持久化单词错题本（JSON 文件存储，重启服务不丢失）。"""

    def __init__(self, path: Path | None = None):
        self.path = path or DEFAULT_MISTAKES_PATH
        self._items: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._items = {}
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._items = {str(k).lower(): v for k, v in data.items() if isinstance(v, dict)}
        except Exception:  # noqa: BLE001
            self._items = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_mistakes(self) -> list[dict[str, Any]]:
        return sorted(
            (dict(v) for v in self._items.values()),
            key=lambda x: (-int(x.get("wrong_count", 1)), -float(x.get("updated_at", 0))),
        )

    def count(self) -> int:
        return len(self._items)

    def record_mistake(self, word_item: dict[str, Any], *, heard: str = "", mode: str = "shadow") -> dict[str, Any]:
        key = str(word_item.get("key") or word_item.get("word", "")).lower().strip()
        existing = self._items.get(key)
        wrong_count = int(existing.get("wrong_count", 0)) + 1 if existing else 1
        rec = {
            "word_id": word_item.get("word_id") or f"mistake:{key}",
            "word": word_item["word"],
            "key": key,
            "pos": word_item.get("pos", ""),
            "meaning": word_item.get("meaning", ""),
            "phonetic": word_item.get("phonetic", ""),
            "phrases": word_item.get("phrases", []),
            "unit_id": word_item.get("unit_id", ""),
            "unit_code": word_item.get("unit_code", ""),
            "book_title": word_item.get("book_title", ""),
            "wrong_count": wrong_count,
            "last_heard": heard,
            "last_mode": mode,
            "updated_at": round(time.time(), 2),
        }
        self._items[key] = rec
        self._save()
        return dict(rec)

    def remove_mistake(self, word_key: str) -> bool:
        key = str(word_key or "").lower().strip()
        if key in self._items:
            del self._items[key]
            self._save()
            return True
        return False

    def clear(self) -> None:
        self._items.clear()
        self._save()
