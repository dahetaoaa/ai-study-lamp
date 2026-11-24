"""英语单词语音识别结果判定：精确匹配、常见同音词、词形变化与长词轻微容错。"""

from __future__ import annotations

import re

# 初中英语高频同音词组（纯语音发音相同，ASR 无法仅靠声音区分，跟读/抽背时应判定读音正确）
HOMOPHONE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"steel", "steal"}),
    frozenset({"see", "sea"}),
    frozenset({"write", "right"}),
    frozenset({"whether", "weather"}),
    frozenset({"pair", "pear"}),
    frozenset({"sun", "son"}),
    frozenset({"one", "won"}),
    frozenset({"two", "to", "too"}),
    frozenset({"four", "for"}),
    frozenset({"eight", "ate"}),
    frozenset({"here", "hear"}),
    frozenset({"there", "their"}),
    frozenset({"buy", "by", "bye"}),
    frozenset({"know", "no"}),
    frozenset({"new", "knew"}),
    frozenset({"hour", "our"}),
    frozenset({"meat", "meet"}),
    frozenset({"week", "weak"}),
    frozenset({"peace", "piece"}),
    frozenset({"wood", "would"}),
    frozenset({"flour", "flower"}),
    frozenset({"wait", "weight"}),
    frozenset({"wear", "where"}),
    frozenset({"blue", "blew"}),
    frozenset({"red", "read"}),
    frozenset({"sent", "cent", "scent"}),
    frozenset({"hole", "whole"}),
    frozenset({"mail", "male"}),
    frozenset({"sail", "sale"}),
    frozenset({"tail", "tale"}),
    frozenset({"plain", "plane"}),
    frozenset({"aloud", "allowed"}),
    frozenset({"passed", "past"}),
    frozenset({"warn", "worn"}),
    frozenset({"die", "dye"}),
    frozenset({"hi", "high"}),
    frozenset({"eye", "i"}),
    frozenset({"be", "bee"}),
    frozenset({"dear", "deer"}),
    frozenset({"fair", "fare"}),
    frozenset({"hair", "hare"}),
    frozenset({"maid", "made"}),
    frozenset({"road", "rode"}),
    frozenset({"role", "roll"}),
    frozenset({"scene", "seen"}),
    frozenset({"stare", "stair"}),
    frozenset({"waste", "waist"}),
    frozenset({"break", "brake"}),
    frozenset({"course", "coarse"}),
    frozenset({"bored", "board"}),
    frozenset({"flu", "flew"}),
    frozenset({"threw", "through"}),
    frozenset({"whose", "who's"}),
    frozenset({"weight", "wait"}),
    frozenset({"guest", "guessed"}),
)

_HOMOPHONE_MAP: dict[str, set[str]] = {}
for _group in HOMOPHONE_GROUPS:
    for _w in _group:
        _HOMOPHONE_MAP.setdefault(_w, set()).update(_group)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def extract_english_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", str(text or ""))]


def _accepted_forms(target: str) -> set[str]:
    t = target.lower().strip()
    forms = {t}
    forms.update(_HOMOPHONE_MAP.get(t, ()))
    # 常见自然词尾（例如复数/三单/过去式），避免学生连短语一起读或带出复数时误判
    if len(t) >= 3:
        forms.add(t + "s")
        forms.add(t + "es")
        if t.endswith("y") and len(t) >= 4:
            forms.add(t[:-1] + "ies")
            forms.add(t[:-1] + "ied")
        if t.endswith("e"):
            forms.add(t + "d")
            forms.add(t[:-1] + "ing")
        else:
            forms.add(t + "ed")
            forms.add(t + "ing")
    return forms


def match_spoken_word(target_word: str, transcript: str, *, mode: str = "shadow") -> tuple[bool, str]:
    """判断学生语音转写是否念对了目标单词。返回 (是否匹配, 展示用识别文本)。"""
    cleaned = str(transcript or "").strip()
    tokens = extract_english_tokens(cleaned)
    if not tokens:
        return False, cleaned

    target = target_word.lower().strip()
    accepted = _accepted_forms(target)

    # 1. 直接词项或同音词/自然词形命中
    for tok in tokens:
        if tok in accepted:
            return True, tok

    # 2. 合词切分容错（如 ASR 把 "post card" 拆成两词，对应 "postcard"）
    joined = "".join(tokens)
    if joined == target or joined in _HOMOPHONE_MAP.get(target, ()):
        return True, cleaned

    # 3. 长词（>=6 字母）允许编辑距离 <= 1（兼容 ASR 轻微拼写偏差，如 pronunciaton / chopsticks）
    if len(target) >= 6:
        for tok in tokens:
            if abs(len(tok) - len(target)) <= 1 and _levenshtein(tok, target) <= 1:
                return True, tok
        if abs(len(joined) - len(target)) <= 1 and _levenshtein(joined, target) <= 1:
            return True, cleaned

    # 4. 跟读模式下 5 字母词也允许尾音轻度偏差（距离=1且首字母一致）
    if mode == "shadow" and len(target) == 5:
        for tok in tokens:
            if tok and tok[0] == target[0] and _levenshtein(tok, target) <= 1:
                return True, tok

    return False, " ".join(tokens)
