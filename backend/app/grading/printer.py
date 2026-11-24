"""变式练习小票排版与可选 ESC/POS 热敏打印机输出（无硬件自动回退浏览器小票打印）。"""

from __future__ import annotations

import os
import re
import select
import stat
import threading
import time
from pathlib import Path
from typing import Any

from app.telemetry import log

RECEIPT_WIDTH = 32


def _clean_printable_math(text: str) -> str:
    """将 LaTeX 公式清理为热敏纸与纯文本小票易读的排版，同时保持题干语义一致。"""
    s = str(text or "").strip()
    s = s.replace("$", "")
    for _ in range(4):
        s_next = re.sub(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
        s_next = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"√(\1)", s_next)
        if s_next == s:
            break
        s = s_next
    s = (
        s.replace("\\times", "×")
        .replace("\\div", "÷")
        .replace("\\cdot", "·")
        .replace("\\pm", "±")
        .replace("\\leq", "≤")
        .replace("\\geq", "≥")
        .replace("\\neq", "≠")
        .replace("**", "^")
        .replace("_1", "₁")
        .replace("_2", "₂")
    )
    s = re.sub(r"\^([23])(?!\d)", lambda m: "²" if m[1] == "2" else "³", s)
    s = re.sub(r"\\(?:left|right|text)\b", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def build_receipt_text(variant: dict[str, Any]) -> str:
    """生成学生端练习小票纯文本（严禁包含任何标准答案或解题步骤，防止剧透）。"""
    rule_heavy = "=" * RECEIPT_WIDTH
    rule_dash = "-" * RECEIPT_WIDTH

    vid = str(variant.get("variant_id") or "var_practice")
    subj = "初中英语" if str(variant.get("subject") or "") == "en" else "初中数学"
    tag = str(variant.get("tag") or "同考点巩固").strip()
    qtype = str(variant.get("qtype") or "fill").lower()
    verified_by = str(variant.get("verified_by") or "dual_llm")
    v_badge = "SymPy符号验算" if "sympy" in verified_by else "双模型独立验算"
    created_ts = variant.get("created_at")
    ts_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(created_ts))) if isinstance(created_ts, (int, float)) else time.strftime("%Y-%m-%d %H:%M")

    stem_clean = _clean_printable_math(str(variant.get("stem") or ""))
    if not re.match(r"^\s*(?:\d+[.、]|第\d+题)", stem_clean):
        stem_line = f"1. {stem_clean}"
    else:
        stem_line = stem_clean

    lines: list[str] = [
        rule_heavy,
        "      AI学伴 · 变式练习",
        rule_dash,
        f"学科：{subj}",
        f"考点：{tag}",
        f"校验：{v_badge}通过",
        f"时间：{ts_str}",
        rule_dash,
        stem_line,
    ]

    options = variant.get("options")
    if isinstance(options, list) and options:
        lines.append("")
        for opt in options:
            opt_clean = _clean_printable_math(str(opt))
            if opt_clean:
                lines.append(f"  {opt_clean}")

    lines.append("")
    lines.append("作答区：")
    workspace_rows = 3 if qtype == "choice" else 6
    for _ in range(workspace_rows):
        lines.append("")
        lines.append("  ____________________________")

    lines.extend(
        [
            "",
            rule_dash,
            "写完后直接放回台灯下自动批改",
            f"单号：{vid}",
            rule_heavy,
        ]
    )
    return "\n".join(lines)


def build_escpos_bytes(receipt_text: str, *, encoding: str = "gb18030") -> bytes:
    """构建兼容常见 58mm/80mm 国产热敏打印机的 ESC/POS 字节流（GB18030/UTF-8 安全降级）。"""
    receipt_text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", receipt_text)
    init_cmd = b"\x1b@"  # ESC @ 初始化打印机
    cn_mode = b"\x1c&"  # FS & 进入汉字模式
    line_spacing = b"\x1b3\x24"  # 设置行距
    try:
        body = (receipt_text + "\n").encode(encoding, errors="replace")
    except LookupError:
        body = (receipt_text + "\n").encode("utf-8", errors="replace")
    feed_and_cut = b"\n\n\n\x1dV\x01"  # 走纸并半切纸
    return init_cmd + cn_mode + line_spacing + body + feed_and_cut


_PRINT_LOCK = threading.Lock()


def _write_device_nonblocking(path: Path, payload: bytes, timeout_s: float = 2.5) -> tuple[bool, str]:
    # Never create/truncate regular files, follow symlinks, or leave a timed-out
    # writer running after returning a browser fallback.
    if not re.fullmatch(r"/dev/(?:usb/lp|lp|ttyUSB|ttyACM)\d+", str(path)):
        return False, "仅支持本机打印机字符设备路径"
    deadline = time.monotonic() + timeout_s
    if not _PRINT_LOCK.acquire(timeout=timeout_s):
        return False, "热敏设备正忙"
    fd = None
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        if not stat.S_ISCHR(os.fstat(fd).st_mode):
            return False, "打印目标不是字符设备"
        remaining = memoryview(payload)
        while remaining:
            timeout = deadline - time.monotonic()
            if timeout <= 0 or not select.select([], [fd], [], max(0, timeout))[1]:
                return False, "热敏设备写入超时"
            try:
                count = os.write(fd, remaining)
            except BlockingIOError:
                continue
            if count <= 0:
                return False, "热敏设备写入失败"
            remaining = remaining[count:]
        return True, ""
    except (OSError, ValueError) as exc:
        return False, str(exc)
    finally:
        if fd is not None:
            os.close(fd)
        _PRINT_LOCK.release()


def print_variant_receipt(
    variant: dict[str, Any],
    device_path: str | Path | None = None,
) -> dict[str, Any]:
    """打印变式练习小票：
    - 若配置了热敏设备文件且在磁盘上存在，通过后台线程安全写入 ESC/POS 字节流；
    - 若未配置硬件或设备不可用，返回 browser_receipt 供前端打开小票预览弹窗一键打印。
    """
    receipt_text = build_receipt_text(variant)
    dev_str = str(device_path or "").strip()
    if dev_str:
        dev = Path(dev_str)
        if dev.exists() and not dev.is_dir():
            escpos_bytes = build_escpos_bytes(receipt_text)
            ok, err = _write_device_nonblocking(dev, escpos_bytes)
            if ok:
                return {
                    "printed": True,
                    "mode": "thermal",
                    "receipt_text": receipt_text,
                }
            log.warning("热敏打印机写入失败 (%s)：%s，自动回退浏览器小票预览", dev, err)

    return {
        "printed": False,
        "mode": "browser_receipt",
        "receipt_text": receipt_text,
    }
