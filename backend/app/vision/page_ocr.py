"""无预设模板自由试卷整页识别、纸张几何矫正与题目/答题区动态提取。

设计分层：
1. 纸面几何层（`app.vision.paper_rectify`）：Lab 低频光照归一化 + 2轮 Huber IRLS 四边拟合 + 文本行微倾角精校；
2. 整页 OCR 层（`PageOCRClient`）：支持 PaddleOCR-VL 按行宽×墨迹行权重等分并发分块 Spotting（默认 `batch=4`、`raw_980` 原图切片）
   + 局部二维闭合表格 `Table Recognition:` Markdown 还原与云端/本地 VLM 兜底；
3. 题目与答题区切分层（`app.vision.freeform_segmenter` + `app.vision.freeform_ink_gate`）：
   全版式自由试卷切题与毫秒级答题区墨迹门控裁剪。
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.telemetry import log, timing
from app.vision.freeform_segmenter import (
    ENG_LETTER_RE,
    FOOTER_RE,
    LOC_LINE_RE,
    MATH_HINT_RE,
    PAIRED_BRACKET_RE as BRACKET_RE,
    QNUM_RE,
    SECTION_RE,
    _infer_subject,
    _parse_paddle_vl_blocks,
    _strip_ocr_tags,
    build_freeform_page_from_lines,
    build_freeform_page_from_vlm_json,
    detect_figure_regions,
    find_underlines,
)
from app.vision.freeform_ink_gate import _normalize_ocr_box
from app.vision.matcher import TemplatePage
from app.vision.paper_rectify import (
    NORM_H,
    NORM_W,
    detect_paper_quad,
    order_quad,
    rectify_paper,
)

__all__ = [
    "BRACKET_RE",
    "ENG_LETTER_RE",
    "FOOTER_RE",
    "FreeformMatch",
    "LOC_LINE_RE",
    "MATH_HINT_RE",
    "NORM_H",
    "NORM_W",
    "PAGE_LAYOUT_PROMPT",
    "PageOCRClient",
    "QNUM_RE",
    "SECTION_RE",
    "_infer_subject",
    "_parse_paddle_vl_blocks",
    "_strip_ocr_tags",
    "build_freeform_page_from_lines",
    "build_freeform_page_from_vlm_json",
    "detect_figure_regions",
    "detect_paper_quad",
    "find_equal_ink_splits",
    "find_underlines",
    "freeform_fingerprint",
    "freeform_fingerprint_from_warped",
    "has_spotting_repetition",
    "merge_chunk_blocks",
    "order_quad",
    "rectify_paper",
]

SPOTTING_CHUNK_TARGET_W = 980
SPOTTING_CHUNK_MAX_PIXELS = 1_000_000
SPOTTING_OVERLAP_HALF_PX = 64
SPOTTING_JPEG_QUALITY = 90
SPOTTING_TIMEOUT_SECONDS = 35.0


_TAIL_REPEAT_CHAR_RE = re.compile(r"(\S)\1{23,}$")
_TAIL_REPEAT_CYCLE_RE = re.compile(r"(.{2,12})\1{10,}")


def has_spotting_repetition(
    text: str,
    *,
    partial: bool = False,
    finish_reason: str | None = None,
) -> bool:
    """检测 PaddleOCR-VL Spotting 输出是否陷入自回归复读或达到 max_tokens 截断。

    实时检测当前未换行尾行与已完成行：
    - `finish_reason == "length"`：达到长度上限被截断；
    - 未换行尾行 `len(tail) > 260 and "<|LOC_" not in tail`，末尾连续 `>= 24` 个相同非空白字符，
      或 `1~12` 字符短周期连续复读 `>= 11` 次；
    - 连续 >= 6 条短行或 >= 10 条任意行缺失 `<|LOC_` 坐标标签（如 `x_1, x_2, ...` 下标自增循环）；
    - 连续 >= 4 条完全相同的带坐标原始行；
    - 单块非空输出行数 >= 95（正常半页试卷最多 ~45 行）。
    """
    if finish_reason == "length":
        return True
    tail = text.rsplit("\n", 1)[-1]
    if (
        (len(tail) > 260 and "<|LOC_" not in tail)
        or _TAIL_REPEAT_CHAR_RE.search(tail.rstrip())
        or _TAIL_REPEAT_CYCLE_RE.search(tail)
    ):
        return True
    if partial and not text.endswith("\n"):
        idx = text.rfind("\n")
        if idx < 0:
            return False
        text = text[:idx]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 95:
        return True
    no_loc_streak = 0
    no_loc_short_streak = 0
    same_raw_streak = 0
    prev_raw: str | None = None
    for ln in lines:
        if "<|LOC_" not in ln:
            no_loc_streak += 1
            if len(ln) <= 48:
                no_loc_short_streak += 1
            else:
                no_loc_short_streak = 0
            if no_loc_short_streak >= 6 or no_loc_streak >= 10:
                return True
        else:
            no_loc_streak = 0
            no_loc_short_streak = 0
        if ln == prev_raw:
            same_raw_streak += 1
            if same_raw_streak >= 4:
                return True
        else:
            same_raw_streak = 1
            prev_raw = ln
    return False


def freeform_fingerprint_from_warped(warped: np.ndarray) -> list[np.ndarray]:
    """从已拉平纸面生成 4×4 网格二值墨迹去重指纹，避免与 extract_page 重复调用 rectify_paper。"""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    small = cv2.resize(gray, (320, 448), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 13) > 100
    patches = []
    for r in range(4):
        for c in range(4):
            patches.append(ink[r * 112 : (r + 1) * 112, c * 80 : (c + 1) * 80])
    return patches


def freeform_fingerprint(image: np.ndarray) -> list[np.ndarray]:
    """无模板页面的墨迹去重指纹：将拉平后的纸面划分为 4×4 网格二值块复用 same_answers 比较。"""
    warped, _, _, _, _ = rectify_paper(image)
    return freeform_fingerprint_from_warped(warped)


def _align28(val: float, min_val: int = 28) -> int:
    return max(min_val, int(round(val / 28.0)) * 28)


def _resize_chunk_for_spotting(
    img: np.ndarray,
    target_w: int = SPOTTING_CHUNK_TARGET_W,
    max_pixels: int = SPOTTING_CHUNK_MAX_PIXELS,
) -> tuple[np.ndarray, int, int]:
    """将分块图像按 28px 对齐缩放至目标宽度（默认 980）且总像素不超过上限（默认 1,000,000）。"""
    h, w = img.shape[:2]
    tw = _align28(target_w)
    th = _align28(h * (tw / float(max(1, w))))
    if tw * th > max_pixels:
        scale = (max_pixels / float(tw * th)) ** 0.5
        tw = _align28(tw * scale)
        th = _align28(th * scale)
        while tw * th > max_pixels and tw > 28 and th > 28:
            if th >= tw:
                th -= 28
            else:
                tw -= 28
    if (tw, th) == (w, h):
        return img, tw, th
    interp = cv2.INTER_AREA if tw < w or th < h else cv2.INTER_CUBIC
    return cv2.resize(img, (tw, th), interpolation=interp), tw, th


def _extract_ink_profile(
    img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """提取页面行墨迹、水平文字段数、横向跨度与有效文字行带，用于均衡切分与块数自适应。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 16)
    x_l, x_r = int(w * 0.03), int(w * 0.97)
    if x_r <= x_l:
        x_l, x_r = 0, w
    my = max(4, int(h * 0.015))
    if h > my * 2:
        bw[:my, :] = 0
        bw[-my:, :] = 0
    sub_bw = bw[:, x_l:x_r]
    span_w = max(1.0, float(x_r - x_l))
    row_ink = (sub_bw > 0).sum(axis=1).astype(np.float32)
    row_smooth = cv2.GaussianBlur(row_ink.reshape(-1, 1), (1, 15), 0).flatten()

    # 仅水平方向闭运算/膨胀合并同词内字符，避免纵向粘连相邻文本行同时保留多栏选项间的水平分段
    kx = max(8, int(round(w * 0.0185)))
    h_dil = cv2.dilate(sub_bw, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    on = (h_dil > 0).astype(np.uint8)
    n_segs = (on[:, 0] > 0).astype(np.float32) + (on[:, 1:] > on[:, :-1]).sum(axis=1).astype(np.float32)
    h_cov = on.sum(axis=1).astype(np.float32) / span_w
    active = (row_ink >= max(4.0, w * 0.004)).astype(np.float32)

    act_idx = np.where(active > 0)[0]
    bands: list[np.ndarray] = []
    if len(act_idx) > 0:
        breaks = np.where(np.diff(act_idx) > 3)[0]
        bands = [b for b in np.split(act_idx, breaks + 1) if len(b) >= 3]
    return row_ink, row_smooth, n_segs, h_cov, active, bands


def _effective_spotting_chunks(
    img: np.ndarray,
    requested_chunks: int,
    *,
    bands: list[np.ndarray] | None = None,
) -> int:
    """根据页面有效高度与有效文字行数自适应降级并发块数，避免短页或稀疏页产生空块浪费。"""
    h = img.shape[0]
    if requested_chunks <= 1 or h < 900:
        return 1
    if bands is None:
        _, _, _, _, _, bands = _extract_ink_profile(img)
    n_bands = len(bands)
    eff_h = int(bands[-1][-1] - bands[0][0] + 1) if n_bands > 0 else 0
    if n_bands < 8 or eff_h < 420:
        return 1
    if n_bands < 12 or eff_h < 700 or h < 1200:
        return min(requested_chunks, 2)
    if n_bands < 16 or eff_h < 950 or h < 1450:
        return min(requested_chunks, 3)
    return requested_chunks


def _compute_equal_ink_splits_from_profile(
    h: int,
    w: int,
    num_chunks: int,
    snap_frac: float,
    row_ink: np.ndarray,
    row_smooth: np.ndarray,
    n_segs: np.ndarray,
    h_cov: np.ndarray,
    active: np.ndarray,
    bands: list[np.ndarray],
) -> list[int]:
    # 综合行内有效文字段数与跨度权，过滤纯表格竖线（低 ink/段）对行权重的干扰
    eff_segs = np.minimum(n_segs, row_ink / 10.0)
    row_weight = active * (0.45 * np.minimum(eff_segs, 7.0) + 0.80 * h_cov)

    # 抑制大字标题（34<bh<=68 且分段少）或高稀疏配图（bh>140 且低覆盖）的垂直行权虚高
    for band in bands:
        bh = int(band[-1] - band[0] + 1)
        if bh <= 34:
            continue
        band_mean_cov = float(h_cov[band].mean())
        band_mean_segs = float(eff_segs[band].mean())
        if bh > 140 and band_mean_cov < 0.24:
            target_h = 48.0 + 0.42 * (bh - 48.0)
            row_weight[band] *= target_h / bh
        elif bh <= 68 and band_mean_cov >= 0.40 and band_mean_segs < 4.0:
            target_h = 32.0 + 0.28 * (bh - 32.0)
            row_weight[band] *= target_h / bh
        elif bh > 48 and band_mean_cov < 0.30 and band_mean_segs < 3.5:
            target_h = 36.0 + 0.35 * (bh - 36.0)
            row_weight[band] *= target_h / bh

    total_w = float(row_weight.sum())
    if total_w <= 1.0:
        return [int(round(h * k / num_chunks)) for k in range(1, num_chunks)]

    cum = np.cumsum(row_weight)
    splits: list[int] = []
    min_gap = min(80, max(16, h // (num_chunks * 3)))
    prev_y = min_gap
    snap_px = max(40, int(h * snap_frac))
    for k in range(1, num_chunks):
        target_w = total_w * (k / float(num_chunks))
        ideal_y = int(np.searchsorted(cum, target_w))
        lo = max(prev_y + min_gap, ideal_y - snap_px)
        hi = min(h - min_gap * (num_chunks - k), ideal_y + snap_px)
        if hi <= lo:
            best_y = max(prev_y + min_gap, min(h - min_gap * (num_chunks - k), ideal_y))
        else:
            sub = row_smooth[lo:hi]
            min_v = float(sub.min())
            cand = np.where(sub <= min_v + max(3.0, w * 0.003))[0]
            if len(cand) > 0:
                breaks = np.where(np.diff(cand) > 3)[0]
                segs = np.split(cand, breaks + 1)
                best_seg = max(segs, key=lambda s: (min(len(s), 14) - 0.18 * abs((s.mean() + lo) - ideal_y)))
                best_y = int(round(lo + best_seg.mean()))
            else:
                best_y = int(lo + np.argmin(sub))
        splits.append(best_y)
        prev_y = best_y
    return splits


def find_equal_ink_splits(
    img: np.ndarray,
    num_chunks: int = 4,
    snap_frac: float = 0.05,
) -> list[int]:
    """按每行文字段数与横向覆盖跨度（含大标题/高图带抑制）将页面等分为 num_chunks 份，
    并在每个目标 Y ±5%*h 区间内兼顾洁净间隙宽度与邻近度吸附到最佳行间空白缝。
    """
    h, w = img.shape[:2]
    if num_chunks <= 1:
        return []
    row_ink, row_smooth, n_segs, h_cov, active, bands = _extract_ink_profile(img)
    return _compute_equal_ink_splits_from_profile(
        h, w, num_chunks, snap_frac, row_ink, row_smooth, n_segs, h_cov, active, bands
    )


def merge_chunk_blocks(
    chunk_results: list[tuple[int, int, list[dict[str, Any]]]],
    page_w: int,
    page_h: int,
    dedup_overlap: bool = True,
) -> list[dict[str, Any]]:
    """将上下分块 Spotting 块还原到整页坐标（保留四点 poly 与 raw_text），并在重叠带去重。"""
    all_items: list[dict[str, Any]] = []
    for ci, (cy0, cy1, blocks) in enumerate(chunk_results):
        for b in blocks:
            if not isinstance(b, dict) or (normalized := _normalize_ocr_box(b)) is None:
                continue
            (x0, y0, x1, y1), text = normalized
            x0, x1 = max(0, x0), min(page_w, x1)
            py0, py1 = max(0, cy0 + y0), min(page_h, cy0 + y1)
            if not text or x1 <= x0 or py1 <= py0:
                continue
            poly = b.get("poly")
            try:
                poly_array = np.asarray(poly, dtype=float)
                shifted_poly = (poly_array + [0, cy0]).tolist() if poly_array.shape == (4, 2) and np.isfinite(poly_array).all() else None
            except (TypeError, ValueError):
                shifted_poly = None
            dist_to_cut = min(
                (py0 - cy0) if ci > 0 else 1e9,
                (cy1 - py1) if ci < len(chunk_results) - 1 else 1e9,
            )
            item: dict[str, Any] = {
                "label": b.get("label", "line"),
                "box": [int(x0), int(py0), int(x1), int(py1)],
                "text": b["text"],
                "raw_text": b.get("raw_text", b["text"]),
                "chunk_idx": ci,
                "dist_to_cut": float(dist_to_cut),
            }
            if shifted_poly is not None:
                item["poly"] = shifted_poly
            all_items.append(item)

    def _clean(it: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": it["label"],
            "box": it["box"],
            "text": it["text"],
            "raw_text": it["raw_text"],
        }
        if "poly" in it:
            out["poly"] = it["poly"]
        return out

    if not dedup_overlap or len(chunk_results) <= 1:
        return [_clean(it) for it in all_items]

    # 丢弃紧贴内部裁剪边缘（<=4px）的残片块，避免被切半的字符/手写字母在边缘产生误识并逃逸重叠去重
    chunk_non_empty = [bool(blocks) for _, _, blocks in chunk_results]
    filtered_items: list[dict[str, Any]] = []
    for it in all_items:
        ci = it["chunk_idx"]
        cy0, cy1, _ = chunk_results[ci]
        _, py0, _, py1 = it["box"]
        at_top_cut = ci > 0 and (py0 - cy0) <= 4.0 and chunk_non_empty[ci - 1]
        at_bot_cut = ci < len(chunk_results) - 1 and (cy1 - py1) <= 4.0 and chunk_non_empty[ci + 1]
        if at_top_cut or at_bot_cut:
            continue
        filtered_items.append(it)
    all_items = filtered_items

    kept: list[dict[str, Any]] = []
    dropped = [False] * len(all_items)
    for i in range(len(all_items)):
        if dropped[i]:
            continue
        ai = all_items[i]
        ax0, ay0, ax1, ay1 = ai["box"]
        ah = max(1, ay1 - ay0)
        aw = max(1, ax1 - ax0)
        for j in range(i + 1, len(all_items)):
            if dropped[j]:
                continue
            aj = all_items[j]
            if ai["chunk_idx"] == aj["chunk_idx"]:
                continue
            bx0, by0, bx1, by1 = aj["box"]
            bh = max(1, by1 - by0)
            bw = max(1, bx1 - bx0)
            iy = max(0, min(ay1, by1) - max(ay0, by0))
            ix = max(0, min(ax1, bx1) - max(ax0, bx0))
            y_ov = iy / min(ah, bh)
            x_ov = ix / min(aw, bw)
            if y_ov >= 0.45 and x_ov >= 0.35:
                score_i = (ai["dist_to_cut"] > 4.0, len(ai["text"]), ai["dist_to_cut"])
                score_j = (aj["dist_to_cut"] > 4.0, len(aj["text"]), aj["dist_to_cut"])
                if score_j > score_i:
                    dropped[i] = True
                    break
                dropped[j] = True
        if not dropped[i]:
            kept.append(_clean(ai))
    return kept


PAGE_LAYOUT_PROMPT = (
    "请对这张试卷页面做整页题目OCR与区域定位。忽略页眉页脚，按从上到下题号顺序提取本页每一道题。\n"
    "要求：\n"
    "1. 准确转录印刷题干（数学公式用标准 $...$ LaTeX，选择题提取 options 列表；若题目配有几何图/函数图象/插图，在题干末尾简要客观描述图形关键已知标记，并设 has_figure=true）。\n"
    "2. 坐标统一用 [x1, y1, x2, y2] 归一化整数（范围 0~1000，左上角为 [0,0]，右下角为 [1000,1000]）：\n"
    "   - bbox：整道题（含题干、选项、配图及作答留白）的外接框；\n"
    "   - answer_bbox：该题学生填写答案的括号、横线或下方空白作答区框；\n"
    "3. 不要把学生的手写答案混进印刷 stem 里！若能看到该题括号/横线/空白处有学生手写作答，填入 student_handwriting（无手写填空字符串 \"\"，并设 is_blank=true）。\n"
    "严格只输出如下 JSON 对象，不要输出任何 Markdown 代码块解释：\n"
    '{"subject":"math|en","title":"试卷标题或章节","passage":null,"questions":['
    '{"number":"1","type":"choice|fill|solution|writing","stem":"...","options":["A. ..."],"has_figure":false,'
    '"bbox":[60,120,920,260],"answer_bbox":[580,125,680,175],"student_handwriting":"","is_blank":true}]}'
)


@dataclass
class FreeformMatch:
    template: TemplatePage
    homography: np.ndarray
    crops: dict
    ocr_source: str


def _cleanup_spotting_blocks_for_segmenter(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对 Spotting 文本块做轻量 HTML 实体反转义，并还原窄框误识右括号 `$ > $` -> `)` 与同行丢点选项 `A...` -> `A. ...`。"""
    if not blocks:
        return blocks
    cleaned: list[dict[str, Any]] = []
    for b in blocks:
        txt = str(b.get("text") or "").strip()
        if not txt:
            continue
        unescaped = html.unescape(txt) if "&" in txt else txt
        box = b.get("box")
        if (
            unescaped == "$ > $"
            and isinstance(box, (list, tuple))
            and len(box) == 4
            and (box[2] - box[0]) <= 28
        ):
            unescaped = ")"
        cleaned.append({**b, "text": unescaped} if unescaped != b.get("text") else b)

    # 若同一行同时出现 B./C. 选项，将紧挨汉字丢失点号的首选项 `A电动` 补齐为 `A. 电动`
    for idx, b in enumerate(cleaned):
        m_a = re.match(r"^([A-D])([一-鿿]{2,}.*)$", b["text"])
        if not m_a:
            continue
        box_a = b.get("box")
        if not isinstance(box_a, (list, tuple)) or len(box_a) != 4:
            continue
        cy_a = 0.5 * (box_a[1] + box_a[3])
        has_sib_opt = any(
            j != idx
            and isinstance(ob.get("box"), (list, tuple))
            and len(ob["box"]) == 4
            and abs(0.5 * (ob["box"][1] + ob["box"][3]) - cy_a) <= 20
            and re.match(r"^[B-D]\s*[.．、]", ob["text"])
            for j, ob in enumerate(cleaned)
        )
        if has_sib_opt:
            cleaned[idx] = {**b, "text": f"{m_a.group(1)}. {m_a.group(2)}"}
    return cleaned


def _encode_full_page_b64(warped: np.ndarray, page_w: int, page_h: int) -> str | None:
    scale = min(1.0, 1540.0 / max(page_w, page_h))
    ocr_img = (
        cv2.resize(warped, (round(page_w * scale), round(page_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else warped
    )
    ok, encoded = cv2.imencode(".jpg", ocr_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode()


_OTSL_CELL_TAG_RE = re.compile(r"<(?:fcel|lcel|ecel|ucel|xcel)>")


def _detect_table_box_in_roi(gray: np.ndarray, bbox: list[int]) -> list[int] | None:
    """在题目 bbox 内检测真实二维闭合表格框（>=2 条长水平线 + >=3 条垂直列线，w>=220, h>=60）。"""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    h_img, w_img = gray.shape[:2]
    qx, qy, qw, qh = (int(v) for v in bbox)
    if qw < 220 or qh < 60:
        return None
    x0, y0 = max(0, qx - 4), max(0, qy - 4)
    x1, y1 = min(w_img, qx + qw + 4), min(h_img, qy + qh + 4)
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0 or sub.shape[1] < 220 or sub.shape[0] < 60:
        return None

    bw = cv2.adaptiveThreshold(sub, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (110, 1)))
    horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35)))
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))

    grid = cv2.bitwise_or(horiz, vert)
    grid_dil = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grid_dil)
    best: tuple[int, list[int]] | None = None
    for i in range(1, n):
        gx, gy, gw, gh, _ = (int(v) for v in stats[i])
        if gw < 220 or gh < 60:
            continue
        h_patch = cv2.dilate(horiz[gy : gy + gh, gx : gx + gw], cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
        v_patch = cv2.dilate(vert[gy : gy + gh, gx : gx + gw], cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
        nh, _, sh, _ = cv2.connectedComponentsWithStats(h_patch)
        nv, _, sv, _ = cv2.connectedComponentsWithStats(v_patch)
        h_lines = sum(1 for j in range(1, nh) if int(sh[j, cv2.CC_STAT_WIDTH]) >= gw * 0.6)
        v_lines = sum(1 for j in range(1, nv) if int(sv[j, cv2.CC_STAT_HEIGHT]) >= gh * 0.6)
        if h_lines >= 2 and v_lines >= 3:
            area = gw * gh
            if best is None or area > best[0]:
                best = (area, [x0 + gx, y0 + gy, x0 + gx + gw, y0 + gy + gh])
    return best[1] if best is not None else None


def _parse_otsl_table(otsl: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for row_str in (otsl or "").split("<nl>"):
        row_str = row_str.strip()
        if not row_str or not _OTSL_CELL_TAG_RE.search(row_str):
            continue
        parts = _OTSL_CELL_TAG_RE.split(row_str)
        cells = [_strip_ocr_tags(c.strip()) for c in parts[1:]]
        if cells:
            rows.append(cells)
    return rows


def _otsl_to_markdown(rows: list[list[str]]) -> str:
    if len(rows) < 2:
        return ""
    ncol = max(len(r) for r in rows)
    if ncol < 2:
        return ""
    norm_rows = [r + [""] * (ncol - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(c.replace("|", "\\|") for c in norm_rows[0]) + " |",
        "| " + " | ".join([":---:"] * ncol) + " |",
    ]
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)


def _norm_table_token(s: str) -> str:
    t = re.sub(r"[\s$]", "", s or "")
    t = t.replace("\\(", "").replace("\\)", "").replace("\\cdots", "...").replace("…", "...")
    return t.lower()


def _merge_markdown_table_into_stem(stem: str, table_rows: list[list[str]], md_table: str) -> str:
    if not md_table:
        return stem
    stem_lines = (stem or "").splitlines()
    if not stem_lines:
        return md_table

    all_table_zh = "".join(re.findall(r"[一-鿿]+", " ".join(c for r in table_rows for c in r)))
    row_norms = [[_norm_table_token(c) for c in r if _norm_table_token(c)] for r in table_rows]

    table_line_idxs: list[int] = []
    for idx, ln in enumerate(stem_lines):
        stripped = ln.strip()
        if not stripped or QNUM_RE.match(stripped):
            continue
        ln_norm = _norm_table_token(stripped)
        if not ln_norm:
            continue
        ln_zh = "".join(re.findall(r"[一-鿿]+", stripped))
        extra_zh = sum(1 for ch in ln_zh if ch not in all_table_zh)
        if extra_zh >= 5:
            continue
        best_hits = 0
        best_len = 1
        for rn in row_norms:
            if not rn:
                continue
            hits = sum(1 for tok in set(rn) if tok in ln_norm)
            if hits > best_hits:
                best_hits = hits
                best_len = len(set(rn))
        if best_hits >= max(2, (best_len + 1) // 2):
            table_line_idxs.append(idx)

    if table_line_idxs:
        i0, i1 = min(table_line_idxs), max(table_line_idxs)
        before = "\n".join(stem_lines[:i0]).rstrip()
        after = "\n".join(stem_lines[i1 + 1 :]).lstrip()
        parts = [p for p in (before, md_table, after) if p]
        return "\n\n".join(parts)

    colon_idx = next((i for i, ln in enumerate(stem_lines) if ln.rstrip().endswith((":", "："))), None)
    if colon_idx is not None:
        before = "\n".join(stem_lines[: colon_idx + 1]).rstrip()
        after = "\n".join(stem_lines[colon_idx + 1 :]).lstrip()
        parts = [p for p in (before, md_table, after) if p]
        return "\n\n".join(parts)

    return stem.rstrip() + "\n\n" + md_table


class PageOCRClient:
    """整页无模板 OCR 与切题客户端：优先走本地专用 OCR 服务（若启用且在线），自动回退本地/云端多模态视觉模型。"""

    def __init__(self, clients):
        self.clients = clients

    async def extract_page(
        self,
        image: np.ndarray,
        *,
        pre_rectified: tuple[np.ndarray, np.ndarray, Any, int, int] | None = None,
        on_partial_blocks: Any = None,
    ) -> FreeformMatch | None:
        started = __import__("time").perf_counter()
        if pre_rectified is not None:
            warped, h_page_to_cam, _, page_w, page_h = pre_rectified
        else:
            warped, h_page_to_cam, _, page_w, page_h = await asyncio.to_thread(rectify_paper, image)

        s = self.clients.settings
        ocr_source = "none"
        paper = page = crops = None
        b64_url: str | None = None

        async def _get_b64_url() -> str | None:
            nonlocal b64_url
            if b64_url is None:
                b64_url = await asyncio.to_thread(_encode_full_page_b64, warped, page_w, page_h)
            return b64_url

        # 路径 A：若本地专用 OCR vLLM 服务（8002，如 PaddleOCR-VL）已就绪，优先调用本地专用 OCR
        if self.clients.health.get("ocr_vllm") or getattr(s, "freeform_ocr_provider", "auto") == "ocr_vllm":
            try:
                is_paddle_vl = "paddleocr" in s.ocr_model.lower()
                url_for_ocr = "" if is_paddle_vl else (await _get_b64_url() or "")
                if is_paddle_vl or url_for_ocr:
                    paper, page, crops = await self._call_ocr_vllm(
                        url_for_ocr,
                        warped,
                        page_w,
                        page_h,
                        on_partial_blocks=on_partial_blocks,
                    )
                    if page and page["questions"]:
                        ocr_source = f"ocr_vllm:{s.ocr_model}"
            except Exception as exc:  # noqa: BLE001
                log.warning("专用OCR服务调用失败，转入下一候选：%s", type(exc).__name__)

        # 路径 B：调用配置的多模态整页解析模型（支持本机 8001 Qwen3.5-2B 或云端视觉模型如 qwen3-vl-plus）
        if not (page and page["questions"]):
            full_b64 = await _get_b64_url()
            if not full_b64:
                return None
            providers = self._vlm_candidates()
            for name, base_url, model_name, headers, timeout_s in providers:
                try:
                    parsed = await self._call_vlm_layout(base_url, model_name, headers, full_b64, timeout_s)
                    if parsed and parsed.get("questions"):
                        paper, page, crops = await asyncio.to_thread(
                            build_freeform_page_from_vlm_json, parsed, warped, page_w, page_h
                        )
                        if page and page["questions"]:
                            ocr_source = f"{name}:{model_name}"
                            break
                except Exception as exc:  # noqa: BLE001
                    log.warning("整页VLM OCR (%s/%s) 未命中：%s", name, model_name, type(exc).__name__)

        if not (paper and page and page["questions"]):
            timing("freeform_ocr", round((__import__("time").perf_counter() - started) * 1000, 1), source=ocr_source)
            return None

        gray_page = await asyncio.to_thread(cv2.cvtColor, warped, cv2.COLOR_BGR2GRAY)
        if ocr_source.startswith("ocr_vllm:") and "paddleocr" in s.ocr_model.lower():
            await self._enhance_tables_in_page(page, warped, gray_page)

        timing("freeform_ocr", round((__import__("time").perf_counter() - started) * 1000, 1), source=ocr_source)
        tpl = TemplatePage(
            paper=paper,
            page=page,
            image=gray_page,
            points=np.empty((0, 2), np.float32),
            descriptors=np.empty((0, 61), np.uint8),
        )
        return FreeformMatch(template=tpl, homography=h_page_to_cam, crops=crops, ocr_source=ocr_source)

    def _vlm_candidates(self) -> list[tuple[str, str, str, dict, float]]:
        s = self.clients.settings
        pref = getattr(s, "freeform_vlm_model", "").strip()
        out = []
        if s.hwr_base_url:
            out.append(("local_vlm", s.hwr_base_url, s.hwr_model, self.clients.headers(True), max(30.0, s.hwr_timeout)))
        if s.cloud_llm_api_key.get_secret_value():
            cloud_vl = pref or "qwen3-vl-plus"
            if getattr(s, "freeform_prefer_cloud_vl", False):
                out.insert(0, ("cloud_vl", s.cloud_llm_base_url, cloud_vl, self.clients.headers(False), 38.0))
            else:
                out.append(("cloud_vl", s.cloud_llm_base_url, cloud_vl, self.clients.headers(False), 38.0))
        return out

    def _can_stream_spotting(self) -> bool:
        http = self.clients.http
        if not callable(getattr(http, "stream", None)):
            return False
        cls_post = getattr(type(http), "post", None)
        inst_post = getattr(http, "post", None)
        return cls_post is not None and getattr(inst_post, "__func__", None) is cls_post

    async def _post_spotting_chunk_with_meta(
        self,
        chunk_img: np.ndarray,
        max_tokens: int = 1200,
        *,
        target_w: int = SPOTTING_CHUNK_TARGET_W,
        max_pixels: int = SPOTTING_CHUNK_MAX_PIXELS,
        repetition_penalty: float | None = None,
        on_stream_text: Any = None,
    ) -> tuple[str, str | None, bool]:
        s = self.clients.settings

        def _prepare() -> str:
            resized, _, _ = _resize_chunk_for_spotting(chunk_img, target_w=target_w, max_pixels=max_pixels)
            ok, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, SPOTTING_JPEG_QUALITY])
            if not ok:
                raise RuntimeError("cv2.imencode failed for spotting chunk")
            return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()

        chunk_b64 = await asyncio.to_thread(_prepare)
        url = s.ocr_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": s.ocr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": chunk_b64}},
                        {"type": "text", "text": "Spotting:"},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty

        if self._can_stream_spotting():
            payload["stream"] = True
            buf: list[str] = []
            finish_reason: str | None = None
            aborted = False
            async with asyncio.timeout(SPOTTING_TIMEOUT_SECONDS), self.clients.http.stream("POST", url, json=payload, timeout=35.0) as response:
                response.raise_for_status()
                self.clients.health["ocr_vllm"] = True
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta", {}).get("content") or ""
                    if delta:
                        buf.append(delta)
                        joined = "".join(buf)
                        if has_spotting_repetition(joined, partial=True):
                            aborted = True
                            break
                        if on_stream_text is not None and "\n" in delta:
                            on_stream_text(joined)
            return "".join(buf), finish_reason, aborted

        response = await self.clients.http.post(url, json=payload, timeout=35.0)
        response.raise_for_status()
        self.clients.health["ocr_vllm"] = True
        ch = response.json()["choices"][0]
        return ch["message"]["content"], ch.get("finish_reason"), False

    async def _post_table_recognition(self, tbl_crop: np.ndarray) -> str:
        s = self.clients.settings

        def _encode() -> str:
            ok, enc = cv2.imencode(".jpg", tbl_crop, [cv2.IMWRITE_JPEG_QUALITY, SPOTTING_JPEG_QUALITY])
            if not ok:
                raise RuntimeError("cv2.imencode failed for table crop")
            return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()

        tbl_b64 = await asyncio.to_thread(_encode)
        url = s.ocr_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": s.ocr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": tbl_b64}},
                        {"type": "text", "text": "Table Recognition:"},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        }
        response = await self.clients.http.post(url, json=payload, timeout=20.0)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    async def _enhance_tables_in_page(self, page: dict, warped: np.ndarray, gray_page: np.ndarray) -> None:
        qs = page.get("questions") or []
        if not qs:
            return
        h_img, w_img = warped.shape[:2]

        def _scan_tables() -> list[tuple[dict, list[int]]]:
            found: list[tuple[dict, list[int]]] = []
            for q in qs:
                bbox = q.get("bbox")
                if not bbox:
                    continue
                tbox = _detect_table_box_in_roi(gray_page, bbox)
                if tbox is not None:
                    found.append((q, tbox))
            return found

        hits = await asyncio.to_thread(_scan_tables)
        if not hits:
            return

        async def _recognize_one(q: dict, tbox: list[int]) -> None:
            q["has_diagram"] = True
            tx0, ty0, tx1, ty1 = tbox
            pad = 6
            crop = warped[max(0, ty0 - pad) : min(h_img, ty1 + pad), max(0, tx0 - pad) : min(w_img, tx1 + pad)]
            if crop.size == 0:
                return
            try:
                otsl = await self._post_table_recognition(crop)
                rows = _parse_otsl_table(otsl)
                md = _otsl_to_markdown(rows)
                if md:
                    q["stem"] = _merge_markdown_table_into_stem(q.get("stem", ""), rows, md)
            except Exception as exc:  # noqa: BLE001
                log.warning("局部表格 Table Recognition 调用失败 (q=%s)：%s", q.get("number"), type(exc).__name__)

        await asyncio.gather(*(_recognize_one(q, tbox) for q, tbox in hits))

    async def _call_ocr_vllm(
        self,
        b64_url: str,
        warped: np.ndarray,
        page_w: int,
        page_h: int,
        *,
        on_partial_blocks: Any = None,
    ) -> tuple[dict | None, dict | None, dict | None]:
        s = self.clients.settings
        if "paddleocr" not in s.ocr_model.lower():
            if not b64_url:
                b64_url = await asyncio.to_thread(_encode_full_page_b64, warped, page_w, page_h) or ""
            if not b64_url:
                return None, None, None
            parsed = await self._call_vlm_layout(
                s.ocr_base_url, s.ocr_model, self.clients.headers(True), b64_url, 35.0
            )
            self.clients.health["ocr_vllm"] = True
            if parsed and parsed.get("questions"):
                return await asyncio.to_thread(build_freeform_page_from_vlm_json, parsed, warped, page_w, page_h)
            return None, None, None

        requested_chunks = int(getattr(s, "ocr_parallel_chunks", 4) or 1)
        if page_h >= 900 and requested_chunks >= 2:
            def _make_chunks() -> list[tuple[int, int, np.ndarray]]:
                row_ink, row_smooth, n_segs, h_cov, active, bands = _extract_ink_profile(warped)
                parallel_chunks = _effective_spotting_chunks(warped, requested_chunks, bands=bands)
                if parallel_chunks < 2:
                    return [(0, page_h, warped)]
                splits = _compute_equal_ink_splits_from_profile(
                    page_h, page_w, parallel_chunks, 0.05, row_ink, row_smooth, n_segs, h_cov, active, bands
                )
                bounds: list[tuple[int, int]] = []
                prev_y = 0
                for sy in splits:
                    bounds.append(
                        (max(0, prev_y - SPOTTING_OVERLAP_HALF_PX), min(page_h, sy + SPOTTING_OVERLAP_HALF_PX))
                    )
                    prev_y = sy
                bounds.append((max(0, prev_y - SPOTTING_OVERLAP_HALF_PX), page_h))
                return [(cy0, cy1, warped[cy0:cy1, :]) for cy0, cy1 in bounds]

            chunks = await asyncio.to_thread(_make_chunks)
        else:
            chunks = [(0, page_h, warped)]

        chunk_max_tokens = 2800 if len(chunks) == 1 else 1200

        async def _run_chunk(ci: int, cy0: int, cy1: int, raw_sub: np.ndarray) -> str:
            safe_y_max = (cy1 - SPOTTING_OVERLAP_HALF_PX) if len(chunks) > 1 else page_h

            def _emit_partial(partial_txt: str) -> None:
                if on_partial_blocks is None or ci != 0:
                    return
                idx = partial_txt.rfind("\n")
                if idx <= 0:
                    return
                c_blocks = _parse_paddle_vl_blocks(partial_txt[:idx], page_w, cy1 - cy0)
                if c_blocks and isinstance(c_blocks[0], dict) and "box" in c_blocks[0]:
                    on_partial_blocks(0, c_blocks, safe_y_max)

            txt, fin, aborted = await self._post_spotting_chunk_with_meta(
                raw_sub,
                max_tokens=chunk_max_tokens,
                on_stream_text=_emit_partial if (on_partial_blocks is not None and ci == 0) else None,
            )
            if not (aborted or has_spotting_repetition(txt, finish_reason=fin)):
                if on_partial_blocks is not None and ci == 0:
                    c_blocks = _parse_paddle_vl_blocks(txt, page_w, cy1 - cy0)
                    if c_blocks and isinstance(c_blocks[0], dict) and "box" in c_blocks[0]:
                        on_partial_blocks(0, c_blocks, safe_y_max)
                return txt
            log.warning(
                "Spotting 分块 %d 触发防复读重试 (finish=%s, aborted=%s, lines=%d)",
                ci,
                fin,
                aborted,
                len(txt.splitlines()),
            )
            txt_alt, fin_alt, aborted_alt = await self._post_spotting_chunk_with_meta(
                raw_sub,
                max_tokens=chunk_max_tokens,
                target_w=840,
                max_pixels=750_000,
                repetition_penalty=1.02,
            )
            if not (aborted_alt or has_spotting_repetition(txt_alt, finish_reason=fin_alt)):
                return txt_alt
            return max((txt, txt_alt), key=lambda t: sum(1 for ln in t.splitlines() if "<|LOC_" in ln))

        chunk_tasks = [asyncio.create_task(_run_chunk(ci, cy0, cy1, raw_sub))
                       for ci, (cy0, cy1, raw_sub) in enumerate(chunks)]
        try:
            raw_texts = await asyncio.gather(*chunk_tasks)
        finally:
            # gather 在一个分块失败后不会取消其他分块；必须在回退 VLM 前回收。
            for task in chunk_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*chunk_tasks, return_exceptions=True)
        parsed_chunks: list[tuple[int, int, list[dict[str, Any]]]] = []
        for (cy0, cy1, _), raw_txt in zip(chunks, raw_texts):
            c_blocks = _parse_paddle_vl_blocks(raw_txt, page_w, cy1 - cy0)
            if c_blocks and isinstance(c_blocks[0], dict) and "stem" in c_blocks[0]:
                if len(chunks) > 1:
                    # 结构化题框使用分块局部坐标，不能冒充整页并丢弃其余块。
                    # 让 extract_page 回退到整页布局解析。
                    raise ValueError("分块 Spotting 返回了整页布局协议")
                return await asyncio.to_thread(
                    build_freeform_page_from_vlm_json, {"questions": c_blocks}, warped, page_w, page_h
                )
            parsed_chunks.append((cy0, cy1, c_blocks))

        merged_blocks = merge_chunk_blocks(parsed_chunks, page_w, page_h, dedup_overlap=len(chunks) > 1)
        if merged_blocks:
            prepped = _cleanup_spotting_blocks_for_segmenter(merged_blocks)
            return await asyncio.to_thread(build_freeform_page_from_lines, prepped, warped, page_w, page_h)

        # 若返回纯文本无坐标块，按文本段落均匀分配行带兜底切题
        para_lines = [ln.strip() for ln in _strip_ocr_tags("\n".join(raw_texts)).splitlines() if ln.strip()]
        if not para_lines:
            return None, None, None
        synth_lines = []
        step_h = max(28, int(page_h * 0.84 / max(1, len(para_lines))))
        for idx, txt in enumerate(para_lines):
            y0 = int(page_h * 0.06) + idx * step_h
            synth_lines.append({"box": [int(page_w * 0.07), y0, int(page_w * 0.92), y0 + step_h - 4], "text": txt})
        return await asyncio.to_thread(build_freeform_page_from_lines, synth_lines, warped, page_w, page_h)

    async def _call_vlm_layout(
        self, base_url: str, model_name: str, headers: dict, b64_url: str, timeout_s: float
    ) -> dict | None:
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_url}},
                        {"type": "text", "text": PAGE_LAYOUT_PROMPT},
                    ],
                }
            ],
            "max_tokens": 2800,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False,
        }
        response = await self.clients.http.post(
            base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout_s,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        text = content.strip()
        if text.startswith("```"):
            m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
            if m:
                text = m.group(1).strip()
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            text = text[start : end + 1]
        return json.loads(text)

    async def extract_plain_text(
        self,
        image: np.ndarray,
        *,
        pre_rectified: tuple[np.ndarray, np.ndarray, Any, int, int] | None = None,
    ) -> tuple[str, str]:
        """提取整页课堂笔记纯文本正文（优先本地 PaddleOCR-VL Spotting，回退 VLM 转录）。"""
        started = __import__("time").perf_counter()
        if pre_rectified is not None:
            warped, _, _, page_w, page_h = pre_rectified
        else:
            warped, _, _, page_w, page_h = await asyncio.to_thread(rectify_paper, image)

        s = self.clients.settings
        ocr_source = "none"
        plain_text = ""

        # 路径 A：本地 PaddleOCR-VL（8002）整页分块 Spotting 并按阅读顺序拼装纯文本
        if (
            (self.clients.health.get("ocr_vllm") or getattr(s, "freeform_ocr_provider", "auto") == "ocr_vllm")
            and "paddleocr" in s.ocr_model.lower()
        ):
            try:
                plain_text = await self._call_paddle_plain_text(warped, page_w, page_h)
                if plain_text.strip():
                    self.clients.health["ocr_vllm"] = True
                    ocr_source = f"ocr_vllm:{s.ocr_model}"
            except Exception as exc:  # noqa: BLE001
                log.warning("笔记专用OCR调用失败，转入VLM回退：%s", type(exc).__name__)

        # 路径 B：回退多模态视觉模型（本地 8001 Qwen3.5-2B 或云端 VL）直接转录笔记正文
        if not plain_text.strip():
            full_b64 = await asyncio.to_thread(_encode_full_page_b64, warped, page_w, page_h)
            if full_b64:
                for name, base_url, model_name, headers, timeout_s in self._vlm_candidates():
                    try:
                        txt = await self._call_vlm_plain_text(base_url, model_name, headers, full_b64, timeout_s)
                        if txt.strip():
                            plain_text = txt.strip()
                            ocr_source = f"{name}:{model_name}"
                            break
                    except Exception as exc:  # noqa: BLE001
                        log.warning("笔记VLM转录 (%s/%s) 失败：%s", name, model_name, type(exc).__name__)

        timing("note_ocr", round((__import__("time").perf_counter() - started) * 1000, 1),
               source=ocr_source, chars=len(plain_text))
        return plain_text.strip(), ocr_source

    async def _call_paddle_plain_text(self, warped: np.ndarray, page_w: int, page_h: int) -> str:
        s = self.clients.settings
        requested_chunks = int(getattr(s, "ocr_parallel_chunks", 4) or 1)
        if page_h >= 900 and requested_chunks >= 2:
            def _make_chunks() -> list[tuple[int, int, np.ndarray]]:
                row_ink, row_smooth, n_segs, h_cov, active, bands = _extract_ink_profile(warped)
                parallel_chunks = _effective_spotting_chunks(warped, requested_chunks, bands=bands)
                if parallel_chunks < 2:
                    return [(0, page_h, warped)]
                splits = _compute_equal_ink_splits_from_profile(
                    page_h, page_w, parallel_chunks, 0.05, row_ink, row_smooth, n_segs, h_cov, active, bands
                )
                bounds: list[tuple[int, int]] = []
                prev_y = 0
                for sy in splits:
                    bounds.append(
                        (max(0, prev_y - SPOTTING_OVERLAP_HALF_PX), min(page_h, sy + SPOTTING_OVERLAP_HALF_PX))
                    )
                    prev_y = sy
                bounds.append((max(0, prev_y - SPOTTING_OVERLAP_HALF_PX), page_h))
                return [(cy0, cy1, warped[cy0:cy1, :]) for cy0, cy1 in bounds]

            chunks = await asyncio.to_thread(_make_chunks)
        else:
            chunks = [(0, page_h, warped)]

        chunk_max_tokens = 2800 if len(chunks) == 1 else 1200

        async def _run_chunk(raw_sub: np.ndarray) -> str:
            txt, fin, aborted = await self._post_spotting_chunk_with_meta(raw_sub, max_tokens=chunk_max_tokens)
            if not (aborted or has_spotting_repetition(txt, finish_reason=fin)):
                return txt
            txt_alt, fin_alt, aborted_alt = await self._post_spotting_chunk_with_meta(
                raw_sub,
                max_tokens=chunk_max_tokens,
                target_w=840,
                max_pixels=750_000,
                repetition_penalty=1.02,
            )
            if not (aborted_alt or has_spotting_repetition(txt_alt, finish_reason=fin_alt)):
                return txt_alt
            return max((txt, txt_alt), key=lambda t: sum(1 for ln in t.splitlines() if "<|LOC_" in ln))

        tasks = [asyncio.create_task(_run_chunk(raw_sub)) for _, _, raw_sub in chunks]
        try:
            raw_texts = await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        parsed_chunks: list[tuple[int, int, list[dict[str, Any]]]] = []
        for (cy0, cy1, _), raw_txt in zip(chunks, raw_texts):
            c_blocks = _parse_paddle_vl_blocks(raw_txt, page_w, cy1 - cy0)
            parsed_chunks.append((cy0, cy1, [b for b in c_blocks if isinstance(b, dict) and "box" in b]))

        merged = merge_chunk_blocks(parsed_chunks, page_w, page_h, dedup_overlap=len(chunks) > 1)
        if merged:
            return _blocks_to_plain_text(merged)
        return "\n".join(ln.strip() for ln in _strip_ocr_tags("\n".join(raw_texts)).splitlines() if ln.strip())

    async def _call_vlm_plain_text(
        self, base_url: str, model_name: str, headers: dict, b64_url: str, timeout_s: float
    ) -> str:
        prompt = (
            "请按阅读顺序逐行完整转录这张学生笔记中的所有手写与印刷文字、标题、序号和数学公式。"
            "只输出笔记正文纯文本，保持原有分层与换行，不要点评、不要补充不存在的内容、不要输出代码块。"
        )
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": 2000,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False,
        }
        response = await self.clients.http.post(
            base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout_s,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return _strip_ocr_tags(str(content or "")).strip()


def _blocks_to_plain_text(blocks: list[dict[str, Any]]) -> str:
    """将带坐标的 OCR 块按从上到下、同行从左到右拼装为干净的笔记正文。"""
    items = []
    for b in blocks:
        box = b.get("box")
        txt = _strip_ocr_tags(str(b.get("text") or "")).strip()
        if not box or len(box) != 4 or not txt:
            continue
        x0, y0, x1, y1 = box
        items.append((0.5 * (y0 + y1), max(12.0, float(y1 - y0)), float(x0), txt))
    if not items:
        return ""
    items.sort(key=lambda it: (it[0], it[2]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for it in items:
        yc, h, _, _ = it
        if not rows:
            rows.append([it])
            continue
        ref_y = sum(r[0] for r in rows[-1]) / len(rows[-1])
        ref_h = max(r[1] for r in rows[-1])
        if abs(yc - ref_y) <= max(14.0, 0.55 * max(h, ref_h)):
            rows[-1].append(it)
        else:
            rows.append([it])
    lines = []
    for row in rows:
        row.sort(key=lambda it: it[2])
        line = " ".join(it[3] for it in row).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)
