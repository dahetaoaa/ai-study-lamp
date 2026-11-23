"""无模板自由试卷答题区毫秒级手写墨迹门控与智能裁剪。

在调用本地 Qwen3.5-2B HWR 之前，先在每个候选答题框内剔除：
1. 纸张边缘阴影与左侧题号（left_margin 右界严格不超过 first_x0 - 3）；
2. PaddleOCR-VL-1.5 已知印刷文本行框（保留独立单字母手写框与括号内部）；
3. 印刷水平/微倾斜横线及表格/坐标轴长直线；
4. 紧贴裁剪边缘的残缺印刷字符与孤立噪点。

仅当干净有效手写墨迹超过安全阈值（或框内存在可靠手写单字母块）时才生成软去边裁剪图送往 HWR；
可靠空白答题区直接标记 is_blank=True，0ms 跳过 HWR 推理并杜绝幻觉误判。
"""

from __future__ import annotations

from functools import lru_cache
import math
import re

import cv2
import numpy as np

DEFAULT_INK_THRESHOLD = 35
PAPER_EDGE_MARGIN_PX = 12

_SINGLE_HW_LETTER_RE = re.compile(r"^[A-Ha-h]$")
_PRINTED_SHORT_TOKEN_RE = re.compile(r"^(?:\d{1,3}[.．]?|[?？!！。，,;；:：\"'“”‘’]+)$")
_CJK_RE = re.compile(r"[一-鿿]")
_BRACKET_SPAN_RE = re.compile(r"[（(]\s*[A-Ha-h]?\s*[）)]")
_TRAILING_NOISE_BRACKET_RE = re.compile(r"[（(]\s*\$\s*[^$=<>]{1,6}\s*\$\s*[）)]\s*$")
_OPEN_BRACKET_TAIL_RE = re.compile(r"[（(]\s*$|\s*\$\s*[A-Ha-h]\s*\$\s*$")


@lru_cache(maxsize=64)
def _line_kernels(length: int) -> tuple[np.ndarray, ...]:
    """预计算并缓存 -4°~+4° 直线开运算核（paper_rectify 已将纸张旋正至 <0.35°）。"""
    kernels: list[np.ndarray] = []
    for deg in (-4, 0, 4):
        rad = math.radians(deg)
        dx = math.cos(rad) * (length * 0.5)
        dy = math.sin(rad) * (length * 0.5)
        h = max(3, int(math.ceil(abs(dy) * 2)) + 3)
        w = max(3, int(math.ceil(abs(dx) * 2)) + 3)
        k = np.zeros((h, w), np.uint8)
        cx, cy = w // 2, h // 2
        p1 = (int(round(cx - dx)), int(round(cy - dy)))
        p2 = (int(round(cx + dx)), int(round(cy + dy)))
        cv2.line(k, p1, p2, 1, 2)
        kernels.append(k)
    return tuple(kernels)


def _normalize_ocr_box(blk: dict | list | tuple) -> tuple[list[int], str] | None:
    if isinstance(blk, dict):
        box = blk.get("box") or blk.get("bbox")
        text = str(blk.get("text") or "")
    elif isinstance(blk, (list, tuple)) and len(blk) >= 4:
        box = blk[:4]
        text = ""
    else:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        bx0, by0, bx1, by1 = [int(round(float(v))) for v in box]
    except (TypeError, ValueError, OverflowError):
        return None
    if bx1 <= bx0 or by1 <= by0:
        return None
    return [bx0, by0, bx1, by1], text


def is_single_handwriting_letter_box(blk: dict | list | tuple, page_w: int) -> bool:
    """判断是否为 Spotting 独立检出的手写单字母框（如 '$ B $'），避免被当作印刷体抹除。"""
    parsed = _normalize_ocr_box(blk)
    if parsed is None:
        return False
    (bx0, _, bx1, _), text = parsed
    t_unwrapped = text.strip().strip("$").strip()
    return bool(_SINGLE_HW_LETTER_RE.fullmatch(t_unwrapped)) and (bx1 - bx0) < page_w * 0.08


def _visual_text_weight(sub: str) -> float:
    """按印刷视觉宽度估算字符串前缀权重（消除 LaTeX 语法符对字符比例定位的拉伸）。"""
    vis = re.sub(r"\\[a-zA-Z]+", "X", sub)
    vis = re.sub(r"[$^{}_]", "", vis)
    vis = re.sub(r"\s+", " ", vis)
    return sum(
        2.0 if ("一" <= c <= "鿿" or "＀" <= c <= "￯") else (0.5 if c == " " else 1.0)
        for c in vis
    )


def visual_span_x(bx0: float, bx1: float, text: str, start: int, end: int) -> tuple[float, float]:
    """根据视觉宽度权重将 text[start:end] 映射回框内 [x0, x1] 像素区间。"""
    tot = _visual_text_weight(text)
    if tot <= 0:
        n = max(1, len(text))
        return bx0 + (bx1 - bx0) * (start / n), bx0 + (bx1 - bx0) * (end / n)
    w0 = _visual_text_weight(text[:start])
    w1 = _visual_text_weight(text[:end])
    return bx0 + (bx1 - bx0) * (w0 / tot), bx0 + (bx1 - bx0) * (w1 / tot)


def _printed_erase_spans(box: list[int], text: str) -> list[list[int]]:
    """计算一个印刷 OCR 框中应当抹除的矩形区间；含括号的题干只抹除括号外侧印刷文字。"""
    bx0, by0, bx1, by1 = box
    if not text:
        return [[bx0 - 2, by0 - 2, bx1 + 2, by1 + 2]]
    bm = _BRACKET_SPAN_RE.search(text) or _TRAILING_NOISE_BRACKET_RE.search(text)
    if bm:
        sx0, sx1 = visual_span_x(bx0, bx1, text, bm.start(), bm.end())
        left_x1 = int(sx0) - 2
        right_x0 = int(sx1) + 2
        spans: list[list[int]] = []
        if left_x1 > bx0 + 2:
            spans.append([bx0 - 2, by0 - 2, left_x1, by1 + 2])
        if bx1 > right_x0 + 4:
            spans.append([right_x0, by0 - 2, bx1 + 2, by1 + 2])
        return spans
    om = _OPEN_BRACKET_TAIL_RE.search(text)
    if om:
        sx0, _ = visual_span_x(bx0, bx1, text, om.start(), om.end())
        left_x1 = int(sx0) - 2
        if left_x1 > bx0 + 2:
            return [[bx0 - 2, by0 - 2, left_x1, by1 + 2]]
        return []
    return [[bx0 - 2, by0 - 2, bx1 + 2, by1 + 2]]


def _box_overlaps_any(box: list[int], targets: list[list[int]]) -> bool:
    bx0, by0, bx1, by1 = box
    bcx = 0.5 * (bx0 + bx1)
    bcy = 0.5 * (by0 + by1)
    area_b = max(1.0, float((bx1 - bx0) * (by1 - by0)))
    for tx0, ty0, tx1, ty1 in targets:
        if (tx0 - 4) <= bcx <= (tx1 + 4) and (ty0 - 4) <= bcy <= (ty1 + 4):
            return True
        ix0, iy0 = max(bx0, tx0), max(by0, ty0)
        ix1, iy1 = min(bx1, tx1), min(by1, ty1)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            area_t = max(1.0, float((tx1 - tx0) * (ty1 - ty0)))
            if inter / min(area_b, area_t) >= 0.45:
                return True
    return False


def _is_top_or_bottom_border_ocr(box: list[int], y0: int, y1: int, printed_y1_max: int | None) -> bool:
    """判断 OCR 框是否为作答区边缘处与印刷题干/下一题重叠的已知印刷行。"""
    if printed_y1_max is not None and box[3] <= printed_y1_max + 4:
        return True
    if box[1] < y0 - 2 and box[3] <= y0 + 36:
        return True
    if box[3] > y1 + 2 and box[1] >= y1 - 36:
        return True
    return False


def _should_erase_printed_ocr_box(
    box: list[int],
    text: str,
    is_hw_letter: bool,
    region_xyxy: list[int],
    *,
    is_math_steps: bool,
    printed_y1_max: int | None,
    handwriting_boxes: list[list[int]] | None,
    border_y_ref: tuple[int, int] | None = None,
    narrow_max_w: float = 0.0,
    keep_x_span: tuple[int, int] | None = None,
) -> bool:
    """判断 OCR 框是否应作为印刷体在区域内擦除（保留手写单字母、已知手写块与误识窄框）。"""
    rx0, ry0, rx1, ry1 = region_xyxy
    if is_hw_letter:
        return False
    if box[2] <= rx0 or box[0] >= rx1 or box[3] <= ry0 or box[1] >= ry1:
        return False
    if handwriting_boxes and _box_overlaps_any(box, handwriting_boxes):
        return False
    if is_math_steps:
        by0, by1 = border_y_ref if border_y_ref is not None else (ry0, ry1)
        return _is_top_or_bottom_border_ocr(box, by0, by1, printed_y1_max)
    t_clean = text.strip().strip("$").strip()
    if (
        (box[2] - box[0]) < narrow_max_w
        and t_clean
        and not _PRINTED_SHORT_TOKEN_RE.fullmatch(t_clean)
        and not _CJK_RE.search(t_clean)
    ):
        bcx = 0.5 * (box[0] + box[2])
        bcy = 0.5 * (box[1] + box[3])
        if keep_x_span is not None:
            if (keep_x_span[0] - 4) <= bcx <= (keep_x_span[1] + 4):
                return False
        elif (rx0 - 4) <= bcx <= (rx1 + 4) and (ry0 - 4) <= bcy <= (ry1 + 4):
            return False
    return True


def _extract_clean_handwriting_mask(
    gray: np.ndarray,
    box_xyxy: list[int],
    qtype: str,
    parsed_ocr: list[tuple[list[int], str, bool]],
    *,
    hint: str = "",
    printed_y1_max: int | None = None,
    handwriting_boxes: list[list[int]] | None = None,
) -> tuple[np.ndarray, int, int, list[int] | None]:
    """在指定框内构建净手写掩码，返回 (clean_mask, clean_pixels, cc_count, ink_bbox_xywh)。"""
    x0, y0, x1, y1 = box_xyxy
    sub = gray[y0:y1, x0:x1]
    sh, sw = sub.shape
    if sh < 4 or sw < 4:
        return np.zeros((max(1, sh), max(1, sw)), np.uint8), 0, 0, None

    is_math_steps = (hint == "math_steps") or (qtype == "solution")

    # 局部光照归一化 + 对比度二值化（同时兼容真实拍照偏灰纸面与纯白合成图）
    bg = cv2.GaussianBlur(sub, (31, 31), 0)
    diff = bg.astype(np.int16) - sub.astype(np.int16)
    bw = ((diff > 18) & (sub < 235)).astype(np.uint8) * 255

    # 1. 擦除印刷水平/微倾斜横线（-4°~+4°）
    h_lines_dil = np.zeros_like(bw)
    hk_len = max(80, int(sw * 0.55)) if is_math_steps else max(24, min(44, int(max(sw, 60) * 0.35)))
    if sw >= hk_len:
        bw_bridge = cv2.dilate(bw, np.ones((2, 2), np.uint8))
        h_lines = np.zeros_like(bw)
        for kernel in _line_kernels(hk_len):
            if kernel.shape[0] <= sh and kernel.shape[1] <= sw:
                h_lines = cv2.bitwise_or(h_lines, cv2.morphologyEx(bw_bridge, cv2.MORPH_OPEN, kernel))
        if qtype == "fill":
            # 仅擦除框底下部（y >= sh * 0.55）的印刷下划线，保留框中上部手写分式的分数线
            hn, h_lbl, h_st, h_cen = cv2.connectedComponentsWithStats((h_lines > 0).astype(np.uint8))
            h_kept = np.zeros_like(h_lines)
            for hi in range(1, hn):
                if float(h_cen[hi][1]) >= sh * 0.55 or int(h_st[hi, cv2.CC_STAT_TOP]) >= int(sh * 0.55):
                    h_kept[h_lbl == hi] = 255
            h_lines = h_kept
        elif is_math_steps:
            # solution 题仅擦除最窄且贯穿整框的印刷边框线，不擦除较短的手写分数线
            hn, h_lbl, h_st, _ = cv2.connectedComponentsWithStats((h_lines > 0).astype(np.uint8))
            h_kept = np.zeros_like(h_lines)
            for hi in range(1, hn):
                hw_c = int(h_st[hi, cv2.CC_STAT_WIDTH])
                hh_c = int(h_st[hi, cv2.CC_STAT_HEIGHT])
                if hw_c >= max(80, int(sw * 0.55)) and hh_c <= 8:
                    h_kept[h_lbl == hi] = 255
            h_lines = h_kept
        h_lines_dil = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
        bw[h_lines_dil > 0] = 0
    h_tip_zone = cv2.dilate(h_lines_dil, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))) > 0

    # 2. 擦除贯穿全高的细垂直表格线/坐标轴线（保留字母 B/D 的竖笔）
    vk_len = max(36, sh - 4)
    if sh >= vk_len:
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len))
        v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)
        v_n, v_lbl, v_st, _ = cv2.connectedComponentsWithStats((v_lines > 0).astype(np.uint8))
        v_mask = np.zeros_like(bw)
        for vi in range(1, v_n):
            if v_st[vi, cv2.CC_STAT_WIDTH] <= 6 and v_st[vi, cv2.CC_STAT_HEIGHT] >= sh - 6:
                v_mask[v_lbl == vi] = 255
        if np.any(v_mask):
            v_mask = cv2.dilate(v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
            bw[v_mask > 0] = 0

    # 3. 擦除已知印刷 OCR 文本区域（保留独立单字母手写框、括号内部、已知手写块及 solution 作答区内部文本）
    narrow_w = gray.shape[1] * 0.055
    for box, text, is_hw_letter in parsed_ocr:
        if not _should_erase_printed_ocr_box(
            box,
            text,
            is_hw_letter,
            box_xyxy,
            is_math_steps=is_math_steps,
            printed_y1_max=printed_y1_max,
            handwriting_boxes=handwriting_boxes,
            narrow_max_w=narrow_w,
        ):
            continue
        for ex0, ey0, ex1, ey1 in _printed_erase_spans(box, text):
            ix0, iy0 = max(x0, ex0), max(y0, ey0)
            ix1, iy1 = min(x1, ex1), min(y1, ey1)
            if ix1 > ix0 and iy1 > iy0:
                bw[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = 0

    # 4. 连通域滤波：剔除孤立小噪点、横线残端、贴边残切印刷字符及纯印刷圆括号弧
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8))
    clean_mask = np.zeros_like(bw)
    kept_px = 0
    kept_cnt = 0
    min_x, min_y = sw, sh
    max_x, max_y = -1, -1

    for i in range(1, n_cc):
        cx, cy, cw_c, ch_c, area = [int(v) for v in stats[i]]
        mcx, mcy = float(centroids[i][0]), float(centroids[i][1])

        # 1) 极小噪点
        if area < 10 or (ch_c <= 4 and cw_c <= 14 and area <= 28):
            continue
        # 2) 扁平横线残端（含擦除区周边残留及轻微翘曲的孤立细长直横线）
        is_thin_line = ch_c <= 5 and cw_c >= 28
        if not is_thin_line and cw_c >= 40 and ch_c <= 18 and cw_c >= ch_c * 3.5 and area <= cw_c * 5:
            ys_c, xs_c = np.where(labels[cy : cy + ch_c, cx : cx + cw_c] == i)
            (_, _), (rw_c, rh_c), _ = cv2.minAreaRect(np.column_stack([xs_c, ys_c]).astype(np.float32))
            is_thin_line = min(rw_c, rh_c) <= 6.5
        is_flat_line = is_thin_line and (
            cw_c >= max(80, int(sw * 0.55)) if is_math_steps else (mcy >= sh * 0.55 if qtype == "fill" else True)
        )
        near_h_tip = ch_c <= 9 and np.any(
            h_tip_zone[cy : cy + ch_c, cx : cx + cw_c] & (labels[cy : cy + ch_c, cx : cx + cw_c] == i)
        )
        if is_flat_line or near_h_tip:
            continue
        # 3) 贴边碎屑（紧贴四边侵入的残缺印刷字符/边框）
        touches_edge = cx <= 1 or cy <= 1 or (cx + cw_c) >= sw - 1 or (cy + ch_c) >= sh - 1
        if (
            (touches_edge and (area < 65 or cw_c <= 5 or ch_c <= 5))
            or (cy <= 2 and mcy < 0.20 * sh) or (cy + ch_c >= sh - 2 and mcy > 0.88 * sh)
            or (cx <= 2 and mcx < 0.12 * sw) or (cx + cw_c >= sw - 2 and mcx > 0.90 * sw)
        ):
            continue
        # 4) 窄印刷括号弧（仅限 choice 框或 fill 左右边缘，降低误杀手写 1/I 风险）
        if (
            cw_c <= 10 and 12 <= ch_c <= 32 and area <= 95 and ch_c >= cw_c * 1.8
            and (qtype == "choice" or (qtype == "fill" and (cx >= sw * 0.80 or (cx + cw_c) <= sw * 0.20)))
        ):
            continue

        clean_mask[labels == i] = 255
        kept_px += area
        kept_cnt += 1
        min_x = min(min_x, cx)
        min_y = min(min_y, cy)
        max_x = max(max_x, cx + cw_c)
        max_y = max(max_y, cy + ch_c)

    ink_bbox = [x0 + min_x, y0 + min_y, max_x - min_x, max_y - min_y] if kept_cnt > 0 else None
    return clean_mask, kept_px, kept_cnt, ink_bbox


def _has_reliable_pre_ocr_hw_in_box(
    pre_ocr_handwriting: str,
    box_xyxy: list[int],
    parsed_ocr: list[tuple[list[int], str, bool]],
    clean_ink_pixels: int,
    ink_threshold: int,
) -> bool:
    """仅当 pre_ocr_handwriting 有对应位置的单字母块或框内真实墨迹支撑时，才视为可靠。"""
    pre = (pre_ocr_handwriting or "").strip().upper()
    if not pre:
        return False
    if clean_ink_pixels >= ink_threshold:
        return True
    x0, y0, x1, y1 = box_xyxy
    for box, text, is_hw in parsed_ocr:
        if not is_hw:
            continue
        t_unwrapped = text.strip().strip("$").strip().upper()
        if t_unwrapped != pre:
            continue
        bcx = 0.5 * (box[0] + box[2])
        bcy = 0.5 * (box[1] + box[3])
        if (x0 - 8) <= bcx <= (x1 + 8) and (y0 - 8) <= bcy <= (y1 + 8):
            return True
    return False


def _soft_clean_crop_borders(
    crop: np.ndarray,
    crop_x0: int,
    crop_y0: int,
    crop_x1: int,
    crop_y1: int,
    parsed_ocr: list[tuple[list[int], str, bool]],
    ink_bbox: list[int] | None,
    *,
    box_y0: int | None = None,
    box_y1: int | None = None,
    is_math_steps: bool = False,
    printed_y1_max: int | None = None,
    handwriting_boxes: list[list[int]] | None = None,
) -> np.ndarray:
    """将紧贴裁剪块边缘、已越界侵入的印刷文字区域涂白，避免干扰 HWR 模型。"""
    if not parsed_ocr:
        return crop
    ch, cw = crop.shape[:2]
    safe_x0 = safe_y0 = safe_x1 = safe_y1 = -1
    if ink_bbox is not None:
        ix, iy, iw, ih = ink_bbox
        safe_x0, safe_y0 = ix - 4, iy - 4
        safe_x1, safe_y1 = ix + iw + 4, iy + ih + 4

    crop_region = [crop_x0, crop_y0, crop_x1, crop_y1]
    border_ref = (box_y0 if box_y0 is not None else crop_y0, box_y1 if box_y1 is not None else crop_y1)
    narrow_w = (crop_x1 - crop_x0) * 0.75 if ink_bbox is not None else 0.0
    keep_span = (ink_bbox[0], ink_bbox[0] + ink_bbox[2]) if ink_bbox is not None else None
    for box, text, is_hw_letter in parsed_ocr:
        if not _should_erase_printed_ocr_box(
            box,
            text,
            is_hw_letter,
            crop_region,
            is_math_steps=is_math_steps,
            printed_y1_max=printed_y1_max,
            handwriting_boxes=handwriting_boxes,
            border_y_ref=border_ref,
            narrow_max_w=narrow_w,
            keep_x_span=keep_span,
        ):
            continue
        for ex0, ey0, ex1, ey1 in _printed_erase_spans(box, text):
            rx0 = max(crop_x0, ex0)
            ry0 = max(crop_y0, ey0)
            rx1 = min(crop_x1, ex1)
            ry1 = min(crop_y1, ey1)
            if rx1 <= rx0 or ry1 <= ry0:
                continue
            # 若待涂白区域与有效手写 ink_bbox 垂直重叠，只涂白 ink_bbox 外侧部分
            if ink_bbox is not None and min(ry1, safe_y1) > max(ry0, safe_y0):
                if rx0 < safe_x0 < rx1:
                    rx1 = min(rx1, safe_x0)
                elif rx0 < safe_x1 < rx1:
                    rx0 = max(rx0, safe_x1)
                elif rx0 >= safe_x0 and rx1 <= safe_x1:
                    continue
            if rx1 > rx0 and ry1 > ry0:
                lx0 = max(0, rx0 - crop_x0)
                ly0 = max(0, ry0 - crop_y0)
                lx1 = min(cw, rx1 - crop_x0)
                ly1 = min(ch, ry1 - crop_y0)
                if lx1 > lx0 and ly1 > ly0:
                    crop[ly0:ly1, lx0:lx1] = 255
    return crop


def prepare_freeform_answer_blocks(
    warped: np.ndarray,
    gray: np.ndarray | None,
    ans_areas: list[dict | list | tuple],
    qtype: str,
    ocr_text_boxes: list[dict | list | tuple] | None = None,
    pre_ocr_handwriting: str = "",
    *,
    first_x0: int | None = None,
    ink_threshold: int = DEFAULT_INK_THRESHOLD,
    handwriting_blocks: list[dict | list | tuple] | None = None,
    printed_y1_max: int | None = None,
) -> dict:
    """无模板答题框手写墨迹门控与智能裁剪。

    返回结构与 cropper.crop_answers 单题输出对齐：
    {
        "blocks": [...],           # 若全部为空白则保留全区占位块，否则仅保留非空白块
        "all_blocks": [...],
        "is_blank": bool,
        "primary_area_index": int,
        "ink_bbox": [x, y, w, h] | None,
        "clean_ink_pixels": int,
        "area_diagnostics": [...],
    }
    """
    if warped is None or warped.size == 0:
        return {
            "blocks": [],
            "all_blocks": [],
            "is_blank": True,
            "primary_area_index": 0,
            "ink_bbox": None,
            "clean_ink_pixels": 0,
            "area_diagnostics": [],
        }

    if gray is None:
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    page_h, page_w = gray.shape[:2]

    parsed_ocr: list[tuple[list[int], str, bool]] = []
    for blk in ocr_text_boxes or []:
        norm = _normalize_ocr_box(blk)
        if norm is None:
            continue
        box, text = norm
        parsed_ocr.append((box, text, is_single_handwriting_letter_box(blk, page_w)))

    parsed_hw_boxes: list[list[int]] = []
    for hblk in handwriting_blocks or []:
        norm = _normalize_ocr_box(hblk)
        if norm is not None:
            parsed_hw_boxes.append(norm[0])

    all_blocks: list[dict] = []
    diagnostics: list[dict] = []

    default_hint = "choice_letter" if qtype == "choice" else ("fill_blank" if qtype == "fill" else "math_steps")
    for ai, area in enumerate(ans_areas or []):
        if isinstance(area, dict):
            bbox = area.get("bbox")
            hint = str(area.get("hint") or default_hint)
        else:
            bbox = area
            hint = default_hint
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue

        try:
            ax, ay, aw, ah = [int(round(float(v))) for v in bbox]
        except (TypeError, ValueError, OverflowError):
            continue
        x0, y0 = max(0, ax), max(0, ay)
        x1, y1 = min(page_w, ax + aw), min(page_h, ay + ah)

        # 识别是否为题号左侧边距槽（left_margin）
        right_cands = [
            box[0]
            for box, _, is_hw in parsed_ocr
            if not is_hw and box[1] < y1 + 4 and box[3] > y0 - 4 and box[0] >= x0 + max(12, int(aw * 0.4))
        ]
        nearest_right_x0 = (
            first_x0
            if first_x0 is not None
            else (min(right_cands) if right_cands else None)
        )
        is_left_margin = (
            hint == "left_margin"
            or (
                qtype == "choice"
                and ax < page_w * 0.16
                and nearest_right_x0 is not None
                and x1 <= nearest_right_x0 + 18
            )
        )

        if is_left_margin:
            if nearest_right_x0 is not None:
                x1 = min(x1, int(nearest_right_x0) - 3)
            x0 = max(x0, min(PAPER_EDGE_MARGIN_PX, max(0, x1 - 16)))

        if x1 <= x0 + 4 or y1 <= y0 + 4:
            diagnostics.append(
                {
                    "index": ai,
                    "clean_ink_pixels": 0,
                    "cc_count": 0,
                    "is_blank": True,
                    "ink_bbox": None,
                    "left_margin": is_left_margin,
                }
            )
            continue

        _, clean_px, cc_cnt, ink_bbox = _extract_clean_handwriting_mask(
            gray,
            [x0, y0, x1, y1],
            qtype,
            parsed_ocr,
            hint=hint,
            printed_y1_max=printed_y1_max,
            handwriting_boxes=parsed_hw_boxes,
        )
        reliable_pre = _has_reliable_pre_ocr_hw_in_box(
            pre_ocr_handwriting, [x0, y0, x1, y1], parsed_ocr, clean_px, ink_threshold
        )
        area_blank = (clean_px < ink_threshold) and not reliable_pre

        diagnostics.append(
            {
                "index": ai,
                "clean_ink_pixels": int(clean_px),
                "cc_count": int(cc_cnt),
                "is_blank": bool(area_blank),
                "ink_bbox": ink_bbox,
                "left_margin": is_left_margin,
            }
        )

        # 生成裁剪框（left_margin 严格不越过 first_x0 - 3 且避开外侧 12px 黑边）
        if is_left_margin:
            crop_x0 = max(PAPER_EDGE_MARGIN_PX, x0 - 4)
            crop_x1 = min(page_w, (int(nearest_right_x0) - 3) if nearest_right_x0 is not None else x1, x1 + 2)
            if crop_x1 <= crop_x0 + 8:
                crop_x0 = max(0, min(crop_x0, crop_x1 - 12))
            crop_y0 = max(0, y0 - 8)
            crop_y1 = min(page_h, y1 + 8)
        else:
            pad_x = 6 if aw > 400 else 8
            pad_y = 8
            crop_x0 = max(0 if ax >= PAPER_EDGE_MARGIN_PX else PAPER_EDGE_MARGIN_PX, x0 - pad_x)
            crop_x1 = min(page_w, x1 + pad_x)
            if crop_x1 <= crop_x0 + 8:
                crop_x0 = max(0, x0)
            crop_y0 = max(0, y0 - pad_y)
            crop_y1 = min(page_h, y1 + pad_y)

        crop = warped[crop_y0:crop_y1, crop_x0:crop_x1]
        if not area_blank and crop.size > 0:
            crop = _soft_clean_crop_borders(
                crop.copy(),
                crop_x0,
                crop_y0,
                crop_x1,
                crop_y1,
                parsed_ocr,
                ink_bbox,
                box_y0=y0,
                box_y1=y1,
                is_math_steps=(hint == "math_steps") or (qtype == "solution"),
                printed_y1_max=printed_y1_max,
                handwriting_boxes=parsed_hw_boxes,
            )

        ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 94]) if crop.size > 0 else (False, None)
        if ok and enc is not None:
            all_blocks.append(
                {
                    "jpeg": enc.tobytes(),
                    "hint": hint,
                    "area_index": ai,
                    "alignment_uncertain": False,
                    "is_blank": bool(area_blank),
                    "ink_pixels": int(clean_px),
                    "ink_bbox": ink_bbox,
                }
            )

    nonblank_blocks = [b for b in all_blocks if not b["is_blank"]]
    all_blank = bool(diagnostics) and all(d["is_blank"] for d in diagnostics)
    if not diagnostics:
        all_blank = True

    primary = max(
        (d for d in diagnostics if not d["is_blank"]),
        key=lambda d: d["clean_ink_pixels"],
        default=None,
    )
    total_ink = sum(d["clean_ink_pixels"] for d in diagnostics)

    return {
        "blocks": nonblank_blocks or all_blocks,
        "all_blocks": all_blocks,
        "is_blank": all_blank,
        "primary_area_index": primary["index"] if primary else 0,
        "ink_bbox": primary["ink_bbox"] if primary else None,
        "clean_ink_pixels": int(total_ink),
        "area_diagnostics": diagnostics,
    }
