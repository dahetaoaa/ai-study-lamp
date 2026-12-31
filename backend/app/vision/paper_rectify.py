"""高精度纸面透视拉平、任意角度方向摆正与文本行精校。

提供生产级接口：
- `detect_paper_quad(image)` -> `(quad_in_cam, paper_ratio)`
- `rectify_paper(image)` -> `(warped_bgr, h_page_to_cam, page_quad_in_cam, page_w, page_h)`
- `estimate_text_line_skew(warped)` -> `(theta_deg, line_count)`
- `estimate_wide_text_angle(image)` -> `(theta_deg, prominence)`
- `detect_upside_down(warped)` -> `(is_upside_down, confidence)`
- `resize_for_ocr(warped, max_long_edge=OCR_MAX_LONG_EDGE)` -> `(resized_bgr, scale)`
- `enhance_rectified_for_display(warped)` -> `enhanced_bgr`
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

NORM_W = 1400
NORM_H = 1980
MIN_PORTRAIT_H = 1750
MAX_PORTRAIT_H = 2150
OCR_MAX_LONG_EDGE = 1280

DESKEW_MIN_DEG = 0.4
DESKEW_MAX_DEG = 12.0
DESKEW_MIN_LINES = 6

_DEFAULT_ORI_MODEL = (
    Path(__file__).resolve().parents[3] / "models/orientation/ch_ppocr_mobile_v2.0_cls_infer.onnx"
)
_ORI_LOCK = threading.Lock()
_ORI_SESSION: Any = None
_ORI_INPUT_NAME: str = ""
_ORI_LOADED_PATH: str | None = None
_ORI_UNAVAILABLE_PATH: str | None = None


def order_quad(pts: np.ndarray) -> np.ndarray:
    """将任意四个顶点排成 [tl, tr, br, bl] 顺时针顺序。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(pts).all() or len(np.unique(pts, axis=0)) != 4:
        raise ValueError("纸张四角无效")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)
    if not cv2.isContourConvex(ordered) or cv2.contourArea(ordered) <= 0:
        raise ValueError("纸张四角退化")
    return ordered


def _detect_border_padding(small: np.ndarray) -> np.ndarray:
    """检测贴合图像外边缘的纯黑旋转留边（如 warpAffine / PIL rotate 默认填充）。"""
    sh, sw = small.shape[:2]
    is_black = (small.max(axis=2) <= 5) if small.ndim == 3 else (small <= 5)
    black_cnt = int(np.count_nonzero(is_black))
    total = sh * sw
    if black_cnt < max(16, int(total * 0.008)) or black_cnt > int(total * 0.85):
        return np.zeros((sh, sw), dtype=bool)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(is_black.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return np.zeros((sh, sw), dtype=bool)
    border_labels = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((sh, sw), dtype=bool)
    pad_area = sum(int(stats[lbl, cv2.CC_STAT_AREA]) for lbl in border_labels)
    if pad_area < max(16, int(total * 0.008)) or pad_area > int(total * 0.85):
        return np.zeros((sh, sw), dtype=bool)
    return np.isin(labels, list(border_labels))


def _fallback_paper_quad(image: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """亮色纸面轮廓兜底检测；若整幅已是近景纸面则退回全图留边四边形。"""
    h, w = image.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(image, (max(16, round(w * scale)), max(16, round(h * scale))), interpolation=cv2.INTER_AREA)
    pad_mask = _detect_border_padding(small)
    valid_px = ~pad_mask
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    if pad_mask.any() and int(np.count_nonzero(valid_px)) > 64:
        valid_vals = blur[valid_px]
        otsu_t, _ = cv2.threshold(valid_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu = ((blur > otsu_t) & valid_px).astype(np.uint8) * 255
        p45 = int(np.percentile(valid_vals, 45))
        bright = ((blur > max(130, p45)) & valid_px).astype(np.uint8) * 255
        total_area = float(np.count_nonzero(valid_px))
    else:
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = (blur > max(130, int(np.percentile(blur, 45)))).astype(np.uint8) * 255
        total_area = float(small.shape[0] * small.shape[1])

    mask = cv2.bitwise_or(otsu, bright)
    if pad_mask.any():
        mask[pad_mask] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        area = float(cv2.contourArea(cnt))
        ratio = area / max(1.0, total_area)
        if ratio < 0.16 or ratio > 0.94:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            q = order_quad(approx.reshape(4, 2) / scale)
        else:
            rect = cv2.minAreaRect(cnt)
            q = order_quad(cv2.boxPoints(rect) / scale)
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        return q, round(ratio, 3), False

    margin_x, margin_y = w * 0.02, h * 0.02
    fallback_q = np.array(
        [[margin_x, margin_y], [w - margin_x, margin_y], [w - margin_x, h - margin_y], [margin_x, h - margin_y]],
        dtype=np.float32,
    )
    return fallback_q, 0.96, True


def _fit_line_huber(pts: np.ndarray, thresh: float = 3.0) -> tuple[float, float, float, float] | None:
    if len(pts) < 8:
        return None
    pts32 = np.asarray(pts, dtype=np.float32)
    pts32 = pts32[np.argsort(pts32[:, 0 if np.ptp(pts32[:, 0]) >= np.ptp(pts32[:, 1]) else 1])]
    mid = len(pts32) // 2
    p1, p2 = np.median(pts32[:mid], axis=0), np.median(pts32[mid:], axis=0)
    v = p2 - p1
    norm = float(np.hypot(v[0], v[1]))
    if norm < 5.0:
        return None
    vx, vy, x0, y0 = float(v[0] / norm), float(v[1] / norm), float(p1[0]), float(p1[1])
    for t in (thresh * 1.5, thresh):
        inliers = pts32[np.abs((pts32[:, 0] - x0) * (-vy) + (pts32[:, 1] - y0) * vx) <= t]
        if len(inliers) < 6:
            return None
        vx, vy, x0, y0 = [float(val) for val in cv2.fitLine(inliers, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()]
    return vx, vy, x0, y0


def _intersect_lines(
    l1: tuple[float, float, float, float],
    l2: tuple[float, float, float, float],
) -> np.ndarray | None:
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx, dy = x2 - x1, y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _edge_touches_border(p0: np.ndarray, p1: np.ndarray, sw: int, sh: int, tol: float = 2.0) -> bool:
    return (
        (p0[0] <= tol and p1[0] <= tol)
        or (p0[0] >= sw - 1.0 - tol and p1[0] >= sw - 1.0 - tol)
        or (p0[1] <= tol and p1[1] <= tol)
        or (p0[1] >= sh - 1.0 - tol and p1[1] >= sh - 1.0 - tol)
    )


def _prune_thin_contour_leak(mask: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """若纸面轮廓因细小桥接粘连到桌面亮角（低凸度/低矩形度），用各向同性开运算剥离泄露分支。"""
    cnt_area = float(cv2.contourArea(cnt))
    if cnt_area < 200.0:
        return cnt
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    rect_area = float(cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(hull))))
    solidity = cnt_area / max(1.0, hull_area)
    rectangularity = cnt_area / max(1.0, rect_area)
    if rectangularity >= 0.84 or solidity >= 0.90:
        return cnt

    comp = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(comp, [cnt], -1, 255, -1)
    for ksize in (9, 13):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        opened = cv2.morphologyEx(comp, cv2.MORPH_OPEN, k)
        sub_cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not sub_cnts:
            break
        best = max(sub_cnts, key=cv2.contourArea)
        b_area = float(cv2.contourArea(best))
        if b_area < cnt_area * 0.70:
            break
        b_hull = cv2.convexHull(best)
        b_sol = b_area / max(1.0, float(cv2.contourArea(b_hull)))
        b_rect = b_area / max(1.0, float(cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(b_hull)))))
        if b_sol >= solidity + 0.04 or b_rect >= rectangularity + 0.08:
            cnt, cnt_area, solidity, rectangularity = best, b_area, b_sol, b_rect
            if rectangularity >= 0.86 and solidity >= 0.93:
                break
    return cnt


def _init_quad_from_contour(cnt: np.ndarray) -> np.ndarray:
    """从主轮廓生成初始四边形；强透视梯形优先采用凸包四顶点逼近，否则用最小外接矩形。"""
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    rect_pts = cv2.boxPoints(cv2.minAreaRect(hull))
    rect_area = float(cv2.contourArea(rect_pts))
    if hull_area / max(1.0, rect_area) < 0.88:
        peri = cv2.arcLength(hull, True)
        for eps in (0.015, 0.025, 0.035, 0.045, 0.055):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                a_area = float(cv2.contourArea(approx))
                if 0.90 * hull_area <= a_area <= 1.06 * hull_area:
                    return order_quad(approx.reshape(4, 2))
    return order_quad(rect_pts)


def _expand_shaded_short_edge(
    init_q: np.ndarray,
    cnt: np.ndarray,
    L_blur: np.ndarray,
    chroma_dist: np.ndarray,
    pad_mask: np.ndarray,
) -> set[int]:
    """旋转无关的侧暗/贴边单次外扩恢复：当主轮廓长宽比 > 1.55 时沿短轴外法向恢复暗侧纸面。"""
    sh, sw = L_blur.shape
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    e_lens = [float(np.hypot(*(init_q[i1] - init_q[i0]))) for i0, i1 in edges]
    avg_w = 0.5 * (e_lens[0] + e_lens[2])
    avg_h = 0.5 * (e_lens[1] + e_lens[3])
    short_len = min(avg_w, avg_h)
    long_len = max(avg_w, avg_h)
    need = max(0.0, long_len / 1.414 - short_len)
    border_pinned: set[int] = set()
    if short_len <= 20.0 or (long_len / short_len) <= 1.55 or need <= 8.0:
        return border_pinned

    main_mask = np.zeros((sh, sw), np.uint8)
    cv2.drawContours(main_mask, [cnt], -1, 1, -1)
    paper_px = main_mask > 0
    if not np.any(paper_px):
        return border_pinned
    cd_tol = max(2.4, float(np.percentile(chroma_dist[paper_px], 90)) + 0.7)
    paper_L = float(np.median(L_blur[paper_px]))
    bg_px = (~paper_px) & (~pad_mask)
    desk_L = float(np.percentile(L_blur[bg_px], 35)) if int(np.count_nonzero(bg_px)) > 50 else paper_L - 40.0
    l_floor = max(desk_L + 6.0, paper_L - 75.0)

    cand_edges = (1, 3) if avg_h >= avg_w else (0, 2)
    s_grid = np.linspace(0.1, 0.9, 32, dtype=np.float32)
    max_step = round(need * 1.15)
    best_edge: int | None = None
    best_span = 0
    for ei in cand_edges:
        i0, i1 = edges[ei]
        p0, p1 = init_q[i0], init_q[i1]
        ev = p1 - p0
        elen = float(np.hypot(ev[0], ev[1]))
        if elen < 10.0:
            continue
        tx, ty = ev[0] / elen, ev[1] / elen
        # init_q 为图像坐标系（y 向下）顺时针排列，外法向为 (ty, -tx)
        ux, uy = ty, -tx
        base_x = p0[0] + s_grid * ev[0]
        base_y = p0[1] + s_grid * ev[1]
        ix0 = np.rint(base_x).astype(np.int32)
        iy0 = np.rint(base_y).astype(np.int32)
        v0 = (ix0 >= 0) & (ix0 < sw) & (iy0 >= 0) & (iy0 < sh)
        if int(v0.sum()) < 6:
            continue
        v0 &= ~pad_mask[np.clip(iy0, 0, sh - 1), np.clip(ix0, 0, sw - 1)]
        if int(v0.sum()) < 6:
            continue
        prev_L = float(np.median(L_blur[iy0[v0], ix0[v0]]))
        span, misses = 0, 0
        for step in range(1, max_step + 1):
            ix = np.rint(base_x + step * ux).astype(np.int32)
            iy = np.rint(base_y + step * uy).astype(np.int32)
            v = (ix >= 0) & (ix < sw) & (iy >= 0) & (iy < sh)
            if int(v.sum()) < 6:
                break
            v &= ~pad_mask[np.clip(iy, 0, sh - 1), np.clip(ix, 0, sw - 1)]
            if int(v.sum()) < 6:
                break
            med_cd = float(np.median(chroma_dist[iy[v], ix[v]]))
            med_L = float(np.median(L_blur[iy[v], ix[v]]))
            if med_cd <= cd_tol and med_L >= l_floor and med_L >= prev_L - 18.0:
                span, misses, prev_L = step, 0, 0.7 * prev_L + 0.3 * med_L
            else:
                misses += 1
                if misses >= 4:
                    break
        if span > best_span:
            best_span, best_edge = span, ei

    if best_edge is not None and best_span >= max(8, int(need * 0.35)):
        i0, i1 = edges[best_edge]
        opp_0 = (i0 - 1) % 4
        opp_1 = (i1 + 1) % 4
        for idx_t, idx_f in ((i0, opp_0), (i1, opp_1)):
            ev = init_q[idx_t] - init_q[idx_f]
            init_q[idx_t] += (ev / max(1.0, float(np.hypot(ev[0], ev[1])))) * best_span
        if _edge_touches_border(init_q[i0], init_q[i1], sw, sh, tol=2.0):
            border_pinned.add(best_edge)
        init_q[:, 0] = np.clip(init_q[:, 0], 0, sw - 1)
        init_q[:, 1] = np.clip(init_q[:, 1], 0, sh - 1)
    return border_pinned


def _detect_paper_quad_ex(image: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """高精度纸面四角检测，附带 `is_fallback`（是否退回全图留边）。"""
    if image is None or not image.size:
        raise ValueError("输入图像为空")
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    pad_mask = _detect_border_padding(small)
    has_pad = bool(pad_mask.any())
    valid_px = ~pad_mask
    pad_ring = (
        cv2.dilate(pad_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if has_pad
        else pad_mask
    )

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)

    # 1. 形态学闭运算擦除黑字与笔迹，仅保留干净纸面与外边界
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    L_clean = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k_close)
    L_blur = cv2.GaussianBlur(L_clean, (5, 5), 0).astype(np.float32)

    # 2. 低频背景估计（排除旋转纯黑留边，避免拉低周边背景均值）
    L_for_bg = L_blur.copy() if has_pad else L_blur
    if has_pad and np.any(valid_px):
        L_for_bg[pad_mask] = float(np.median(L_blur[valid_px]))
    tiny_w, tiny_h = max(8, sw // 16), max(8, sh // 16)
    bg_tiny = cv2.GaussianBlur(cv2.resize(L_for_bg, (tiny_w, tiny_h), interpolation=cv2.INTER_AREA), (9, 9), 0)
    bg_L = cv2.resize(bg_tiny, (sw, sh), interpolation=cv2.INTER_LINEAR)

    gx = cv2.Sobel(L_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L_blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # 自适应白纸色度参考（高亮度低梯度有效像素中位 a/b），消除 AWB 漂移
    inner_valid = ~pad_ring if has_pad else valid_px
    stat_mask = inner_valid if int(np.count_nonzero(inner_valid)) > 64 else valid_px
    if not np.any(stat_mask):
        return _fallback_paper_quad(bgr)
    l_hi = float(np.percentile(L_blur[stat_mask], 75))
    g_lo = float(np.percentile(gmag[stat_mask], 75))
    ref_mask = stat_mask & (L_blur >= l_hi) & (gmag <= g_lo)
    if int(np.count_nonzero(ref_mask)) < 20:
        ref_mask = stat_mask & (L_blur >= l_hi)
    a_ref = float(np.median(a[ref_mask]))
    b_ref = float(np.median(b[ref_mask]))
    chroma_dist = np.hypot(a - a_ref, b - b_ref)

    white_score = (L_blur - bg_L) + 2.0 * (1.8 - chroma_dist)
    edge_barrier = gmag > float(np.percentile(gmag[stat_mask], 94))
    score_u8 = np.clip((white_score + 15.0) * 5.0, 0, 255).astype(np.uint8)
    if has_pad:
        otsu_t, _ = cv2.threshold(score_u8[stat_mask].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = ((score_u8 > otsu_t) & valid_px).astype(np.uint8) * 255
    else:
        _, mask = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[edge_barrier] = 0
    if has_pad:
        mask[pad_ring] = 0
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_open, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _fallback_paper_quad(bgr)

    total_valid = float(np.count_nonzero(valid_px)) if has_pad else float(sw * sh)
    cx_img, cy_img = sw * 0.5, sh * 0.5

    def _cnt_score(c: np.ndarray) -> float:
        ar = cv2.contourArea(c)
        if ar < 0.12 * total_valid:
            return -1.0
        moments = cv2.moments(c)
        if moments["m00"] <= 0:
            return float(ar)
        mx, my = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        dist = float(np.hypot((mx - cx_img) / sw, (my - cy_img) / sh))
        return float(ar * max(0.2, 1.0 - dist))

    cnt = max(contours, key=_cnt_score)
    cnt = _prune_thin_contour_leak(mask, cnt)
    ratio = float(cv2.contourArea(cnt)) / max(1.0, total_valid)
    if ratio < 0.12:
        return _fallback_paper_quad(bgr)

    init_q = _init_quad_from_contour(cnt)
    border_pinned_edges = _expand_shaded_short_edge(init_q, cnt, L_blur, chroma_dist, pad_mask)

    # 3. 沿四边内法向向量化搜寻“暗桌面 -> 亮纸面”最强单向阶跃梯度，2轮 Huber IRLS 拟合直线
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    fitted_lines: list[tuple[float, float, float, float] | None] = []
    band = max(14.0, 0.07 * min(sw, sh))
    d_offsets = np.arange(-int(band), int(band) + 1, dtype=np.float32)
    s_samples = np.linspace(0.08, 0.92, 64, dtype=np.float32)

    for ei, (i0, i1) in enumerate(edges):
        if ei in border_pinned_edges:
            fitted_lines.append(None)
            continue
        p0, p1 = init_q[i0], init_q[i1]
        ev = p1 - p0
        elen = float(np.hypot(ev[0], ev[1]))
        if elen < 20.0:
            fitted_lines.append(None)
            continue
        tx, ty = ev[0] / elen, ev[1] / elen
        nx, ny = -ty, tx

        cx = p0[0] + s_samples[:, None] * ev[0]
        cy = p0[1] + s_samples[:, None] * ev[1]
        fx = cx + d_offsets[None, :] * nx
        fy = cy + d_offsets[None, :] * ny
        px = np.rint(fx).astype(np.int32)
        py = np.rint(fy).astype(np.int32)
        valid = (px >= 3) & (px < sw - 3) & (py >= 3) & (py < sh - 3)
        px_safe = np.clip(px, 0, sw - 1)
        py_safe = np.clip(py, 0, sh - 1)
        if has_pad:
            valid &= ~pad_ring[py_safe, px_safe]
        dg = gx[py_safe, px_safe] * nx + gy[py_safe, px_safe] * ny
        dg = np.where(valid, dg, -1e9)

        best_idx = np.argmax(dg, axis=1)
        best_vals = dg[np.arange(len(s_samples)), best_idx]
        keep = best_vals > 18.0
        if int(keep.sum()) >= 12:
            pts = np.stack([fx[keep, best_idx[keep]], fy[keep, best_idx[keep]]], axis=1).astype(np.float32)
            fitted_lines.append(_fit_line_huber(pts))
        else:
            fitted_lines.append(None)

    refined = []
    fitted_corner = []
    for k in range(4):
        l_prev = fitted_lines[(k - 1) % 4]
        l_curr = fitted_lines[k]
        pt = _intersect_lines(l_prev, l_curr) if (l_prev is not None and l_curr is not None) else None
        if pt is not None:
            in_ext = (-0.28 * sw <= pt[0] <= 1.28 * sw) and (-0.28 * sh <= pt[1] <= 1.28 * sh)
            near_init = np.linalg.norm(pt - init_q[k]) <= band * 8.0
            if in_ext and near_init:
                refined.append(pt)
                fitted_corner.append(True)
                continue
        refined.append(init_q[k])
        fitted_corner.append(False)

    n_fitted = sum(1 for ln in fitted_lines if ln is not None)
    # 满屏近景白纸无真实桌面边界时，Otsu 易把台灯微弱阴影切成伪轮廓；此时直接退回全图留边。
    if n_fitted == 0 and not border_pinned_edges:
        margin_x, margin_y = w * 0.02, h * 0.02
        return (
            np.array(
                [[margin_x, margin_y], [w - margin_x, margin_y], [w - margin_x, h - margin_y], [margin_x, h - margin_y]],
                dtype=np.float32,
            ),
            0.96,
            True,
        )
    if n_fitted <= 1 and not border_pinned_edges and ratio < 0.55:
        cnt_mask = np.zeros((sh, sw), np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 1, -1)
        in_px = cnt_mask > 0
        out_px = (~in_px) & valid_px
        if np.any(in_px) and np.any(out_px):
            l_gap = float(np.median(L_blur[in_px]) - np.median(L_blur[out_px]))
            cd_gap = float(np.median(chroma_dist[out_px]) - np.median(chroma_dist[in_px]))
            if l_gap < 18.0 and cd_gap < 4.5:
                margin_x, margin_y = w * 0.02, h * 0.02
                return (
                    np.array(
                        [[margin_x, margin_y], [w - margin_x, margin_y], [w - margin_x, h - margin_y], [margin_x, h - margin_y]],
                        dtype=np.float32,
                    ),
                    0.96,
                    True,
                )

    refined_arr = np.array(refined, dtype=np.float32) / scale
    pad_x, pad_y = w * 0.01, h * 0.01
    ext_x, ext_y = w * 0.28, h * 0.28
    for k in range(4):
        lim_x, lim_y = (ext_x, ext_y) if fitted_corner[k] else (pad_x, pad_y)
        refined_arr[k, 0] = np.clip(refined_arr[k, 0], -lim_x, w - 1 + lim_x)
        refined_arr[k, 1] = np.clip(refined_arr[k, 1], -lim_y, h - 1 + lim_y)
    try:
        q_out = order_quad(refined_arr)
    except ValueError:
        q_out = order_quad(init_q / scale)
        q_out[:, 0] = np.clip(q_out[:, 0], -pad_x, w - 1 + pad_x)
        q_out[:, 1] = np.clip(q_out[:, 1], -pad_y, h - 1 + pad_y)
    return q_out, round(float(cv2.contourArea(cnt)) / float(sw * sh), 3), False


def detect_paper_quad(image: np.ndarray) -> tuple[np.ndarray, float]:
    """高精度纸面四角检测：
    1) Lab 空间去字迹（L 闭运算）+ 低频光照归一化，消除桌面台灯明暗梯度；
    2) 排除旋转纯黑留边，结合局部亮度差、中性低色度与强梯度阻隔，并剥离细小粘连亮角；
    3) 强透视梯形自动切换凸包四顶点逼近，沿四边内法向搜寻单向阶跃梯度并用 2 轮 Huber IRLS 拟合求交。
    """
    q, ratio, _ = _detect_paper_quad_ex(image)
    return q, ratio


def _estimate_text_line_skew_stats(warped: np.ndarray) -> tuple[float, int, float, float]:
    """返回 `(theta_deg, valid_line_count, total_weight, proj_roughness)`。"""
    if warped is None or not warped.size:
        return 0.0, 0, 0.0, 0.0
    h, w = warped.shape[:2]
    scale = min(1.0, 700.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(warped, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    k_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    otsu_t, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_t < 8:
        bw[:] = 0

    k_line = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    lines = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_line)

    # 屏蔽外周 4% 边缘，避免纸张边框或桌面边缘线干扰
    mx, my = max(4, int(sw * 0.04)), max(4, int(sh * 0.04))
    lines[:my, :] = 0
    lines[-my:, :] = 0
    lines[:, :mx] = 0
    lines[:, -mx:] = 0

    bw_inner = bw[my : max(my + 1, sh - my), mx : max(mx + 1, sw - mx)]
    row_prof = (bw_inner > 0).mean(axis=1, dtype=np.float64)
    proj_roughness = float(np.mean(np.diff(row_prof) ** 2)) if len(row_prof) > 1 else 0.0

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
    angles: list[float] = []
    weights: list[float] = []
    min_cw = sw * 0.08
    max_ch = sh * 0.06
    for i in range(1, n_cc):
        x, y, cw, ch, _ = stats[i]
        if cw < min_cw or ch < 3 or ch > max_ch or cw / max(1, ch) < 2.5:
            continue
        ys, xs = np.nonzero(labels[y : y + ch, x : x + cw] == i)
        if len(xs) < 12:
            continue
        dx = xs.astype(np.float64) - float(xs.mean())
        dy = ys.astype(np.float64) - float(ys.mean())
        cov_xx = float(np.dot(dx, dx))
        cov_xy = float(np.dot(dx, dy))
        cov_yy = float(np.dot(dy, dy))
        if cov_xx <= cov_yy:
            continue
        ang = float(np.degrees(0.5 * np.arctan2(2.0 * cov_xy, cov_xx - cov_yy)))
        if abs(ang) <= DESKEW_MAX_DEG:
            angles.append(ang)
            weights.append(float(cw))

    total_w = float(sum(weights))
    if not angles:
        return 0.0, 0, 0.0, proj_roughness
    if len(angles) < DESKEW_MIN_LINES or total_w < sw:
        return 0.0, len(angles), total_w, proj_roughness

    order = np.argsort(angles)
    sa = np.asarray(angles, dtype=np.float64)[order]
    sw_arr = np.asarray(weights, dtype=np.float64)[order]
    cum = np.cumsum(sw_arr)
    med = float(sa[np.searchsorted(cum, cum[-1] * 0.5)])
    med = max(-DESKEW_MAX_DEG, min(DESKEW_MAX_DEG, med))
    return round(med, 3), len(angles), total_w, proj_roughness


def estimate_text_line_skew(warped: np.ndarray) -> tuple[float, int]:
    """在拉平后的正视图上通过缩略图黑帽 + 横向闭运算提取文本行连通域，估计中位数倾角（度）。

    返回 `(theta_deg, valid_line_count)`：
    - `theta_deg > 0` 表示文本行从左到右略微向下倾斜，对应 `cv2.getRotationMatrix2D(..., theta_deg, 1.0)` 可将其旋平。
    """
    theta, n_lines, _, _ = _estimate_text_line_skew_stats(warped)
    return theta, n_lines


def estimate_wide_text_angle(image: np.ndarray) -> tuple[float, float]:
    """各向同性宽角度文本行方向估计（[-90°, 90°)），基于前景笔画投影剖面梯度能量峰值。

    返回 `(theta_deg, prominence)`：
    - `theta_deg` 可直接传入 `cv2.getRotationMatrix2D(center, theta_deg, 1.0)` 将文本行旋成水平；
    - `prominence = peak / median`，大于 ~2.2 表示存在明确平行文本行。
    """
    if image is None or not image.size:
        return 0.0, 0.0
    h, w = image.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    mx, my = max(6, int(sw * 0.05)), max(6, int(sh * 0.05))
    bh[:my, :] = 0
    bh[-my:, :] = 0
    bh[:, :mx] = 0
    bh[:, -mx:] = 0

    pad_mask = _detect_border_padding(small)
    if pad_mask.any():
        bh[cv2.dilate(pad_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0

    otsu_t, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_t < 10:
        return 0.0, 0.0

    ys, xs = np.nonzero(bw)
    if len(xs) < 120:
        return 0.0, 0.0
    stride = max(1, len(xs) // 10_000)
    xc = xs[::stride].astype(np.float32) - sw * 0.5
    yc = ys[::stride].astype(np.float32) - sh * 0.5
    radius = float(np.hypot(sw * 0.5, sh * 0.5)) + 2.0

    def _score_angle(deg: float, bin_w: float) -> float:
        rad = np.deg2rad(deg)
        proj = -xc * float(np.sin(rad)) + yc * float(np.cos(rad))
        idx = np.floor((proj + radius) / bin_w).astype(np.int32)
        hist = np.bincount(idx)
        if len(hist) < 3:
            return 0.0
        diff = np.diff(hist.astype(np.float64))
        return float(np.dot(diff, diff))

    coarse_angles = np.arange(-90.0, 90.0, 1.5)
    coarse_scores = np.array([_score_angle(float(a), 2.0) for a in coarse_angles], dtype=np.float64)
    med = float(np.median(coarse_scores))
    best_i = int(np.argmax(coarse_scores))
    best_coarse = float(coarse_angles[best_i])
    prominence = float(coarse_scores[best_i] / max(1.0, med))

    fine_best_ang = best_coarse
    fine_best_score = -1.0
    for delta in np.linspace(-2.0, 2.0, 17):
        ang = ((best_coarse + float(delta) + 90.0) % 180.0) - 90.0
        sc = _score_angle(ang, 1.5)
        if sc > fine_best_score:
            fine_best_score = sc
            fine_best_ang = ang

    return round(fine_best_ang, 2), round(prominence, 3)


def _get_orientation_session() -> tuple[Any | None, str]:
    global _ORI_SESSION, _ORI_INPUT_NAME, _ORI_LOADED_PATH, _ORI_UNAVAILABLE_PATH
    model_path = Path(os.environ.get("PAPER_ORIENTATION_MODEL") or _DEFAULT_ORI_MODEL)
    key = str(model_path)
    if _ORI_SESSION is not None and _ORI_LOADED_PATH == key:
        return _ORI_SESSION, _ORI_INPUT_NAME
    if _ORI_UNAVAILABLE_PATH == key:
        return None, ""
    with _ORI_LOCK:
        if _ORI_SESSION is not None and _ORI_LOADED_PATH == key:
            return _ORI_SESSION, _ORI_INPUT_NAME
        if not model_path.is_file():
            _ORI_UNAVAILABLE_PATH = key
            return None, ""
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            sess = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
            _ORI_SESSION = sess
            _ORI_INPUT_NAME = sess.get_inputs()[0].name
            _ORI_LOADED_PATH = key
            _ORI_UNAVAILABLE_PATH = None
            return _ORI_SESSION, _ORI_INPUT_NAME
        except Exception as exc:  # noqa: BLE001
            log.warning("文本方向分类 ONNX 加载失败，回退几何启发式：%s", type(exc).__name__)
            _ORI_UNAVAILABLE_PATH = key
            return None, ""


def _extract_orientation_line_boxes(
    warped: np.ndarray,
) -> tuple[list[tuple[float, int, int, int, int]], float, int, int]:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    h, w = gray.shape
    scale = min(1.0, 800.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    bh = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7)))
    otsu_t, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_t < 8:
        return [], scale, sw, sh
    lines = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3)))
    mx, my = max(4, int(sw * 0.03)), max(4, int(sh * 0.03))
    lines[:my, :] = 0
    lines[-my:, :] = 0
    lines[:, :mx] = 0
    lines[:, -mx:] = 0

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(lines)
    boxes: list[tuple[float, int, int, int, int]] = []
    min_cw = sw * 0.06
    max_ch = sh * 0.06
    for i in range(1, n_cc):
        x, y, cw, ch, _ = (int(v) for v in stats[i])
        if cw < min_cw or ch < 6 or ch > max_ch or cw / max(1, ch) < 2.0:
            continue
        fill = float(np.count_nonzero(bw[y : y + ch, x : x + cw])) / max(1, cw * ch)
        if 0.08 <= fill <= 0.78:
            boxes.append((cw * fill, x, y, cw, ch))
    boxes.sort(reverse=True)
    return boxes, scale, sw, sh


def _extract_orientation_line_crops(warped: np.ndarray, max_crops: int = 24) -> list[np.ndarray]:
    boxes, scale, _, _ = _extract_orientation_line_boxes(warped)
    if not boxes:
        return []
    h, w = warped.shape[:2]
    crops: list[np.ndarray] = []
    for _, x, y, cw, ch in boxes:
        pad_x = max(4, int(ch * 0.25 / scale))
        pad_y = max(3, int(ch * 0.18 / scale))
        x0 = max(0, int(x / scale) - pad_x)
        y0 = max(0, int(y / scale) - pad_y)
        x1 = min(w, int((x + cw) / scale) + pad_x)
        y1 = min(h, int((y + ch) / scale) + pad_y)
        lh, lw = y1 - y0, x1 - x0
        if lh < 8 or lw <= lh * 1.4:
            continue
        seg_w = int(lh * 4.0)
        if lw <= seg_w * 1.25:
            crops.append(warped[y0:y1, x0:x1])
        else:
            crops.append(warped[y0:y1, x0 : x0 + seg_w])
            if len(crops) < max_crops:
                mid = x0 + (lw - seg_w) // 2
                crops.append(warped[y0:y1, mid : mid + seg_w])
        if len(crops) >= max_crops:
            break
    return crops


def _estimate_upside_down_heuristic(warped: np.ndarray) -> tuple[bool, float]:
    """ONNX 模型缺失时的保守几何兜底：左对齐排版在正放时左边距稳定、右边距参差，倒置 180° 则相反。"""
    boxes, _, sw, sh = _extract_orientation_line_boxes(warped)
    if len(boxes) < 6:
        return False, 0.0
    items = sorted(((y + ch * 0.5, ch, x, x + cw) for _, x, y, cw, ch in boxes), key=lambda t: t[0])
    rows: list[list[float]] = []  # [sum_y, cnt, max_h, min_x, max_x]
    for yc, ch, x0, x1 in items:
        if rows and abs(yc - rows[-1][0] / rows[-1][1]) <= max(8.0, 0.6 * max(ch, rows[-1][2])):
            rows[-1][0] += yc
            rows[-1][1] += 1.0
            rows[-1][2] = max(rows[-1][2], ch)
            rows[-1][3] = min(rows[-1][3], x0)
            rows[-1][4] = max(rows[-1][4], x1)
        else:
            rows.append([yc, 1.0, float(ch), float(x0), float(x1)])
    if len(rows) < 6 or sh <= 0 or sw <= 0:
        return False, 0.0
    left_m = np.array([r[3] / sw for r in rows], dtype=np.float64)
    right_m = np.array([(sw - r[4]) / sw for r in rows], dtype=np.float64)
    widths = np.array([(r[4] - r[3]) / sw for r in rows], dtype=np.float64)
    if float(widths.max()) < float(widths.min()) * 1.5:
        return False, 0.0
    std_l, std_r = float(np.std(left_m)), float(np.std(right_m))
    iqr_l = float(np.percentile(left_m, 75) - np.percentile(left_m, 25))
    iqr_r = float(np.percentile(right_m, 75) - np.percentile(right_m, 25))
    if std_r < std_l * 0.62 and iqr_r < iqr_l * 0.70 and (std_l - std_r) >= 0.055:
        return True, round(std_l - std_r, 4)
    if std_l < std_r * 0.62 and iqr_l < iqr_r * 0.70 and (std_r - std_l) >= 0.055:
        return False, round(std_r - std_l, 4)
    return False, 0.0


def detect_upside_down(warped: np.ndarray) -> tuple[bool, float]:
    """检测文本行已水平的纸面是否上下倒置（180°）。

    优先使用 PP-OCR 轻量文本行方向分类 ONNX，并对每个文本行切片同时评估 `0°` 与 `180°`
    的对称配对差值，确保正倒判定严格对称无偏置；模型缺失时回退保守版式对齐启发式。
    """
    if warped is None or not warped.size:
        return False, 0.0
    sess, inp_name = _get_orientation_session()
    if sess is None:
        return _estimate_upside_down_heuristic(warped)
    crops = _extract_orientation_line_crops(warped, max_crops=24)
    if not crops:
        return False, 0.0

    def _encode(img: np.ndarray) -> np.ndarray:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        ch, cw = bgr.shape[:2]
        rw = min(192, max(1, int(np.ceil(48.0 * cw / float(ch)))))
        rs = cv2.resize(bgr, (rw, 48)).astype(np.float32).transpose(2, 0, 1) / 255.0
        rs = (rs - 0.5) * 2.0
        pad = np.zeros((3, 48, 192), dtype=np.float32)
        pad[:, :, :rw] = rs
        return pad

    n = len(crops)
    batch = np.stack(
        [_encode(c) for c in crops] + [_encode(cv2.rotate(c, cv2.ROTATE_180)) for c in crops],
        axis=0,
    )
    probs = sess.run(None, {inp_name: batch})[0]
    p180 = probs[:, 1]
    votes = p180[:n] - p180[n:]
    margin = float(np.mean(votes))
    flip = (n >= 2 and margin > 0.08) or (n == 1 and margin > 0.35)
    return flip, round(abs(margin), 4)


def _mat_rot90_cw(w: int, h: int) -> tuple[np.ndarray, int, int]:
    """与 `cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)` 严格一致的 3×3 齐次矩阵及输出尺寸 `(new_w, new_h)`。"""
    m = np.array([[0.0, -1.0, float(h - 1)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return m, h, w


def _mat_rot180(w: int, h: int) -> np.ndarray:
    """与 `cv2.rotate(img, cv2.ROTATE_180)` 严格一致的 3×3 齐次矩阵。"""
    return np.array([[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_scale_to_canvas(src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    sx = float(dst_w) / max(1.0, float(src_w))
    sy = float(dst_h) / max(1.0, float(src_h))
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _normalize_oriented_size(w: int, h: int, *, preserve_aspect: bool) -> tuple[int, int]:
    """将已对齐到水平文本轴的页面规整到标准输出尺寸。"""
    if w <= 0 or h <= 0:
        return NORM_W, NORM_H
    aspect = float(h) / float(w)
    if preserve_aspect:
        if aspect >= 1.0:
            nw = NORM_W
            nh = max(900, min(2500, round(NORM_W * aspect)))
        else:
            nh = NORM_W
            nw = max(900, min(2500, round(NORM_W / aspect)))
        return nw, nh
    if w > h * 1.15:
        return NORM_H, max(1100, min(1600, round(NORM_H * aspect)))
    return NORM_W, max(MIN_PORTRAIT_H, min(MAX_PORTRAIT_H, round(NORM_W * aspect)))


def resize_for_ocr(warped: np.ndarray, max_long_edge: int = OCR_MAX_LONG_EDGE) -> tuple[np.ndarray, float]:
    """将正视图按长边 `1280` 档位友好比例等比缩放以送入整页 OCR。"""
    ph, pw = warped.shape[:2]
    scale = min(1.0, float(max_long_edge) / max(1, pw, ph))
    if scale >= 1.0:
        return warped, 1.0
    ow, oh = max(16, round(pw * scale)), max(16, round(ph * scale))
    return cv2.resize(warped, (ow, oh), interpolation=cv2.INTER_AREA), scale


def rectify_paper(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """将任意角度拍摄的试卷透视拉平、自动旋转至正向可读，并执行文本行精校（同步合成到 Homography）。

    返回: `(warped_bgr, homography_page_to_cam, page_quad_in_cam, page_w, page_h)`
    其中 `homography_page_to_cam` 始终满足:
    `project(point_on_warped_page, homography_page_to_cam) -> point_on_original_camera_image`
    """
    q, _, is_fallback = _detect_paper_quad_ex(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ih, iw = image.shape[:2]
    top_w = float(np.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]))
    bot_w = float(np.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1]))
    left_h = float(np.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]))
    right_h = float(np.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1]))
    avg_w = max(320.0, (top_w + bot_w) * 0.5)
    avg_h = max(320.0, (left_h + right_h) * 0.5)

    any_clipped = any(
        _edge_touches_border(q[i], q[(i + 1) % 4], iw, ih, tol=4.0) for i in range(4)
    )
    near_square_clipped = any_clipped and (0.85 <= (avg_h / avg_w) < 1.15)
    preserve_aspect = is_fallback or near_square_clipped

    # 竖版试卷统一到接近 A4 比例（NORM_W=1400, 高度限制在 [1750, 2150]）；
    # 近景全图兜底或贴边被裁成近正方形时保持原始纵横比，避免后续旋转前产生剪切/拉伸。
    if preserve_aspect:
        aspect = avg_h / avg_w
        if aspect >= 1.0:
            dst_w = NORM_W
            dst_h = max(900, min(2500, round(NORM_W * aspect)))
        else:
            dst_h = NORM_W
            dst_w = max(900, min(2500, round(NORM_W / aspect)))
    elif avg_w > avg_h * 1.15:
        dst_w = NORM_H
        dst_h = max(1100, min(1600, round(NORM_H * (avg_h / avg_w))))
    elif avg_w > avg_h:
        dst_w = NORM_W
        dst_h = max(1100, min(1600, round(NORM_W * (avg_h / avg_w))))
    else:
        dst_w = NORM_W
        dst_h = max(MIN_PORTRAIT_H, min(MAX_PORTRAIT_H, round(NORM_W * (avg_h / avg_w))))

    src_page = np.array([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]], dtype=np.float32)
    h_page_to_cam = cv2.getPerspectiveTransform(src_page, q).astype(np.float64)
    h_cam_to_page = cv2.getPerspectiveTransform(q, src_page).astype(np.float64)
    warped = cv2.warpPerspective(image, h_cam_to_page, (dst_w, dst_h), borderValue=(255, 255, 255))

    def _compose_and_rewarp(m: np.ndarray, new_w: int, new_h: int) -> None:
        nonlocal h_cam_to_page, h_page_to_cam, warped, dst_w, dst_h
        h_cam_to_page = m @ h_cam_to_page
        h_page_to_cam = h_page_to_cam @ np.linalg.inv(m)
        dst_w, dst_h = int(new_w), int(new_h)
        warped = cv2.warpPerspective(image, h_cam_to_page, (dst_w, dst_h), borderValue=(255, 255, 255))

    def _apply_fine_deskew(theta: float, n_lines: int) -> None:
        if n_lines < DESKEW_MIN_LINES or not (DESKEW_MIN_DEG <= abs(theta) <= DESKEW_MAX_DEG):
            return
        r_2x3 = cv2.getRotationMatrix2D((dst_w * 0.5, dst_h * 0.5), theta, 1.0)
        _compose_and_rewarp(np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64), dst_w, dst_h)
        if abs(theta) >= 6.0 or any_clipped:
            theta2, n2 = estimate_text_line_skew(warped)
            if n2 >= DESKEW_MIN_LINES and DESKEW_MIN_DEG <= abs(theta2) <= DESKEW_MAX_DEG:
                r2 = cv2.getRotationMatrix2D((dst_w * 0.5, dst_h * 0.5), theta2, 1.0)
                _compose_and_rewarp(np.vstack([r2, [0.0, 0.0, 1.0]]).astype(np.float64), dst_w, dst_h)

    # 阶段 A：判定文本行主轴（水平 0° vs 垂直 90°），若缺失明确横/竖行则启用宽角度 Radon 估计
    theta_h, n_h, w_h, proj_h = _estimate_text_line_skew_stats(warped)
    rot90_preview = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    theta_v, n_v, w_v, proj_v = _estimate_text_line_skew_stats(rot90_preview)

    horiz_strong = n_h >= 4 and w_h >= w_v * 1.4 and n_h >= n_v
    vert_strong = n_v >= 4 and w_v >= w_h * 1.4 and n_v >= n_h

    if vert_strong and not horiz_strong:
        m90, new_w, new_h = _mat_rot90_cw(dst_w, dst_h)
        if n_v >= DESKEW_MIN_LINES and DESKEW_MIN_DEG <= abs(theta_v) <= DESKEW_MAX_DEG:
            r_2x3 = cv2.getRotationMatrix2D((new_w * 0.5, new_h * 0.5), theta_v, 1.0)
            m90 = np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64) @ m90
        norm_w, norm_h = _normalize_oriented_size(
            round(avg_h), round(avg_w), preserve_aspect=preserve_aspect
        )
        if (norm_w, norm_h) != (new_w, new_h):
            m90 = _mat_scale_to_canvas(new_w, new_h, norm_w, norm_h) @ m90
        _compose_and_rewarp(m90, norm_w, norm_h)
        if abs(theta_v) >= 6.0 or any_clipped:
            t2, n2 = estimate_text_line_skew(warped)
            _apply_fine_deskew(t2, n2)
    elif horiz_strong and not vert_strong:
        _apply_fine_deskew(theta_h, n_h)
    else:
        wide_ang, prom = estimate_wide_text_angle(warped)
        if prom >= 2.2:
            if abs(wide_ang) >= 90.0 - DESKEW_MAX_DEG:
                m90, new_w, new_h = _mat_rot90_cw(dst_w, dst_h)
                # rot90_cw 等价于 theta = -90°；将 wide_ang 折算为残余微倾角
                rem = ((wide_ang + 90.0 + 90.0) % 180.0) - 90.0
                if DESKEW_MIN_DEG <= abs(rem) <= DESKEW_MAX_DEG:
                    r_2x3 = cv2.getRotationMatrix2D((new_w * 0.5, new_h * 0.5), rem, 1.0)
                    m90 = np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64) @ m90
                norm_w, norm_h = _normalize_oriented_size(
                    round(avg_h), round(avg_w), preserve_aspect=preserve_aspect
                )
                if (norm_w, norm_h) != (new_w, new_h):
                    m90 = _mat_scale_to_canvas(new_w, new_h, norm_w, norm_h) @ m90
                _compose_and_rewarp(m90, norm_w, norm_h)
            elif abs(wide_ang) <= DESKEW_MAX_DEG:
                if abs(wide_ang) >= DESKEW_MIN_DEG:
                    r_2x3 = cv2.getRotationMatrix2D((dst_w * 0.5, dst_h * 0.5), wide_ang, 1.0)
                    m_deskew = np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64)
                    _compose_and_rewarp(m_deskew, dst_w, dst_h)
            else:
                # 近景/缺边导致文本大角度斜置：旋转并扩展画布以防裁掉四角正文
                cx, cy = dst_w * 0.5, dst_h * 0.5
                r_2x3 = cv2.getRotationMatrix2D((cx, cy), wide_ang, 1.0)
                cos_a, sin_a = abs(float(r_2x3[0, 0])), abs(float(r_2x3[0, 1]))
                exp_w = max(16, round(dst_h * sin_a + dst_w * cos_a))
                exp_h = max(16, round(dst_h * cos_a + dst_w * sin_a))
                r_2x3[0, 2] += exp_w * 0.5 - cx
                r_2x3[1, 2] += exp_h * 0.5 - cy
                m_rot = np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64)
                norm_w, norm_h = _normalize_oriented_size(exp_w, exp_h, preserve_aspect=True)
                if (norm_w, norm_h) != (exp_w, exp_h):
                    m_rot = _mat_scale_to_canvas(exp_w, exp_h, norm_w, norm_h) @ m_rot
                _compose_and_rewarp(m_rot, norm_w, norm_h)
            # 宽角度旋转后再补一轮精细文本行微倾角校正
            res_theta, res_n = estimate_text_line_skew(warped)
            _apply_fine_deskew(res_theta, res_n)
        elif n_v > n_h and proj_v > proj_h * 1.5 and n_v >= 1:
            m90, new_w, new_h = _mat_rot90_cw(dst_w, dst_h)
            norm_w, norm_h = _normalize_oriented_size(
                round(avg_h), round(avg_w), preserve_aspect=preserve_aspect
            )
            if (norm_w, norm_h) != (new_w, new_h):
                m90 = _mat_scale_to_canvas(new_w, new_h, norm_w, norm_h) @ m90
            _compose_and_rewarp(m90, norm_w, norm_h)

    # 阶段 B：水平文本行正向/倒置（0° vs 180°）判定与无损翻转
    is_upside_down, _ = detect_upside_down(warped)
    if is_upside_down:
        m180 = _mat_rot180(dst_w, dst_h)
        h_cam_to_page = m180 @ h_cam_to_page
        h_page_to_cam = h_page_to_cam @ m180
        warped = cv2.rotate(warped, cv2.ROTATE_180)

    return warped, h_page_to_cam, q, dst_w, dst_h


def enhance_rectified_for_display(warped: np.ndarray) -> np.ndarray:
    """对透视拉正后的纸面图像执行温和光照均匀化与锐化，供前端定格展示。

    保持输出尺寸与输入严格一致（不改变任何题目/批改标注坐标），
    仅在 Lab 亮度通道处理以保留红蓝铅笔等手写笔迹的原始色彩。
    """
    if warped is None or not warped.size:
        return warped
    bgr = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR) if warped.ndim == 2 else warped
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return bgr.copy()

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L_u8, a_ch, b_ch = cv2.split(lab)
    L_f = L_u8.astype(np.float32)

    # 1. 低频背景估计 + 温和光照均衡（消除台灯侧光阴影，保留纸面质感）
    tiny_w, tiny_h = max(8, w // 16), max(8, h // 16)
    bg_tiny = cv2.GaussianBlur(
        cv2.resize(L_f, (tiny_w, tiny_h), interpolation=cv2.INTER_AREA),
        (9, 9),
        0,
    )
    bg_L = cv2.resize(bg_tiny, (w, h), interpolation=cv2.INTER_LINEAR)
    target_L = min(246.0, max(228.0, float(np.percentile(bg_L, 90))))
    gain = np.clip(target_L / np.maximum(bg_L, 70.0), 0.85, 1.35)
    L_even = np.clip(L_f * (0.35 + 0.65 * gain), 0.0, 255.0)

    # 2. Unsharp Mask 锐化（增强印刷文字与手写笔迹清晰度）
    L_blur = cv2.GaussianBlur(L_even, (0, 0), sigmaX=1.2)
    L_sharp = np.clip(1.65 * L_even - 0.65 * L_blur, 0.0, 255.0).astype(np.uint8)

    merged = cv2.merge([L_sharp, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
