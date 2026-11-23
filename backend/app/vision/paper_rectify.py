"""高精度纸面透视拉平与文本行微倾角精校（Lab 低频光照归一化 + 2轮 Huber IRLS 四边拟合 + Deskew）。

提供生产级接口：
- `detect_paper_quad(image)` -> `(quad_in_cam, paper_ratio)`
- `rectify_paper(image)` -> `(warped_bgr, h_page_to_cam, page_quad_in_cam, page_w, page_h)`
- `estimate_text_line_skew(warped)` -> `(theta_deg, line_count)`
- `resize_for_ocr(warped, max_long_edge=OCR_MAX_LONG_EDGE)` -> `(resized_bgr, scale)`
"""

from __future__ import annotations

import cv2
import numpy as np

NORM_W = 1400
NORM_H = 1980
MIN_PORTRAIT_H = 1750
MAX_PORTRAIT_H = 2150
OCR_MAX_LONG_EDGE = 1280

DESKEW_MIN_DEG = 0.4
DESKEW_MAX_DEG = 12.0
DESKEW_MIN_LINES = 6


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



def _fallback_paper_quad(image: np.ndarray) -> tuple[np.ndarray, float]:
    """亮色纸面轮廓兜底检测；若整幅已是近景纸面则退回全图留边四边形。"""
    h, w = image.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(image, (max(16, round(w * scale)), max(16, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (blur > max(130, int(np.percentile(blur, 45)))).astype(np.uint8) * 255
    mask = cv2.bitwise_or(otsu, bright)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = float(small.shape[0] * small.shape[1])
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        area = float(cv2.contourArea(cnt))
        ratio = area / max(1.0, total_area)
        if ratio < 0.16:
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
        return q, round(ratio, 3)

    margin_x, margin_y = w * 0.02, h * 0.02
    fallback_q = np.array(
        [[margin_x, margin_y], [w - margin_x, margin_y], [w - margin_x, h - margin_y], [margin_x, h - margin_y]],
        dtype=np.float32,
    )
    return fallback_q, 0.96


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


def detect_paper_quad(image: np.ndarray) -> tuple[np.ndarray, float]:
    """高精度纸面四角检测：
    1) Lab 空间去字迹（L 闭运算）+ 低频光照归一化，消除桌面台灯明暗梯度；
    2) 结合局部亮度差与中性低色度（a/b 偏白）+ 强梯度边缘阻隔（p94），防止与邻近桌面/底纸粘连；
    3) 沿粗框四边内法向搜寻“暗桌面 -> 亮纸面”单向梯度峰值点，2轮 Huber IRLS 拟合四条直线求交。
    """
    if image is None or not image.size:
        raise ValueError("输入图像为空")
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)

    # 1. 形态学闭运算擦除黑字与笔迹，仅保留干净纸面与外边界
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    L_clean = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k_close)
    L_blur = cv2.GaussianBlur(L_clean, (5, 5), 0).astype(np.float32)

    # 2. 低频背景估计（1/16 下采样后高斯模糊再上采样）
    tiny_w, tiny_h = max(8, sw // 16), max(8, sh // 16)
    bg_tiny = cv2.GaussianBlur(cv2.resize(L_blur, (tiny_w, tiny_h), interpolation=cv2.INTER_AREA), (9, 9), 0)
    bg_L = cv2.resize(bg_tiny, (sw, sh), interpolation=cv2.INTER_LINEAR)

    gx = cv2.Sobel(L_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L_blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # 自适应白纸色度参考（高亮度低梯度像素中位 a/b），消除相机 AWB 漂移导致的固定偏移误切
    l_hi = float(np.percentile(L_blur, 75))
    g_lo = float(np.percentile(gmag, 75))
    ref_mask = (L_blur >= l_hi) & (gmag <= g_lo)
    if int(np.count_nonzero(ref_mask)) < 20:
        ref_mask = L_blur >= l_hi
    a_ref = float(np.median(a[ref_mask]))
    b_ref = float(np.median(b[ref_mask]))
    chroma_dist = np.hypot(a - a_ref, b - b_ref)

    white_score = (L_blur - bg_L) + 2.0 * (1.8 - chroma_dist)
    edge_barrier = gmag > np.percentile(gmag, 94)
    score_u8 = np.clip((white_score + 15.0) * 5.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[edge_barrier] = 0
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_open, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _fallback_paper_quad(bgr)

    cx_img, cy_img = sw * 0.5, sh * 0.5

    def _cnt_score(c: np.ndarray) -> float:
        ar = cv2.contourArea(c)
        if ar < 0.12 * sw * sh:
            return -1.0
        moments = cv2.moments(c)
        if moments["m00"] <= 0:
            return float(ar)
        mx, my = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        dist = float(np.hypot((mx - cx_img) / sw, (my - cy_img) / sh))
        return float(ar * max(0.2, 1.0 - dist))

    cnt = max(contours, key=_cnt_score)
    ratio = float(cv2.contourArea(cnt)) / float(sw * sh)
    if ratio < 0.12:
        return _fallback_paper_quad(bgr)

    hull = cv2.convexHull(cnt)
    init_q = order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))

    # 2b. 若侧暗/贴边导致主轮廓仍显著偏窄 (H/W > 1.55)，沿中性低色度纸面列单次外扩恢复
    top_w = float(np.hypot(init_q[1][0] - init_q[0][0], init_q[1][1] - init_q[0][1]))
    bot_w = float(np.hypot(init_q[2][0] - init_q[3][0], init_q[2][1] - init_q[3][1]))
    left_h = float(np.hypot(init_q[3][0] - init_q[0][0], init_q[3][1] - init_q[0][1]))
    right_h = float(np.hypot(init_q[2][0] - init_q[1][0], init_q[2][1] - init_q[1][1]))
    avg_w, avg_h = 0.5 * (top_w + bot_w), 0.5 * (left_h + right_h)
    need_w = max(0.0, avg_h / 1.414 - avg_w)
    border_pinned_edges: set[int] = set()
    if avg_w > 20.0 and (avg_h / avg_w) > 1.55 and need_w > 8.0:
        main_mask = np.zeros((sh, sw), np.uint8)
        cv2.drawContours(main_mask, [cnt], -1, 1, -1)
        paper_px = main_mask > 0
        cd_tol = max(2.4, float(np.percentile(chroma_dist[paper_px], 90)) + 0.7)
        paper_L = float(np.median(L_blur[paper_px]))
        bg_px = ~paper_px
        desk_L = float(np.percentile(L_blur[bg_px], 35)) if int(np.count_nonzero(bg_px)) > 50 else paper_L - 40.0
        l_floor = max(desk_L + 6.0, paper_L - 75.0)
        y0_s = max(0, int(min(init_q[0][1], init_q[1][1]) + 0.1 * avg_h))
        y1_s = min(sh, int(max(init_q[2][1], init_q[3][1]) - 0.1 * avg_h))
        if y1_s > y0_s + 10:
            col_cd_all = np.median(chroma_dist[y0_s:y1_s, :], axis=0)
            col_L_all = np.median(L_blur[y0_s:y1_s, :], axis=0)
            best_side, best_span = None, 0
            for side_dir in (1, -1):
                x0_s = int(round(0.5 * (init_q[1][0] + init_q[2][0]) if side_dir == 1 else 0.5 * (init_q[0][0] + init_q[3][0])))
                if not (0 <= x0_s < sw):
                    continue
                prev_L, span, misses = float(col_L_all[x0_s]), 0, 0
                for step in range(1, int(round(need_w * 1.15)) + 1):
                    xc = x0_s + side_dir * step
                    if not (0 <= xc < sw):
                        break
                    if col_cd_all[xc] <= cd_tol and col_L_all[xc] >= l_floor and col_L_all[xc] >= prev_L - 18.0:
                        span, misses, prev_L = step, 0, 0.7 * prev_L + 0.3 * float(col_L_all[xc])
                    else:
                        misses += 1
                        if misses >= 4:
                            break
                if span > best_span:
                    best_span, best_side = span, side_dir
            if best_side is not None and best_span >= max(8, int(need_w * 0.35)):
                pairs = ((1, 0), (2, 3)) if best_side == 1 else ((0, 1), (3, 2))
                for idx_t, idx_f in pairs:
                    ev = init_q[idx_t] - init_q[idx_f]
                    init_q[idx_t] += (ev / max(1.0, float(np.hypot(ev[0], ev[1])))) * best_span
                if best_side == 1 and init_q[1][0] >= sw - 2.0 and init_q[2][0] >= sw - 2.0:
                    border_pinned_edges.add(1)
                elif best_side == -1 and init_q[0][0] <= 1.0 and init_q[3][0] <= 1.0:
                    border_pinned_edges.add(3)
                init_q[:, 0] = np.clip(init_q[:, 0], 0, sw - 1)
                init_q[:, 1] = np.clip(init_q[:, 1], 0, sh - 1)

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
    for k in range(4):
        l_prev = fitted_lines[(k - 1) % 4]
        l_curr = fitted_lines[k]
        pt = _intersect_lines(l_prev, l_curr) if (l_prev is not None and l_curr is not None) else None
        if pt is None or np.linalg.norm(pt - init_q[k]) > band * 3.0:
            pt = init_q[k]
        refined.append(pt)

    q_out = order_quad(np.array(refined, dtype=np.float32) / scale)
    pad_x, pad_y = w * 0.01, h * 0.01
    q_out[:, 0] = np.clip(q_out[:, 0], -pad_x, w - 1 + pad_x)
    q_out[:, 1] = np.clip(q_out[:, 1], -pad_y, h - 1 + pad_y)
    return q_out, round(ratio, 3)


def estimate_text_line_skew(warped: np.ndarray) -> tuple[float, int]:
    """在拉平后的正视图上通过缩略图黑帽 + 横向闭运算提取文本行连通域，估计中位数倾角（度）。

    返回 `(theta_deg, valid_line_count)`：
    - `theta_deg > 0` 表示文本行从左到右略微向下倾斜，对应 `cv2.getRotationMatrix2D(..., theta_deg, 1.0)` 可将其旋平。
    """
    if warped is None or not warped.size:
        return 0.0, 0
    h, w = warped.shape[:2]
    scale = min(1.0, 700.0 / max(h, w))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(warped, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    k_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    _, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_line = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    lines = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_line)

    # 屏蔽外周 4% 边缘，避免纸张边框或桌面边缘线干扰
    mx, my = max(4, int(sw * 0.04)), max(4, int(sh * 0.04))
    lines[:my, :] = 0
    lines[-my:, :] = 0
    lines[:, :mx] = 0
    lines[:, -mx:] = 0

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

    if len(angles) < DESKEW_MIN_LINES or sum(weights) < sw:
        return 0.0, len(angles)

    order = np.argsort(angles)
    sa = np.asarray(angles, dtype=np.float64)[order]
    sw_arr = np.asarray(weights, dtype=np.float64)[order]
    cum = np.cumsum(sw_arr)
    med = float(sa[np.searchsorted(cum, cum[-1] * 0.5)])
    med = max(-DESKEW_MAX_DEG, min(DESKEW_MAX_DEG, med))
    return round(med, 3), len(angles)


def resize_for_ocr(warped: np.ndarray, max_long_edge: int = OCR_MAX_LONG_EDGE) -> tuple[np.ndarray, float]:
    """将正视图按长边 `1280` 档位友好比例等比缩放以送入整页 OCR。"""
    ph, pw = warped.shape[:2]
    scale = min(1.0, float(max_long_edge) / max(1, pw, ph))
    if scale >= 1.0:
        return warped, 1.0
    ow, oh = max(16, round(pw * scale)), max(16, round(ph * scale))
    return cv2.resize(warped, (ow, oh), interpolation=cv2.INTER_AREA), scale


def rectify_paper(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """将检测到的试卷四边形透视拉平为标准正视图，并执行文本行微倾角精校（同步合成到 Homography）。

    返回: `(warped_bgr, homography_page_to_cam, page_quad_in_cam, page_w, page_h)`
    其中 `homography_page_to_cam` 始终满足:
    `project(point_on_warped_page, homography_page_to_cam) -> point_on_original_camera_image`
    """
    q, _ = detect_paper_quad(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    top_w = float(np.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]))
    bot_w = float(np.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1]))
    left_h = float(np.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]))
    right_h = float(np.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1]))
    avg_w = max(320.0, (top_w + bot_w) * 0.5)
    avg_h = max(320.0, (left_h + right_h) * 0.5)

    # 竖版试卷统一到接近 A4 比例（NORM_W=1400, 高度限制在 [1750, 2150] 避免过度拉伸）
    if avg_w > avg_h * 1.15:
        dst_w = NORM_H
        dst_h = max(1100, min(1600, round(NORM_H * (avg_h / avg_w))))
    else:
        dst_w = NORM_W
        dst_h = max(MIN_PORTRAIT_H, min(MAX_PORTRAIT_H, round(NORM_W * (avg_h / avg_w))))

    src_page = np.array([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]], dtype=np.float32)
    h_page_to_cam = cv2.getPerspectiveTransform(src_page, q).astype(np.float64)
    h_cam_to_page = cv2.getPerspectiveTransform(q, src_page).astype(np.float64)
    warped = cv2.warpPerspective(image, h_cam_to_page, (dst_w, dst_h), borderValue=(255, 255, 255))

    # 二次精校：文本行微倾角检测与 Homography 同步合成
    theta, n_lines = estimate_text_line_skew(warped)
    if n_lines >= DESKEW_MIN_LINES and DESKEW_MIN_DEG <= abs(theta) <= DESKEW_MAX_DEG:
        cx, cy = dst_w * 0.5, dst_h * 0.5
        r_2x3 = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
        m_deskew = np.vstack([r_2x3, [0.0, 0.0, 1.0]]).astype(np.float64)
        m_deskew_inv = np.linalg.inv(m_deskew)
        h_cam_to_page = m_deskew @ h_cam_to_page
        h_page_to_cam = h_page_to_cam @ m_deskew_inv
        warped = cv2.warpPerspective(image, h_cam_to_page, (dst_w, dst_h), borderValue=(255, 255, 255))

    return warped, h_page_to_cam, q, dst_w, dst_h
