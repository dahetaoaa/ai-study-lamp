"""Legacy image transforms used only for diagnostic A/B comparisons, not production OCR."""

import cv2
import numpy as np


def enhance_contrast_paper(img: np.ndarray) -> np.ndarray:
    """光照归一化 + 纸面底噪漂白：仅用于 Spotting OCR 输入，避免阴影梯度和浅色纸纹干扰。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg_f = np.maximum(bg.astype(np.float32), 32.0)
    norm = np.clip((gray.astype(np.float32) / bg_f) * 255.0, 0, 255).astype(np.uint8)
    lut = np.clip((np.arange(256, dtype=np.float32) - 35.0) * (255.0 / (226.0 - 35.0)), 0, 255).astype(np.uint8)
    clean = cv2.LUT(norm, lut)
    return cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)


def find_blank_split_y(img: np.ndarray) -> int:
    """在页面中部 [0.41*h, 0.59*h] 区间寻找墨迹最稀疏的行间空白带作为上下分块切缝。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 16)
    x_l, x_r = int(w * 0.03), int(w * 0.97)
    row_ink = (bw[:, x_l:x_r] > 0).sum(axis=1).astype(np.float32)
    row_smooth = cv2.GaussianBlur(row_ink.reshape(-1, 1), (1, 15), 0).flatten()

    lo = max(40, int(h * 0.41))
    hi = min(h - 40, int(h * 0.59))
    if hi <= lo:
        return h // 2
    sub = row_smooth[lo:hi]
    min_v = float(sub.min())
    cand = np.where(sub <= min_v + max(2.0, w * 0.002))[0]
    if len(cand) > 0:
        breaks = np.where(np.diff(cand) > 3)[0]
        segs = np.split(cand, breaks + 1)
        best_seg = max(segs, key=lambda s: (len(s), -abs((s.mean() + lo) - h * 0.5)))
        return int(round(lo + best_seg.mean()))
    return int(lo + np.argmin(sub))
