"""自动稳帧、累计场景变化与去重；线上和录制回放共享此状态机。"""
from collections import deque
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    version: str = "placement-v2"
    stable_seconds: float = 0.50
    fast_stable_seconds: float = 0.32
    fast_motion_threshold: float = 0.85
    motion_threshold: float = 2.5
    change_ratio: float = 0.045
    change_delta: float = 18.0
    min_sharpness: float = 25.0
    rearm_seconds: float = 0.18
    retry_seconds: float = 2.0

    @classmethod
    def from_settings(cls, settings):
        return cls(
            stable_seconds=settings.auto_stable_seconds,
            fast_stable_seconds=min(settings.auto_stable_seconds, settings.auto_fast_stable_seconds),
            change_ratio=settings.auto_change_ratio,
            min_sharpness=settings.auto_min_sharpness,
        )


def _small_bgr_and_gray(frame):
    if frame is None or not frame.size:
        raise ValueError("没有有效相机帧")
    h, w = frame.shape[:2]
    scale = min(1, 320 / max(h, w))
    small = cv2.resize(frame, (max(8, round(w * scale)), max(8, round(h * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return small, gray


def small_gray(frame):
    return _small_bgr_and_gray(frame)[1]


def _blur3(gray):
    return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)


def _blur_diff(blur_a, blur_b):
    if blur_b is None or blur_a.shape != blur_b.shape:
        return None
    diff = blur_a - blur_b
    # 降采样一倍估计整体曝光偏移中位数，与全量计算误差 <1e-4 且耗时减半。
    med = float(np.median(diff[::2, ::2]))
    return np.abs(diff - med)


def difference(a, b):
    if b is None or a.shape != b.shape:
        return None
    # 降低传感器噪声/一像素边缘变化，抵消整体曝光偏移，不抹掉局部纸面变化。
    return _blur_diff(_blur3(a), _blur3(b))


def _analyze_paper_and_hand(small, gray):
    """自适应相对亮度纸面检测 + 轻量 YCrCb/HSV 手部离场检测（320px 缩略图 < 1ms）。"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = gray > 145
    is_color = small.ndim == 3
    if is_color:
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        if 0 < otsu_t < 145:
            fg_mask = gray > otsu_t
            bg_mask = ~fg_mask
            if np.any(fg_mask) and np.any(bg_mask):
                fg_mean = float(gray[fg_mask].mean())
                bg_mean = float(gray[bg_mask].mean())
                if fg_mean - bg_mean >= 15.0 and fg_mean >= bg_mean * 1.15:
                    bright = bright | ((gray > max(92.0, float(otsu_t))) & (s_ch <= 48))
    elif 0 < otsu_t < 145:
        fg_mask = gray > otsu_t
        bg_mask = ~fg_mask
        if np.any(fg_mask) and np.any(bg_mask):
            fg_mean = float(gray[fg_mask].mean())
            bg_mean = float(gray[bg_mask].mean())
            if fg_mean - bg_mean >= 15.0 and fg_mean >= bg_mean * 1.15:
                bright = bright | (gray > max(92.0, float(otsu_t)))

    n_p, lbls_p, stats_p, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    if n_p <= 1:
        return 0.0, False
    best_lbl = 1 + int(np.argmax(stats_p[1:, cv2.CC_STAT_AREA]))
    best_area = int(stats_p[best_lbl, cv2.CC_STAT_AREA])
    paper_ratio = float(best_area / gray.size)

    hand_present = False
    if paper_ratio > 0.18 and is_color:
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        # 避开暖色灯光下白纸自身的低饱和度偏暖区域（Cr~132, S~35）
        skin = (cr >= 137) & (cr <= 175) & (cb >= 77) & (cb <= 125) & (s_ch >= 60) & (v_ch >= 50)
        min_hand_area = max(140, int(gray.size * 0.0025))
        if int(np.count_nonzero(skin)) >= min_hand_area:
            pm = (lbls_p == best_lbl).astype(np.uint8)
            cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull_mask = np.zeros_like(pm)
            if cnts:
                cv2.fillConvexPoly(hull_mask, cv2.convexHull(cnts[0]), 1)
            outside_hull = hull_mask == 0
            outside_cnt = int(np.count_nonzero(outside_hull))
            desk_skin_ratio = (
                float(np.count_nonzero(skin & outside_hull)) / outside_cnt
                if outside_cnt > 0
                else 0.0
            )
            # 若纸外桌面本身大面积呈暖木色（>35%），仅统计压入纸面凸包内部的手部肤色连通域；
            # 否则在纸面外接框（+4px）内统计，并按连通域饱和度中位数过滤高饱和橙黄背景物件（如橙色椅背 p50_S>195）。
            if desk_skin_ratio > 0.35:
                cand_skin = skin & (hull_mask > 0)
            else:
                px, py, pw, ph = stats_p[best_lbl, :4]
                x0, y0 = max(0, int(px) - 4), max(0, int(py) - 4)
                x1, y1 = min(gray.shape[1], int(px + pw) + 4), min(gray.shape[0], int(py + ph) + 4)
                in_box = np.zeros_like(pm, dtype=bool)
                in_box[y0:y1, x0:x1] = True
                cand_skin = skin & in_box
            n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(cand_skin.astype(np.uint8))
            for idx_s in range(1, n_s):
                if int(st_s[idx_s, cv2.CC_STAT_AREA]) < min_hand_area:
                    continue
                if float(np.median(s_ch[lbl_s == idx_s])) <= 190.0:
                    hand_present = True
                    break
    return paper_ratio, hand_present


class Stability:
    def __init__(self, config=None):
        self.config = config or DetectionConfig()
        self.reset()

    def reset(self):
        self.state = "idle"
        self.previous = None
        self._prev_blur = None
        self.reference = None
        self._ref_blur = None
        self.settling_at = None
        self.fast_settling_at = None
        self.settle_reference = None
        self._settle_blur = None
        self.moving_at = None
        self.absent_at = None
        self.force_cycle = False
        self.retry_at = 0.0
        self.blocked_reason = ""
        self.frames = deque(maxlen=3)

    def lock(self, frame):
        self.reference = small_gray(frame)
        self._ref_blur = _blur3(self.reference)
        self.state = "locked"
        self.settling_at = self.fast_settling_at = self.moving_at = self.absent_at = None
        self.force_cycle = False
        self.frames.clear()

    def reject(self, reason, now):
        self.state = "rejected"
        self.blocked_reason = reason
        self.retry_at = now + self.config.retry_seconds
        self.settling_at = self.fast_settling_at = None
        self.frames.clear()

    def update(self, frame, now):
        c = self.config
        small, gray = _small_bgr_and_gray(frame)
        gray_blur = _blur3(gray)
        prev_blur = self._prev_blur if self._prev_blur is not None else (_blur3(self.previous) if self.previous is not None else None)
        diff = _blur_diff(gray_blur, prev_blur)
        motion = float(diff.mean()) if diff is not None else 100.0
        raw_motion = float(cv2.absdiff(gray, self.previous).mean()) if self.previous is not None and gray.shape == self.previous.shape else 100.0
        self.previous = gray
        self._prev_blur = gray_blur
        ref_blur = self._ref_blur if self._ref_blur is not None else (_blur3(self.reference) if self.reference is not None else None)
        change = _blur_diff(gray_blur, ref_blur)
        changed = float((change > c.change_delta).mean()) if change is not None else 1.0
        h, w = gray.shape
        center = gray[h // 8: h * 7 // 8, w // 8: w * 7 // 8]
        sharpness = float(cv2.Laplacian(center, cv2.CV_64F).var())
        paper_ratio, hand_present = _analyze_paper_and_hand(small, gray)
        paper = paper_ratio > 0.18
        textured = sharpness >= c.min_sharpness
        captured, progress, reason = None, 0.0, "waiting_paper"

        if self.state == "rejected":
            if changed >= c.change_ratio or now >= self.retry_at:
                self.state = "idle"
                self.force_cycle = True  # 前次候选未成功抓拍，允许同帧重新匹配
            else:
                reason = self.blocked_reason

        if self.state in ("locked", "captured"):
            self.state = "locked"
            reason = "already_captured"
            self.absent_at = (now if self.absent_at is None else self.absent_at) if not paper else None
            departed = self.absent_at is not None and now - self.absent_at >= c.rearm_seconds
            # reference=None 兼容启动前手工设置的锁定状态；正常使用累计变化判据。
            altered = changed >= c.change_ratio if self.reference is not None else raw_motion > 12
            self.moving_at = (now if self.moving_at is None else self.moving_at) if altered else None
            moved = self.moving_at is not None and now - self.moving_at >= c.rearm_seconds
            if departed or moved:
                self.force_cycle = departed
                self.state = "idle"
                self.settling_at = self.fast_settling_at = None
                self.frames.clear()
                reason = "scene_changed"

        if self.state not in ("locked", "rejected"):
            if not paper:
                reason = "waiting_paper"
                self.settling_at = self.fast_settling_at = None
                self.frames.clear()
                self.state = "idle"
                # 短暂离开后再出现相同试卷，也算新一次放置。
                if self.reference is not None:
                    self.absent_at = now if self.absent_at is None else self.absent_at
                    if now - self.absent_at >= c.rearm_seconds:
                        self.force_cycle = True
            elif hand_present:
                reason = "hand_present"
                self.settling_at = self.fast_settling_at = None
                self.frames.clear()
                self.state = "idle"
            elif motion >= c.motion_threshold:
                reason = "moving"
                self.settling_at = self.fast_settling_at = None
                self.frames.clear()
                self.state = "idle"
            elif not textured:
                reason = "blurry"
                self.settling_at = self.fast_settling_at = None
                self.frames.clear()
                self.state = "idle"
            else:
                if self.settling_at is None:
                    self.settling_at = now
                    self.settle_reference = gray
                    self._settle_blur = gray_blur
                settle_blur = self._settle_blur if self._settle_blur is not None else (_blur3(self.settle_reference) if self.settle_reference is not None else None)
                drift = _blur_diff(gray_blur, settle_blur)
                drifting = drift is not None and float((drift > 8).mean()) >= c.change_ratio
                if drifting:
                    self.settling_at, self.settle_reference, self._settle_blur = now, gray, gray_blur
                    self.fast_settling_at = None
                    self.frames.clear()
                elif motion < c.fast_motion_threshold:
                    if self.fast_settling_at is None:
                        self.fast_settling_at = now
                else:
                    self.fast_settling_at = None
                self.state = "settling"
                reason = "moving" if drifting else "settling"
                self.frames.append((sharpness, frame))
                fast_sec = max(1e-3, min(c.stable_seconds, c.fast_stable_seconds))
                p_normal = (now - self.settling_at) / c.stable_seconds
                p_fast = ((now - self.fast_settling_at) / fast_sec) if self.fast_settling_at is not None else 0.0
                progress = min(1.0, max(p_normal, p_fast))
                if progress >= 1:
                    if self.reference is not None and changed < c.change_ratio and not self.force_cycle:
                        self.state, reason = "locked", "already_captured"
                    else:
                        captured = max(self.frames, key=lambda item: item[0])[1].copy()
                        self.lock(captured)
                        self.state, reason = "captured", "candidate"
        return {
            "stability": self.state, "reason": reason, "progress": round(progress, 3),
            "motion_score": round(motion, 2), "scene_change_ratio": round(changed, 4),
            "sharpness": round(sharpness, 2), "paper_ratio": round(paper_ratio, 3),
            "hand_present": hand_present, "detector_version": c.version,
        }, captured

    def parameters(self):
        return asdict(self.config)
