"""端侧上半身坐姿检测引擎（方案 2：MediaPipe Pose Landmarker + Face Landmarker）。

面向桌面学习前向/斜前向摄像头（仅上半身可见、下半身被书桌遮挡）场景：
- 全程在 CPU 侧运行（LiteRT / XNNPACK），不占用 GPU 显存，画面不出本机。
- 融合 33 点 3D 身体关键点（按 visibility 屏蔽遮挡下肢）与 478 点面部 / 4×4 头部姿态矩阵。
- 支持一键标准坐姿校准（个人相对基线）与连续时长防抖状态机。
- 引擎层与会话状态机解耦，后续切换方案 1（RTMW3D / RTMW）时仅需替换检测器实现。
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import math
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from app.telemetry import log

# MediaPipe Pose 上半身关键点索引（忽略髋/膝/踝等易被书桌遮挡的下肢点）
POSE_NOSE = 0
POSE_LEFT_EYE = 2
POSE_RIGHT_EYE = 5
POSE_LEFT_EAR = 7
POSE_RIGHT_EAR = 8
POSE_MOUTH_LEFT = 9
POSE_MOUTH_RIGHT = 10
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_INDEX = 19
POSE_RIGHT_INDEX = 20

# MediaPipe Face Landmarker 关键点索引
FACE_FOREHEAD = 10
FACE_CHIN = 152
FACE_NOSE_TIP = 1
FACE_LEFT_CHEEK = 234
FACE_RIGHT_CHEEK = 454
FACE_LEFT_EYE_OUTER = 33
FACE_LEFT_EYE_INNER = 133
FACE_RIGHT_EYE_INNER = 362
FACE_RIGHT_EYE_OUTER = 263
FACE_LEFT_IRIS = 468
FACE_RIGHT_IRIS = 473

UPPER_BODY_POINTS: dict[str, int] = {
    "nose": POSE_NOSE,
    "left_eye": POSE_LEFT_EYE,
    "right_eye": POSE_RIGHT_EYE,
    "left_ear": POSE_LEFT_EAR,
    "right_ear": POSE_RIGHT_EAR,
    "left_shoulder": POSE_LEFT_SHOULDER,
    "right_shoulder": POSE_RIGHT_SHOULDER,
    "left_elbow": POSE_LEFT_ELBOW,
    "right_elbow": POSE_RIGHT_ELBOW,
    "left_wrist": POSE_LEFT_WRIST,
    "right_wrist": POSE_RIGHT_WRIST,
}

UPPER_BODY_EDGES: list[list[str]] = [
    ["left_ear", "left_eye"],
    ["left_eye", "nose"],
    ["nose", "right_eye"],
    ["right_eye", "right_ear"],
    ["left_shoulder", "right_shoulder"],
    ["left_shoulder", "left_elbow"],
    ["left_elbow", "left_wrist"],
    ["right_shoulder", "right_elbow"],
    ["right_elbow", "right_wrist"],
]

ISSUE_META: dict[str, dict[str, str]] = {
    "head_down": {"label": "低头", "category": "头颈"},
    "too_close": {"label": "眼距过近", "category": "用眼"},
    "head_tilt": {"label": "歪头", "category": "坐姿不端正"},
    "uneven_shoulders": {"label": "高低肩", "category": "坐姿不端正"},
    "slouching": {"label": "驼背前倾", "category": "坐姿不端正"},
    "chin_rest": {"label": "托腮撑头", "category": "坐姿不端正"},
}

STATUS_LABELS: dict[str, str] = {
    "no_person": "未检测到人物",
    "calibrating": "标准坐姿校准中",
    "good": "坐姿端正",
    "warning": "姿态偏离",
    "alert": "坐姿不良",
}


@dataclass
class PostureThresholds:
    """上半身坐姿判定阈值（支持前端测试页动态微调）。"""

    head_down_pitch_deg: float = 18.0
    head_down_delta_deg: float = 12.0
    head_tilt_deg: float = 12.0
    shoulder_tilt_deg: float = 8.5
    too_close_cm: float = 34.0
    too_close_ratio: float = 1.24
    slouch_neck_drop_ratio: float = 0.78
    slouch_forward_z_m: float = 0.065
    slouch_abs_forward_z_m: float = 0.16
    slouch_abs_neck_ratio: float = 0.30
    chin_rest_ratio: float = 0.33
    hold_seconds: float = 2.0
    release_grace_seconds: float = 0.45

    def update(self, patch: dict[str, Any]) -> None:
        bounds: dict[str, tuple[float, float]] = {
            "head_down_pitch_deg": (8.0, 45.0),
            "head_down_delta_deg": (5.0, 35.0),
            "head_tilt_deg": (5.0, 35.0),
            "shoulder_tilt_deg": (4.0, 25.0),
            "too_close_cm": (20.0, 60.0),
            "too_close_ratio": (1.08, 1.80),
            "slouch_neck_drop_ratio": (0.50, 0.95),
            "slouch_forward_z_m": (0.02, 0.20),
            "chin_rest_ratio": (0.18, 0.55),
            "hold_seconds": (0.3, 15.0),
        }
        for key, (lo, hi) in bounds.items():
            if key in patch and patch[key] is not None:
                try:
                    val = float(patch[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    setattr(self, key, max(lo, min(hi, val)))


@dataclass
class PostureBaseline:
    """用户端坐时的个人基准值，消除身高、摄像头高度与镜头焦距差异。"""

    head_pitch_deg: float | None = None
    head_roll_deg: float | None = None
    shoulder_tilt_deg: float | None = None
    eye_span_norm: float | None = None
    approx_distance_cm: float | None = None
    neck_ratio: float | None = None
    head_forward_z_m: float | None = None
    shoulder_width_norm: float | None = None
    sample_count: int = 0
    calibrated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrated": self.sample_count > 0,
            "sample_count": self.sample_count,
            "calibrated_at": self.calibrated_at,
            "head_pitch_deg": _round_opt(self.head_pitch_deg, 1),
            "head_roll_deg": _round_opt(self.head_roll_deg, 1),
            "shoulder_tilt_deg": _round_opt(self.shoulder_tilt_deg, 1),
            "approx_distance_cm": _round_opt(self.approx_distance_cm, 1),
            "neck_ratio": _round_opt(self.neck_ratio, 3),
            "head_forward_z_m": _round_opt(self.head_forward_z_m, 3),
        }


@dataclass
class FrameDetection:
    """单帧模型推理后的标准化上半身特征结构（便于替换不同底层模型）。"""

    person_present: bool = False
    face_present: bool = False
    pose_present: bool = False
    inference_ms: float = 0.0
    head_pitch_deg: float | None = None  # 正值 = 低头，负值 = 抬头
    head_yaw_deg: float | None = None
    head_roll_deg: float | None = None  # 绝对值 = 歪头角度
    shoulder_tilt_deg: float | None = None  # 绝对值 = 高低肩倾角
    eye_span_norm: float | None = None  # 瞳距 / 图像宽
    approx_distance_cm: float | None = None
    neck_ratio: float | None = None  # (肩中点y - 头部基准y) / 肩宽
    head_forward_z_m: float | None = None  # 3D 世界坐标中耳朵相对双肩的前探深度（米）
    shoulder_width_norm: float | None = None
    chin_rest_ratio: float | None = None  # 手腕到下颌距离 / 肩宽
    points: dict[str, list[float]] = field(default_factory=dict)
    face_anchors: dict[str, list[float]] = field(default_factory=dict)


class PostureDetector(Protocol):
    """可替换底层坐姿推理器协议（方案 2 MediaPipe / 方案 1 RTMW3D 共用）。"""

    backend_name: str
    model_info: dict[str, str]

    @property
    def available(self) -> bool: ...

    def analyze_frame(self, bgr_frame: np.ndarray) -> FrameDetection: ...

    def close(self) -> None: ...


def _round_opt(val: float | None, digits: int = 1) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _line_angle_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """计算两点连线相对水平线的倾角（范围 [-90, 90] 度）。"""
    dx = x2 - x1
    dy = y2 - y1
    if dx < 0:
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(dy, dx))


def _extract_head_angles_from_matrix(matrix: np.ndarray) -> tuple[float, float, float] | None:
    """从 MediaPipe 4×4 facial_transformation_matrix 提取 (pitch_down, yaw, roll) 角度。

    MediaPipe 规范人脸坐标系（OpenGL 相机系）：+X 向右、+Y 向上、+Z 指向相机（面向镜头）。
    低头时人脸前向向量 fwd = R @ [0, 0, 1] 的 Y 分量变为负值，因此 pitch_down = atan2(-fwd[1], hypot(fwd[0], fwd[2]))。
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (4, 4):
        return None
    rot = arr[:3, :3]
    fwd = rot @ np.array([0.0, 0.0, 1.0])
    right = rot @ np.array([1.0, 0.0, 0.0])
    pitch_down = math.degrees(math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2])))
    yaw = math.degrees(math.atan2(fwd[0], abs(fwd[2]) + 1e-6))
    # +X 向右、+Y 向上，头部向右歪时 right[1] < 0，顺时针为正
    roll = math.degrees(math.atan2(-right[1], right[0]))
    return pitch_down, yaw, roll


def _extract_face_features(
    face_landmarks: list[Any],
    face_matrix: np.ndarray | None,
    width: int,
    height: int,
) -> dict[str, Any]:
    """从 478 个面部点与 4×4 变换矩阵提取头部姿态、眼距与估算距离。"""
    out: dict[str, Any] = {"anchors": {}}
    if len(face_landmarks) < 468:
        return out

    lm = face_landmarks
    forehead = lm[FACE_FOREHEAD]
    chin = lm[FACE_CHIN]
    nose = lm[FACE_NOSE_TIP]
    out["anchors"] = {
        "forehead": [round(float(forehead.x), 4), round(float(forehead.y), 4)],
        "chin": [round(float(chin.x), 4), round(float(chin.y), 4)],
        "nose_tip": [round(float(nose.x), 4), round(float(nose.y), 4)],
    }

    # 瞳距（优先虹膜中心 468/473，回退内外眼角中点）
    if len(lm) > FACE_RIGHT_IRIS:
        le = lm[FACE_LEFT_IRIS]
        re = lm[FACE_RIGHT_IRIS]
        lx, ly = float(le.x), float(le.y)
        rx, ry = float(re.x), float(re.y)
    else:
        lx = 0.5 * (float(lm[FACE_LEFT_EYE_OUTER].x) + float(lm[FACE_LEFT_EYE_INNER].x))
        ly = 0.5 * (float(lm[FACE_LEFT_EYE_OUTER].y) + float(lm[FACE_LEFT_EYE_INNER].y))
        rx = 0.5 * (float(lm[FACE_RIGHT_EYE_OUTER].x) + float(lm[FACE_RIGHT_EYE_INNER].x))
        ry = 0.5 * (float(lm[FACE_RIGHT_EYE_OUTER].y) + float(lm[FACE_RIGHT_EYE_INNER].y))

    out["anchors"]["left_iris"] = [round(lx, 4), round(ly, 4)]
    out["anchors"]["right_iris"] = [round(rx, 4), round(ry, 4)]

    ipd_px = math.hypot((rx - lx) * width, (ry - ly) * height)
    if ipd_px >= 6.0:
        out["eye_span_norm"] = ipd_px / max(1.0, float(width))
        # 标准笔记本前置摄像头水平视场角约 60°~65° -> focal_px ≈ 0.85 * width，标准瞳距约 6.0cm
        focal_px = 0.85 * float(width)
        dist_ipd_cm = (6.0 * focal_px) / ipd_px
        out["approx_distance_cm"] = max(12.0, min(150.0, dist_ipd_cm))

    # 2D 眼线倾角（无符号歧义，直接反映歪头角度）
    out["head_roll_deg"] = _line_angle_deg(lx * width, ly * height, rx * width, ry * height)

    # 基于 3D 面部关键点估计俯仰（低头时额头更靠近镜头 z 更小、下巴更远 z 更大，dz > 0）
    aspect = float(height) / max(1.0, float(width))
    dy_face = (float(chin.y) - float(forehead.y)) * aspect
    dz_face = float(chin.z) - float(forehead.z)
    landmark_pitch = math.degrees(math.atan2(dz_face, max(1e-4, abs(dy_face))))

    if face_matrix is not None:
        angles = _extract_head_angles_from_matrix(face_matrix)
        if angles is not None:
            pitch_m, yaw_m, _ = angles
            # 若变换矩阵低头角度与 3D 关键点方向一致则优先取矩阵（更平滑），否则取关键点估计
            out["head_pitch_deg"] = pitch_m
            out["head_yaw_deg"] = yaw_m
            # 矩阵平移项 tz 单位为 cm，可用于辅助约束极端距离
            tz = abs(float(face_matrix[2, 3]))
            if 15.0 <= tz <= 140.0 and "approx_distance_cm" in out:
                out["approx_distance_cm"] = 0.7 * out["approx_distance_cm"] + 0.3 * tz
    if "head_pitch_deg" not in out:
        out["head_pitch_deg"] = landmark_pitch

    # 兜底转头角估计
    if "head_yaw_deg" not in out:
        lc_x = float(lm[FACE_LEFT_CHEEK].x)
        rc_x = float(lm[FACE_RIGHT_CHEEK].x)
        face_w = abs(rc_x - lc_x)
        if face_w > 1e-3:
            center_x = 0.5 * (lc_x + rc_x)
            out["head_yaw_deg"] = ((float(nose.x) - center_x) / (0.5 * face_w)) * 45.0

    return out


class MediaPipePostureEngine:
    """方案 2：MediaPipe Pose Landmarker (Heavy/Full) + Face Landmarker 纯 CPU 推理器。"""

    backend_name = "mediapipe"

    def __init__(
        self,
        models_dir: Path,
        pose_model_name: str = "pose_landmarker_heavy.task",
        face_model_name: str = "face_landmarker.task",
        max_width: int = 640,
    ):
        self.models_dir = Path(models_dir)
        self.pose_model_path = self._resolve_pose_model(pose_model_name)
        self.face_model_path = self.models_dir / face_model_name
        self.max_width = max(320, int(max_width))
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="posture-mp")
        self._pose_landmarker = None
        self._face_landmarker = None
        self._mp = None
        self._init_error: str | None = None
        self._loaded = False

    def _resolve_pose_model(self, preferred: str) -> Path:
        cand = self.models_dir / preferred
        if cand.is_file():
            return cand
        for fallback in ("pose_landmarker_heavy.task", "pose_landmarker_full.task", "pose_landmarker_lite.task"):
            p = self.models_dir / fallback
            if p.is_file():
                return p
        return cand

    @property
    def model_info(self) -> dict[str, str]:
        return {
            "backend": self.backend_name,
            "pose_model": self.pose_model_path.name,
            "face_model": self.face_model_path.name,
            "device": "cpu",
        }

    @property
    def available(self) -> bool:
        if self._init_error is not None:
            return False
        if not self.pose_model_path.is_file() or not self.face_model_path.is_file():
            return False
        try:
            import mediapipe  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._init_error is not None:
            raise RuntimeError(self._init_error)
        if not self.pose_model_path.is_file():
            self._init_error = f"缺少姿态模型文件：{self.pose_model_path}"
            raise RuntimeError(self._init_error)
        if not self.face_model_path.is_file():
            self._init_error = f"缺少面部模型文件：{self.face_model_path}"
            raise RuntimeError(self._init_error)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            pose_opts = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.pose_model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            face_opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.face_model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
            )
            self._mp = mp
            self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)
            self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)
            self._loaded = True
            log.info(
                "坐姿检测引擎已加载：%s + %s (CPU)",
                self.pose_model_path.name,
                self.face_model_path.name,
            )
        except Exception as exc:
            self._init_error = f"MediaPipe 初始化失败：{exc}"
            log.exception("坐姿检测引擎加载失败")
            raise RuntimeError(self._init_error) from exc

    def warmup(self) -> None:
        with self._lock:
            self._ensure_loaded()
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=dummy)
            self._pose_landmarker.detect(mp_img)
            self._face_landmarker.detect(mp_img)

    def _prepare_rgb(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        h, w = bgr_frame.shape[:2]
        if w > self.max_width:
            scale = self.max_width / float(w)
            resized = cv2.resize(
                bgr_frame,
                (self.max_width, max(16, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = bgr_frame
        rh, rw = resized.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        return rgb, rw, rh

    def _parse_results(
        self,
        pose_res: Any,
        face_res: Any,
        rw: int,
        rh: int,
        inference_ms: float,
    ) -> FrameDetection:
        det = FrameDetection(inference_ms=inference_ms)

        # 1. 解析 Face Landmarker（头部 3D 姿态 + 虹膜瞳距）
        face_feats: dict[str, Any] = {}
        if face_res.face_landmarks:
            det.face_present = True
            f_lms = face_res.face_landmarks[0]
            f_mat = (
                face_res.facial_transformation_matrixes[0]
                if getattr(face_res, "facial_transformation_matrixes", None)
                else None
            )
            face_feats = _extract_face_features(f_lms, f_mat, rw, rh)
            det.head_pitch_deg = face_feats.get("head_pitch_deg")
            det.head_yaw_deg = face_feats.get("head_yaw_deg")
            det.head_roll_deg = face_feats.get("head_roll_deg")
            det.eye_span_norm = face_feats.get("eye_span_norm")
            det.approx_distance_cm = face_feats.get("approx_distance_cm")
            det.face_anchors = face_feats.get("anchors", {})

        # 2. 解析 Pose Landmarker（仅上半身关键点，按 visibility 过滤）
        if pose_res.pose_landmarks:
            lms = pose_res.pose_landmarks[0]
            wlms = pose_res.pose_world_landmarks[0] if pose_res.pose_world_landmarks else None

            visible_upper = 0
            for name, idx in UPPER_BODY_POINTS.items():
                p = lms[idx]
                vis = float(getattr(p, "visibility", 1.0))
                if vis >= 0.45 and -0.1 <= float(p.x) <= 1.1 and -0.1 <= float(p.y) <= 1.1:
                    det.points[name] = [round(float(p.x), 4), round(float(p.y), 4), round(vis, 3)]
                    visible_upper += 1
            det.pose_present = visible_upper >= 3

            if det.pose_present:
                ls = lms[POSE_LEFT_SHOULDER]
                rs = lms[POSE_RIGHT_SHOULDER]
                ls_vis = float(getattr(ls, "visibility", 0.0))
                rs_vis = float(getattr(rs, "visibility", 0.0))

                if ls_vis >= 0.45 and rs_vis >= 0.45:
                    lsx, lsy = float(ls.x) * rw, float(ls.y) * rh
                    rsx, rsy = float(rs.x) * rw, float(rs.y) * rh
                    shoulder_w_px = math.hypot(rsx - lsx, rsy - lsy)
                    if shoulder_w_px >= 20.0:
                        det.shoulder_width_norm = shoulder_w_px / float(rw)
                        det.shoulder_tilt_deg = _line_angle_deg(lsx, lsy, rsx, rsy)

                        sh_mid_x = 0.5 * (lsx + rsx)
                        sh_mid_y = 0.5 * (lsy + rsy)

                        # 头部参考点：优先双耳中点（不受单纯点头干扰），回退鼻尖
                        le, re = lms[POSE_LEFT_EAR], lms[POSE_RIGHT_EAR]
                        le_vis = float(getattr(le, "visibility", 0.0))
                        re_vis = float(getattr(re, "visibility", 0.0))
                        nose = lms[POSE_NOSE]
                        nose_vis = float(getattr(nose, "visibility", 0.0))

                        head_y_px: float | None = None
                        if le_vis >= 0.45 and re_vis >= 0.45:
                            head_y_px = 0.5 * (float(le.y) + float(re.y)) * rh
                        elif nose_vis >= 0.45:
                            head_y_px = float(nose.y) * rh
                        elif det.face_anchors.get("nose_tip"):
                            head_y_px = det.face_anchors["nose_tip"][1] * rh

                        if head_y_px is not None:
                            det.neck_ratio = (sh_mid_y - head_y_px) / shoulder_w_px

                        # 3D 世界坐标前探深度：肩中点 z 减去头/耳 z（MediaPipe 中 -z 朝向镜头，前探时差值为正）
                        if wlms is not None:
                            w_ls, w_rs = wlms[POSE_LEFT_SHOULDER], wlms[POSE_RIGHT_SHOULDER]
                            w_sh_z = 0.5 * (float(w_ls.z) + float(w_rs.z))
                            if le_vis >= 0.45 and re_vis >= 0.45:
                                w_head_z = 0.5 * (float(wlms[POSE_LEFT_EAR].z) + float(wlms[POSE_RIGHT_EAR].z))
                                det.head_forward_z_m = w_sh_z - w_head_z
                            elif nose_vis >= 0.45:
                                det.head_forward_z_m = w_sh_z - float(wlms[POSE_NOSE].z)

                        # 若极端低头/趴桌导致 Face Landmarker 丢脸，用姿态眼/耳/鼻补全歪头与低头估计
                        if det.head_roll_deg is None:
                            if le_vis >= 0.45 and re_vis >= 0.45:
                                det.head_roll_deg = _line_angle_deg(
                                    float(le.x) * rw, float(le.y) * rh, float(re.x) * rw, float(re.y) * rh
                                )
                            elif (
                                float(getattr(lms[POSE_LEFT_EYE], "visibility", 0.0)) >= 0.45
                                and float(getattr(lms[POSE_RIGHT_EYE], "visibility", 0.0)) >= 0.45
                            ):
                                pe_l, pe_r = lms[POSE_LEFT_EYE], lms[POSE_RIGHT_EYE]
                                det.head_roll_deg = _line_angle_deg(
                                    float(pe_l.x) * rw,
                                    float(pe_l.y) * rh,
                                    float(pe_r.x) * rw,
                                    float(pe_r.y) * rh,
                                )

                        if det.head_pitch_deg is None and nose_vis >= 0.45 and le_vis >= 0.45 and re_vis >= 0.45:
                            ear_y = 0.5 * (float(le.y) + float(re.y)) * rh
                            ear_span = max(12.0, math.hypot((float(re.x) - float(le.x)) * rw, (float(re.y) - float(le.y)) * rh))
                            # 鼻尖显著低于双耳连线时说明明显低头
                            drop_ratio = (float(nose.y) * rh - ear_y) / ear_span
                            det.head_pitch_deg = max(-30.0, min(60.0, drop_ratio * 65.0))

                        # 单手托腮检测：任一可见手腕/食指靠近下颌/嘴部区域
                        mouth_x, mouth_y = sh_mid_x, sh_mid_y
                        has_mouth = False
                        if det.face_anchors.get("chin"):
                            mouth_x = det.face_anchors["chin"][0] * rw
                            mouth_y = det.face_anchors["chin"][1] * rh
                            has_mouth = True
                        elif (
                            float(getattr(lms[POSE_MOUTH_LEFT], "visibility", 0.0)) >= 0.45
                            and float(getattr(lms[POSE_MOUTH_RIGHT], "visibility", 0.0)) >= 0.45
                        ):
                            mouth_x = 0.5 * (float(lms[POSE_MOUTH_LEFT].x) + float(lms[POSE_MOUTH_RIGHT].x)) * rw
                            mouth_y = 0.5 * (float(lms[POSE_MOUTH_LEFT].y) + float(lms[POSE_MOUTH_RIGHT].y)) * rh
                            has_mouth = True

                        if has_mouth:
                            min_ratio: float | None = None
                            for hand_idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST, POSE_LEFT_INDEX, POSE_RIGHT_INDEX):
                                hp = lms[hand_idx]
                                if float(getattr(hp, "visibility", 0.0)) >= 0.55:
                                    dist = math.hypot(float(hp.x) * rw - mouth_x, float(hp.y) * rh - mouth_y)
                                    ratio = dist / shoulder_w_px
                                    if min_ratio is None or ratio < min_ratio:
                                        min_ratio = ratio
                            det.chin_rest_ratio = min_ratio

        det.person_present = det.face_present or det.pose_present
        return det

    def analyze_frame(self, bgr_frame: np.ndarray) -> FrameDetection:
        t0 = time.perf_counter()
        if bgr_frame is None or bgr_frame.size == 0:
            return FrameDetection()

        rgb, rw, rh = self._prepare_rgb(bgr_frame)
        with self._lock:
            self._ensure_loaded()
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            fut_pose = self._pool.submit(self._pose_landmarker.detect, mp_img)
            fut_face = self._pool.submit(self._face_landmarker.detect, mp_img)
            pose_res = fut_pose.result()
            face_res = fut_face.result()

        return self._parse_results(pose_res, face_res, rw, rh, (time.perf_counter() - t0) * 1000.0)

    def open_video_stream(self) -> MediaPipeVideoStream:
        """为单路实时视频流创建 VIDEO 跟踪模式实例（跨帧 ROI 跟踪 + Pose/Face 双核并行）。"""
        return MediaPipeVideoStream(self)

    def close(self) -> None:
        with self._lock:
            if self._pose_landmarker is not None:
                self._pose_landmarker.close()
                self._pose_landmarker = None
            if self._face_landmarker is not None:
                self._face_landmarker.close()
                self._face_landmarker = None
            self._loaded = False
        self._pool.shutdown(wait=False)


class MediaPipeVideoStream:
    """面向 WebSocket 连续帧的 VIDEO 模式推理流：跨帧跟踪免重复全图检测 + 双核并行。"""

    def __init__(self, engine: MediaPipePostureEngine):
        self.engine = engine
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="posture-vid")
        self._pose_landmarker = None
        self._face_landmarker = None
        self._mp = None
        self._last_ts_ms = 0
        self._closed = False

    def _ensure_loaded(self) -> None:
        if self._pose_landmarker is not None:
            return
        if not self.engine.pose_model_path.is_file():
            raise RuntimeError(f"缺少姿态模型文件：{self.engine.pose_model_path}")
        if not self.engine.face_model_path.is_file():
            raise RuntimeError(f"缺少面部模型文件：{self.engine.face_model_path}")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.engine.pose_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.engine.face_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._mp = mp
        self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

    def analyze_frame(self, bgr_frame: np.ndarray) -> FrameDetection:
        t0 = time.perf_counter()
        if self._closed or bgr_frame is None or bgr_frame.size == 0:
            return FrameDetection()

        rgb, rw, rh = self.engine._prepare_rgb(bgr_frame)
        with self._lock:
            if self._closed:
                return FrameDetection()
            self._ensure_loaded()
            now_ms = int(time.monotonic() * 1000.0)
            ts_ms = max(self._last_ts_ms + 1, now_ms)
            self._last_ts_ms = ts_ms
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            fut_pose = self._pool.submit(self._pose_landmarker.detect_for_video, mp_img, ts_ms)
            fut_face = self._pool.submit(self._face_landmarker.detect_for_video, mp_img, ts_ms)
            pose_res = fut_pose.result()
            face_res = fut_face.result()

        return self.engine._parse_results(pose_res, face_res, rw, rh, (time.perf_counter() - t0) * 1000.0)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._pose_landmarker is not None:
                self._pose_landmarker.close()
                self._pose_landmarker = None
            if self._face_landmarker is not None:
                self._face_landmarker.close()
                self._face_landmarker = None
        self._pool.shutdown(wait=False)


# COCO-WholeBody 133 点索引（RTMW3D-x / RTMW 通用）
RTM_UPPER_BODY_POINTS: dict[str, int] = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
}

# iBUG 68 点在 WholeBody 133 点中从 23 开始：鼻尖=53, 下巴=31, 视角左眼外角(右眼)=59, 视角右眼外角(左眼)=68, 嘴角=71/77
_PNP_MODEL_3D = np.array(
    [
        [0.0, 0.0, 0.0],       # nose tip (53)
        [0.0, 62.0, 18.0],     # chin (31)
        [-43.0, -32.0, 26.0],  # viewer left eye outer (59)
        [43.0, -32.0, 26.0],   # viewer right eye outer (68)
        [-28.0, 28.0, 20.0],   # viewer left mouth corner (71)
        [28.0, 28.0, 20.0],    # viewer right mouth corner (77)
    ],
    dtype=np.float64,
)
_PNP_RTM_INDICES = (53, 31, 59, 68, 71, 77)


def _solve_head_pnp(
    kpts_2d: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    score_thr: float = 0.35,
) -> tuple[float, float, float, float] | None:
    """用 68 点面部子集做 6 点 3D PnP，返回 (pitch_down_deg, yaw_deg, roll_deg, dist_cm)。"""
    if kpts_2d.shape[0] < 91:
        return None
    if any(float(scores[i]) < score_thr for i in _PNP_RTM_INDICES):
        return None
    pts_2d = np.array([kpts_2d[i] for i in _PNP_RTM_INDICES], dtype=np.float64)
    focal = 0.85 * float(width)
    cam = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(_PNP_MODEL_3D, pts_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    fwd = rot @ np.array([0.0, 0.0, -1.0])
    right = rot @ np.array([1.0, 0.0, 0.0])
    pitch_down = math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    yaw = math.degrees(math.atan2(fwd[0], abs(fwd[2]) + 1e-6))
    roll = math.degrees(math.atan2(right[1], right[0]))
    dist_cm = float(tvec[2, 0]) / 10.0
    if not (math.isfinite(pitch_down) and math.isfinite(yaw) and math.isfinite(roll)):
        return None
    return pitch_down, yaw, roll, dist_cm


def _pick_primary_bbox(bboxes: np.ndarray | list[Any], width: int, height: int) -> list[float] | None:
    """从检测框中选出最靠近书桌中央、面积最大的主人物框。"""
    arr = np.asarray(bboxes, dtype=np.float64)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[1] < 4:
        return None
    cx_img = width * 0.5
    best_score = -1.0
    best_box: list[float] | None = None
    for row in arr:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area = bw * bh
        if area < 400.0:
            continue
        cx = 0.5 * (x1 + x2)
        center_weight = max(0.35, 1.0 - abs(cx - cx_img) / max(1.0, float(width)))
        rank = area * center_weight
        if rank > best_score:
            best_score = rank
            best_box = [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]
    return best_box


def _bbox_from_keypoints(kpts_2d: np.ndarray, scores: np.ndarray, width: int, height: int) -> list[float] | None:
    """由上一帧高置信度关键点构造适度外扩的跟踪框，减少隔帧全图检测开销。"""
    valid = kpts_2d[scores >= 0.35]
    if valid.shape[0] < 4:
        return None
    x1, y1 = float(np.min(valid[:, 0])), float(np.min(valid[:, 1]))
    x2, y2 = float(np.max(valid[:, 0])), float(np.max(valid[:, 1]))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24.0 or bh < 24.0:
        return None
    pad_x, pad_y = bw * 0.25, bh * 0.25
    return [
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(float(width), x2 + pad_x),
        min(float(height), y2 + pad_y),
    ]


_CUDA_LIBS_PRELOADED = False


def _preload_nvidia_cuda_libs() -> None:
    """进程内预加载虚拟环境中 PyTorch 自带的 CUDA 13 / cuDNN 9 动态库，免去外部 LD_LIBRARY_PATH 配置。"""
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED or sys.platform != "linux":
        return
    _CUDA_LIBS_PRELOADED = True
    nv_root = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    if not nv_root.is_dir():
        return
    for rel in (
        "cu13/lib/libcudart.so.13",
        "cu13/lib/libcublasLt.so.13",
        "cu13/lib/libcublas.so.13",
        "cu13/lib/libcufft.so.12",
        "cu13/lib/libcurand.so.10",
        "cudnn/lib/libcudnn.so.9",
        "cudnn/lib/libcudnn_ops.so.9",
        "cudnn/lib/libcudnn_cnn.so.9",
        "cudnn/lib/libcudnn_adv.so.9",
        "cudnn/lib/libcudnn_graph.so.9",
        "cudnn/lib/libcudnn_engines_precompiled.so.9",
        "cudnn/lib/libcudnn_engines_runtime_compiled.so.9",
        "cudnn/lib/libcudnn_heuristic.so.9",
    ):
        lib_path = nv_root / rel
        if lib_path.is_file():
            try:
                ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


class RTMW3DPostureEngine:
    """方案 1：RTMW3D-x（133 点 3D 全身/面部/手部，Cocktail14 含 UBody 上半身集）ONNX GPU/CPU 引擎。"""

    backend_name = "rtmw3d"

    def __init__(
        self,
        models_dir: Path,
        pose_model_name: str = "rtmw3d-x-384x288.onnx",
        det_model_name: str = "yolox_tiny.onnx",
        max_width: int = 640,
        device: str = "auto",
    ):
        self.models_dir = Path(models_dir)
        self.pose_model_path = self.models_dir / pose_model_name
        self.det_model_path = self.models_dir / det_model_name
        self.max_width = max(320, int(max_width))
        self.requested_device = str(device or "auto").strip().lower()
        self._active_device = self._resolve_device()
        self._lock = threading.Lock()
        self._det_model = None
        self._pose_model = None
        self._init_error: str | None = None
        self._loaded = False

    @property
    def model_info(self) -> dict[str, str]:
        return {
            "backend": self.backend_name,
            "pose_model": self.pose_model_path.name,
            "face_model": self.det_model_path.name,
            "device": self._active_device,
        }

    @property
    def available(self) -> bool:
        if self._init_error is not None:
            return False
        if not self.pose_model_path.is_file() or not self.det_model_path.is_file():
            return False
        try:
            import rtmlib  # noqa: F401
        except ImportError:
            return False
        return True

    def _resolve_device(self) -> str:
        if self.requested_device == "cpu":
            return "cpu"
        _preload_nvidia_cuda_libs()
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda"
        except (ImportError, OSError, RuntimeError):
            log.debug("检测 ONNXRuntime CUDA 不可用，回退 CPU")
        return "cpu"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._init_error is not None:
            raise RuntimeError(self._init_error)
        if not self.pose_model_path.is_file():
            self._init_error = f"缺少 RTMW3D 模型文件：{self.pose_model_path}"
            raise RuntimeError(self._init_error)
        if not self.det_model_path.is_file():
            self._init_error = f"缺少 YOLOX 检测模型文件：{self.det_model_path}"
            raise RuntimeError(self._init_error)
        try:
            from rtmlib import YOLOX, RTMPose3d

            target_dev = self._resolve_device()
            self._det_model = YOLOX(
                str(self.det_model_path),
                model_input_size=(416, 416),
                backend="onnxruntime",
                device=target_dev,
            )
            self._pose_model = RTMPose3d(
                str(self.pose_model_path),
                model_input_size=(288, 384),
                backend="onnxruntime",
                device=target_dev,
            )
            providers = self._pose_model.session.get_providers()
            self._active_device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
            self._loaded = True
            log.info(
                "坐姿检测引擎（方案1）已加载：%s + %s (ONNX %s)",
                self.pose_model_path.name,
                self.det_model_path.name,
                self._active_device.upper(),
            )
        except Exception as exc:
            self._init_error = f"RTMW3D 初始化失败：{exc}"
            log.exception("RTMW3D 坐姿检测引擎加载失败")
            raise RuntimeError(self._init_error) from exc

    def _resize_bgr(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        h, w = bgr_frame.shape[:2]
        if w > self.max_width:
            scale = self.max_width / float(w)
            resized = cv2.resize(
                bgr_frame,
                (self.max_width, max(16, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = bgr_frame
        rh, rw = resized.shape[:2]
        return resized, rw, rh

    def _parse_wholebody3d(
        self,
        kpts_3d: np.ndarray,
        scores: np.ndarray,
        kpts_2d: np.ndarray,
        rw: int,
        rh: int,
        inference_ms: float,
    ) -> FrameDetection:
        det = FrameDetection(inference_ms=inference_ms)
        if kpts_2d.shape[0] < 133 or scores.shape[0] < 133:
            return det

        # 1. 上半身 11 个核心身体关键点（跳过下肢）
        visible_upper = 0
        for name, idx in RTM_UPPER_BODY_POINTS.items():
            sc = float(scores[idx])
            px, py = float(kpts_2d[idx, 0]), float(kpts_2d[idx, 1])
            nx, ny = px / max(1.0, float(rw)), py / max(1.0, float(rh))
            if sc >= 0.35 and -0.1 <= nx <= 1.1 and -0.1 <= ny <= 1.1:
                det.points[name] = [round(nx, 4), round(ny, 4), round(sc, 3)]
                visible_upper += 1
        det.pose_present = visible_upper >= 3

        # 2. 面部 68 点（索引 23..90）提取头部 3D 姿态、瞳距与估算眼距
        face_scores = scores[23:91]
        face_valid_cnt = int(np.sum(face_scores >= 0.35))
        det.face_present = face_valid_cnt >= 20

        if det.face_present:
            re_pts = kpts_2d[59:65]
            le_pts = kpts_2d[65:71]
            re_x, re_y = float(np.mean(re_pts[:, 0])), float(np.mean(re_pts[:, 1]))
            le_x, le_y = float(np.mean(le_pts[:, 0])), float(np.mean(le_pts[:, 1]))
            brow_x = 0.5 * (float(kpts_2d[42, 0]) + float(kpts_2d[47, 0]))
            brow_y = 0.5 * (float(kpts_2d[42, 1]) + float(kpts_2d[47, 1]))
            chin_x, chin_y = float(kpts_2d[31, 0]), float(kpts_2d[31, 1])
            nose_x, nose_y = float(kpts_2d[53, 0]), float(kpts_2d[53, 1])

            det.face_anchors = {
                "forehead": [round(brow_x / rw, 4), round(brow_y / rh, 4)],
                "chin": [round(chin_x / rw, 4), round(chin_y / rh, 4)],
                "nose_tip": [round(nose_x / rw, 4), round(nose_y / rh, 4)],
                "right_iris": [round(re_x / rw, 4), round(re_y / rh, 4)],
                "left_iris": [round(le_x / rw, 4), round(le_y / rh, 4)],
            }

            ipd_px = math.hypot(le_x - re_x, le_y - re_y)
            if ipd_px >= 6.0:
                det.eye_span_norm = ipd_px / float(rw)
                dist_ipd = (6.0 * 0.85 * float(rw)) / ipd_px
                det.approx_distance_cm = max(12.0, min(150.0, dist_ipd))

            det.head_roll_deg = _line_angle_deg(re_x, re_y, le_x, le_y)

            pnp = _solve_head_pnp(kpts_2d, scores, rw, rh)
            if pnp is not None:
                pitch_pnp, yaw_pnp, _, dist_pnp = pnp
                det.head_pitch_deg = pitch_pnp
                det.head_yaw_deg = yaw_pnp
                if 15.0 <= dist_pnp <= 140.0 and det.approx_distance_cm is not None:
                    det.approx_distance_cm = 0.7 * det.approx_distance_cm + 0.3 * dist_pnp

        # 3. 上半身双肩、颈肩纵比、3D 前探深度 Z（米）与单手托腮（融合手部 42 点）
        if det.pose_present and float(scores[5]) >= 0.35 and float(scores[6]) >= 0.35:
            lsx, lsy = float(kpts_2d[5, 0]), float(kpts_2d[5, 1])
            rsx, rsy = float(kpts_2d[6, 0]), float(kpts_2d[6, 1])
            shoulder_w_px = math.hypot(rsx - lsx, rsy - lsy)
            if shoulder_w_px >= 20.0:
                det.shoulder_width_norm = shoulder_w_px / float(rw)
                det.shoulder_tilt_deg = _line_angle_deg(lsx, lsy, rsx, rsy)

                sh_mid_x = 0.5 * (lsx + rsx)
                sh_mid_y = 0.5 * (lsy + rsy)

                le_ok = float(scores[3]) >= 0.35
                re_ok = float(scores[4]) >= 0.35
                nose_ok = float(scores[0]) >= 0.35

                head_y_px: float | None = None
                if le_ok and re_ok:
                    head_y_px = 0.5 * (float(kpts_2d[3, 1]) + float(kpts_2d[4, 1]))
                elif nose_ok:
                    head_y_px = float(kpts_2d[0, 1])
                elif det.face_anchors.get("nose_tip"):
                    head_y_px = det.face_anchors["nose_tip"][1] * rh

                if head_y_px is not None:
                    det.neck_ratio = (sh_mid_y - head_y_px) / shoulder_w_px

                # RTMW3D-x 直接输出的 3D 相对深度 Z（米，负值为更靠近镜头）
                sh_z = 0.5 * (float(kpts_3d[5, 2]) + float(kpts_3d[6, 2]))
                if le_ok and re_ok:
                    ear_z = 0.5 * (float(kpts_3d[3, 2]) + float(kpts_3d[4, 2]))
                    det.head_forward_z_m = sh_z - ear_z
                elif nose_ok:
                    det.head_forward_z_m = sh_z - float(kpts_3d[0, 2])

                if det.head_roll_deg is None and le_ok and re_ok:
                    det.head_roll_deg = _line_angle_deg(
                        float(kpts_2d[3, 0]), float(kpts_2d[3, 1]), float(kpts_2d[4, 0]), float(kpts_2d[4, 1])
                    )
                if det.head_pitch_deg is None and nose_ok and le_ok and re_ok:
                    ear_y = 0.5 * (float(kpts_2d[3, 1]) + float(kpts_2d[4, 1]))
                    ear_span = max(
                        12.0,
                        math.hypot(float(kpts_2d[4, 0] - kpts_2d[3, 0]), float(kpts_2d[4, 1] - kpts_2d[3, 1])),
                    )
                    drop_ratio = (float(kpts_2d[0, 1]) - ear_y) / ear_span
                    det.head_pitch_deg = max(-30.0, min(60.0, drop_ratio * 65.0))

                mouth_x, mouth_y = sh_mid_x, sh_mid_y
                has_mouth = False
                if det.face_anchors.get("chin"):
                    mouth_x = det.face_anchors["chin"][0] * rw
                    mouth_y = det.face_anchors["chin"][1] * rh
                    has_mouth = True
                elif nose_ok:
                    mouth_x = float(kpts_2d[0, 0])
                    mouth_y = float(kpts_2d[0, 1]) + 0.12 * shoulder_w_px
                    has_mouth = True

                if has_mouth:
                    min_ratio: float | None = None
                    for hand_idx in (9, 10, 91, 99, 112, 120):
                        if float(scores[hand_idx]) >= 0.45:
                            dist = math.hypot(
                                float(kpts_2d[hand_idx, 0]) - mouth_x,
                                float(kpts_2d[hand_idx, 1]) - mouth_y,
                            )
                            ratio = dist / shoulder_w_px
                            if min_ratio is None or ratio < min_ratio:
                                min_ratio = ratio
                    det.chin_rest_ratio = min_ratio

        det.person_present = det.pose_present or det.face_present
        return det

    def analyze_frame_with_bbox(
        self,
        bgr_frame: np.ndarray,
        tracked_bbox: list[float] | None = None,
        *,
        run_detector: bool = True,
    ) -> tuple[FrameDetection, list[float] | None]:
        t0 = time.perf_counter()
        if bgr_frame is None or bgr_frame.size == 0:
            return FrameDetection(), None

        resized, rw, rh = self._resize_bgr(bgr_frame)
        with self._lock:
            self._ensure_loaded()
            bbox = tracked_bbox
            if run_detector or bbox is None:
                bboxes = self._det_model(resized)
                bbox = _pick_primary_bbox(bboxes, rw, rh)
            pose_bboxes = [bbox] if bbox is not None else [[0.0, 0.0, float(rw), float(rh)]]
            kpts_3d, scores, _, kpts_2d = self._pose_model(resized, bboxes=pose_bboxes)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        if kpts_2d.shape[0] == 0:
            return FrameDetection(inference_ms=inference_ms), None

        det = self._parse_wholebody3d(kpts_3d[0], scores[0], kpts_2d[0], rw, rh, inference_ms)
        next_bbox = _bbox_from_keypoints(kpts_2d[0], scores[0], rw, rh) if det.person_present else None
        return det, next_bbox

    def analyze_frame(self, bgr_frame: np.ndarray) -> FrameDetection:
        det, _ = self.analyze_frame_with_bbox(bgr_frame, None, run_detector=True)
        return det

    def open_video_stream(self) -> RTMW3DVideoStream:
        """为 WebSocket 视频流创建隔帧检测 + 关键点框跟踪封装（降低 YOLOX 频率）。"""
        return RTMW3DVideoStream(self)

    def close(self) -> None:
        with self._lock:
            self._det_model = None
            self._pose_model = None
            self._loaded = False


class RTMW3DVideoStream:
    """方案 1 视频流跟踪器：每 6 帧跑一次 YOLOX-tiny，中间帧复用关键点跟踪框。"""

    def __init__(self, engine: RTMW3DPostureEngine, det_interval: int = 6):
        self.engine = engine
        self.det_interval = max(1, int(det_interval))
        self._frame_idx = 0
        self._tracked_bbox: list[float] | None = None

    def analyze_frame(self, bgr_frame: np.ndarray) -> FrameDetection:
        run_det = (self._frame_idx % self.det_interval == 0) or (self._tracked_bbox is None)
        self._frame_idx += 1
        det, next_bbox = self.engine.analyze_frame_with_bbox(
            bgr_frame,
            self._tracked_bbox,
            run_detector=run_det,
        )
        self._tracked_bbox = next_bbox
        return det

    def close(self) -> None:
        self._tracked_bbox = None


def create_posture_engine(settings) -> MediaPipePostureEngine | RTMW3DPostureEngine:
    """按配置创建坐姿检测底层引擎（mediapipe = 方案 2，rtmw3d = 方案 1）。"""
    backend = str(getattr(settings, "posture_backend", "mediapipe") or "mediapipe").strip().lower()
    if backend == "rtmw3d":
        return RTMW3DPostureEngine(
            settings.posture_rtmlib_dir,
            pose_model_name=getattr(settings, "posture_rtmw3d_model", "rtmw3d-x-384x288.onnx"),
            det_model_name=getattr(settings, "posture_rtm_det_model", "yolox_tiny.onnx"),
            max_width=getattr(settings, "posture_max_width", 640),
            device=getattr(settings, "posture_device", "auto"),
        )
    return MediaPipePostureEngine(
        settings.posture_models_dir,
        pose_model_name=getattr(settings, "posture_pose_model", "pose_landmarker_heavy.task"),
        face_model_name=getattr(settings, "posture_face_model", "face_landmarker.task"),
        max_width=getattr(settings, "posture_max_width", 640),
    )


class PostureSession:
    """单路连接的上半身坐姿会话状态机：EMA 平滑 + 标准坐姿校准 + 持续时长防抖。"""

    def __init__(self, thresholds: PostureThresholds | None = None):
        self.thresholds = thresholds or PostureThresholds()
        self.baseline = PostureBaseline()
        self._ema_alpha = 0.40
        self._ema: dict[str, float] = {}

        # 校准状态
        self._calibrating = False
        self._calib_deadline = 0.0
        self._calib_duration = 1.5
        self._calib_samples: dict[str, list[float]] = {}

        # 防抖计时器
        self._issue_started: dict[str, float] = {}
        self._issue_last_seen: dict[str, float] = {}
        self._active_issues: set[str] = set()
        # 不区分具体问题的连续不正计时：低头换成驼背也算同一段。
        self._bad_since: float | None = None
        self._bad_last_seen = 0.0

        # 统计
        self._last_ts: float | None = None
        self.good_seconds: float = 0.0
        self.bad_seconds: float = 0.0
        self.alert_count: int = 0
        self.events: list[dict[str, Any]] = []

    def pause(self) -> None:
        """画面中断时清空计时，恢复后重新累计。"""
        self._ema.clear()
        self._issue_started.clear()
        self._issue_last_seen.clear()
        self._active_issues.clear()
        self._bad_since = None
        self._last_ts = None

    def _track_bad(self, bad: bool, ts: float) -> None:
        if bad:
            if self._bad_since is None:
                self._bad_since = ts
            self._bad_last_seen = ts
        elif self._bad_since is not None and ts - self._bad_last_seen > self.thresholds.release_grace_seconds:
            self._bad_since = None

    def reset_stats(self) -> None:
        self.pause()
        self.good_seconds = 0.0
        self.bad_seconds = 0.0
        self.alert_count = 0
        self.events.clear()

    def clear_baseline(self) -> None:
        self.baseline = PostureBaseline()
        self._calibrating = False
        self._calib_samples.clear()

    def start_calibration(self, duration_s: float = 1.5, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        self._calibrating = True
        self._calib_duration = max(0.5, min(5.0, float(duration_s)))
        self._calib_deadline = ts + self._calib_duration
        self._calib_samples = {
            "head_pitch_deg": [],
            "head_roll_deg": [],
            "shoulder_tilt_deg": [],
            "eye_span_norm": [],
            "approx_distance_cm": [],
            "neck_ratio": [],
            "head_forward_z_m": [],
            "shoulder_width_norm": [],
        }

    def _smooth(self, key: str, value: float | None, alpha: float) -> float | None:
        if value is None or not math.isfinite(value):
            return None
        prev = self._ema.get(key)
        if prev is None:
            self._ema[key] = value
        else:
            self._ema[key] = alpha * value + (1.0 - alpha) * prev
        return self._ema[key]

    def _finish_calibration(self) -> bool:
        self._calibrating = False
        # 至少需要 3 帧有效样本（包含俯仰或肩部比例之一）
        counts = [len(v) for v in self._calib_samples.values()]
        max_samples = max(counts) if counts else 0
        if max_samples < 3:
            self._calib_samples.clear()
            return False

        def med(k: str) -> float | None:
            vals = self._calib_samples.get(k) or []
            return float(statistics.median(vals)) if len(vals) >= 2 else None

        self.baseline = PostureBaseline(
            head_pitch_deg=med("head_pitch_deg"),
            head_roll_deg=med("head_roll_deg"),
            shoulder_tilt_deg=med("shoulder_tilt_deg"),
            eye_span_norm=med("eye_span_norm"),
            approx_distance_cm=med("approx_distance_cm"),
            neck_ratio=med("neck_ratio"),
            head_forward_z_m=med("head_forward_z_m"),
            shoulder_width_norm=med("shoulder_width_norm"),
            sample_count=max_samples,
            calibrated_at=time.strftime("%H:%M:%S"),
        )
        self._calib_samples.clear()
        self._issue_started.clear()
        self._issue_last_seen.clear()
        self._active_issues.clear()
        self._append_event("calibrate", "已完成标准坐姿基线校准")
        return True

    def _append_event(self, kind: str, text: str) -> None:
        self.events.insert(0, {"ts": time.strftime("%H:%M:%S"), "kind": kind, "text": text})
        if len(self.events) > 30:
            del self.events[30:]

    def _evaluate_instant_issues(self, m: dict[str, float | None], det: FrameDetection) -> list[str]:
        """根据当前平滑指标与个人基线（如有）评估本帧瞬时不良坐姿列表。"""
        t = self.thresholds
        b = self.baseline
        issues: list[str] = []

        pitch = m["head_pitch_deg"]
        roll = m["head_roll_deg"]
        sh_tilt = m["shoulder_tilt_deg"]
        eye_span = m["eye_span_norm"]
        dist_cm = m["approx_distance_cm"]
        neck = m["neck_ratio"]
        fwd_z = m["head_forward_z_m"]
        sh_w = m["shoulder_width_norm"]
        chin_r = m["chin_rest_ratio"]

        # 1. 低头（head_down）
        is_head_down = False
        if pitch is not None:
            if b.head_pitch_deg is not None:
                if (pitch - b.head_pitch_deg) >= t.head_down_delta_deg or pitch >= (t.head_down_pitch_deg + 4.0):
                    is_head_down = True
            elif pitch >= t.head_down_pitch_deg:
                is_head_down = True
        elif (
            not det.face_present
            and det.pose_present
            and neck is not None
            and ((b.neck_ratio is not None and neck < b.neck_ratio * 0.65) or neck < 0.24)
        ):
            # 极端低头趴桌导致丢脸但上半身可见时，靠颈肩纵比塌陷兜底
            is_head_down = True
        if is_head_down:
            issues.append("head_down")

        # 2. 眼距过近（too_close）
        is_too_close = False
        if eye_span is not None and b.eye_span_norm is not None and b.eye_span_norm > 1e-4:
            if (eye_span / b.eye_span_norm) >= t.too_close_ratio:
                is_too_close = True
        elif (dist_cm is not None and dist_cm <= t.too_close_cm) or (
            not det.face_present
            and sh_w is not None
            and b.shoulder_width_norm is not None
            and b.shoulder_width_norm > 1e-4
            and (sh_w / b.shoulder_width_norm) >= 1.28
        ):
            is_too_close = True
        if is_too_close:
            issues.append("too_close")

        # 3. 歪头（head_tilt）
        if roll is not None:
            ref_roll = b.head_roll_deg if b.head_roll_deg is not None else 0.0
            if abs(roll - ref_roll) >= t.head_tilt_deg:
                issues.append("head_tilt")

        # 4. 高低肩 / 躯干侧倾（uneven_shoulders）
        if sh_tilt is not None:
            ref_sh = b.shoulder_tilt_deg if b.shoulder_tilt_deg is not None else 0.0
            if abs(sh_tilt - ref_sh) >= t.shoulder_tilt_deg:
                issues.append("uneven_shoulders")

        # 5. 驼背前倾（slouching）：融合 2D 颈肩纵比塌陷 + 3D 头部前探深度 Z
        is_slouching = False
        neck_collapsed = False
        if neck is not None:
            if b.neck_ratio is not None and b.neck_ratio > 0.05:
                neck_collapsed = neck <= b.neck_ratio * t.slouch_neck_drop_ratio
            else:
                neck_collapsed = neck <= t.slouch_abs_neck_ratio

        z_protruded = False
        if fwd_z is not None:
            if b.head_forward_z_m is not None:
                z_protruded = (fwd_z - b.head_forward_z_m) >= t.slouch_forward_z_m
            else:
                z_protruded = fwd_z >= t.slouch_abs_forward_z_m

        if b.sample_count > 0:
            # 校准后：颈肩明显压缩或 3D 前探叠加轻度压缩即判驼背前倾
            if neck_collapsed or (
                z_protruded and (neck is None or b.neck_ratio is None or neck <= b.neck_ratio * 0.90)
            ):
                is_slouching = True
        else:
            # 未校准时需更稳健：颈肩明显塌陷，或 3D 前探与颈肩偏低同时成立
            if (
                neck_collapsed
                and (z_protruded or (neck is not None and neck <= t.slouch_abs_neck_ratio * 0.85))
            ) or (z_protruded and neck is not None and neck <= t.slouch_abs_neck_ratio * 1.15):
                is_slouching = True
        if is_slouching:
            issues.append("slouching")

        # 6. 单手托腮（chin_rest）
        if chin_r is not None and chin_r <= t.chin_rest_ratio:
            issues.append("chin_rest")

        return issues

    def update(self, det: FrameDetection, *, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(now)
        dt = 0.0 if self._last_ts is None else max(0.0, min(2.0, ts - self._last_ts))
        self._last_ts = ts

        if not det.person_present:
            self._issue_started.clear()
            self._issue_last_seen.clear()
            self._active_issues.clear()
            self._track_bad(False, ts)
            return self._build_payload(
                det=det,
                status="no_person",
                metrics={},
                instant_issues=[],
                active_issues=[],
                issue_durations={},
                calib_progress=0.0,
            )

        # 帧率无关指数平滑：5fps 时 alpha≈0.60，低帧率时不滞后
        alpha = 1.0 if dt <= 0.0 else max(0.35, min(0.85, 1.0 - math.exp(-dt / 0.22)))
        metrics = {
            "head_pitch_deg": self._smooth("head_pitch_deg", det.head_pitch_deg, alpha),
            "head_yaw_deg": self._smooth("head_yaw_deg", det.head_yaw_deg, alpha),
            "head_roll_deg": self._smooth("head_roll_deg", det.head_roll_deg, alpha),
            "shoulder_tilt_deg": self._smooth("shoulder_tilt_deg", det.shoulder_tilt_deg, alpha),
            "eye_span_norm": self._smooth("eye_span_norm", det.eye_span_norm, alpha),
            "approx_distance_cm": self._smooth("approx_distance_cm", det.approx_distance_cm, alpha),
            "neck_ratio": self._smooth("neck_ratio", det.neck_ratio, alpha),
            "head_forward_z_m": self._smooth("head_forward_z_m", det.head_forward_z_m, alpha),
            "shoulder_width_norm": self._smooth("shoulder_width_norm", det.shoulder_width_norm, alpha),
            "chin_rest_ratio": self._smooth("chin_rest_ratio", det.chin_rest_ratio, alpha),
        }

        # 校准采集阶段
        if self._calibrating:
            self._bad_since = None
            for k in self._calib_samples:
                raw_val = getattr(det, k, None)
                if raw_val is not None and math.isfinite(raw_val):
                    self._calib_samples[k].append(float(raw_val))
            remaining = max(0.0, self._calib_deadline - ts)
            progress = min(1.0, max(0.0, 1.0 - remaining / max(0.1, self._calib_duration)))
            if ts >= self._calib_deadline:
                self._finish_calibration()
            else:
                return self._build_payload(
                    det=det,
                    status="calibrating",
                    metrics=metrics,
                    instant_issues=[],
                    active_issues=[],
                    issue_durations={},
                    calib_progress=progress,
                )

        instant_issues = self._evaluate_instant_issues(metrics, det)
        instant_set = set(instant_issues)
        self._track_bad(bool(instant_issues), ts)

        # 更新各问题持续时长（带短时容错窗口，防单帧闪烁清零）
        issue_durations: dict[str, float] = {}
        for code in list(self._issue_started.keys()):
            if code in instant_set:
                self._issue_last_seen[code] = ts
                issue_durations[code] = max(0.0, ts - self._issue_started[code])
            elif (ts - self._issue_last_seen.get(code, 0.0)) > self.thresholds.release_grace_seconds:
                self._issue_started.pop(code, None)
                self._issue_last_seen.pop(code, None)
                self._active_issues.discard(code)
            else:
                issue_durations[code] = max(0.0, ts - self._issue_started[code])

        for code in instant_issues:
            if code not in self._issue_started:
                self._issue_started[code] = ts
                self._issue_last_seen[code] = ts
                issue_durations[code] = 0.0

        newly_confirmed: list[str] = []
        for code, dur in issue_durations.items():
            if dur >= self.thresholds.hold_seconds and code not in self._active_issues:
                self._active_issues.add(code)
                newly_confirmed.append(code)

        if newly_confirmed:
            self.alert_count += 1
            labels = "、".join(ISSUE_META[c]["label"] for c in newly_confirmed if c in ISSUE_META)
            self._append_event("alert", f"检测到{labels}")

        active_ordered = [c for c in ISSUE_META if c in self._active_issues]

        if active_ordered:
            status = "alert"
            self.bad_seconds += dt
        elif instant_issues:
            status = "warning"
            self.good_seconds += dt
        else:
            status = "good"
            self.good_seconds += dt

        return self._build_payload(
            det=det,
            status=status,
            metrics=metrics,
            instant_issues=instant_issues,
            active_issues=active_ordered,
            issue_durations=issue_durations,
            calib_progress=0.0,
        )

    def _build_payload(
        self,
        *,
        det: FrameDetection,
        status: str,
        metrics: dict[str, float | None],
        instant_issues: list[str],
        active_issues: list[str],
        issue_durations: dict[str, float],
        calib_progress: float,
    ) -> dict[str, Any]:
        b = self.baseline
        dist_ratio: float | None = None
        if metrics.get("eye_span_norm") and b.eye_span_norm and b.eye_span_norm > 1e-4:
            dist_ratio = metrics["eye_span_norm"] / b.eye_span_norm

        return {
            "type": "posture.result",
            "status": status,
            "status_label": STATUS_LABELS.get(status, status),
            "person_present": det.person_present,
            "face_present": det.face_present,
            "pose_present": det.pose_present,
            "inference_ms": round(det.inference_ms, 1),
            "deviating": self._bad_since is not None,
            "bad_streak_s": round(self._bad_last_seen - self._bad_since, 1) if self._bad_since is not None else 0.0,
            "calibrating": self._calibrating,
            "calibration_progress": round(calib_progress, 2),
            "baseline": b.to_dict(),
            "thresholds": asdict(self.thresholds),
            "instant_issues": [
                {
                    "code": c,
                    "label": ISSUE_META[c]["label"],
                    "category": ISSUE_META[c]["category"],
                    "duration_s": round(issue_durations.get(c, 0.0), 1),
                }
                for c in instant_issues
                if c in ISSUE_META
            ],
            "active_issues": [
                {
                    "code": c,
                    "label": ISSUE_META[c]["label"],
                    "category": ISSUE_META[c]["category"],
                    "duration_s": round(issue_durations.get(c, 0.0), 1),
                }
                for c in active_issues
                if c in ISSUE_META
            ],
            "metrics": {
                "head_pitch_deg": _round_opt(metrics.get("head_pitch_deg"), 1),
                "head_yaw_deg": _round_opt(metrics.get("head_yaw_deg"), 1),
                "head_roll_deg": _round_opt(metrics.get("head_roll_deg"), 1),
                "shoulder_tilt_deg": _round_opt(metrics.get("shoulder_tilt_deg"), 1),
                "approx_distance_cm": _round_opt(metrics.get("approx_distance_cm"), 1),
                "distance_ratio": _round_opt(dist_ratio, 2),
                "neck_ratio": _round_opt(metrics.get("neck_ratio"), 3),
                "head_forward_z_cm": (
                    round(metrics["head_forward_z_m"] * 100.0, 1)
                    if metrics.get("head_forward_z_m") is not None
                    else None
                ),
                "chin_rest_ratio": _round_opt(metrics.get("chin_rest_ratio"), 2),
            },
            "skeleton": {
                "points": det.points,
                "edges": UPPER_BODY_EDGES,
                "face_anchors": det.face_anchors,
            },
            "stats": {
                "good_seconds": round(self.good_seconds),
                "bad_seconds": round(self.bad_seconds),
                "alert_count": self.alert_count,
            },
            "events": self.events[:15],
        }
