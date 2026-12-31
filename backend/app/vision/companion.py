"""端侧桌面陪伴监测：在座/专注/停笔/离座纯本地视觉状态机 + 本地手机检测与先提醒孩子机制。

严格隐私约束：所有相机帧仅在本机内存（OpenCV / 本地 ONNX / 本机回环 127.0.0.1 HWR VLM）处理，
绝不向任何非本机回环地址上传监控画面。
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np

from app.telemetry import log
from app.vision.stability import _analyze_paper_and_hand, _blur3, _blur_diff, _small_bgr_and_gray

PRIVACY_NOTE = "端侧本地识别 · 画面不出设备"
DEFAULT_PHONE_VOICE_REMINDER = "小宇，先专心把这几道题写完，写完再看手机吧？"
DEFAULT_PHONE_TIMELINE_TEXT = "检测到桌上有手机，已先语音提醒孩子"
DEFAULT_PHONE_ALERT_MESSAGE = "检测到桌上有手机 · 已先语音提醒小宇"
MUTED_PHONE_ALERT_MESSAGE = "检测到桌上有手机"
MUTED_PHONE_TIMELINE_TEXT = "检测到桌上有手机（静音提醒）"

COCO_CELL_PHONE_CLASS_ID = 67
LOCAL_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

STATUS_LABELS: dict[str, str] = {
    "studying": "专注学习中",
    "idle_pen": "停笔思考中",
    "phone_detected": "检测到手机",
    "posture_alert": "坐姿不良",
    "away": "暂时离座",
    "no_camera": "未接入摄像头",
    "paused": "陪伴监测已暂停",
}

POSTURE_VOICE_PRIORITY: tuple[str, ...] = (
    "too_close",
    "head_down",
    "slouching",
    "head_tilt",
    "uneven_shoulders",
    "chin_rest",
)

POSTURE_VOICE_REMINDERS: dict[str, str] = {
    "too_close": "小宇，眼睛离书本太近啦，稍微坐直抬起头保护眼睛哦。",
    "head_down": "小宇，头低得有点久啦，抬抬头挺直背再继续写吧。",
    "slouching": "小宇，背有点弯啦，挺直腰背坐端正会更舒服哦。",
    "head_tilt": "小宇，头歪着看容易累，把头摆正再看题吧。",
    "uneven_shoulders": "小宇，肩膀有点歪啦，双肩放平坐端正哦。",
    "chin_rest": "小宇，别用手托着下巴啦，坐直专心写吧。",
}


def build_posture_reminder(issues: list[dict[str, Any]]) -> tuple[str, str]:
    """根据当前确认的坐姿问题列表生成简洁标签和温和语音提醒词。"""
    codes = [str(it.get("code", "")) for it in issues if isinstance(it, dict)]
    labels = [str(it.get("label", "")) for it in issues if isinstance(it, dict) and it.get("label")]
    short_label = " · ".join(labels[:2]) if labels else "坐姿不良"
    for code in POSTURE_VOICE_PRIORITY:
        if code in codes and code in POSTURE_VOICE_REMINDERS:
            return short_label, POSTURE_VOICE_REMINDERS[code]
    return short_label, "小宇，注意坐姿哦，腰背挺直保护眼睛。"

PHONE_VLM_PROMPT = (
    "判断桌面监控画面中是否出现智能手机（如放在桌面上或拿在手里的手机屏幕或机身）。"
    "注意：普通试卷、书本、笔记本、笔、尺子、橡皮、计算器或台灯底座都不是手机；不确定时判为false。"
    '严格只输出JSON：{"phone":false} 或 {"phone":true}。'
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")
_PHONE_KV_RE = re.compile(
    r'["\']?(?:phone|has_phone|phone_present)["\']?\s*:\s*(true|false|1|0|["\']true["\']|["\']false["\'])',
    re.IGNORECASE,
)


def is_strictly_local_url(url: str | None) -> bool:
    """校验模型服务地址是否严格为本机回环地址，防止桌面监控帧发往公网或局域网外部。"""
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in LOCAL_LOOPBACK_HOSTS


def _coerce_phone_flag(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().strip("\"'").lower()
        if norm in ("true", "yes", "1", "是", "有"):
            return True
        if norm in ("false", "no", "0", "否", "无", ""):
            return False
    return None


def parse_phone_vlm_response(content: str | None) -> bool:
    """稳健解析本地小模型返回的手机二分类 JSON（兼容 think 标签、Markdown 代码块与残缺文本）。"""
    if not content or not isinstance(content, str):
        return False
    cleaned = _THINK_BLOCK_RE.sub("", content).strip()
    if not cleaned:
        return False

    fenced = _CODE_FENCE_RE.search(cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()

    candidates = [cleaned]
    obj_match = _JSON_OBJ_RE.search(cleaned)
    if obj_match and obj_match.group(0) != cleaned:
        candidates.append(obj_match.group(0))

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            for key in ("phone", "has_phone", "phone_present"):
                if key in parsed:
                    coerced = _coerce_phone_flag(parsed[key])
                    if coerced is not None:
                        return coerced
            return False
        coerced = _coerce_phone_flag(parsed)
        if coerced is not None:
            return coerced

    kv_match = _PHONE_KV_RE.search(cleaned)
    if kv_match:
        coerced = _coerce_phone_flag(kv_match.group(1))
        if coerced is not None:
            return coerced

    lowered = cleaned.lower()
    if any(neg in lowered for neg in ("没有手机", "无手机", "未见手机", "未检测到手机", "no phone", "false")):
        return False
    if any(pos in lowered for pos in ("检测到手机", "有手机", "看到手机")) or re.fullmatch(
        r"\s*(?:true|yes)\s*", lowered
    ):
        return True
    return False


def encode_phone_thumbnail(frame: np.ndarray, *, max_width: int = 448, quality: int = 70) -> bytes:
    """将原始帧缩放为低延迟本地检测缩略图（默认最大边 448px，JPEG quality 70）。"""
    if frame is None or not frame.size:
        raise ValueError("无效的相机帧")
    h, w = frame.shape[:2]
    scale = min(1.0, float(max_width) / max(1, max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            frame,
            (max(8, round(w * scale)), max(8, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("缩略图编码失败")
    return encoded.tobytes()


def resolve_initial_backend(settings) -> str:
    pref = str(getattr(settings, "phone_detector_backend", "auto") or "auto").strip().lower()
    onnx_path = getattr(settings, "phone_detector_onnx", None)
    if pref in ("onnx", "auto") and onnx_path and Path(onnx_path).is_file():
        return "onnx"
    if pref in ("local_vlm", "auto") and is_strictly_local_url(getattr(settings, "hwr_base_url", "")):
        return "local_vlm"
    return "heuristic"


def default_companion_state(settings) -> dict[str, Any]:
    enabled = bool(getattr(settings, "companion_enabled", True))
    voice_enabled = bool(getattr(settings, "companion_voice_enabled", True))
    status = "studying" if enabled else "paused"
    return {
        "enabled": enabled,
        "voice_enabled": voice_enabled,
        "status": status,
        "status_label": STATUS_LABELS[status],
        "seated_seconds": 0,
        "focused_seconds": 0,
        "idle_seconds": 0,
        "away_seconds": 0,
        "phone_present": False,
        "phone_streak": 0,
        "phone_alert_count": 0,
        "posture_active": False,
        "posture_status": "off",
        "posture_label": "",
        "posture_level": "off",  # off | deviating 偏离 | persistent 连续不正达到时限
        "posture_issues": [],
        "posture_alert_count": 0,
        "posture_distance_cm": None,
        "posture_pitch_deg": None,
        "posture_calibrated": False,
        "last_alert_text": "",
        "last_alert_at": None,
        "detector_backend": resolve_initial_backend(settings),
        "privacy_note": PRIVACY_NOTE,
    }


def _is_voice_idle(voice) -> bool:
    """仅在语音通道空闲（未播报、未流式对话、学生未正在说话）时播报温和提醒，绝不粗暴打断正常讲题。"""
    if voice is None:
        return False
    if getattr(voice, "is_playing", False) is True:
        return False
    task = getattr(voice, "task", None)
    if isinstance(task, asyncio.Future) and not task.done():
        return False
    chat_lock = getattr(voice, "chat_lock", None)
    if isinstance(chat_lock, asyncio.Lock) and chat_lock.locked():
        return False
    inputs = getattr(voice, "inputs", None)
    if isinstance(inputs, (set, list, tuple)):
        if any(getattr(inp, "speaking", False) is True for inp in inputs):
            return False
    return True


def _parse_yolo_onnx_phone(pred: np.ndarray, conf_threshold: float = 0.35) -> bool:
    """解析 YOLOv8/YOLO11/YOLOv5 ONNX 输出张量，检测 COCO cell phone (class 67)。"""
    arr = np.asarray(pred)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return False

    # 端到端 NMS 输出格式: (N, 6) -> [x1, y1, x2, y2, score, class_id]
    if arr.shape[1] == 6:
        cls_mask = np.round(arr[:, 5]).astype(np.int32) == COCO_CELL_PHONE_CLASS_ID
        return bool(np.any(arr[cls_mask, 4] >= conf_threshold))
    if arr.shape[0] == 6 and arr.shape[1] > 6:
        cls_mask = np.round(arr[5, :]).astype(np.int32) == COCO_CELL_PHONE_CLASS_ID
        return bool(np.any(arr[4, cls_mask] >= conf_threshold))

    # YOLOv8/v11 原始输出: (84, N)，标准 COCO 80 类为 4 + 80 = 84
    if arr.shape[0] == 84 and arr.shape[1] != 84:
        scores = arr[4 + COCO_CELL_PHONE_CLASS_ID, :]
        return bool(float(np.max(scores)) >= conf_threshold)
    if arr.shape[0] == 85 and arr.shape[1] != 85:
        scores = arr[4, :] * arr[5 + COCO_CELL_PHONE_CLASS_ID, :]
        return bool(float(np.max(scores)) >= conf_threshold)

    # 转置后 (N, 84) 或 YOLOv5 (N, 85)
    if arr.shape[1] == 84:
        scores = arr[:, 4 + COCO_CELL_PHONE_CLASS_ID]
        return bool(float(np.max(scores)) >= conf_threshold)
    if arr.shape[1] >= 85 and 5 + COCO_CELL_PHONE_CLASS_ID < arr.shape[1]:
        scores = arr[:, 4] * arr[:, 5 + COCO_CELL_PHONE_CLASS_ID]
        return bool(float(np.max(scores)) >= conf_threshold)
    return False


class CompanionMonitor:
    """非阻塞端侧桌面陪伴监测器：在座/专注计时 + 异步本地手机检测 + 语音温和提醒。"""

    def __init__(
        self,
        settings,
        session=None,
        clients=None,
        voice=None,
        *,
        is_hwr_busy=None,
    ):
        self.settings = settings
        self.session = session
        self.clients = clients
        self.voice = voice
        self.is_hwr_busy = is_hwr_busy

        self.enabled: bool = bool(getattr(settings, "companion_enabled", True))
        self.voice_enabled: bool = bool(getattr(settings, "companion_voice_enabled", True))
        self.check_interval_s: float = float(getattr(settings, "companion_check_interval_s", 2.0))
        self.phone_confirm_hits: int = max(1, int(getattr(settings, "companion_phone_confirm_hits", 2)))
        self.alert_cooldown_s: float = max(0.0, float(getattr(settings, "companion_alert_cooldown_s", 30.0)))
        self.posture_alert_cooldown_s: float = max(
            0.0, float(getattr(settings, "companion_posture_cooldown_s", 25.0))
        )
        self.away_threshold_s: float = max(1.0, float(getattr(settings, "companion_away_seconds", 45.0)))
        self.idle_threshold_s: float = max(1.0, float(getattr(settings, "companion_idle_seconds", 180.0)))
        self.backend_pref: str = str(getattr(settings, "phone_detector_backend", "auto") or "auto").strip().lower()
        onnx_cfg = getattr(settings, "phone_detector_onnx", None)
        self.onnx_path: Path | None = Path(onnx_cfg) if onnx_cfg else None

        self._ort_session = None
        self._ort_failed = False
        self._check_task: asyncio.Task | None = None
        self._local_http: httpx.AsyncClient | None = None
        self._state_lock = threading.RLock()
        self._generation: int = 0
        self.reset()

    def reset(self):
        with self._state_lock:
            self._posture_source: object | None = None
            self._posture_source_seen: float = 0.0
            self._generation += 1
            self.status: str = "studying" if self.enabled else "paused"
            self._base_desk_status: str = "studying"
            self.seated_seconds: float = 0.0
            self.focused_seconds: float = 0.0
            self.idle_seconds: float = 0.0
            self.away_seconds: float = 0.0
            self.phone_present: bool = False
            self.phone_streak: int = 0
            self._phone_from_detector: bool = False
            self.phone_alert_count: int = 0
            self.posture_active: bool = False
            self.posture_status: str = "off"
            self.posture_label: str = ""
            self.posture_level: str = "off"
            self.posture_issues: list[dict[str, str]] = []
            self.posture_alert_count: int = 0
            self.posture_distance_cm: float | None = None
            self.posture_pitch_deg: float | None = None
            self.posture_calibrated: bool = False
            self.last_alert_at: str | None = None
            self.last_alert_text: str = ""
            self.detector_backend: str = resolve_initial_backend(self.settings)

            self._last_observe_at: float | None = None
            self._idle_since: float | None = None
            self._away_since: float | None = None
            self._last_check_at: float | None = None
            self._last_vlm_query_at: float | None = None
            self._last_alert_mono: float | None = None
            self._last_posture_alert_mono: float | None = None
            self._manual_phone_until: float = 0.0
            self._vlm_backoff_until: float = 0.0
            self._prev_blur: np.ndarray | None = None
            self._last_checked_gray: np.ndarray | None = None

    def set_voice(self, voice):
        self.voice = voice

    def set_config(self, *, enabled: bool | None = None, voice_enabled: bool | None = None) -> dict[str, Any]:
        with self._state_lock:
            if enabled is not None:
                was_enabled = self.enabled
                self.enabled = bool(enabled)
                if self.enabled != was_enabled:
                    self._generation += 1
                if not self.enabled:
                    self.status = "paused"
                    self.phone_present = False
                    self.phone_streak = 0
                    self._phone_from_detector = False
                    self._manual_phone_until = 0.0
                    self._idle_since = None
                    self._away_since = None
                    self.idle_seconds = 0.0
                    self.away_seconds = 0.0
                elif not was_enabled:
                    self.status = self._base_desk_status or "studying"
                    self._last_observe_at = None
            if voice_enabled is not None:
                self.voice_enabled = bool(voice_enabled)
            return self.state_payload()

    def state_payload(self) -> dict[str, Any]:
        with self._state_lock:
            status = "paused" if not self.enabled else self.status
            if status == "posture_alert" and self.posture_label:
                status_label = self.posture_label
            else:
                status_label = STATUS_LABELS.get(status, "专注学习中")
            return {
                "enabled": self.enabled,
                "voice_enabled": self.voice_enabled,
                "status": status,
                "status_label": status_label,
                "seated_seconds": int(round(self.seated_seconds)),
                "focused_seconds": int(round(self.focused_seconds)),
                "idle_seconds": int(round(self.idle_seconds)),
                "away_seconds": int(round(self.away_seconds)),
                "phone_present": self.phone_present,
                "phone_streak": self.phone_streak,
                "phone_alert_count": self.phone_alert_count,
                "posture_active": self.posture_active,
                "posture_status": self.posture_status,
                "posture_label": self.posture_label,
                "posture_level": self.posture_level,
                "posture_issues": list(self.posture_issues),
                "posture_alert_count": self.posture_alert_count,
                "posture_distance_cm": self.posture_distance_cm,
                "posture_pitch_deg": self.posture_pitch_deg,
                "posture_calibrated": self.posture_calibrated,
                "last_alert_text": self.last_alert_text,
                "last_alert_at": self.last_alert_at,
                "detector_backend": self.detector_backend,
                "privacy_note": PRIVACY_NOTE,
            }

    def _compute_frame_signals(self, frame: np.ndarray) -> tuple[float, bool, float]:
        small, gray = _small_bgr_and_gray(frame)
        gray_blur = _blur3(gray)
        with self._state_lock:
            generation, prev_blur = self._generation, self._prev_blur
        diff = _blur_diff(gray_blur, prev_blur)
        motion_score = float(diff.mean()) if diff is not None else 0.0
        with self._state_lock:
            if generation == self._generation:
                self._prev_blur = gray_blur
        paper_ratio, hand_present = _analyze_paper_and_hand(small, gray)
        return paper_ratio, hand_present, motion_score

    def observe(
        self,
        frame: np.ndarray | None = None,
        detection_state: dict[str, Any] | None = None,
        *,
        now: float | None = None,
        camera_available: bool = True,
    ) -> dict[str, Any]:
        """利用实时帧与已有检测指标更新在座/专注/停笔/离座状态（纯本地轻量计算，不阻塞主循环）。"""
        ts = perf_counter() if now is None else float(now)
        reason = (detection_state or {}).get("reason")
        has_state_signals = isinstance(detection_state, dict) and (
            "paper_ratio" in detection_state
            or "hand_present" in detection_state
            or "motion_score" in detection_state
        )
        has_frame = frame is not None and getattr(frame, "size", 0) > 0

        with self._state_lock:
            generation = self._generation
        # 耗时图像特征计算放在锁外执行，避免阻塞事件循环上的配置切换或人工触发接口。
        computed_signals: tuple[float, bool, float] | None = None
        if (
            self.enabled
            and camera_available
            and reason not in ("no_camera", "camera_stalled")
            and (has_frame or has_state_signals)
            and not has_state_signals
        ):
            computed_signals = self._compute_frame_signals(frame)

        with self._state_lock:
            if generation != self._generation:
                return self.state_payload()
            is_first = self._last_observe_at is None
            dt = 0.0 if is_first else max(0.0, ts - self._last_observe_at)
            self._last_observe_at = ts

            if not self.enabled:
                self.status = "paused"
                self._idle_since = None
                self._away_since = None
                self.idle_seconds = 0.0
                self.away_seconds = 0.0
                self.phone_present = False
                self.phone_streak = 0
                self._phone_from_detector = False
                self._manual_phone_until = 0.0
                return self.state_payload()

            if (
                not camera_available
                or reason in ("no_camera", "camera_stalled")
                or (not has_frame and not has_state_signals)
            ):
                if self.status != "no_camera":
                    self._generation += 1
                self.status = "no_camera"
                self.phone_present = False
                self.phone_streak = 0
                self._phone_from_detector = False
                self._manual_phone_until = 0.0
                self._last_observe_at = None
                self._idle_since = None
                self._away_since = None
                self.idle_seconds = 0.0
                self.away_seconds = 0.0
                return self.state_payload()

            if has_state_signals:
                paper_ratio = float(detection_state.get("paper_ratio", 0.0))
                hand_present = bool(detection_state.get("hand_present", False))
                motion_score = float(detection_state.get("motion_score", 0.0))
            else:
                paper_ratio, hand_present, motion_score = computed_signals or (0.0, False, 0.0)

            paper_present = paper_ratio > 0.18
            # Stability 首帧无前帧差分时会给出 motion_score=100.0，过滤首帧初始化哨兵值。
            active_motion = motion_score >= 1.2 and not (is_first and motion_score >= 99.0)

            if hand_present or active_motion:
                self._idle_since = None
                self._away_since = None
                self.idle_seconds = 0.0
                self.away_seconds = 0.0
                self._base_desk_status = "studying"
            elif paper_present:
                self._away_since = None
                self.away_seconds = 0.0
                if self._idle_since is None:
                    self._idle_since = ts
                self.idle_seconds = max(0.0, ts - self._idle_since)
                if self.idle_seconds >= self.idle_threshold_s:
                    self._base_desk_status = "idle_pen"
                else:
                    self._base_desk_status = "studying"
            else:
                self._idle_since = None
                self.idle_seconds = 0.0
                if self._away_since is None:
                    self._away_since = ts
                self.away_seconds = max(0.0, ts - self._away_since)
                if self.away_seconds >= self.away_threshold_s:
                    self._base_desk_status = "away"
                else:
                    self._base_desk_status = "studying"

            if self._manual_phone_until > 0 and ts >= self._manual_phone_until:
                self._manual_phone_until = 0.0
                if not self._phone_from_detector:
                    self.phone_present = False
                    self.phone_streak = 0

            if self.phone_present:
                self.status = "phone_detected"
            elif self.posture_active and self.posture_status == "alert":
                self.status = "posture_alert"
            else:
                self.status = self._base_desk_status

            if self.status != "away":
                self.seated_seconds += dt
            if self.status == "studying":
                self.focused_seconds += dt

            return self.state_payload()

    def _run_onnx_phone(self, frame: np.ndarray) -> bool | None:
        if self._ort_failed or not self.onnx_path or not self.onnx_path.is_file():
            return None
        try:
            if self._ort_session is None:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
            inp = self._ort_session.get_inputs()[0]
            shape = inp.shape
            ih = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 640
            iw = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 640

            h, w = frame.shape[:2]
            scale = min(iw / max(1, w), ih / max(1, h))
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
            top = (ih - nh) // 2
            left = (iw - nw) // 2
            canvas[top : top + nh, left : left + nw] = resized
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
            outputs = self._ort_session.run(None, {inp.name: blob[None, ...]})
            return _parse_yolo_onnx_phone(outputs[0])
        except Exception:  # noqa: BLE001 — 本地可选ONNX损坏或格式不兼容时平滑回退本地VLM
            log.exception("本地手机检测 ONNX 推理失败，回退本地 VLM")
            self._ort_failed = True
            self._ort_session = None
            return None

    def _should_query_vlm(self, frame: np.ndarray, ts: float) -> bool:
        """快速 OpenCV 预筛：若已处于离座静止且画面无变化，直接跳过 VLM 推理节省算力。"""
        with self._state_lock:
            generation = self._generation
        _, gray = _small_bgr_and_gray(frame)
        with self._state_lock:
            if generation != self._generation:
                return False
            if self.phone_present or self.phone_streak > 0 or self._last_checked_gray is None:
                self._last_checked_gray = gray
                return True
            if gray.shape != self._last_checked_gray.shape:
                self._last_checked_gray = gray
                return True
            mean_diff = float(cv2.absdiff(gray, self._last_checked_gray).mean())
            if mean_diff >= 0.8:
                self._last_checked_gray = gray
                return True
            if self.status == "away":
                return False
            if self._last_vlm_query_at is None or (ts - self._last_vlm_query_at) >= 6.0:
                self._last_checked_gray = gray
                return True
            return False

    async def _detect_phone_local_vlm(self, frame: np.ndarray, ts: float) -> tuple[bool, str, bool]:
        """调用本机回环 Qwen3.5-2B 进行轻量缩略图手机判别；返回值：(detected, backend, skipped)。"""
        if self.clients is None:
            return False, "heuristic", False
        hwr_url = getattr(self.settings, "hwr_base_url", "")
        if not is_strictly_local_url(hwr_url):
            log.warning("拒绝向非本机回环地址发送桌面监控帧：%s", hwr_url)
            return False, "heuristic", False
        if self.is_hwr_busy and self.is_hwr_busy():
            return False, "local_vlm", True
        if ts < self._vlm_backoff_until:
            return False, "heuristic", True

        should_query = await asyncio.to_thread(self._should_query_vlm, frame, ts)
        if not should_query:
            return False, "local_vlm", False

        jpeg = await asyncio.to_thread(encode_phone_thumbnail, frame, max_width=448, quality=70)
        b64 = base64.b64encode(jpeg).decode("ascii")
        payload = {
            "model": getattr(self.settings, "hwr_model", "Qwen3.5-2B"),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PHONE_VLM_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 32,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False,
        }
        headers = self.clients.headers(True) if hasattr(self.clients, "headers") else {}
        slots = getattr(self.clients, "hwr_slots", None)
        endpoint = hwr_url.rstrip("/") + "/chat/completions"

        if self._local_http is None:
            # Dedicated transport: environment HTTP(S)_PROXY and redirects must
            # never carry monitoring frames outside the loopback interface.
            self._local_http = httpx.AsyncClient(trust_env=False, follow_redirects=False)
        try:
            if slots is not None:
                async with slots:
                    async with asyncio.timeout(3.5):
                        resp = await self._local_http.post(
                            endpoint,
                            headers=headers,
                            json=payload,
                            timeout=3.5,
                        )
            else:
                async with asyncio.timeout(3.5):
                    resp = await self._local_http.post(
                        endpoint,
                        headers=headers,
                        json=payload,
                        timeout=3.5,
                    )
            resp.raise_for_status()
            data = resp.json()
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            self._last_vlm_query_at = ts
            if hasattr(self.clients, "health") and isinstance(self.clients.health, dict):
                self.clients.health["hwr_vllm"] = True
            return parse_phone_vlm_response(content), "local_vlm", False
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError):
            self._vlm_backoff_until = ts + 8.0
            return False, "heuristic", True

    async def evaluate_phone_frame(
        self,
        frame: np.ndarray,
        *,
        now: float | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        """对单帧执行端侧手机检测，并按连续命中阈值与冷却窗口更新状态与语音提醒。"""
        ts = perf_counter() if now is None else float(now)
        if generation is None:
            generation = self._generation
        if not self.enabled or frame is None or getattr(frame, "size", 0) == 0:
            return self.state_payload()

        pref = self.backend_pref
        if pref in ("onnx", "auto") and self.onnx_path and self.onnx_path.is_file() and not self._ort_failed:
            onnx_res = await asyncio.to_thread(self._run_onnx_phone, frame)
            if generation is not None and generation != self._generation:
                return self.state_payload()
            if onnx_res is not None:
                return await self.record_phone_observation(onnx_res, backend="onnx", now=ts)

        if pref in ("local_vlm", "auto"):
            detected, backend, skipped = await self._detect_phone_local_vlm(frame, ts)
            if generation is not None and generation != self._generation:
                return self.state_payload()
            if skipped:
                with self._state_lock:
                    self.detector_backend = backend
                return self.state_payload()
            return await self.record_phone_observation(detected, backend=backend, now=ts)

        if generation is not None and generation != self._generation:
            return self.state_payload()
        return await self.record_phone_observation(False, backend="heuristic", now=ts)

    async def record_phone_observation(
        self,
        detected: bool,
        *,
        backend: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """记录一次手机检测布尔结果；连续命中达标且过冷却期才真正触发提醒，防止单帧误报。"""
        ts = perf_counter() if now is None else float(now)
        fire_alert = False
        emit_state_payload: dict[str, Any] | None = None

        with self._state_lock:
            if backend:
                self.detector_backend = backend
            if not self.enabled:
                return self.state_payload()

            if detected:
                self.phone_streak += 1
                if self.phone_streak >= self.phone_confirm_hits:
                    was_present = self.phone_present
                    self.phone_present = True
                    self._phone_from_detector = True
                    self.status = "phone_detected"
                    cooldown_elapsed = (
                        self._last_alert_mono is None
                        or (ts - self._last_alert_mono) >= self.alert_cooldown_s
                    )
                    if cooldown_elapsed:
                        fire_alert = True
                    elif not was_present:
                        emit_state_payload = self.state_payload()
            else:
                self.phone_streak = 0
                self._phone_from_detector = False
                if ts >= self._manual_phone_until:
                    was_present = self.phone_present
                    self._manual_phone_until = 0.0
                    self.phone_present = False
                    if self.status == "phone_detected":
                        self.status = self._base_desk_status
                    if was_present:
                        emit_state_payload = self.state_payload()

        if fire_alert:
            await self._fire_phone_alert(now=ts, source="detector")
        elif emit_state_payload is not None and self.session is not None:
            self.session.data["companion"] = emit_state_payload
            await self.session.emit({"type": "companion.state", **emit_state_payload})

        return self.state_payload()

    async def trigger_phone_alert(
        self,
        *,
        source: str = "manual",
        respect_cooldown: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """显式触发一次手机提醒（用于演示兜底或联调测试，跳过连续帧等待，完整走状态/时间线/TTS）。"""
        ts = perf_counter() if now is None else float(now)
        with self._state_lock:
            if not self.enabled:
                self.enabled = True
            self.phone_streak = max(self.phone_streak, self.phone_confirm_hits)
            self.phone_present = True
            self._phone_from_detector = False
            self.status = "phone_detected"
            self._manual_phone_until = ts + 8.0

            cooldown_ok = (
                not respect_cooldown
                or self._last_alert_mono is None
                or (ts - self._last_alert_mono) >= self.alert_cooldown_s
            )
            payload = self.state_payload()

        if cooldown_ok:
            await self._fire_phone_alert(now=ts, source=source)
        elif self.session is not None:
            self.session.data["companion"] = payload
            await self.session.emit({"type": "companion.state", **payload})
        return self.state_payload()

    async def _fire_phone_alert(self, *, now: float, source: str = "detector"):
        generation = self._generation
        will_speak = bool(self.voice_enabled and _is_voice_idle(self.voice))
        if will_speak:
            try:
                will_speak = await self.voice.speak_text(DEFAULT_PHONE_VOICE_REMINDER, reason="companion_phone") is not False
            except Exception:  # noqa: BLE001
                will_speak = False
                log.exception("手机提醒语音播报失败")
        with self._state_lock:
            if generation != self._generation or not self.enabled:
                return
            self.phone_alert_count += 1
            self._last_alert_mono = now
            wall_ts = time.strftime("%H:%M:%S")
            self.last_alert_at = wall_ts

            message = DEFAULT_PHONE_ALERT_MESSAGE if will_speak else MUTED_PHONE_ALERT_MESSAGE
            timeline_text = DEFAULT_PHONE_TIMELINE_TEXT if will_speak else MUTED_PHONE_TIMELINE_TEXT
            self.last_alert_text = message
            count_val = self.phone_alert_count
            voice_on = self.voice_enabled
            payload = self.state_payload()

        if self.session is not None:
            self.session.data["companion"] = payload
            await self.session.emit(
                {
                    "type": "companion.alert",
                    "kind": "phone",
                    "source": source,
                    "message": message,
                    "spoken_text": DEFAULT_PHONE_VOICE_REMINDER if voice_on else "",
                    "voice_triggered": will_speak,
                    "count": count_val,
                    "ts": wall_ts,
                }
            )
            await self.session.timeline("alert", timeline_text)
            await self.session.emit({"type": "companion.state", **payload})

    def claim_posture_source(self, source: object, person_present: bool, *, now: float | None = None) -> bool:
        """多个页面同时开着前摄时只采用一路；这一路 3 秒没有拍到人，才让给拍到人的另一路。"""
        ts = perf_counter() if now is None else float(now)
        with self._state_lock:
            if self._posture_source is None or (
                self._posture_source is not source and person_present and ts - self._posture_source_seen > 3.0
            ):
                self._posture_source = source
                self._posture_source_seen = ts
            if self._posture_source is not source:
                return False
            if person_present:
                self._posture_source_seen = ts
            return True

    def release_posture_source(self, source: object) -> bool:
        with self._state_lock:
            if self._posture_source is not source:
                return False
            self._posture_source = None
            return True

    async def record_posture_observation(
        self,
        posture_payload: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """接入前摄坐姿检测结果：同步陪伴状态，在不良坐姿确认且过冷却窗口时触发温和语音提醒。"""
        ts = perf_counter() if now is None else float(now)
        p_status = str(posture_payload.get("status") or "no_person")
        active_raw = posture_payload.get("active_issues") or []
        issues: list[dict[str, str]] = [
            {"code": str(it["code"]), "label": str(it.get("label") or it["code"])}
            for it in active_raw
            if isinstance(it, dict) and it.get("code")
        ]
        metrics = posture_payload.get("metrics") or {}
        baseline = posture_payload.get("baseline") or {}
        short_label, spoken_text = build_posture_reminder(issues)

        fire_alert = False
        emit_state_payload: dict[str, Any] | None = None

        with self._state_lock:
            prev_sig = (
                self.posture_active,
                self.posture_status,
                self.posture_label,
                self.posture_level,
                self.posture_calibrated,
                tuple(i["code"] for i in self.posture_issues),
            )
            self.posture_active = True
            self.posture_status = p_status
            self.posture_issues = issues
            self.posture_label = short_label if (p_status == "alert" and issues) else str(
                posture_payload.get("status_label") or ""
            )
            if not posture_payload.get("deviating"):
                self.posture_level = "off"
            elif float(posture_payload.get("bad_streak_s") or 0) >= self.settings.companion_posture_hold_seconds:
                self.posture_level = "persistent"
            else:
                self.posture_level = "deviating"
            self.posture_distance_cm = metrics.get("approx_distance_cm")
            self.posture_pitch_deg = metrics.get("head_pitch_deg")
            self.posture_calibrated = bool(baseline.get("calibrated"))

            if self.enabled:
                if self.phone_present:
                    self.status = "phone_detected"
                elif p_status == "alert" and issues:
                    self.status = "posture_alert"
                    cooldown_elapsed = (
                        self._last_posture_alert_mono is None
                        or (ts - self._last_posture_alert_mono) >= self.posture_alert_cooldown_s
                    )
                    if cooldown_elapsed:
                        fire_alert = True
                elif self.status == "posture_alert":
                    self.status = self._base_desk_status

            cur_sig = (
                self.posture_active,
                self.posture_status,
                self.posture_label,
                self.posture_level,
                self.posture_calibrated,
                tuple(i["code"] for i in self.posture_issues),
            )
            if not fire_alert and cur_sig != prev_sig:
                emit_state_payload = self.state_payload()

        if fire_alert:
            await self._fire_posture_alert(
                issues=issues,
                label=short_label,
                spoken_text=spoken_text,
                now=ts,
            )
        elif emit_state_payload is not None and self.session is not None:
            self.session.data["companion"] = emit_state_payload
            await self.session.emit({"type": "companion.state", **emit_state_payload})
        return self.state_payload()

    async def set_posture_inactive(self) -> dict[str, Any]:
        """前摄坐姿流关闭时清空活跃坐姿状态，恢复桌面基础状态。"""
        emit_payload: dict[str, Any] | None = None
        with self._state_lock:
            changed = self.posture_active or self.posture_status != "off"
            self.posture_active = False
            self.posture_status = "off"
            self.posture_label = ""
            self.posture_level = "off"
            self.posture_issues = []
            self.posture_distance_cm = None
            self.posture_pitch_deg = None
            if self.enabled and self.status == "posture_alert":
                self.status = "phone_detected" if self.phone_present else self._base_desk_status
            if changed:
                emit_payload = self.state_payload()
        if emit_payload is not None and self.session is not None:
            self.session.data["companion"] = emit_payload
            await self.session.emit({"type": "companion.state", **emit_payload})
        return self.state_payload()

    async def _fire_posture_alert(
        self,
        *,
        issues: list[dict[str, str]],
        label: str,
        spoken_text: str,
        now: float,
    ):
        generation = self._generation
        will_speak = bool(self.voice_enabled and _is_voice_idle(self.voice))
        if will_speak:
            try:
                will_speak = (
                    await self.voice.speak_text(spoken_text, reason="companion_posture") is not False
                )
            except Exception:  # noqa: BLE001
                will_speak = False
                log.exception("坐姿提醒语音播报失败")
        with self._state_lock:
            if generation != self._generation or not self.enabled:
                return
            self.posture_alert_count += 1
            self._last_posture_alert_mono = now
            wall_ts = time.strftime("%H:%M:%S")
            self.last_alert_at = wall_ts
            message = f"检测到{label} · 已先语音提醒小宇" if will_speak else f"检测到{label}"
            timeline_text = (
                f"检测到坐姿问题（{label}），已先语音提醒孩子"
                if will_speak
                else f"检测到坐姿问题（{label}）（静音提醒）"
            )
            self.last_alert_text = message
            count_val = self.posture_alert_count
            voice_on = self.voice_enabled
            payload = self.state_payload()

        if self.session is not None:
            self.session.data["companion"] = payload
            await self.session.emit(
                {
                    "type": "companion.alert",
                    "kind": "posture",
                    "source": "detector",
                    "label": label,
                    "issues": issues,
                    "message": message,
                    "spoken_text": spoken_text if voice_on else "",
                    "voice_triggered": will_speak,
                    "count": count_val,
                    "ts": wall_ts,
                }
            )
            await self.session.timeline("alert", timeline_text)
            await self.session.emit({"type": "companion.state", **payload})

    def maybe_schedule_check(
        self,
        frame: np.ndarray | None,
        *,
        now: float | None = None,
    ) -> asyncio.Task | None:
        """在主循环按低频周期调度单实例后台检测任务，绝不重叠、绝不阻塞 15fps 抓拍循环。"""
        ts = perf_counter() if now is None else float(now)
        with self._state_lock:
            if not self.enabled or self.status == "no_camera":
                return None
            if frame is None or getattr(frame, "size", 0) == 0:
                return None
            if self._check_task is not None and not self._check_task.done():
                return None
            if self._last_check_at is not None and (ts - self._last_check_at) < self.check_interval_s:
                return None

            self._last_check_at = ts
            gen = self._generation
        frame_copy = frame.copy()
        self._check_task = asyncio.create_task(self._run_scheduled_check(frame_copy, gen))
        return self._check_task

    async def _run_scheduled_check(self, frame: np.ndarray, generation: int | None = None):
        try:
            await self.evaluate_phone_frame(frame, generation=generation)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("后台手机检测任务异常")

    async def close(self):
        with self._state_lock:
            self._generation += 1
        task, self._check_task = self._check_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._local_http is not None:
            await self._local_http.aclose()
            self._local_http = None
