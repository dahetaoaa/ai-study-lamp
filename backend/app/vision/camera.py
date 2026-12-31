"""相机线程独占读取与预览 JPEG 编码，多路订阅复用同一帧。"""

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.telemetry import log


class Camera:
    def __init__(self, settings):
        self.settings = settings
        self.backend = "mock"
        self.local_backend = "mock"
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame = np.full((1080, 1920, 3), 65, np.uint8)
        self.jpeg = b""
        self.sequence = 0
        self.frame_sequence = 0
        self.frame_timestamp = 0.0
        self.thread = None
        self.mock_images = []
        self.injected = None
        self._browser_stream_id = None
        self._browser_stream_counter = 0

    def start(self):
        self.thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def latest(self):
        with self.lock:
            return self.frame.copy()

    def latest_packet(self):
        """视频采样和检测共用真实采集序号，不用预览刷新序号冒充新帧。"""
        with self.lock:
            return self.frame_sequence, self.frame_timestamp, self.frame.copy()

    def preview(self):
        with self.lock:
            return self.sequence, self.jpeg

    def inject(self, frame):
        with self.lock:
            self.injected = frame.copy()
            self.frame = frame.copy()
            self.frame_sequence += 1
            self.frame_timestamp = time.monotonic()

    def begin_browser_stream(self) -> int:
        """接管为浏览器端 USB 摄像头推流源，断开时自动恢复原本地后端。"""
        with self.lock:
            self._browser_stream_counter += 1
            stream_id = self._browser_stream_counter
            if self._browser_stream_id is None:
                self.local_backend = self.backend
            self._browser_stream_id = stream_id
            self.backend = "browser"
            self.frame_timestamp = time.monotonic()
            return stream_id

    def push_browser_frame(self, stream_id: int, frame: np.ndarray) -> int | None:
        """接收浏览器端推入的一帧图像；若已被新连接接管则返回 None。"""
        now = time.monotonic()
        with self.lock:
            if self._browser_stream_id != stream_id:
                return None
            self.frame = frame
            self.frame_sequence += 1
            self.frame_timestamp = now
            return self.frame_sequence

    def end_browser_stream(self, stream_id: int) -> bool:
        """释放当前浏览器推流源，仅当仍是活跃连接时恢复本地后端。"""
        with self.lock:
            if self._browser_stream_id != stream_id:
                return False
            self._browser_stream_id = None
            self.backend = self.local_backend
            return True

    def _rotate_local_frame(self, frame: np.ndarray) -> np.ndarray:
        deg = int(getattr(self.settings, "camera_rotate", 90) or 0) % 360
        if deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _run(self):
        s = self.settings
        cap = None
        if s.camera_backend != "mock" and s.camera_index >= 0:
            detected_backend = (
                s.camera_backend
                if s.camera_backend != "auto"
                else ("avfoundation" if sys.platform == "darwin" else "v4l2")
            )
            api = cv2.CAP_AVFOUNDATION if detected_backend == "avfoundation" else cv2.CAP_V4L2
            try:
                cap = cv2.VideoCapture(s.camera_index, api)
                if not cap.isOpened():
                    raise RuntimeError("相机不可用")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.camera_height)
                cap.set(cv2.CAP_PROP_FPS, 30)
                if detected_backend != "avfoundation":
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                with self.lock:
                    self.local_backend = detected_backend
                    if self._browser_stream_id is None:
                        self.backend = detected_backend
            except (cv2.error, RuntimeError):
                log.warning("相机打开失败，自动降级 mock 图片模式")
                if cap:
                    cap.release()
                cap = None
                with self.lock:
                    self.local_backend = "mock"
                    if self._browser_stream_id is None:
                        self.backend = "mock"
        files = sorted(Path(s.mock_captures_dir).glob("*.jpg")) + sorted(
            Path(s.mock_captures_dir).glob("*.png")
        )
        self.mock_images = [img for p in files if (img := cv2.imread(str(p))) is not None]
        start, last_encode, failures = time.monotonic(), 0.0, 0
        placeholder = np.full((1080, 1920, 3), 65, np.uint8)
        last_source = None
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                with self.lock:
                    browser_active = self._browser_stream_id is not None
                    browser_frame = self.frame if browser_active else None
                if browser_active:
                    if cap is not None:
                        cap.grab()
                    frame = browser_frame
                elif cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        failures += 1
                        if failures > 20:
                            log.warning("相机读取中断，自动降级 mock")
                            cap.release()
                            cap = None
                            with self.lock:
                                self.local_backend = "mock"
                                if self._browser_stream_id is None:
                                    self.backend = "mock"
                        self.stop_event.wait(0.03)
                        continue
                    failures = 0
                    # 在采集源统一转正，保证预览、抓拍和识别坐标使用同一方向。
                    frame = self._rotate_local_frame(frame)
                else:
                    with self.lock:
                        injected = self.injected
                    if injected is not None:
                        frame = injected
                    elif self.mock_images:
                        phase = (now - start) % 9
                        image = self.mock_images[int((now - start) // 9) % len(self.mock_images)]
                        if phase < 1 or phase > 8:
                            # 运动阶段持续产生大帧差，便于 LOCKED 重武装。
                            shade = 20 + int(now * 750) % 180
                            frame = np.full((1080, 1920, 3), shade, np.uint8)
                        else:
                            frame = image
                    else:
                        frame = placeholder
                if not browser_active:
                    with self.lock:
                        if self._browser_stream_id is None:
                            self.frame = frame
                            self.frame_sequence += 1
                            self.frame_timestamp = now
                        else:
                            frame = self.frame
                if now - last_encode >= 0.05:
                    # mock稳定帧内容不变，直接复用JPEG，避免空闲时重复耗用CPU。
                    if frame is not last_source and frame is not None and frame.size:
                        h, w = frame.shape[:2]
                        preview = cv2.resize(frame, (1280, max(1, round(h * 1280 / w))))
                        ok, data = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            with self.lock:
                                self.jpeg = data.tobytes()
                            last_source = frame
                    with self.lock:
                        self.sequence += 1
                    last_encode = now
                if browser_active or cap is None:
                    self.stop_event.wait(1 / 30)
        finally:
            if cap is not None:
                cap.release()
