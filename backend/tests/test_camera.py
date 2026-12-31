from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.vision.camera import Camera


@pytest.mark.parametrize("source", ["camera", "mock", "injected"])
def test_camera_orientation_and_preview(monkeypatch, tmp_path, source):
    frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    camera = Camera(SimpleNamespace(
        camera_backend="v4l2" if source == "camera" else "mock",
        camera_index=0,
        camera_width=6,
        camera_height=4,
        mock_captures_dir=tmp_path,
    ))

    class Capture:
        released = False

        def isOpened(self):
            return True

        def set(self, *_):
            return True

        def read(self):
            return True, frame.copy()

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    if source == "injected":
        camera.inject(frame)
    elif source == "mock":
        assert cv2.imwrite(str(tmp_path / "frame.png"), frame)
        # 固定在 mock 稳定阶段，避免循环生成的运动占位帧。
        times = iter([100.0, 102.0])
        monkeypatch.setattr("app.vision.camera.time.monotonic", lambda: next(times))

    previews = []

    def encode(_, image, __):
        previews.append(image.copy())
        camera.stop_event.set()  # 同步运行一帧，不启动线程或访问真实设备。
        return True, np.array([1, 2, 3], dtype=np.uint8)

    monkeypatch.setattr(cv2, "imencode", encode)
    camera._run()

    # 真实相机顺时针旋转；已有方向的 mock/注入图片保持原样。
    expected = np.rot90(frame, k=-1) if source == "camera" else frame
    np.testing.assert_array_equal(camera.latest(), expected)
    h, w = expected.shape[:2]
    np.testing.assert_array_equal(
        previews[0], cv2.resize(expected, (1280, round(h * 1280 / w)))
    )
    assert camera.preview() == (1, b"\x01\x02\x03")
    assert capture.released is (source == "camera")


def test_camera_browser_stream_lifecycle(tmp_path):
    camera = Camera(SimpleNamespace(
        camera_backend="mock",
        camera_index=-1,
        camera_width=640,
        camera_height=480,
        mock_captures_dir=tmp_path,
    ))
    assert camera.backend == "mock"

    sid1 = camera.begin_browser_stream()
    assert camera.backend == "browser"
    frame1 = np.full((120, 160, 3), 200, dtype=np.uint8)
    seq1 = camera.push_browser_frame(sid1, frame1)
    assert seq1 == 1
    assert camera.latest().shape == (120, 160, 3)

    # 新连接接管后，旧连接推帧和关闭不得覆盖或释放新连接。
    sid2 = camera.begin_browser_stream()
    assert camera.push_browser_frame(sid1, frame1) is None
    assert camera.end_browser_stream(sid1) is False
    assert camera.backend == "browser"

    frame2 = np.full((240, 320, 3), 120, dtype=np.uint8)
    seq2 = camera.push_browser_frame(sid2, frame2)
    assert seq2 == 2
    assert camera.latest().shape == (240, 320, 3)

    assert camera.end_browser_stream(sid2) is True
    assert camera.backend == "mock"


def test_ws_camera_ingest_and_capture_endpoint(tmp_path):
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(
        _env_file=None,
        camera_backend="mock",
        auto_capture=False,
        tts_provider="mock",
        templates_dir=tmp_path,
        homework_mistakes_path=tmp_path / "mistakes.json",
    )
    img = np.full((240, 320, 3), 240, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok
    jpeg_bytes = encoded.tobytes()

    with TestClient(create_app(settings)) as client:
        with client.websocket_connect("/ws/camera") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "camera.ready"
            assert ready["backend"] == "browser"

            ws.send_bytes(jpeg_bytes)
            ack = ws.receive_json()
            assert ack["type"] == "camera.ack"
            assert ack["width"] == 320 and ack["height"] == 240

            health = client.get("/api/health").json()
            assert health["camera"]["backend"] == "browser"
            assert health["camera"]["res"] == [320, 240]

        # 断开 WebSocket 后恢复本地 mock 后端
        health_after = client.get("/api/health").json()
        assert health_after["camera"]["backend"] == "mock"

        resp = client.post(
            "/api/camera/capture",
            data={"target": "homework", "grade": "false"},
            files={"file": ("usb-capture.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body.get("capture_id")

