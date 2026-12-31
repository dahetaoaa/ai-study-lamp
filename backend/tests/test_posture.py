"""上半身坐姿检测模块与接口回归测试。"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import ROOT, Settings
from app.main import create_app
from app.vision.posture import (
    FrameDetection,
    MediaPipePostureEngine,
    PostureSession,
    PostureThresholds,
    RTMW3DPostureEngine,
    _extract_head_angles_from_matrix,
    _solve_head_pnp,
)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float64)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def test_matrix_head_pitch_down_sign():
    # OpenGL 相机系（+X右,+Y上,+Z朝向相机）：绕 +X 正向旋转使前向向量 [0,0,1] 向下（Y<0）
    # 即低头时 pitch_down 为正值，抬头为负值。
    m_down = _rot_x(25.0)
    # 旋转矩阵中 fwd = R @ [0,0,1] = [0, -sin(25), cos(25)] -> pitch_down = +25°
    angles_down = _extract_head_angles_from_matrix(m_down)
    assert angles_down is not None
    pitch_down, yaw, roll = angles_down
    assert pitch_down == pytest.approx(25.0, abs=0.1)
    assert abs(yaw) < 0.1
    assert abs(roll) < 0.1

    angles_up = _extract_head_angles_from_matrix(_rot_x(-20.0))
    assert angles_up is not None
    assert angles_up[0] == pytest.approx(-20.0, abs=0.1)


def _good_frame() -> FrameDetection:
    return FrameDetection(
        person_present=True,
        face_present=True,
        pose_present=True,
        inference_ms=18.5,
        head_pitch_deg=5.0,
        head_yaw_deg=1.0,
        head_roll_deg=1.5,
        shoulder_tilt_deg=1.0,
        eye_span_norm=0.11,
        approx_distance_cm=48.0,
        neck_ratio=0.52,
        head_forward_z_m=0.05,
        shoulder_width_norm=0.38,
        chin_rest_ratio=0.68,
    )


def test_posture_session_debounce_and_issues():
    session = PostureSession(PostureThresholds(hold_seconds=2.0))

    # 正常坐姿
    r0 = session.update(_good_frame(), now=10.0)
    assert r0["status"] == "good"
    assert r0["active_issues"] == []

    # 低头 + 眼距过近 + 歪头 + 高低肩：第 0 秒仅 warning，不立即报警
    bad = _good_frame()
    bad.head_pitch_deg = 28.0
    bad.approx_distance_cm = 26.0
    bad.head_roll_deg = 18.0
    bad.shoulder_tilt_deg = 14.0
    bad.chin_rest_ratio = 0.25

    r1 = session.update(bad, now=11.0)
    assert r1["status"] == "warning"
    instant_codes = {x["code"] for x in r1["instant_issues"]}
    assert {"head_down", "too_close", "head_tilt", "uneven_shoulders", "chin_rest"} <= instant_codes
    assert r1["active_issues"] == []

    # 持续 2.2 秒后升级为 alert，并记录事件
    session.update(bad, now=11.5)
    session.update(bad, now=12.0)
    r2 = session.update(bad, now=13.2)
    assert r2["status"] == "alert"
    active_codes = {x["code"] for x in r2["active_issues"]}
    assert {"head_down", "too_close", "head_tilt", "uneven_shoulders", "chin_rest"} <= active_codes
    assert r2["stats"]["alert_count"] == 1
    assert len(r2["events"]) >= 1

    # 恢复端正并超过容错释放窗口后，状态回到 good
    session.update(_good_frame(), now=13.5)
    session.update(_good_frame(), now=13.8)
    r3 = session.update(_good_frame(), now=14.4)
    assert r3["status"] == "good"
    assert r3["active_issues"] == []


def test_posture_calibration_and_slouch_detection():
    session = PostureSession(PostureThresholds(hold_seconds=1.0))
    session.start_calibration(duration_s=1.0, now=1.0)

    # 摄像头位置偏高导致端坐时默认自带 10° 俯仰，通过校准作为个人基准
    for t in (1.1, 1.4, 1.7, 2.05):
        ref = _good_frame()
        ref.head_pitch_deg = 10.0
        ref.eye_span_norm = 0.10
        ref.neck_ratio = 0.50
        ref.head_forward_z_m = 0.04
        res = session.update(ref, now=t)

    assert res["baseline"]["calibrated"] is True
    assert res["baseline"]["head_pitch_deg"] == pytest.approx(10.0, abs=0.5)

    # 轻微 18° 仅比基准多 8°（未超 delta=12°），不误报低头
    mild = _good_frame()
    mild.head_pitch_deg = 18.0
    mild.eye_span_norm = 0.105
    r_mild = session.update(mild, now=3.0)
    assert "head_down" not in {x["code"] for x in r_mild["instant_issues"]}

    # 驼背前倾（3D 前探 + 颈肩纵比下降）+ 眼距放大 1.3× -> 触发 slouching + too_close
    slouch = _good_frame()
    slouch.head_pitch_deg = 14.0
    slouch.eye_span_norm = 0.132
    slouch.neck_ratio = 0.35
    slouch.head_forward_z_m = 0.13
    session.update(slouch, now=4.0)
    session.update(slouch, now=4.4)
    r_slouch = session.update(slouch, now=5.5)
    active_codes = {x["code"] for x in r_slouch["active_issues"]}
    assert "slouching" in active_codes
    assert "too_close" in active_codes


def test_extreme_head_down_face_lost_fallback():
    session = PostureSession(PostureThresholds(hold_seconds=0.5))
    # 极端趴桌低头导致面部丢失，仅上半身姿态可见且颈肩纵比塌陷
    dropped = FrameDetection(
        person_present=True,
        face_present=False,
        pose_present=True,
        neck_ratio=0.18,
        shoulder_tilt_deg=2.0,
    )
    session.update(dropped, now=1.0)
    res = session.update(dropped, now=1.8)
    assert res["status"] == "alert"
    assert "head_down" in {x["code"] for x in res["active_issues"]}


def test_mediapipe_engine_and_http_ws_routes(tmp_path):
    engine = MediaPipePostureEngine(ROOT / "models/mediapipe")
    assert engine.available is True

    blank = np.full((360, 480, 3), 120, dtype=np.uint8)
    det = engine.analyze_frame(blank)
    assert det.person_present is False
    assert det.inference_ms > 0.0
    engine.close()

    settings = Settings(
        posture_backend="mediapipe",
        camera_backend="mock",
        auto_capture=False,
        tts_provider="mock",
        templates_dir=tmp_path,
        homework_mistakes_path=tmp_path / "mistakes.json",
    )
    app = create_app(settings)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok
    jpeg_bytes = encoded.tobytes()

    with TestClient(app) as client:
        page = client.get("/posture")
        assert page.status_code == 200
        assert "坐姿检测" in page.text

        info = client.get("/api/posture/info")
        assert info.status_code == 200
        body = info.json()
        assert body["available"] is True
        assert body["engine"]["backend"] == "mediapipe"

        an = client.post("/api/posture/analyze", files={"file": ("blank.jpg", jpeg_bytes, "image/jpeg")})
        assert an.status_code == 200
        assert an.json()["status"] == "no_person"

        with client.websocket_connect("/ws/posture") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "posture.ready"
            assert ready["available"] is True

            ws.send_json({"type": "set_thresholds", "thresholds": {"hold_seconds": 1.5}})
            ack = ws.receive_json()
            assert ack["type"] == "posture.ack"
            assert ack["thresholds"]["hold_seconds"] == pytest.approx(1.5)

            ws.send_bytes(jpeg_bytes)
            res = ws.receive_json()
            assert res["type"] == "posture.result"
            assert res["status"] == "no_person"


def test_rtmw3d_pnp_and_ws_route(tmp_path):
    # 验证 6 点 PnP 角度方向：低头为正值
    w, h = 480, 360
    focal = 0.85 * w
    cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    model_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 62.0, 18.0],
            [-43.0, -32.0, 26.0],
            [43.0, -32.0, 26.0],
            [-28.0, 28.0, 20.0],
            [28.0, 28.0, 20.0],
        ],
        dtype=np.float64,
    )
    rx = math.radians(22.0)
    rot_x = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    rvec, _ = cv2.Rodrigues(rot_x)
    tvec = np.array([[0.0], [0.0], [500.0]])
    proj, _ = cv2.projectPoints(model_3d, rvec, tvec, cam, np.zeros((4, 1)))
    kpts_2d = np.zeros((133, 2), dtype=np.float64)
    scores = np.zeros(133, dtype=np.float64)
    for idx, pt in zip((53, 31, 59, 68, 71, 77), proj.reshape(-1, 2), strict=True):
        kpts_2d[idx] = pt
        scores[idx] = 0.9
    res_pnp = _solve_head_pnp(kpts_2d, scores, w, h)
    assert res_pnp is not None
    pitch_down, yaw, roll, dist_cm = res_pnp
    assert pitch_down == pytest.approx(22.0, abs=0.5)
    assert abs(yaw) < 0.5
    assert abs(roll) < 0.5
    assert dist_cm == pytest.approx(50.0, abs=1.0)

    assert Settings().posture_backend == "rtmw3d"
    engine = RTMW3DPostureEngine(ROOT / "models/rtmlib")
    assert engine.available is True

    blank = np.full((360, 480, 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok
    jpeg_bytes = encoded.tobytes()

    settings = Settings(
        posture_backend="rtmw3d",
        camera_backend="mock",
        auto_capture=False,
        tts_provider="mock",
        templates_dir=tmp_path,
        homework_mistakes_path=tmp_path / "mistakes.json",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        info = client.get("/api/posture/info").json()
        assert info["available"] is True
        assert info["engine"]["backend"] == "rtmw3d"

        with client.websocket_connect("/ws/posture") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "posture.ready"
            assert ready["engine"]["backend"] == "rtmw3d"
            ws.send_bytes(jpeg_bytes)
            res = ws.receive_json()
            assert res["type"] == "posture.result"
            assert res["status"] == "no_person"
            assert res["inference_ms"] > 0.0


@pytest.mark.asyncio
async def test_companion_posture_voice_reminder_and_cooldown():
    from app.state import Session
    from app.vision.companion import CompanionMonitor

    settings = Settings(companion_posture_cooldown_s=20.0)
    session = Session(settings)
    spoken: list[tuple[str, str]] = []

    class DummyVoice:
        is_playing = False
        task = None
        chat_lock = None
        inputs = ()

        async def speak_text(self, text: str, *, reason: str = ""):
            spoken.append((text, reason))
            return True

    voice = DummyVoice()
    mon = CompanionMonitor(settings, session=session, voice=voice)

    alert_payload = {
        "status": "alert",
        "status_label": "坐姿不良",
        "active_issues": [
            {"code": "head_down", "label": "低头", "duration_s": 5.2},
            {"code": "too_close", "label": "眼距过近", "duration_s": 5.2},
        ],
        "metrics": {"approx_distance_cm": 27.5, "head_pitch_deg": 26.0},
        "baseline": {"calibrated": True},
    }

    st1 = await mon.record_posture_observation(alert_payload, now=100.0)
    assert st1["status"] == "posture_alert"
    assert st1["posture_alert_count"] == 1
    assert st1["posture_active"] is True
    assert len(spoken) == 1
    assert spoken[0][1] == "companion_posture"
    assert "眼睛" in spoken[0][0]  # too_close 优先级最高
    assert session.data["companion"]["posture_alert_count"] == 1
    assert session.data["companion"]["status"] == "posture_alert"

    # 冷却期内不重复播报语音
    st2 = await mon.record_posture_observation(alert_payload, now=108.0)
    assert st2["posture_alert_count"] == 1
    assert len(spoken) == 1

    # 语音通道忙碌（正在讲题）时不打断，仅静音提醒
    voice.is_playing = True
    st3 = await mon.record_posture_observation(alert_payload, now=125.0)
    assert st3["posture_alert_count"] == 2
    assert len(spoken) == 1
    assert "已先语音提醒" not in st3["last_alert_text"]

    # 恢复端坐 -> 状态切回 studying；关闭前摄 -> posture_active 归 False
    voice.is_playing = False
    st4 = await mon.record_posture_observation(
        {"status": "good", "status_label": "坐姿端正", "active_issues": [], "metrics": {}, "baseline": {}},
        now=130.0,
    )
    assert st4["status"] == "studying"
    st5 = await mon.set_posture_inactive()
    assert st5["posture_active"] is False
    assert st5["posture_status"] == "off"


def test_bad_streak_spans_different_issues_and_restarts_after_recovery():
    session = PostureSession(PostureThresholds(hold_seconds=5.0))
    down, tilt = _good_frame(), _good_frame()
    down.head_pitch_deg = 30.0
    tilt.head_roll_deg = 30.0

    assert session.update(_good_frame(), now=0.0)["deviating"] is False
    first = session.update(down, now=1.0)
    assert first["deviating"] is True and first["bad_streak_s"] == 0.0
    for step in range(1, 11):
        out = session.update(down if step < 6 else tilt, now=1.0 + step * 0.5)
    assert out["bad_streak_s"] == 5.0  # 低头接歪头，合计连续 5 秒
    assert out["active_issues"] == []

    # 短于容错窗口的端正不打断，超过后重新计时
    assert session.update(_good_frame(), now=6.3)["deviating"] is True
    for t in (6.6, 6.9, 7.2):
        out = session.update(_good_frame(), now=t)
    assert out["deviating"] is False and out["bad_streak_s"] == 0.0

    # 画面中断后不把中断时间算进去
    session.update(down, now=8.0)
    session.pause()
    assert session.update(down, now=30.0)["bad_streak_s"] == 0.0


async def test_companion_posture_level_follows_streak():
    from app.state import Session
    from app.vision.companion import CompanionMonitor

    settings = Settings(_env_file=None)
    mon = CompanionMonitor(settings, session=Session(settings), voice=None)
    payload = {"status": "warning", "status_label": "姿态偏离", "deviating": True}
    levels = []
    for streak in (0.0, 4.9, 5.0):
        levels.append((await mon.record_posture_observation({**payload, "bad_streak_s": streak}))["posture_level"])
    assert levels == ["deviating", "deviating", "persistent"]
    assert mon.session.data["companion"]["posture_level"] == "persistent"
    good = await mon.record_posture_observation({"status": "good", "deviating": False, "bad_streak_s": 0.0})
    assert good["posture_level"] == "off"
    await mon.record_posture_observation({**payload, "bad_streak_s": 9.0})
    assert (await mon.set_posture_inactive())["posture_level"] == "off"


def test_only_one_posture_source_is_used_at_a_time():
    from app.vision.companion import CompanionMonitor

    mon = CompanionMonitor(Settings(_env_file=None), session=None, voice=None)
    laptop, phone = object(), object()
    assert mon.claim_posture_source(laptop, True, now=0.0)
    assert not mon.claim_posture_source(phone, True, now=1.0)
    assert not mon.release_posture_source(phone)
    # 笔记本前没人满 3 秒，手机拍到人后接管
    assert mon.claim_posture_source(laptop, False, now=2.0)
    assert not mon.claim_posture_source(phone, False, now=4.0)
    assert mon.claim_posture_source(phone, True, now=4.1)
    assert not mon.claim_posture_source(laptop, True, now=4.2)
    assert mon.release_posture_source(phone)
    assert mon.claim_posture_source(laptop, True, now=4.3)
