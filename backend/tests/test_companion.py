"""端侧桌面陪伴监测（在座/专注/停笔/离座状态机、2帧防抖确认、冷却抑制、严格本地VLM/ONNX与HTTP/WS接口）单测。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.grading.client import ModelClients
from app.knowledge.service import get_overview_payload
from app.main import create_app
from app.state import Session
from app.vision.companion import (
    COCO_CELL_PHONE_CLASS_ID,
    DEFAULT_PHONE_TIMELINE_TEXT,
    DEFAULT_PHONE_VOICE_REMINDER,
    PRIVACY_NOTE,
    CompanionMonitor,
    _parse_yolo_onnx_phone,
    encode_phone_thumbnail,
    is_strictly_local_url,
    parse_phone_vlm_response,
)


def _make_desk_frame(*, paper: bool = True, seed: int = 0) -> np.ndarray:
    frame = np.full((360, 640, 3), 42, dtype=np.uint8)
    if paper:
        cv2.rectangle(frame, (120, 40), (520, 320), (225, 225, 225), -1)
        cv2.putText(
            frame,
            f"Math Homework #{seed}",
            (150, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
        )
    return frame


def test_presence_focus_idle_pen_and_away_transitions():
    settings = Settings(
        _env_file=None,
        companion_enabled=True,
        companion_idle_seconds=180.0,
        companion_away_seconds=45.0,
    )
    session = Session(settings)
    mon = CompanionMonitor(settings, session=session)

    # t=0..60s: 桌上有试卷且正在书写 -> studying，在座与专注同步累加
    st = mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": True, "motion_score": 3.4},
        now=0.0,
    )
    assert st["status"] == "studying"
    assert st["privacy_note"] == PRIVACY_NOTE

    st = mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": True, "motion_score": 2.8},
        now=60.0,
    )
    assert st["status"] == "studying"
    assert st["seated_seconds"] == 60
    assert st["focused_seconds"] == 60
    assert st["idle_seconds"] == 0
    assert st["away_seconds"] == 0

    # t=60..180s（停笔 120s < 180s）：正常读题思考不应误报走神
    mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": False, "motion_score": 0.1},
        now=60.0,
    )
    st = mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": False, "motion_score": 0.1},
        now=180.0,
    )
    assert st["status"] == "studying"
    assert st["idle_seconds"] == 120
    assert st["seated_seconds"] == 180
    assert st["focused_seconds"] == 180

    # t=240s（连续停笔满 180s）：进入 idle_pen，在座继续累加但专注时长不再增长
    st = mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": False, "motion_score": 0.08},
        now=240.0,
    )
    assert st["status"] == "idle_pen"
    assert st["status_label"] == "停笔思考中"
    assert st["idle_seconds"] == 180
    assert st["seated_seconds"] == 240
    assert st["focused_seconds"] == 180

    # t=250s：手部回到画面继续动笔 -> 立即恢复 studying 并清零 idle_seconds
    st = mon.observe(
        None,
        {"paper_ratio": 0.46, "hand_present": True, "motion_score": 4.2},
        now=250.0,
    )
    assert st["status"] == "studying"
    assert st["idle_seconds"] == 0
    assert st["seated_seconds"] == 250
    assert st["focused_seconds"] == 190

    # t=250..295s（拿走作业且桌面连续无动静满 45s）：进入 away，在座与专注均暂停累加
    mon.observe(
        None,
        {"paper_ratio": 0.0, "hand_present": False, "motion_score": 0.05},
        now=250.0,
    )
    st_mid = mon.observe(
        None,
        {"paper_ratio": 0.0, "hand_present": False, "motion_score": 0.05},
        now=280.0,
    )
    assert st_mid["status"] == "studying"
    assert st_mid["away_seconds"] == 30

    st_away = mon.observe(
        None,
        {"paper_ratio": 0.0, "hand_present": False, "motion_score": 0.05},
        now=295.0,
    )
    assert st_away["status"] == "away"
    assert st_away["status_label"] == "暂时离座"
    assert st_away["away_seconds"] == 45

    seated_before = st_away["seated_seconds"]
    focused_before = st_away["focused_seconds"]
    st_still_away = mon.observe(
        None,
        {"paper_ratio": 0.0, "hand_present": False, "motion_score": 0.02},
        now=355.0,
    )
    assert st_still_away["status"] == "away"
    assert st_still_away["seated_seconds"] == seated_before
    assert st_still_away["focused_seconds"] == focused_before

    # 无摄像头与暂停状态分支
    st_nocam = mon.observe(None, {"reason": "no_camera"}, now=360.0, camera_available=False)
    assert st_nocam["status"] == "no_camera"

    mon.set_config(enabled=False)
    st_paused = mon.observe(_make_desk_frame(), None, now=370.0)
    assert st_paused["status"] == "paused"


@pytest.mark.asyncio
async def test_two_hit_confirmation_cooldown_and_voice_courtesy():
    settings = Settings(
        _env_file=None,
        companion_enabled=True,
        companion_voice_enabled=True,
        companion_phone_confirm_hits=2,
        companion_alert_cooldown_s=30.0,
    )
    session = Session(settings)
    voice = SimpleNamespace(
        is_playing=False,
        task=None,
        chat_lock=asyncio.Lock(),
        inputs=set(),
        speak_text=AsyncMock(),
    )
    mon = CompanionMonitor(settings, session=session, voice=voice)
    mon.observe(None, {"paper_ratio": 0.42, "hand_present": True, "motion_score": 2.0}, now=1.0)

    # 单次命中（streak=1 < 2）：绝不误报，不播语音，不写时间线
    st1 = await mon.record_phone_observation(True, backend="local_vlm", now=2.0)
    assert st1["phone_streak"] == 1
    assert st1["phone_present"] is False
    assert st1["phone_alert_count"] == 0
    assert st1["status"] == "studying"
    assert voice.speak_text.await_count == 0
    assert len(session.data["events"]) == 0

    # 中间一帧未检出 -> streak 归零，再来单帧命中仍不报警
    await mon.record_phone_observation(False, backend="local_vlm", now=4.0)
    st_reset = await mon.record_phone_observation(True, backend="local_vlm", now=6.0)
    assert st_reset["phone_streak"] == 1
    assert st_reset["phone_alert_count"] == 0

    # 连续第 2 次命中 -> 确认检测到手机，递增计数 + 写时间线 + 先用温和语音提醒孩子
    st2 = await mon.record_phone_observation(True, backend="local_vlm", now=8.0)
    assert st2["phone_streak"] == 2
    assert st2["phone_present"] is True
    assert st2["status"] == "phone_detected"
    assert st2["phone_alert_count"] == 1
    assert session.data["companion"]["phone_alert_count"] == 1
    assert session.data["companion"]["status"] == "phone_detected"
    assert any(DEFAULT_PHONE_TIMELINE_TEXT in ev["text"] for ev in session.data["events"])
    voice.speak_text.assert_awaited_once_with(
        DEFAULT_PHONE_VOICE_REMINDER,
        reason="companion_phone",
    )

    # 冷却窗口内（t=15s，距上次 7s < 30s）持续检出或重新拿起手机：不重复播报打扰
    st3 = await mon.record_phone_observation(True, backend="local_vlm", now=15.0)
    assert st3["phone_alert_count"] == 1
    assert voice.speak_text.await_count == 1

    await mon.record_phone_observation(False, backend="local_vlm", now=18.0)
    assert mon.state_payload()["phone_present"] is False
    assert mon.state_payload()["status"] == "studying"

    await mon.record_phone_observation(True, backend="local_vlm", now=22.0)
    st_cool = await mon.record_phone_observation(True, backend="local_vlm", now=24.0)
    assert st_cool["phone_present"] is True
    assert st_cool["phone_alert_count"] == 1
    assert voice.speak_text.await_count == 1

    # 冷却结束后（t=40s，距 8s 已满 32s >= 30s）：若老师正在讲题（is_playing=True），记录提醒但不强行打断对话语音
    voice.is_playing = True
    st_after_cool = await mon.record_phone_observation(True, backend="local_vlm", now=40.0)
    assert st_after_cool["phone_alert_count"] == 2
    assert voice.speak_text.await_count == 1  # 讲题播放中不硬插打断

    # 下一轮冷却结束后且语音空闲 -> 正常再次温和提醒
    voice.is_playing = False
    st_idle_again = await mon.record_phone_observation(True, backend="local_vlm", now=75.0)
    assert st_idle_again["phone_alert_count"] == 3
    assert voice.speak_text.await_count == 2


def test_vlm_response_parser_and_strict_local_url_guard():
    assert parse_phone_vlm_response('{"phone": true}') is True
    assert parse_phone_vlm_response('{"phone": false}') is False
    assert parse_phone_vlm_response("```json\n{\"phone\": true, \"note\": \"hand\"}\n```") is True
    assert (
        parse_phone_vlm_response("<think>The student is holding a pen, no phone.</think>\n{\"phone\": false}")
        is False
    )
    assert parse_phone_vlm_response('Result: {"phone": "true"}') is True
    assert parse_phone_vlm_response('broken json {"phone": true') is True
    assert parse_phone_vlm_response('broken json {"phone": false') is False
    assert parse_phone_vlm_response("桌面上只有数学试卷和中性笔，没有手机。") is False
    assert parse_phone_vlm_response("") is False
    assert parse_phone_vlm_response(None) is False

    # 严格本机回环校验：绝不允许公网或非回环主机接收摄像头监控帧
    assert is_strictly_local_url("http://127.0.0.1:8001/v1") is True
    assert is_strictly_local_url("http://localhost:8001/v1") is True
    assert is_strictly_local_url("http://[::1]:8001/v1") is True
    assert is_strictly_local_url("https://api.dahetao.org/v1") is False
    assert is_strictly_local_url("http://192.168.1.50:8001/v1") is False
    assert is_strictly_local_url("https://dashscope.aliyuncs.com/compatible-mode/v1") is False

    big_frame = _make_desk_frame()
    big_frame = cv2.resize(big_frame, (1920, 1080))
    thumb_bytes = encode_phone_thumbnail(big_frame, max_width=448, quality=70)
    decoded = cv2.imdecode(np.frombuffer(thumb_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert max(decoded.shape[:2]) <= 448


@pytest.mark.asyncio
async def test_local_vlm_never_calls_cloud_and_respects_hwr_busy():
    requested_urls: list[str] = []
    responses = ['```json\n{"phone": true}\n```', '{"phone": true}']

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        text = responses.pop(0) if responses else '{"phone": false}'
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    # 1) 当 hwr_base_url 为本机 127.0.0.1，即使 cloud_llm_base_url 指向公网，也只调用 127.0.0.1
    local_settings = Settings(
        _env_file=None,
        hwr_base_url="http://127.0.0.1:8001/v1",
        cloud_llm_base_url="https://api.dahetao.org/v1",
        companion_phone_confirm_hits=2,
    )
    clients = ModelClients(local_settings)
    await clients.http.aclose()
    clients.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = Session(local_settings)
    voice = SimpleNamespace(is_playing=False, task=None, chat_lock=None, inputs=(), speak_text=AsyncMock())

    busy = {"on": True}
    mon = CompanionMonitor(
        local_settings,
        session=session,
        clients=clients,
        voice=voice,
        is_hwr_busy=lambda: busy["on"],
    )
    mon._local_http = clients.http
    frame1 = _make_desk_frame(seed=1)
    frame2 = _make_desk_frame(seed=2)

    # 作业批改占用 HWR 时跳过手机检测，不抢占本地模型
    await mon.evaluate_phone_frame(frame1, now=1.0)
    assert requested_urls == []

    busy["on"] = False
    st_a = await mon.evaluate_phone_frame(frame1, now=3.0)
    assert st_a["phone_streak"] == 1
    assert st_a["phone_alert_count"] == 0

    st_b = await mon.evaluate_phone_frame(frame2, now=5.5)
    assert st_b["phone_streak"] == 2
    assert st_b["phone_present"] is True
    assert st_b["phone_alert_count"] == 1
    assert len(requested_urls) == 2
    assert all(u.startswith("http://127.0.0.1:8001/v1/") for u in requested_urls)
    assert not any("dahetao.org" in u for u in requested_urls)
    await clients.http.aclose()

    # 2) 若有人误将 hwr_base_url 配置成公网地址，隐私守卫直接拦截，0 次网络请求外发
    cloud_urls: list[str] = []
    bad_settings = Settings(
        _env_file=None,
        hwr_base_url="https://api.dahetao.org/v1",
        cloud_llm_base_url="https://api.dahetao.org/v1",
    )
    bad_clients = ModelClients(bad_settings)
    await bad_clients.http.aclose()
    bad_clients.http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: (cloud_urls.append(str(req.url)) or httpx.Response(200, json={}))
        )
    )
    bad_mon = CompanionMonitor(bad_settings, clients=bad_clients)
    st_bad = await bad_mon.evaluate_phone_frame(frame1, now=10.0)
    assert cloud_urls == []
    assert st_bad["detector_backend"] == "heuristic"
    await bad_clients.http.aclose()


def test_onnx_postprocess_cell_phone_class(tmp_path):
    # YOLOv8 标准张量 (1, 84, 8400) 与小张量 (1, 84, 10)
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    raw[0, 4 + 0, 2] = 0.92  # person 高分不应触发手机报警
    assert _parse_yolo_onnx_phone(raw) is False

    raw[0, 4 + COCO_CELL_PHONE_CLASS_ID, 5] = 0.68
    assert _parse_yolo_onnx_phone(raw) is True

    small_raw = np.zeros((1, 84, 10), dtype=np.float32)
    small_raw[0, 4 + COCO_CELL_PHONE_CLASS_ID, 3] = 0.75
    assert _parse_yolo_onnx_phone(small_raw) is True

    # NMS 后张量 (1, 4, 6) -> [x1, y1, x2, y2, score, class_id]
    nms = np.array([[[10, 20, 90, 180, 0.72, float(COCO_CELL_PHONE_CLASS_ID)]]], dtype=np.float32)
    assert _parse_yolo_onnx_phone(nms) is True

    # 验证配置 phone_detector_onnx 时的本地 ONNX 推理链路
    fake_onnx = tmp_path / "yolo_phone.onnx"
    fake_onnx.write_bytes(b"fake-onnx")
    settings = Settings(_env_file=None, phone_detector_onnx=fake_onnx)
    mon = CompanionMonitor(settings)

    class FakeInput:
        name = "images"
        shape = [1, 3, 320, 320]

    class FakeOrtSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _, feed):
            assert feed["images"].shape == (1, 3, 320, 320)
            out = np.zeros((1, 84, 20), dtype=np.float32)
            out[0, 4 + COCO_CELL_PHONE_CLASS_ID, 7] = 0.81
            return [out]

    mon._ort_session = FakeOrtSession()
    assert mon._run_onnx_phone(_make_desk_frame()) is True


def test_companion_http_and_ws_endpoints(tmp_path):
    async def fake_warmup(self):
        self.health.update(hwr_vllm=True, cloud_llm=True)

    app = create_app(
        Settings(
            _env_file=None,
            camera_backend="mock",
            auto_capture=False,
            tts_provider="mock",
            templates_dir=tmp_path,
        )
    )
    with patch.object(ModelClients, "warmup", fake_warmup), TestClient(app) as client:
        r_state = client.get("/api/companion/state")
        assert r_state.status_code == 200
        init_state = r_state.json()
        assert init_state["enabled"] is True
        assert init_state["phone_alert_count"] == 0
        assert init_state["privacy_note"] == PRIVACY_NOTE

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "session.snapshot"
            assert snap["companion"]["enabled"] is True

            # POST /api/companion/config 静音/暂停联动并广播 companion.state
            r_cfg = client.post("/api/companion/config", json={"enabled": False, "voice_enabled": False})
            assert r_cfg.status_code == 200
            assert r_cfg.json()["enabled"] is False
            assert r_cfg.json()["status"] == "paused"

            ev_cfg = None
            for _ in range(20):
                msg = ws.receive_json()
                if msg["type"] == "companion.state" and msg.get("enabled") is False:
                    ev_cfg = msg
                    break
            assert ev_cfg is not None
            assert ev_cfg["voice_enabled"] is False

            # 通过 WS session.set_mode 恢复陪伴监测并开启语音提醒
            client.post("/api/companion/config", json={"voice_enabled": True})
            ws.send_json({"type": "session.set_mode", "companion_enabled": True})
            for _ in range(20):
                msg = ws.receive_json()
                if msg["type"] == "session.snapshot" and msg["companion"]["enabled"] is True:
                    break
            else:
                pytest.fail("未收到恢复 companion_enabled 的快照")

            # POST /api/companion/trigger-phone 手动兜底触发：广播 companion.alert + timeline.event + TTS
            r_trig = client.post("/api/companion/trigger-phone")
            assert r_trig.status_code == 200
            trig_body = r_trig.json()
            assert trig_body["ok"] is True
            assert trig_body["phone_present"] is True
            assert trig_body["phone_alert_count"] == 1
            assert trig_body["status"] == "phone_detected"

            seen_types = []
            alert_ev = None
            for _ in range(30):
                packet = ws.receive()
                if "text" in packet and packet["text"]:
                    import json as _json

                    ev = _json.loads(packet["text"])
                    seen_types.append(ev["type"])
                    if ev["type"] == "companion.alert":
                        alert_ev = ev
                    if "companion.alert" in seen_types and "timeline.event" in seen_types:
                        break
            assert alert_ev is not None
            assert alert_ev["kind"] == "phone"
            assert alert_ev["count"] == 1

        # /api/knowledge/overview 暴露真实 companion 摘要
        ov = client.get("/api/knowledge/overview").json()
        assert "companion" in ov
        assert ov["companion"]["phone_alert_count"] == 1
        assert ov["companion"]["status"] == "phone_detected"
        assert isinstance(ov["companion"]["focused_minutes"], int)
