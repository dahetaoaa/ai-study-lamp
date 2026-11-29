"""已识别题目清空接口（HTTP + WS）回归测试。"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.grading.client import ModelClients
from app.main import create_app


async def _noop_warmup(self):
    pass


def _recv_snapshot(ws):
    for _ in range(40):
        ev = ws.receive_json()
        if ev.get("type") == "session.snapshot":
            return ev
    raise AssertionError("session.snapshot not received")


def test_clear_recognized_questions_http_and_ws_preserves_other_state(tmp_path):
    settings = Settings(
        _env_file=None,
        camera_backend="mock",
        auto_capture=False,
        tts_provider="mock",
        templates_dir=tmp_path,
        homework_mistakes_path=tmp_path / "mistakes.json",
    )
    app = create_app(settings)
    with patch.object(ModelClients, "warmup", _noop_warmup), TestClient(app) as client:
        session = app.state.session
        engine = app.state.engine

        # 准备已识别题目、抓拍、题级对话、变式题，以及需要保留的陪伴/笔记/全局对话/错题状态
        rec = app.state.mistakes.record_wrong_question({"stem": "解方程 x^2=9"})
        session.data["mistakes_review"] = app.state.mistakes.summary_payload()
        engine.companion.seated_seconds = 420
        engine.companion.focused_seconds = 360
        session.data["companion"] = engine.companion.state_payload()
        session.data["notes"] = {"note_1": {"note_id": "note_1", "status": "done"}}
        session.data["active_note_id"] = "note_1"
        session.data["threads"] = {
            "all": [{"msg_id": "m_all", "role": "user", "text": "全局对话"}],
            "q_1": [{"msg_id": "m_q1", "role": "user", "text": "第1题追问"}],
        }
        session.data["captures"] = {"cap_1": {"capture_id": "cap_1", "question_uids": ["q_1"]}}
        session.data["questions"] = {"q_1": {"question_uid": "q_1", "capture_id": "cap_1", "no": "1", "status": "wrong"}}
        session.data["active_capture_id"] = "cap_1"
        session.data["selected_question_uid"] = "q_1"
        session.data["variants"] = {
            "var_q1": {"variant_id": "var_q1", "source_question_uid": "q_1"},
            "var_mk": {"variant_id": "var_mk", "source_question_uid": ""},
        }
        engine.captures["cap_1"] = {"jpeg": b"jpg", "match": None}
        started_at = session.data["study_started_at"]

        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # initial snapshot
            res = client.post("/api/questions/clear")
            assert res.status_code == 200
            body = res.json()
            assert body == {"ok": True, "cleared_questions": 1, "cleared_captures": 1}

            snap = _recv_snapshot(ws)
            assert snap["type"] == "session.snapshot"
            assert snap["captures"] == {}
            assert snap["questions"] == {}
            assert snap["active_capture_id"] is None
            assert snap["selected_question_uid"] is None
            assert list(snap["threads"].keys()) == ["all"]
            assert len(snap["threads"]["all"]) == 1
            assert list(snap["variants"].keys()) == ["var_mk"]
            assert snap["notes"] == {"note_1": {"note_id": "note_1", "status": "done"}}
            assert snap["active_note_id"] == "note_1"
            assert snap["study_started_at"] == started_at
            assert snap["companion"]["seated_seconds"] >= 420
            assert snap["mistakes_review"]["items"][0]["mistake_id"] == rec["mistake_id"]
            assert len(engine.captures) == 0

            # 再次写入题目后验证 WS session.clear_questions
            session.data["captures"] = {"cap_2": {"capture_id": "cap_2", "question_uids": ["q_2"]}}
            session.data["questions"] = {"q_2": {"question_uid": "q_2", "capture_id": "cap_2", "no": "2", "status": "right"}}
            engine.captures["cap_2"] = {"jpeg": b"jpg2", "match": None}

            ws.send_json({"type": "session.clear_questions"})
            snap2 = _recv_snapshot(ws)
            assert snap2["type"] == "session.snapshot"
            assert snap2["captures"] == {}
            assert snap2["questions"] == {}
            assert len(engine.captures) == 0
