"""全局语音助手：学习概况只含真实记录；语音按页面与闯关状态分流；对话线程独立。"""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.state import Session
from app.voice.assistant import learning_overview
from app.voice.controller import VoiceController

NOW = time.mktime((2026, 12, 30, 20, 0, 0, 0, 0, -1))
DAY = 86400


class RecordingSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.events = []

    async def emit(self, event):
        self.events.append(event)
        await super().emit(event)


def make_voice(reply="今天对了1道。"):
    settings = Settings(_env_file=None, tts_provider="mock", stt_provider="sensevoice")
    session = RecordingSession(settings)
    seen = []

    async def stream(messages, **kwargs):
        seen.append(messages)
        yield reply

    return VoiceController(settings, session, SimpleNamespace(stream=stream)), session, seen


def question(uid, cap, stem, status, **extra):
    return {"question_uid": uid, "capture_id": cap, "stem": stem, "status": status, "qtype": "fill", **extra}


def fill_homework(data):
    data["captures"] = {
        "yesterday": {"subject": "math", "captured_at": NOW - DAY},
        "first": {"subject": "math", "captured_at": NOW - 3600},
        "retake": {"subject": "math", "captured_at": NOW - 60},
        "english": {"subject": "en", "captured_at": NOW - 30},
    }
    rows = [
        question("y1", "yesterday", "昨天的题目 x+1=2", "wrong"),
        question("a1", "first", "解方程 x²=3x 的全部根", "wrong", tag="因式分解法"),
        question("a2", "first", "解方程 x²-4=0 的全部根", "uncertain"),
        question("b1", "retake", "解方程 x²=3x 的全部根", "right", tag="因式分解法"),
        question("e1", "english", "If it ____ tomorrow, we stay", "wrong", tag="主将从现", error_note="时态用错"),
        question("e2", "english", "Write an essay about school", "blank", qtype="writing"),
    ]
    data["questions"] = {q["question_uid"]: q for q in rows}


def test_overview_counts_today_and_keeps_latest_retake():
    _, session, _ = make_voice()
    fill_homework(session.data)
    hw = learning_overview(session.data, now=NOW)["今日作业"]
    assert (hw["抓拍页数"], hw["计分题数"]) == (3, 3)
    assert (hw["正确"], hw["错误"], hw["待确认"]) == (1, 1, 1)
    assert hw["分科"]["英语"] == {"题数": 1, "正确": 0, "错误": 1}
    assert [w["错因"] for w in hw["错题"]] == ["时态用错"]
    assert hw["考点对错"]["因式分解法"] == {"对": 1, "错": 0}


def test_overview_reports_missing_records_instead_of_preset_values():
    _, session, _ = make_voice()
    text = json.dumps(learning_overview(session.data, now=NOW), ensure_ascii=False)
    for expected in ("今天还没有批改记录", "错题本是空的", "今天还没有检查笔记", "本次启动后还没有背单词"):
        assert expected in text
    # 首页的预设笔记分、连续天数和图谱掌握度不能作为事实提供给模型。
    assert not any(preset in text for preset in ("78", "23天", "mastery", "点亮"))


def test_overview_recomputes_due_mistakes():
    _, session, _ = make_voice()
    base = {"subject": "math", "stem": "x²=3x", "stage": 1, "mastered": False, "is_due": False}
    session.data["mistakes_review"] = {"items": [
        {**base, "next_review_at": NOW - 10, "last_wrong_at": NOW - 100},
        {**base, "next_review_at": NOW + DAY, "last_wrong_at": NOW - 2 * DAY, "last_reviewed_at": NOW - 5},
        {**base, "mastered": True, "stage": 4},
    ]}
    mk = learning_overview(session.data, now=NOW)["错题本"]
    assert (mk["未掌握"], mk["现在该复习"], mk["已掌握"]) == (2, 1, 1)
    assert (mk["今天做错"], mk["今天复习过"]) == (1, 1)


async def test_voice_goes_to_assistant_thread_even_with_a_selected_question():
    c, s, seen = make_voice()
    s.data["mode"]["voice_target"] = "assistant"
    s.data["questions"]["q1"] = question("q1", "cap", "旧选中题", "wrong")
    s.data["selected_question_uid"] = "q1"
    c.companion_state_provider = lambda: {"enabled": True, "status": "studying", "focused_seconds": 1500}
    v = c.new_input()
    c.stt.transcribe = AsyncMock(return_value="今天作业做得怎么样")
    await v.begin()
    await v.end()
    await asyncio.wait_for(c.task, 2)
    assert [m["role"] for m in s.data["threads"]["assistant"]] == ["user", "assistant"]
    assert s.data["threads"]["all"] == [] and "q1" not in s.data["threads"]
    assert "语音助手" in seen[0][0]["content"] and '"专注分钟": 25' in seen[0][0]["content"]
    assert any(isinstance(e, bytes) for e in s.events), "回答要播报"

    await c.chat("那错题呢", scope="assistant", speak=False)
    await asyncio.wait_for(c.task, 2)
    assert [m["content"] for m in seen[1][1:]] == ["今天作业做得怎么样", "今天对了1道。", "那错题呢"]
    await c.close()


@pytest.mark.parametrize("active,expected", [(False, "assistant"), (True, "vocab")])
async def test_vocab_page_uses_assistant_only_between_rounds(active, expected):
    c, s, _ = make_voice()
    s.data["mode"]["voice_target"] = "vocab"
    s.data["vocab"] = {"active": active}
    v = c.new_input()
    await v.begin()
    assert v.target == expected
    await c.close()


async def test_continued_assistant_utterance_merges_in_its_own_thread():
    c, s, _ = make_voice()

    async def stream(*args, **kwargs):
        await asyncio.Event().wait()
        yield "unused"

    c.clients.stream = stream
    s.data["mode"]["voice_target"] = "assistant"
    v = c.new_input()
    await c.chat("今天作业", scope="assistant", utterance_id="u1", voice_input=v)
    c.stt.transcribe = AsyncMock(return_value="错了几道")
    await v.begin()
    await v.end()
    users = [m["text"] for m in s.data["threads"]["assistant"] if m["role"] == "user"]
    assert users == ["今天作业错了几道"]
    await c.close()


async def test_only_one_input_takes_an_utterance():
    c, _, _ = make_voice()
    c.session.data["mode"]["voice_mode"] = "vad"
    first, second = c.new_input(), c.new_input()
    for v in (first, second):
        v.vad = SimpleNamespace(available=True, probabilities=lambda pcm: [0.9, 0.9, 0.9, 0.9])
    c.stt.transcribe = AsyncMock(return_value="")
    frame = b"\x01\x00\x00\x00" + b"\0" * 640
    await first.submit(frame)
    await asyncio.sleep(0.05)
    await second.submit(frame)
    await asyncio.sleep(0.05)
    assert first.speaking and not second.speaking
    await c.close()


async def test_tutor_prompt_gets_counts_without_other_pages_content():
    c, s, seen = make_voice()
    fill_homework(s.data)
    for cap in s.data["captures"].values():
        cap["captured_at"] = time.time()
    await c.chat("今天错了几道", scope="question", question_uid="b1", speak=False)
    await asyncio.wait_for(c.task, 2)
    prompt = seen[0][0]["content"]
    assert "学习概况" in prompt and "计分题数" in prompt
    assert "If it" not in prompt and "时态用错" not in prompt
    await c.close()


def test_ws_accepts_assistant_target():
    app = create_app(Settings(_env_file=None, camera_backend="mock", tts_provider="mock", auto_capture=False))
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "session.set_mode", "voice_target": "assistant"})
        for _ in range(10):
            event = ws.receive_json()
            if event["type"] == "session.snapshot":
                break
        assert event["mode"]["voice_target"] == "assistant"
        assert app.state.voice.companion_state_provider()["enabled"]


async def test_assistant_is_off_until_enabled_and_discard_frees_the_floor():
    c, s, _ = make_voice()
    s.data["mode"].update(voice_mode="vad", voice_target="assistant")
    v, other = c.new_input(), c.new_input()
    for item in (v, other):
        item.vad = SimpleNamespace(available=True, probabilities=lambda pcm: [0.9] * 4)
    c.stt.transcribe = AsyncMock(return_value="")
    frame = b"\x01\x00\x00\x00" + b"\0" * 640

    await v.submit(frame)
    await asyncio.sleep(0.05)
    assert not v.speaking, "助手默认关闭，不收话"

    v.assistant_enabled = True
    await v.submit(frame)
    await asyncio.sleep(0.05)
    assert v.speaking

    # 另一台设备停在批改页，讲题不受本页影响；说到一半关麦后轮到它
    other.page_target = "chat"
    await v.submit(None)
    await asyncio.sleep(0.05)
    assert not v.speaking and s.events[-1] == {"type": "vad.state", "speaking": False}
    await other.submit(frame)
    await asyncio.sleep(0.05)
    assert other.speaking and other.target == "chat"
    await c.close()


def test_posture_is_reported_without_a_desk_camera():
    _, session, _ = make_voice()
    state = {"enabled": True, "status": "no_camera", "posture_active": True, "posture_status": "good",
             "posture_label": "坐姿端正", "posture_distance_cm": 48.0, "posture_alert_count": 2}
    view = learning_overview(session.data, companion=state, now=NOW)
    assert view["坐姿"] == {"当前": "坐姿端正", "估算眼距厘米": 48.0, "本次启动以来提醒次数": 2}
    assert "没有接入摄像头" in view["专注情况"]["说明"]
    off = learning_overview(session.data, companion={"enabled": True, "posture_active": False}, now=NOW)
    assert "没有开启" in off["坐姿"]["说明"]


def test_overview_gives_facts_needed_to_explain_mistakes():
    _, session, _ = make_voice()
    options = ["A. x₁=1, x₂=-1", "B. x=0"]
    session.data["captures"] = {"c": {"subject": "math", "captured_at": NOW}}
    session.data["questions"] = {
        "q2": question("q2", "c", "方程 x²-1=0 的解是", "wrong", no="2", options=options, student_display="B",
                       model_answer="A"),
        "q3": question("q3", "c", "抛物线 y=(x+1)²+2 的顶点", "blank", no="3"),
    }
    session.data["mistakes_review"] = {"items": [
        {"subject": "math", "stem": "a", "tag": "开平方法", "wrong_count": 33},
        {"subject": "math", "stem": "b", "tag": "方程的根", "wrong_count": 34},
        {"subject": "math", "stem": "c", "tag": "已会", "wrong_count": 99, "mastered": True},
    ]}
    view = learning_overview(session.data, now=NOW)
    wrong = view["今日作业"]["错题"][0]
    assert (wrong["选项"], wrong["学生作答"], wrong["正确答案"]) == (options, "B", "A")
    assert view["今日作业"]["未作答题号"] == ["数学第3题"]
    weak = next(v for k, v in view["错题本"].items() if k.startswith("薄弱考点"))
    assert [w["累计错误次数"] for w in weak] == [34, 33]
