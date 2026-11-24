"""单词背诵模块单测：语音匹配、短语挖空、二次容错自动入错题本、跟读/随机抽背与语音路由。"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.state import Session
from app.vocab import VocabBank, VocabController, VocabMistakeStore, mask_word_in_phrase, match_spoken_word
from app.voice.controller import VoiceController


class RecordingSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.events = []

    async def emit(self, event):
        self.events.append(event)
        await super().emit(event)


def test_match_spoken_word_and_phrase_masking():
    assert match_spoken_word("glass", "Glass.")[0] is True
    assert match_spoken_word("steel", "steal")[0] is True  # 同音词放行
    assert match_spoken_word("glass", "a glass of water")[0] is True
    assert match_spoken_word("glass", "glasses")[0] is True
    assert match_spoken_word("pronunciation", "pronunciaton")[0] is True  # 长词轻微拼写偏差容错
    assert match_spoken_word("cat", "cut", mode="quiz")[0] is False  # 短词不误判
    assert match_spoken_word("glass", "不知道")[0] is False

    assert mask_word_in_phrase("made of glass", "glass") == "made of ____"
    assert mask_word_in_phrase("wear glasses", "glass") == "wear ____"


async def test_vocab_two_strike_retry_reveal_mistake_book_and_auto_advance(tmp_path):
    settings = Settings(_env_file=None, tts_provider="mock")
    session = RecordingSession(settings)
    spoken = []
    voice = SimpleNamespace(
        task=None,
        speak_text=AsyncMock(side_effect=lambda t, **kw: spoken.append(t)),
        interrupt=AsyncMock(),
    )
    mistakes = VocabMistakeStore(tmp_path / "mistakes.json")
    vc = VocabController(session, voice, bank=VocabBank(), mistakes=mistakes)
    vc.auto_advance_correct_delay = 0.02
    vc.auto_advance_reveal_delay = 0.02

    try:
        # 1. 跟读模式启动（2词小关）
        await vc.start(mode="shadow", source="en_9_u5", count=2, speak=True)
        w0 = vc.current_word()["word"]
        w1 = session.data["vocab"]["queue"][1]["word"]
        assert session.data["vocab"]["status"] == "playing"
        assert w0 in spoken[-1]

        # 2. 第一词一次念对 -> 自动推进到第二词
        await vc.submit_answer(w0, speak=True)
        assert session.data["vocab"]["status"] == "correct"
        assert session.data["vocab"]["xp"] == 15
        assert session.data["vocab"]["streak"] == 1
        await asyncio.sleep(0.08)
        assert session.data["vocab"]["index"] == 1
        assert session.data["vocab"]["status"] == "playing"
        assert vc.current_word()["word"] == w1

        # 3. 第二词第一次念错 -> 先报一次错，保留原词，不记错题本
        await vc.submit_answer("wrongword", speak=True)
        assert session.data["vocab"]["status"] == "retry"
        assert session.data["vocab"]["attempts"] == 1
        assert mistakes.count() == 0
        assert "再跟读一遍" in spoken[-1]

        # 4. 第二词第二次还错 -> 显示正确答案，自动记入单词错题本，扣1红心，自动结束本关
        await vc.submit_answer("stillwrong", speak=True)
        assert session.data["vocab"]["status"] == "revealed"
        assert session.data["vocab"]["attempts"] == 2
        assert session.data["vocab"]["hearts"] == 4
        assert mistakes.count() == 1
        assert mistakes.list_mistakes()[0]["word"] == w1
        assert f"正确答案是 {w1}" in spoken[-1]

        await asyncio.sleep(0.08)
        assert session.data["vocab"]["status"] == "completed"
        assert session.data["vocab"]["active"] is False

        # 5. 单词错题本专项随机抽背：第一次错给首字母提示，第二次念对移出错题本
        await vc.start(mode="quiz", source="mistakes", count=10, speak=True)
        assert session.data["vocab"]["total"] == 1
        assert "请说出" in spoken[-1]
        await vc.submit_answer("nope", speak=True)
        assert session.data["vocab"]["status"] == "retry"
        assert session.data["vocab"]["hint_letter"] == w1[0].upper()
        assert f"首字母是 {w1[0].upper()}" in spoken[-1]

        await vc.submit_answer(w1, speak=True)
        assert session.data["vocab"]["status"] == "correct"
        assert mistakes.count() == 0
    finally:
        await vc.close()


async def test_voice_input_routes_to_vocab_and_biases_asr(tmp_path):
    settings = Settings(_env_file=None, tts_provider="mock", stt_provider="sensevoice")
    session = RecordingSession(settings)
    voice = VoiceController(settings, session, SimpleNamespace())
    vc = VocabController(session, voice, bank=VocabBank(), mistakes=VocabMistakeStore(tmp_path / "m.json"))
    vc.auto_advance_correct_delay = 5.0
    voice.vocab_handler = vc.submit_answer
    voice.vocab_context_provider = vc.current_asr_context
    session.data["mode"]["voice_target"] = "vocab"

    await vc.start(mode="shadow", source="en_9_u5", count=2, speak=False)
    target = vc.current_word()["word"]
    vi = voice.new_input()
    voice.stt.transcribe = AsyncMock(return_value=target)
    try:
        await vi.begin()
        assert target in vi.asr_context
        await vi.end()
        assert session.data["vocab"]["status"] == "correct"
        assert any(e.get("type") == "vocab.heard" and e.get("text") == target for e in session.events)
    finally:
        await vc.close()
        await voice.close()


def test_vocab_http_and_ws_endpoints():
    settings = Settings(_env_file=None, camera_backend="mock", tts_provider="mock", auto_capture=False)
    app = create_app(settings)
    with TestClient(app) as client:
        cat = client.get("/api/vocab/catalog")
        assert cat.status_code == 200
        body = cat.json()
        assert body["total_words"] == 608
        assert body["default_unit_id"] == "en_9_u5"

        bank = VocabBank()
        assert len(bank.words_by_key) == 608
        assert all(w.get("phonetic") for w in bank.words_by_key.values())
        assert all(
            len(w.get("phrases", [])) >= 2 and not any("learn the word" in p["en"] for p in w["phrases"])
            for w in bank.words_by_key.values()
        )

        unit = client.get("/api/vocab/unit/en_9_u5")
        assert unit.status_code == 200
        words = unit.json()["words"]
        assert len(words) == 12
        assert all(w.get("phrases") and len(w["phrases"]) >= 2 for w in words)

        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # initial snapshot
            ws.send_json({"type": "vocab.start", "mode": "shadow", "source": "en_9_u5", "count": 2, "speak": False})
            state_ev = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev.get("type") == "vocab.state":
                    state_ev = ev
                    break
            assert state_ev is not None and state_ev["active"] is True and state_ev["total"] == 2
            ws.send_json({"type": "vocab.stop"})
