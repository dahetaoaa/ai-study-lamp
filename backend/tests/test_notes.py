"""笔记检查模块单测：预设模板解析、纯文本 OCR 拼装、自动抓拍路由、去重与 API。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.engine import Engine
from app.knowledge.service import get_overview_payload
from app.main import create_app
from app.notes import NOTE_TEMPLATE, blank_note_evaluation, note_eval_messages, parse_note_evaluation
from app.state import Session
from app.vision.autocapture import AutoDetector
from app.vision.page_ocr import _blocks_to_plain_text
from app.vision.stability import DetectionConfig


class RecordingSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.events = []

    async def emit(self, event):
        self.events.append(event)
        await super().emit(event)


def make_note_image(seed: int = 1) -> np.ndarray:
    """生成带高对比度模拟文字线条的白纸图像（供单测与稳定检测使用）。"""
    img = np.full((720, 960, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (40, 30), (920, 690), (255, 255, 255), -1)
    for row in range(8):
        y = 90 + row * 70 + (seed * 3)
        cv2.putText(
            img,
            f"Note line {row + 1} x^2 - 3x = 0 (seed {seed})",
            (80, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
    return img


def test_parse_note_evaluation_reconciles_score_grade_and_order():
    raw = """```json
    {
      "detected_topic": "九年级数学 · 一元二次方程解法",
      "score": 999,
      "grade": "待完善",
      "completeness_summary": "标题和公式较完整，缺少易错反思与方法小结。",
      "template_checks": [
        {"key": "core_knowledge", "status": "complete", "score": 28, "finding": "写清了因式分解法步骤。", "suggestion": "保持。"},
        {"key": "title_meta", "status": "complete", "score": 15, "finding": "写明了章节标题与日期。", "suggestion": "保持。"},
        {"key": "worked_examples", "status": "partial", "score": 18, "finding": "有例题但跳过移项步骤。", "suggestion": "补全移项过程。"},
        {"key": "pitfalls_reflection", "status": "missing", "score": 0, "finding": "未记录丢根易错点。", "suggestion": "用红笔补上不能随便同除x的提醒。"},
        {"key": "summary_structure", "status": "partial", "score": 6, "finding": "条目清晰但无结尾小结。", "suggestion": "末尾加两句方法口诀。"}
      ],
      "missing_items": ["易错点反思", "结尾小结"],
      "suggestions": ["补全例题移项步骤", "红笔标注丢根陷阱"]
    }
    ```"""
    parsed = parse_note_evaluation(raw)
    assert [c["key"] for c in parsed["template_checks"]] == [s["key"] for s in NOTE_TEMPLATE["sections"]]
    assert parsed["score"] == 15 + 28 + 18 + 0 + 6
    assert parsed["grade"] == "合格"
    assert parsed["detected_topic"] == "九年级数学 · 一元二次方程解法"
    assert len(parsed["suggestions"]) == 2


def test_blank_note_evaluation_returns_zero():
    res = blank_note_evaluation("")
    assert res["score"] == 0
    assert res["grade"] == "待完善"
    assert len(res["template_checks"]) == len(NOTE_TEMPLATE["sections"])
    assert all(c["status"] == "missing" for c in res["template_checks"])


def test_note_eval_messages_embeds_fixed_template():
    msgs = note_eval_messages("第二十一章 一元二次方程\n因式分解法")
    assert msgs[0]["role"] == "system"
    for sec in NOTE_TEMPLATE["sections"]:
        assert sec["key"] in msgs[0]["content"]
        assert sec["name"] in msgs[0]["content"]
    assert "因式分解法" in msgs[1]["content"]


def test_blocks_to_plain_text_orders_lines_and_strips_tags():
    blocks = [
        {"box": [300, 102, 520, 130], "text": "2026-11-24"},
        {"box": [60, 100, 280, 132], "text": "第二十一章 一元二次方程"},
        {"box": [60, 180, 480, 210], "text": "<|LOC_1|>1. 因式分解法：先移项再提公因式"},
    ]
    text = _blocks_to_plain_text(blocks)
    assert text == "第二十一章 一元二次方程 2026-11-24\n1. 因式分解法：先移项再提公因式"


def test_autodetector_skip_template_accepts_notes_page():
    det = AutoDetector(None, DetectionConfig(stable_seconds=0.05, fast_stable_seconds=0.05), allow_freeform=False)
    img = make_note_image(1)
    captured = None
    state = {}
    for step_idx in range(6):
        state, candidate, match = det.step(img, 1.0 + step_idx * 0.05, skip_template=True)
        if candidate is not None:
            captured = candidate
            assert match is None
            break
    assert captured is not None
    assert state.get("reason") == "ready"
    assert state.get("mode") == "notes"


async def test_engine_capture_note_pipeline_dedup_and_overview_sync():
    settings = Settings(_env_file=None, tts_provider="mock")
    session = RecordingSession(settings)

    eval_json = json.dumps(
        {
            "detected_topic": "九年级数学 · 一元二次方程",
            "score": 84,
            "grade": "良好",
            "completeness_summary": "结构清楚，核心解法和例题齐全，建议补一条丢根易错提醒。",
            "template_checks": [
                {"key": "title_meta", "status": "complete", "score": 14, "finding": "标题明确", "suggestion": "保持"},
                {"key": "core_knowledge", "status": "complete", "score": 27, "finding": "公式与步骤准确", "suggestion": "保持"},
                {"key": "worked_examples", "status": "complete", "score": 23, "finding": "例题过程完整", "suggestion": "保持"},
                {"key": "pitfalls_reflection", "status": "partial", "score": 12, "finding": "未注明x=0情况", "suggestion": "红笔补充x可能为0"},
                {"key": "summary_structure", "status": "complete", "score": 8, "finding": "分层清晰", "suggestion": "保持"},
            ],
            "missing_items": ["x=0 丢根警示"],
            "suggestions": ["在例题旁用红笔标出不能直接两边同除未知数", "末尾补一句先移项再因式分解口诀"],
        },
        ensure_ascii=False,
    )

    async def fake_stream(messages, **kwargs):
        assert "标准五要素课堂笔记模板" in messages[0]["content"]
        yield eval_json

    engine = Engine(settings, session, None, None, SimpleNamespace(stream=fake_stream))
    engine.page_ocr.extract_plain_text = AsyncMock(
        return_value=("21.2.3 因式分解法\n例：解方程 x²=3x\n移项得 x²-3x=0\nx(x-3)=0, x₁=0, x₂=3", "ocr_vllm:PaddleOCR-VL-1.6")
    )

    img = make_note_image(2)
    res1 = await engine.capture_note(img, source="auto")
    note_id = res1["note_id"]
    await asyncio.wait_for(engine.note_tasks[note_id], 5)

    ev_types = [e["type"] for e in session.events]
    assert "note.captured" in ev_types
    assert "note.ocr_done" in ev_types
    assert "note.evaluated" in ev_types

    saved = session.data["notes"][note_id]
    assert saved["status"] == "done"
    assert saved["score"] == 84
    assert saved["grade"] == "良好"
    assert "因式分解法" in saved["ocr_text"]

    # 同页再次抓拍应直接去重复用
    res2 = await engine.capture_note(img, source="auto")
    assert res2["reused"] is True and res2["note_id"] == note_id
    assert any(e["type"] == "note.reused" and e["note_id"] == note_id for e in session.events)

    # 总览页的笔记得分应联动更新为本次检查结果
    overview = get_overview_payload(session.data)
    assert overview["tasks"]["notes"]["last_score"] == 84
    assert overview["tasks"]["notes"]["checked_count"] == 1
    await engine.close()


def test_notes_http_and_ws_endpoints():
    settings = Settings(_env_file=None, camera_backend="mock", tts_provider="mock", auto_capture=False)
    app = create_app(settings)
    with TestClient(app) as client:
        tpl = client.get("/api/notes/template")
        assert tpl.status_code == 200
        body = tpl.json()
        assert body["max_score"] == 100 and len(body["sections"]) == 5

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["mode"]["capture_target"] == "homework"
            ws.send_json({"type": "session.set_mode", "capture_target": "notes"})
            updated = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev.get("type") == "session.snapshot":
                    updated = ev
                    break
            assert updated is not None
            assert updated["mode"]["capture_target"] == "notes"
