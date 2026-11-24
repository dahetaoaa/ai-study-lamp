"""内置题库秒判（整页模板 + 无模板单题模糊检索）与未命中实时回退测试。"""

from __future__ import annotations

import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.engine import Engine
from app.grading.bank import QuestionBank, enrich_question_from_bank
from app.grading.judge import explain_with_bank_messages, local_bank_verdict
from app.state import Session
from app.vision.matcher import TemplateLibrary


class _RecSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.events = []

    async def emit(self, event):
        self.events.append(event)
        await super().emit(event)


def test_question_bank_lookup_hits_reformatted_and_cross_page_questions():
    s = Settings(_env_file=None)
    lib = TemplateLibrary(s.templates_dir)
    lib.load()
    bank = QuestionBank.from_library(lib)
    assert len(bank.entries) >= 50

    # 1. 即使题号重编（改成 99）、题干有少量 OCR 空格/标点差异，也能准确命中题库
    ocr_q = {
        "id": "free_q1",
        "number": "99",
        "type": "choice",
        "stem": "99. 抛物线 $ y = (x + 1)^2 + 2 $ 的顶点坐标为（ ）",
        "options": ["A. $(-1, 2)$", "B. $(1, 2)$", "C. $(1, -2)$", "D. $(2, 1)$"],
        "tag": "",
    }
    hit = bank.lookup(ocr_q, subject="math")
    assert hit is not None
    assert hit.reference_answer == "A"
    enriched = enrich_question_from_bank(ocr_q, hit)
    assert enriched["reference_answer"] == "A"
    assert enriched["tag"]  # 自动补齐知识点 tag 用于知识图谱联动

    # 2. 跨页缺选项/缺原文的阅读理解题（如 p7 Q63 只有 A 选项）命中后自动补齐全部选项和原文
    cross_q = {
        "id": "free_q63",
        "number": "63",
        "type": "choice",
        "stem": "63. Which of the following is TRUE about swifts?",
        "options": ["A. Swifts don't usually live on land because of their wings."],
        "tag": "",
    }
    hit63 = bank.lookup(cross_q, subject="en")
    assert hit63 is not None
    assert hit63.reference_answer == "C"
    enriched63 = enrich_question_from_bank(cross_q, hit63)
    assert len(enriched63["options"]) == 4
    assert enriched63["passage"]  # 补齐阅读理解原文

    # 3. 题库外全新陌生题目必须不误命中，走实时回退
    novel_q = {
        "id": "free_novel",
        "number": "1",
        "type": "choice",
        "stem": "1. 已知正方体棱长为 5 cm，其表面积是多少平方厘米？（ ）",
        "options": ["A. 100", "B. 125", "C. 150", "D. 25"],
    }
    assert bank.lookup(novel_q, subject="math") is None


@pytest.mark.asyncio
async def test_engine_bank_instant_verdict_and_streaming_explain_with_answer():
    seen_payloads = []

    async def fake_stream(messages, **kwargs):
        seen_payloads.append((messages[0]["content"], json.loads(messages[-1]["content"])))
        yield "本题考查一元二次方程根的求法，"
        yield "移项开平方得 $x=\\pm 1$，故正确答案选 A。"

    settings = Settings(_env_file=None, tts_provider="mock", question_bank_enabled=True)
    session = _RecSession(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace(stream=fake_stream))
    item = {"question_uid": "q2", "capture_id": "cap1", "answer_quads": [], "mark_pos": [1, 1]}
    session.data["questions"]["q2"] = dict(item)
    session.data["captures"]["cap1"] = {}
    engine.captures["cap1"] = {
        "items": {"q2": item},
        "started": perf_counter(),
        "timings_ms": {},
        "verdict_count": 0,
        "question_count": 1,
    }
    engine.hwr.recognize = AsyncMock(return_value=("C", False))

    q = {
        "id": "q2",
        "type": "choice",
        "stem": "方程 $x^2-1=0$ 的解是（ ）",
        "options": ["A. $x_1=1, x_2=-1$", "B. $x=0$", "C. $x=1$", "D. $x=-1$"],
        "reference_answer": "A",
        "answer_display": "A",
        "tag": "直接开平方法",
    }
    status = await engine.grade_question("cap1", q, {"is_blank": False, "blocks": [{"jpeg": b"img"}]})
    assert status == "wrong"

    # 验证事件顺序：question.verdict 在 question.explain_delta 之前（本地 0ms 秒判，云端只负责流式讲解）
    ev_types = [e["type"] for e in session.events]
    assert ev_types.index("question.verdict") < ev_types.index("question.explain_delta")
    vd = next(e for e in session.events if e["type"] == "question.verdict")
    assert vd["source"] == "bank"
    assert vd["model_answer"] == "A"
    assert vd["status"] == "wrong"

    # 验证标准答案已传给 LLM 辅助讲解，且无 JSON 协议混入正文
    assert len(seen_payloads) == 1
    assert seen_payloads[0][1]["标准答案"] == "A"
    assert seen_payloads[0][1]["已判定结果"] == "错误"
    assert "移项开平方" in session.data["questions"]["q2"]["explain_text"]


@pytest.mark.asyncio
async def test_engine_novel_question_falls_back_to_realtime_llm_judge():
    seen_payloads = []

    async def fake_stream(messages, **kwargs):
        seen_payloads.append(json.loads(messages[-1]["content"]))
        yield "正方体有 6 个面，表面积为 $6\\times 5^2=150$，选 C。\n<<<VERDICT>>>\n"
        yield json.dumps({"status": "right", "model_answer": "C", "student_display": "C", "error_note": None, "board_steps": []})

    settings = Settings(_env_file=None, tts_provider="mock", question_bank_enabled=True)
    session = _RecSession(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace(stream=fake_stream))
    item = {"question_uid": "qn", "capture_id": "cap2", "answer_quads": [], "mark_pos": [1, 1]}
    session.data["questions"]["qn"] = dict(item)
    session.data["captures"]["cap2"] = {}
    engine.captures["cap2"] = {
        "items": {"qn": item},
        "started": perf_counter(),
        "timings_ms": {},
        "verdict_count": 0,
        "question_count": 1,
    }
    engine.hwr.recognize = AsyncMock(return_value=("C", False))

    novel_q = {
        "id": "qn",
        "type": "choice",
        "stem": "正方体棱长为 5 cm，表面积是多少？",
        "options": ["A. 100", "B. 125", "C. 150", "D. 25"],
    }
    status = await engine.grade_question("cap2", novel_q, {"is_blank": False, "blocks": [{"jpeg": b"img"}]})
    assert status == "right"
    assert "标准答案" not in seen_payloads[0]
    vd = next(e for e in session.events if e["type"] == "question.verdict")
    assert vd["source"] == "cloud_llm"
    assert vd["model_answer"] == "C"
    assert "150" in session.data["questions"]["qn"]["explain_text"]


def test_section_normalization_and_inference():
    from app.grading.bank import infer_question_section, normalize_section_title

    assert normalize_section_title("一、单选题") == "选择题"
    assert normalize_section_title("二、填空题（每小题4分，共24分）") == "填空题"
    assert normalize_section_title("三、解答题") == "解答题"
    assert normalize_section_title("第二部分(非选择题）") == ""
    assert normalize_section_title("（每小题3分，共30分）") == ""
    assert normalize_section_title("第二节完形填空从每小题所给的A、B、C三个选项中") == "完形填空"
    assert normalize_section_title("IV.阅读单选") == "阅读理解"
    assert normalize_section_title("VI.看图写句根据每小题所提供的图画情景") == "看图写句"

    assert infer_question_section({"type": "choice", "passage_id": "P_cloze"}, subject="en") == "完形填空"
    assert infer_question_section({"type": "text", "passage_id": "P_readE", "tag": "汉译英"}, subject="en") == "任务型阅读"
    assert infer_question_section({"type": "choice"}, subject="en") == "单项选择"
    assert infer_question_section({"type": "math"}, subject="math") == "解答题"
    assert infer_question_section({"type": "fill", "section": "二、填空题"}, subject="math") == "填空题"

