"""Unit tests for Batch 1B optimizations: multimodal diagram judge, 0ms blank local verdict,
rectify caching, and fill/solution stem isolation & ink-gate preservation."""

from __future__ import annotations

import base64
import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

from app.config import Settings
from app.engine import Engine
from app.grading.hwr_client import _FREEFORM_PROMPT
from app.grading.judge import judge_messages
from app.state import Session
from app.vision.freeform_ink_gate import prepare_freeform_answer_blocks
from app.vision.freeform_segmenter import build_freeform_page_from_lines, build_freeform_page_from_vlm_json


def test_judge_messages_multimodal_question_jpeg_and_plain_str():
    q = {"type": "choice", "stem": "如图，求角度", "options": ["A. 30°", "B. 60°"], "has_diagram": True}
    plain = judge_messages(q, "B", False, low_confidence=False, question_jpeg=None)
    assert isinstance(plain[-1]["content"], str)
    assert json.loads(plain[-1]["content"])["含配图"] is True

    jpeg_bytes = b"\xff\xd8\xff\xe0dummy-jpeg"
    mm = judge_messages(q, "B", False, low_confidence=False, question_jpeg=jpeg_bytes)
    content = mm[-1]["content"]
    assert isinstance(content, list)
    assert len(content) == 2
    assert content[0]["type"] == "text"
    assert json.loads(content[0]["text"])["学生作答"] == "B"
    assert content[1]["type"] == "image_url"
    expected_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    assert content[1]["image_url"]["url"] == expected_url


def test_freeform_segmenter_skips_question_jpeg_for_plain_choice_and_fill():
    warped = np.full((1000, 800, 3), 245, np.uint8)
    parsed = {
        "questions": [
            {
                "number": "1",
                "type": "choice",
                "stem": "1 + 1 = ( )",
                "options": ["A. 1", "B. 2"],
                "has_figure": False,
                "bbox": [50, 50, 700, 150],
                "answer_bbox": [300, 55, 380, 95],
            },
            {
                "number": "2",
                "type": "fill",
                "stem": "x = ____",
                "has_figure": False,
                "bbox": [50, 180, 700, 260],
                "answer_bbox": [200, 190, 340, 240],
            },
            {
                "number": "3",
                "type": "choice",
                "stem": "如图，求面积",
                "options": ["A. 2", "B. 4"],
                "has_figure": True,
                "bbox": [50, 280, 700, 420],
                "answer_bbox": [300, 285, 380, 325],
            },
            {
                "number": "4",
                "type": "solution",
                "stem": "解方程 x^2 = 4。",
                "has_figure": False,
                "bbox": [50, 450, 700, 700],
                "answer_bbox": [50, 500, 700, 700],
            },
            {
                "number": "5",
                "type": "writing",
                "stem": "Write a short letter.",
                "has_figure": False,
                "bbox": [50, 720, 700, 950],
                "answer_bbox": [50, 780, 700, 950],
            },
        ]
    }
    _, page, crops = build_freeform_page_from_vlm_json(parsed, warped, 800, 1000)
    qs = page["questions"]
    assert crops[qs[0]["id"]]["question_jpeg"] is None
    assert crops[qs[1]["id"]]["question_jpeg"] is None
    assert isinstance(crops[qs[2]["id"]]["question_jpeg"], bytes)
    assert isinstance(crops[qs[3]["id"]]["question_jpeg"], bytes)
    assert isinstance(crops[qs[4]["id"]]["question_jpeg"], bytes)


async def test_blank_scored_question_verdict_is_local_zero_ms_without_cloud_call():
    settings = Settings(_env_file=None, tts_provider="mock")
    session = Session(settings)
    events = []

    async def emit(ev):
        events.append(ev)
        await Session.emit(session, ev)

    session.emit = emit
    stream_calls = []

    async def stream(messages, **kwargs):
        stream_calls.append(messages)
        yield '{"status":"blank"}\n'

    engine = Engine(settings, session, None, None, SimpleNamespace(stream=stream))
    item = {
        "question_uid": "q_blank",
        "capture_id": "cap_b",
        "answer_quads": [[[10, 10], [50, 10], [50, 30], [10, 30]]],
        "mark_pos": [50, 20],
        "mark_quad": [[10, 10], [50, 10], [50, 30], [10, 30]],
    }
    session.data["questions"]["q_blank"] = dict(item)
    session.data["captures"]["cap_b"] = {}
    engine.captures["cap_b"] = {
        "items": {"q_blank": item},
        "started": perf_counter(),
        "timings_ms": {},
        "verdict_count": 0,
        "question_count": 1,
        "freeform": True,
    }

    res = await engine.grade_question(
        "cap_b",
        {"id": "q_blank", "type": "fill", "stem": "2 + 2 = ____"},
        {"is_blank": True, "blocks": [{"jpeg": b"x"}]},
    )
    assert res == "blank"
    assert len(stream_calls) == 0
    assert [e["type"] for e in events] == ["question.ocr", "question.verdict", "question.explain_done"]
    verdict_ev = events[1]
    assert verdict_ev["status"] == "blank"
    assert verdict_ev["is_blank"] is True
    assert verdict_ev["source"] == "local"
    assert events[2]["full_text"] == ""
    assert events[2]["board_steps"] == []

    # writing 题即使空白仍走云端点评
    w_item = {**item, "question_uid": "q_write"}
    session.data["questions"]["q_write"] = dict(w_item)
    engine.captures["cap_b"]["items"]["q_write"] = w_item
    engine.captures["cap_b"]["question_count"] = 2
    res_w = await engine.grade_question(
        "cap_b",
        {"id": "q_write", "type": "writing", "stem": "Write a story."},
        {"is_blank": True, "blocks": [{"jpeg": b"x"}]},
    )
    assert res_w == "blank"
    assert len(stream_calls) == 1


async def test_engine_capture_caches_rectify_paper_and_forwards_when_supported():
    settings = Settings(_env_file=None, tts_provider="mock", freeform_ocr_enabled=True)
    session = Session(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace())

    img = np.full((600, 800, 3), 240, np.uint8)
    fake_warped = np.full((1980, 1400, 3), 245, np.uint8)
    fake_rect = (fake_warped, np.eye(3), np.zeros((4, 2), np.float32), 1400, 1980)

    received = {}

    async def fake_extract(image, *, pre_rectified=None):
        received["pre_rectified"] = pre_rectified
        return None

    engine.page_ocr.extract_page = fake_extract

    with patch("app.engine.rectify_paper", return_value=fake_rect) as mock_rect:
        out = await engine.capture(img, grade=False)
        await engine.tasks[out["capture_id"]]

    assert mock_rect.call_count == 1
    assert received["pre_rectified"] is fake_rect
    await engine.close()


def test_hwr_freeform_prompt_ignores_crossed_out_strokes():
    assert "忽略划掉或涂黑的废笔迹" in _FREEFORM_PROMPT


def test_multiline_handwritten_math_solution_not_merged_into_stem_or_erased():
    page_w, page_h = 1400, 1980
    warped = np.full((page_h, page_w, 3), 248, np.uint8)

    # 印刷题干行（y = 200..236）
    cv2.putText(warped, "15. (6) Solve: x^2 - 3x + 2 = 0.", (100, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)

    # 模拟学生手写多行解答：含汉字“解：”区域、手写方程、以及分式分数线
    cv2.putText(warped, "Sol:", (110, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (35, 35, 35), 2)
    cv2.putText(warped, "(x - 1)(x - 2) = 0", (200, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (35, 35, 35), 2)
    # 手写分式 x = (3 +/- 1) / 2，含一条 65px 水平分数线（不能被当成印刷横线抹掉！）
    cv2.putText(warped, "3 + 1", (210, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 2)
    cv2.line(warped, (205, 405), (275, 405), (30, 30, 30), 2)
    cv2.putText(warped, "2", (232, 435), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 2)
    cv2.putText(warped, "x1 = 1, x2 = 2", (110, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (35, 35, 35), 2)

    # 下一题在 y = 1100
    cv2.putText(warped, "16. Next question.", (100, 1130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)

    # 模拟 PaddleOCR-VL 顺带识别出了印刷题干与手写解答步骤块（含汉字 "解：" 和方程行）
    lines = [
        {"box": [100, 200, 720, 236], "text": "15. (6分) 解方程：$x^2 - 3x + 2 = 0$。"},
        {"box": [105, 285, 520, 325], "text": "解：$(x-1)(x-2)=0$"},
        {"box": [200, 365, 285, 442], "text": "$\\frac{3+1}{2}$"},
        {"box": [105, 470, 380, 510], "text": "$x_1=1, x_2=2$"},
        {"box": [100, 1100, 420, 1136], "text": "16. 下一道题。"},
    ]

    _, page, crops = build_freeform_page_from_lines(lines, warped, page_w, page_h)
    q15 = page["questions"][0]
    assert q15["number"] == "15"
    assert q15["type"] == "solution"
    # 手写步骤不能并入 stem
    assert "解：" not in q15["stem"]
    assert "x_1=1" not in q15["stem"]
    assert "解方程" in q15["stem"]

    # 向下留白放宽至 0.30 * page_h（覆盖到手写末行 + 0.30 * 1980 并截断于 next_top - 10）
    assert q15["bbox"][1] + q15["bbox"][3] >= 1050
    assert q15["answer_areas"][0]["bbox"][1] >= 236

    crop15 = crops[q15["id"]]
    assert crop15["is_blank"] is False
    assert crop15["clean_ink_pixels"] >= 200
    assert len(crop15["handwriting_blocks"]) == 3

    # 单独验证 ink gate 对 solution 下方作答区（含分数线、汉字“解：”、Spotting 方程块）不会整行清零
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    frac_only = np.full((300, 600), 248, np.uint8)
    cv2.putText(frac_only, "15. (6) Solve:", (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 25, 2)
    # 只画一条手写分数线（60px 宽）和手写数字，并传入对应的 Spotting OCR 块
    cv2.line(frac_only, (150, 120), (210, 120), 25, 2)
    cv2.putText(frac_only, "1", (172, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 25, 2)
    cv2.putText(frac_only, "2", (172, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 25, 2)
    frac_bgr = cv2.cvtColor(frac_only, cv2.COLOR_GRAY2BGR)
    gate_sol = prepare_freeform_answer_blocks(
        frac_bgr,
        frac_only,
        [{"id": "a1", "bbox": [30, 32, 540, 240], "hint": "math_steps"}],
        "solution",
        ocr_text_boxes=[
            {"box": [40, 8, 280, 34], "text": "15. (6分) 解方程"},
            {"box": [140, 82, 220, 155], "text": "解：$\\frac{1}{2}$"},
        ],
    )
    assert gate_sol["is_blank"] is False
    assert gate_sol["clean_ink_pixels"] >= 80
    # 确认分数线所在坐标行 y=120 确实留存有效墨迹（未当作印刷横线抹除）
    assert gate_sol["ink_bbox"] is not None
    ix, iy, iw, ih = gate_sol["ink_bbox"]
    assert ix <= 155 and ix + iw >= 205
    assert iy <= 120 < iy + ih


def test_fill_handwriting_on_underline_excluded_from_stem_and_fraction_bar_preserved():
    page_w, page_h = 1400, 1980
    warped = np.full((page_h, page_w, 3), 248, np.uint8)

    # 印刷题干与下划线
    cv2.putText(warped, "11. Value of x is", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2)
    cv2.line(warped, (410, 306), (590, 306), (25, 25, 25), 2)
    # 下划线上方手写分式（含框中上部的分数线 y=276，下划线在 y=306）
    cv2.putText(warped, "x+1", (465, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.line(warped, (460, 276), (520, 276), (25, 25, 25), 2)
    cv2.putText(warped, "2", (482, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)

    lines = [
        {"box": [100, 272, 390, 305], "text": "11. 若方程有解，则 x ="},
        {"box": [455, 252, 535, 302], "text": "平行四边形"},
    ]
    _, page, crops = build_freeform_page_from_lines(lines, warped, page_w, page_h)
    q11 = page["questions"][0]
    assert q11["type"] == "fill"
    assert "平行四边形" not in q11["stem"]
    assert len(q11["handwriting_blocks"]) == 1
    assert q11["handwriting_blocks"][0]["text"] == "平行四边形"

    crop11 = crops[q11["id"]]
    assert crop11["is_blank"] is False
    assert crop11["clean_ink_pixels"] >= 60

    # 直接验证 fill 框中上部的水平分数线（宽度 45px，y=18 < sh*0.55）不会被抹掉，而底部 y=48 下划线正常抹除
    fill_img = np.full((120, 300), 248, np.uint8)
    # 底部印刷下划线 y=74 (box y=30..84, sh=54, local y=44 >= 54*0.55=29.7)
    cv2.line(fill_img, (60, 74), (240, 74), 25, 2)
    # 框中上部仅一条手写分数线 y=46 (local y=16 < 29.7)，宽 50px
    cv2.line(fill_img, (125, 46), (175, 46), 25, 2)
    fill_bgr = cv2.cvtColor(fill_img, cv2.COLOR_GRAY2BGR)
    res_fill = prepare_freeform_answer_blocks(
        fill_bgr,
        fill_img,
        [{"id": "a1", "bbox": [60, 30, 180, 54], "hint": "fill_blank"}],
        "fill",
        ocr_text_boxes=[],
    )
    assert res_fill["is_blank"] is False
    assert res_fill["ink_bbox"] is not None
    assert res_fill["ink_bbox"][1] <= 46 < res_fill["ink_bbox"][1] + res_fill["ink_bbox"][3]


def test_structured_json_schema_parser_and_reconcile_verdict():
    from app.grading.judge import JUDGE_RESPONSE_FORMAT, FirstLineParser, reconcile_verdict

    assert JUDGE_RESPONSE_FORMAT["type"] == "json_schema"
    assert JUDGE_RESPONSE_FORMAT["json_schema"]["strict"] is True
    assert "board_steps" in JUDGE_RESPONSE_FORMAT["json_schema"]["schema"]["properties"]

    # 验证 json_schema 模式下 explanation 能被实时逐块流式解码（含跨 chunk 转义字符与 \\uXXXX）
    parser = FirstLineParser()
    chunks = [
        '{"explanation": "第一空 by hand，',
        '第二空 for processing，选 A。\\',
        'n学生填 \\u0042 与正确答案不符。",',
        ' "model_answer": "A", "status": "right", "student_display": "B", "error_note": null,',
        ' "board_steps": [{"latex": "x^2-1=0", "label": "移项"}]}',
    ]
    streamed = []
    for ch in chunks:
        v, t = parser.feed(ch)
        assert v is None
        if t:
            streamed.append(t)
    assert len(streamed) >= 2
    full_exp = "".join(streamed)
    assert full_exp == "第一空 by hand，第二空 for processing，选 A。\n学生填 B 与正确答案不符。"

    data = parser.finish()
    assert data is not None
    assert data["model_answer"] == "A"
    assert "_explanation" not in data  # 已经流式输出完毕，不再重复发整段
    assert data["board_steps"] == [{"latex": "x^2-1=0", "label": "移项"}]

    # 验证真流式 explain-first + <<<VERDICT>>> 协议（跨 chunk 分隔符不泄漏至正文）
    ef_parser = FirstLineParser()
    ef_chunks = [
        "方程 $x^2-1=0$ 解得 $x=\\pm 1$，",
        "学生漏了负根。\n<<<VER",
        "DICT>>>\n",
        '{"status":"wrong","model_answer":"A","student_display":"C","error_note":"漏负根","board_steps":[{"latex":"x=\\\\pm 1","label":"开方"}]}',
    ]
    ef_deltas = []
    for ch in ef_chunks:
        v, t = ef_parser.feed(ch)
        assert v is None
        if t:
            ef_deltas.append(t)
    assert len(ef_deltas) >= 2
    assert "".join(ef_deltas) == "方程 $x^2-1=0$ 解得 $x=\\pm 1$，学生漏了负根。"
    assert "<<<VERDICT>>>" not in "".join(ef_deltas)
    ef_v = ef_parser.finish()
    assert ef_v["status"] == "wrong" and ef_v["model_answer"] == "A"
    assert ef_v["board_steps"] == [{"latex": "x=\\pm 1", "label": "开方"}]

    # 确定性校验把 "model_answer=A, student=B, status=right" 纠正为 wrong
    fixed = reconcile_verdict(data, {"type": "choice"}, "B", blank=False, low=False)
    assert fixed["status"] == "wrong"

    # 若一致且有误填 error_note，自动清除 error_note
    ok_fixed = reconcile_verdict(
        {"status": "wrong", "model_answer": "C", "error_note": "误报"},
        {"type": "choice"},
        "C",
        blank=False,
        low=False,
    )
    assert ok_fixed["status"] == "right"
    assert ok_fixed["error_note"] is None


def test_freeform_only_bypasses_template_library():
    import asyncio
    from unittest.mock import MagicMock

    s = Settings(_env_file=None, freeform_only=True, freeform_ocr_enabled=True, camera_backend="mock", auto_capture=False)
    lib = MagicMock()
    lib.match = MagicMock(side_effect=AssertionError("freeform_only 模式下不应调用 template library.match"))
    sess = Session(s)
    eng = Engine(s, sess, None, lib, SimpleNamespace(settings=s))
    assert eng.detector.library is None
    img = np.full((120, 120, 3), 240, np.uint8)
    with patch("app.engine.rectify_paper", return_value=(img, np.eye(3), None, 120, 120)), patch.object(
        eng, "spawn", lambda cid, coro: coro.close()
    ):
        res = asyncio.run(eng.capture(img, grade=False))
    assert res["capture_id"].startswith("cap_")
    lib.match.assert_not_called()


