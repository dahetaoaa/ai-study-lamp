"""Confirmed correctness regressions from the 7ada1e6..3906f14 review."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import httpx
import numpy as np
import pytest

from app.config import Settings
from app.engine import Engine
from app.grading.bank import QuestionBank
from app.grading.judge import FirstLineParser, exact_match, local_bank_verdict
from app.state import Session
from app.vision import page_ocr, streaming_pipeline
from app.vision.freeform_ink_gate import prepare_freeform_answer_blocks
from app.vision.freeform_segmenter import (
    _extract_options_from_texts, _parse_paddle_vl_blocks,
    build_freeform_page_from_lines, build_freeform_page_from_vlm_json,
)
from app.vision.paper_rectify import order_quad, rectify_paper
from app.vision.streaming_pipeline import FreeformPrefetcher, PrefetchHandle, _norm


def make_bank(*questions):
    return QuestionBank.from_library(SimpleNamespace(papers={
        str(i): {"paper_id": str(i), "subject": q.get("subject", "math"),
                 "passages": {"p": q.get("passage", "")},
                 "pages": [{"questions": [{"id": "q", "number": "1", "type": "choice",
                                           "reference_answer": "A", "passage_id": "p", **q}]}]}
        for i, q in enumerate(questions)
    }))


@pytest.mark.parametrize("original,changed", [
    ("计算 x-12 的结果是（ ）", "计算 x12 的结果是（ ）"),
    ("计算 1.5 乘 2 的结果是（ ）", "计算 15 乘 2 的结果是（ ）"),
    ("判断下列说法正确的是（ ）", "判断下列说法不正确的是（ ）"),
    ("已知正方体棱长为 5 cm，求表面积", "已知正方体棱长为 6 cm，求表面积"),
    ("Choose: now here or there?", "Choose: nowhere or there?"),
])
def test_bank_rejects_similar_but_different_conditions(original, changed):
    bank = make_bank({"stem": original, "options": ["A. 1", "B. 2"]})
    assert bank.lookup({"type": "choice", "stem": changed, "options": ["A. 1", "B. 2"]}) is None


def test_bank_checks_all_candidates_and_context_not_just_top_six():
    stem = "Which of the following is true about the writer?"
    qs = [{"stem": stem, "reference_answer": "A", "passage": "First story"} for _ in range(7)]
    bank = make_bank(*qs, {"stem": stem, "reference_answer": "B", "passage": "Other story"})
    assert bank.lookup({"stem": stem, "number": "1", "type": "choice"}) is None
    hit = bank.lookup({"stem": stem, "type": "choice", "passage": "Other story"})
    assert hit.reference_answer == "B"


def test_bank_rejects_changed_options_and_short_placeholder():
    bank = make_bank({"stem": "请计算这道题的结果（ ）", "options": ["A. 1", "B. 2"]})
    assert bank.lookup({"stem": "请计算这道题的结果（ ）", "options": ["A. 2", "B. 1"]}) is None
    short = make_bank({"stem": "___", "options": ["A. would", "B. could"]})
    assert short.lookup({"stem": "___", "options": ["A. would", "B. could"]}) is None


@pytest.mark.parametrize("display", [None, "", [], ["A", "a"]])
def test_bank_display_is_scalar_and_not_python_list_repr(display):
    bank = make_bank({"stem": "Which word is the correct one?", "answer_display": display})
    assert bank.entries[0].answer_display == "A"


@pytest.mark.parametrize("reference,student", [("1.5", "15"), ("(1,2)", "12"), ("(0,1)", "[0,1]"), ("A", "a"), ("now here", "nowhere"), ("1 2", "12")])
def test_fill_instant_grading_preserves_mathematical_meaning(reference, student):
    q = {"type": "fill", "reference_answer": reference}
    assert not exact_match(q, student)
    assert local_bank_verdict(q, student) is None


def test_bank_nonstring_options_do_not_crash_lookup():
    bank = make_bank({"stem": "A complete printed question", "options": ["A. yes", "B. no"]})
    assert bank.lookup({"stem": "A complete printed question", "options": [None, 3]}) is None
    assert not make_bank({"stem": "A complete printed question", "options": [None, 3]}).entries


def test_choice_with_non_letter_reference_requires_cloud_review():
    assert local_bank_verdict({"type": "choice", "reference_answer": "x=2"}, "A") is None


@pytest.mark.parametrize("marker", ["<<<VERDICT>>>\n", "<<< VERDICT >>>\n", "< < < VERDICT > > >\n", ""])
@pytest.mark.parametrize("fence", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_explain_first_protocol_never_leaks_tail_json(marker, fence, chunk_size):
    data = {"status": "right", "model_answer": r"\sqrt{2}+\frac{1}{2}", "student_display": "A"}
    text = "这是先输出的讲解正文，应当实时可见。\n" + marker
    text += ("```json\n" if fence else "") + json.dumps(data, ensure_ascii=False, indent=2) + ("\n```" if fence else "")
    parser, body = FirstLineParser(), ""
    for pos in range(0, len(text), chunk_size):
        _, delta = parser.feed(text[pos:pos + chunk_size])
        body += delta
    verdict = parser.finish()
    assert verdict["status"] == "right"
    assert verdict["model_answer"] == data["model_answer"]
    assert body.strip() == "这是先输出的讲解正文，应当实时可见。"


def test_inline_verdict_without_marker_is_not_displayed():
    parser = FirstLineParser()
    body = ""
    for ch in '结果为 A。{"status":"right","model_answer":"A"}':
        _, delta = parser.feed(ch)
        body += delta
    assert parser.finish()["status"] == "right"
    assert body == "结果为 A。"


def test_math_less_than_does_not_block_explanation_streaming():
    parser = FirstLineParser()
    _, text = parser.feed("由 x < 0 可以推导后面的结论，这一段讲解仍然需要实时显示。" * 3)
    assert "推导后面的结论" in text


def test_null_student_display_does_not_discard_model_answer():
    result = FirstLineParser.parse('{"status":"right","model_answer":"B","student_display":null}')
    assert result["model_answer"] == "B" and result["student_display"] == ""


def test_verdict_parser_preserves_answer_when_latex_escape_is_invalid_json():
    value = FirstLineParser.parse(r'{"status":"right","model_answer":"\sqrt{2}"}')
    assert value["model_answer"] == r"\sqrt{2}"


def prefetch_slot():
    pre = FreeformPrefetcher(None, 100, 100, None, None)
    q = {"id": "q", "number": "1", "type": "choice", "stem": "Compute 200 + 300 = ( )",
         "options": ["A. 500", "B. 600"]}
    crop = {"is_blank": False, "blocks": [{"jpeg": b"original"}], "pre_ocr_handwriting": "A"}
    handle = PrefetchHandle("1", q, crop, _norm(q["stem"]))
    pre._slots["1"] = handle
    return pre, handle, deepcopy(q), deepcopy(crop)


@pytest.mark.parametrize("change", ["stem", "options", "crop", "bank", "pre_ocr"])
async def test_prefetch_rejects_semantic_and_hwr_input_changes(change):
    pre, handle, q, crop = prefetch_slot()
    if change == "stem":
        q["stem"] = q["stem"].replace("300", "301")
    elif change == "options":
        q["options"] = list(reversed(q["options"]))
    elif change == "crop":
        crop["blocks"][0]["jpeg"] = b"corrected answer region"
    elif change == "bank":
        q.update(reference_answer="B", bank_question_id="other")
    else:
        crop["pre_ocr_handwriting"] = "B"
    assert pre.take(q, crop) is None
    await pre.close()


async def test_prefetch_taken_before_hwr_done_publishes_final_protocol_flag():
    pre, handle, q, crop = prefetch_slot()
    release = asyncio.Event()
    async def recognize(*args, **kwargs):
        await release.wait()
        return "A", False
    async def stream(*args, **kwargs):
        yield "讲解"
    pre.hwr_client = SimpleNamespace(recognize=recognize)
    pre.model_clients = SimpleNamespace(stream=stream)
    pre.question_bank = object()
    q["reference_answer"] = handle.question["reference_answer"] = "A"
    handle.task = asyncio.create_task(pre._run_slot(handle))
    taken = pre.take(q, crop)
    assert taken is handle and not taken.hwr_done.is_set()
    release.set()
    await asyncio.wait_for(taken.hwr_done.wait(), 1)
    assert taken.explain_only
    await pre.close()


async def test_prefetch_cancel_wakes_hwr_and_stream_waiters():
    pre, handle, _, _ = prefetch_slot()
    waiting = asyncio.Event()
    async def recognize(*args, **kwargs):
        waiting.set()
        await asyncio.Event().wait()
    pre.hwr_client = SimpleNamespace(recognize=recognize)
    handle.task = asyncio.create_task(pre._run_slot(handle))
    await waiting.wait()
    await pre.close()
    await asyncio.wait_for(handle.hwr_done.wait(), 1)
    kind, error = await asyncio.wait_for(handle.queue.get(), 1)
    assert kind == "error" and isinstance(error, asyncio.CancelledError)


async def test_seal_prevents_late_segmentation_from_creating_slots(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def segment(*args):
        entered.set()
        release.wait(2)
        return {}, {"questions": [{"id": "q", "number": "1", "bbox": [0, 0, 20, 20]}, {}]}, {"q": {"is_blank": False}}
    monkeypatch.setattr(streaming_pipeline, "build_freeform_page_from_lines", segment)
    pre = FreeformPrefetcher(np.zeros((100, 100, 3), np.uint8), 100, 100, None, None)
    task = asyncio.create_task(pre._process_partial([], 90))
    pre._seg_tasks.add(task)
    await asyncio.to_thread(entered.wait, 1)
    try:
        await pre.seal()
        assert pre.take({"number": "1"}, {}) is None
    finally:
        release.set()
        await pre.close()
    assert task.done() and not pre._slots


class RecordingSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.events = []
    async def emit(self, event):
        self.events.append(event)
        await super().emit(event)


def grading_engine(stream, *, reference="A"):
    settings = Settings(_env_file=None, tts_provider="mock")
    session = RecordingSession(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace(stream=stream))
    q = {"id": "q", "number": "1", "type": "choice", "stem": "Pick the correct answer", "reference_answer": reference}
    item = {"question_uid": "q", "capture_id": "c", "answer_quads": [], "mark_pos": [1, 1]}
    session.data["questions"]["q"] = {**item, "status": "judging"}
    session.data["captures"]["c"] = {}
    engine.captures["c"] = {"items": {"q": item}, "started": perf_counter(), "timings_ms": {}, "verdict_count": 0, "question_count": 1}
    engine.hwr.recognize = AsyncMock(return_value=("A", False))
    return engine, session, q


@pytest.mark.parametrize("error", [TimeoutError(), httpx.ReadError("network"), ValueError("bad response"), RuntimeError("stream closed")])
async def test_bank_explanation_failure_preserves_verdict_and_partial_text(error):
    async def stream(*args, **kwargs):
        yield "已输出部分讲解"
        raise error
    engine, session, q = grading_engine(stream)
    status = await engine.grade_question("c", q, {"is_blank": False, "blocks": [{"jpeg": b"x"}]})
    assert status == "right" and session.data["questions"]["q"]["status"] == "right"
    assert [e["code"] for e in session.events if e["type"] == "error"] == ["EXPLANATION_FAILED"]
    assert len([e for e in session.events if e["type"] == "question.verdict"]) == 1
    assert session.events[-1]["full_text"] == "已输出部分讲解"


async def test_runtime_stream_error_is_isolated_to_question():
    async def stream(*args, **kwargs):
        raise RuntimeError("stream failed")
        yield ""
    engine, session, q = grading_engine(stream, reference=None)
    assert await engine.grade_question("c", q, {"is_blank": False, "blocks": [{}]}) is None
    assert session.events[-1]["type"] == "question.explain_done"
    assert session.data["questions"]["q"]["status"] == "idle"


async def test_grade_current_can_retry_failed_completed_capture():
    engine, session, _ = grading_engine(None)
    session.data["active_capture_id"] = "c"
    session.data["captures"]["c"]["grade_result"] = {"error_uids": ["q"]}
    engine.captures["c"].update(match=object(), grade_started=True)
    seen = []
    async def grade(cid):
        seen.append(engine.captures[cid]["grade_started"])
    engine.grade = grade
    await engine.grade_current()
    await asyncio.gather(*engine.tasks.values())
    assert seen == [False]


@pytest.mark.parametrize("footer", ["试卷第1页", "第 2 页", "第1/4页", "第 1 页，共 4 页"])
def test_footer_without_total_pages_is_not_handwriting(footer):
    from app.grading.hwr_client import parse_recognition
    from app.vision.freeform_segmenter import FOOTER_RE
    assert parse_recognition(json.dumps({"student_raw": footer, "low_confidence": False}), "fill", freeform=True) == ("", False)
    assert not FOOTER_RE.search("请参照第1页的示意图计算。")


def test_ocr_accepts_top_level_json_array():
    blocks = [{"box": [0, 0, 20, 20], "text": "1. Test"}]
    assert _parse_paddle_vl_blocks(json.dumps(blocks), 100, 100) == blocks


def test_seven_option_reading_pool_preserves_g():
    options = [f"{letter}. A possible sentence." for letter in "ABCDEFG"]
    assert _extract_options_from_texts(options) == options


@pytest.mark.parametrize("bad_box", [[0, 0, "bad", 10], [0, 0, float("nan"), 20], [0, 0, float("inf"), 20], [1], [20, 20, 0, 0]])
def test_invalid_ocr_coordinates_do_not_destroy_valid_page(bad_box):
    image = np.full((200, 300, 3), 255, np.uint8)
    blocks = [{"text": "bad", "box": bad_box}, {"text": "1. Calculate 2 + 3", "box": [30, 40, 250, 65]}]
    merged = page_ocr.merge_chunk_blocks([(0, 200, blocks)], 300, 200)
    assert len(merged) == 1
    _, page, _ = build_freeform_page_from_lines(blocks, image, 300, 200)
    assert len(page["questions"]) == 1
    result = prepare_freeform_answer_blocks(image, None, [{"bbox": [30, 40, 100, 60]}], "fill", blocks)
    assert result["is_blank"]


def test_normalized_box_out_of_range_does_not_switch_to_pixel_units():
    image = np.full((500, 400, 3), 255, np.uint8)
    _, page, _ = build_freeform_page_from_vlm_json({"questions": [{"stem": "Test", "bbox": [100, 200, 1010, 600]}]}, image, 400, 500)
    assert page["questions"][0]["bbox"] == [40, 100, 360, 200]


async def test_failed_ocr_chunk_cancels_siblings_before_fallback(monkeypatch):
    settings = Settings(_env_file=None)
    client = page_ocr.PageOCRClient(SimpleNamespace(settings=settings))
    monkeypatch.setattr(page_ocr, "_effective_spotting_chunks", lambda *a, **k: 2)
    monkeypatch.setattr(page_ocr, "_compute_equal_ink_splits_from_profile", lambda *a: [600])
    started, cancelled = asyncio.Event(), asyncio.Event()
    calls = 0
    async def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await started.wait()
            raise ValueError("chunk 0 failed")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    client._post_spotting_chunk_with_meta = post
    with pytest.raises(ValueError, match="chunk 0"):
        await client._call_ocr_vllm("", np.full((1200, 500, 3), 255, np.uint8), 500, 1200)
    assert cancelled.is_set()


async def test_structured_chunk_does_not_replace_entire_page(monkeypatch):
    client = page_ocr.PageOCRClient(SimpleNamespace(settings=Settings(_env_file=None)))
    monkeypatch.setattr(page_ocr, "_effective_spotting_chunks", lambda *a, **k: 2)
    monkeypatch.setattr(page_ocr, "_compute_equal_ink_splits_from_profile", lambda *a: [600])
    client._post_spotting_chunk_with_meta = AsyncMock(return_value=(
        json.dumps({"questions": [{"stem": "Chunk-local question", "bbox": [0, 0, 1000, 1000]}]}), None, False))
    with pytest.raises(ValueError, match="整页布局协议"):
        await client._call_ocr_vllm("", np.full((1200, 500, 3), 255, np.uint8), 500, 1200)


async def test_spotting_heartbeats_have_total_timeout(monkeypatch):
    settings = Settings(_env_file=None)
    closed = asyncio.Event()
    class Response:
        def raise_for_status(self):
            pass
        async def aiter_lines(self):
            while True:
                await asyncio.sleep(.001)
                yield ": heartbeat"
    class HTTP:
        async def post(self, *a, **k):
            raise AssertionError("stream expected")
        @asynccontextmanager
        async def stream(self, *a, **k):
            try:
                yield Response()
            finally:
                closed.set()
    monkeypatch.setattr(page_ocr, "SPOTTING_TIMEOUT_SECONDS", .02)
    client = page_ocr.PageOCRClient(SimpleNamespace(settings=settings, http=HTTP(), health={}))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(client._post_spotting_chunk_with_meta(np.full((30, 30, 3), 255, np.uint8)), 2)
    assert closed.is_set()


def test_diamond_quad_keeps_four_distinct_corners():
    q = order_quad(np.float32([[50, 0], [100, 50], [50, 100], [0, 50]]))
    assert len(np.unique(q, axis=0)) == 4
    assert cv2.isContourConvex(q) and cv2.contourArea(q) == 5000


def test_rectify_grayscale_returns_documented_bgr_image():
    warped, _, _, _, _ = rectify_paper(np.full((100, 80), 255, np.uint8))
    assert warped.ndim == 3 and warped.shape[2] == 3


@pytest.mark.parametrize("step", [1, 2, 7])
def test_structured_unicode_surrogate_pair_is_safe_for_websocket(step):
    text = json.dumps({"explanation": "数学变量𝑥与𝑦", "status": "right"})
    parser, explanation = FirstLineParser(), ""
    for pos in range(0, len(text), step):
        _, delta = parser.feed(text[pos:pos + step])
        delta.encode("utf-8")  # 每一个事件本身都必须可编码，不仅是最终拼接文本。
        explanation += delta
    assert parser.finish()["status"] == "right"
    assert explanation == "数学变量𝑥与𝑦"


@pytest.mark.parametrize("text", ['{"status":"right","model_answer":"B"', '{"status":"wrong",broken}'])
def test_truncated_json_does_not_become_authoritative_verdict(text):
    with pytest.raises(ValueError):
        FirstLineParser.parse(text)


async def test_grade_cleans_sibling_tasks_on_unexpected_failure():
    engine, session, q = grading_engine(None)
    q2 = {**q, "id": "q2"}
    cap = engine.captures["c"]
    cap.update(grade_started=False, freeform=True, pre_crops={"q": {}, "q2": {}},
               match=SimpleNamespace(template=SimpleNamespace(page={"questions": [q, q2]}, paper={})))
    cap["items"]["q2"] = {"question_uid": "q2"}
    session.data["questions"]["q2"] = {"capture_id": "c"}
    entered, cancelled = asyncio.Event(), asyncio.Event()
    async def grade_one(cid, question, crop):
        if question["id"] == "q":
            await entered.wait()
            raise RuntimeError("unexpected annotation failure")
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    engine.grade_question = grade_one
    with pytest.raises(RuntimeError):
        await engine.grade("c")
    assert cancelled.is_set()
    assert not cap["grade_started"]


def test_diagnostic_tools_import_and_target_current_model(monkeypatch):
    import runpy
    from pathlib import Path
    tools = Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    for name in ("analyze_accuracy_headroom", "probe_speed_headroom"):
        module = runpy.run_path(str(tools / f"{name}.py"), run_name="review_import_only")
        image = np.full((100, 80, 3), 240, np.uint8)
        assert module["enhance_contrast_paper"](image).shape == image.shape
        assert 0 < module["find_blank_split_y"](image) < 100
        if "OCR_MODEL" in module:
            assert module["OCR_MODEL"] == Settings(_env_file=None).ocr_model


def test_frontend_protocol_regressions():
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("gjs"):
        pytest.skip("gjs is not installed")
    script = Path(__file__).resolve().parents[2] / "tools/check_frontend.mjs"
    subprocess.run(["gjs", "-m", str(script)], check=True, capture_output=True, text=True)
