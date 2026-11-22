"""Unit tests for FreeformPrefetcher and Engine streaming prefetch integration."""

from __future__ import annotations

import asyncio
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from app.config import Settings
from app.engine import Engine
from app.state import Session
from app.vision.freeform_segmenter import build_freeform_page_from_lines
from app.vision.streaming_pipeline import FreeformPrefetcher


def _make_math_page_and_blocks():
    page_w, page_h = 1000, 1400
    warped = np.full((page_h, page_w, 3), 248, np.uint8)
    # 印刷题干 + 括号内手写答案（Q1: y=80..220, Q2: y=280..420, Q3: y=650..790）
    cv2.putText(warped, "1. Compute 2 + 3 = (   )", (80, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
    cv2.putText(warped, "B", (405, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
    cv2.putText(warped, "A. 4   B. 5   C. 6   D. 7", (95, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)

    cv2.putText(warped, "2. Compute 3 + 4 = (   )", (80, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
    cv2.putText(warped, "C", (405, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
    cv2.putText(warped, "A. 5   B. 6   C. 7   D. 8", (95, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)

    cv2.putText(warped, "3. Compute 4 + 5 = (   )", (80, 685), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
    cv2.putText(warped, "A", (405, 685), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
    cv2.putText(warped, "A. 9   B. 8   C. 7   D. 6", (95, 745), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)

    chunk0_blocks = [
        {"box": [78, 88, 445, 126], "text": "1. Compute 2 + 3 = (   )"},
        {"box": [400, 88, 428, 124], "text": "$ B $"},
        {"box": [92, 150, 490, 184], "text": "A. 4   B. 5   C. 6   D. 7"},
        {"box": [78, 288, 445, 326], "text": "2. Compute 3 + 4 = (   )"},
        {"box": [400, 288, 428, 324], "text": "$ C $"},
        {"box": [92, 350, 490, 384], "text": "A. 5   B. 6   C. 7   D. 8"},
    ]
    chunk1_blocks = [
        {"box": [78, 658, 445, 696], "text": "3. Compute 4 + 5 = (   )"},
        {"box": [400, 658, 428, 694], "text": "$ A $"},
        {"box": [92, 720, 490, 754], "text": "A. 9   B. 8   C. 7   D. 6"},
    ]
    return warped, page_w, page_h, chunk0_blocks, chunk1_blocks


async def test_prefetch_overlaps_hwr_and_cloud_before_full_ocr_completes():
    warped, page_w, page_h, chunk0_blocks, chunk1_blocks = _make_math_page_and_blocks()
    all_blocks = chunk0_blocks + chunk1_blocks

    settings = Settings(_env_file=None, tts_provider="mock", freeform_ocr_enabled=True)
    session = Session(settings)
    events = []

    async def emit(ev):
        events.append(ev)
        await Session.emit(session, ev)

    session.emit = emit

    hwr_calls = []
    stream_calls = []

    async def fake_post(url, **kwargs):
        raise AssertionError("HTTP post should not be called directly")

    async def fake_stream(messages, **kwargs):
        stream_calls.append((perf_counter(), kwargs))
        await asyncio.sleep(0.24)
        yield '{"status":"right","model_answer":"B","student_display":"B"}\n'
        yield "答案正确。"

    clients = SimpleNamespace(
        settings=settings,
        http=SimpleNamespace(post=fake_post),
        health={},
        stream=fake_stream,
    )
    engine = Engine(settings, session, None, None, clients)

    async def fake_recognize(blocks, qtype, *, freeform=False):
        hwr_calls.append((perf_counter(), qtype, len(blocks)))
        await asyncio.sleep(0.14)
        return "B", False

    engine.hwr.recognize = fake_recognize

    from app.vision.matcher import TemplatePage
    from app.vision.page_ocr import FreeformMatch

    async def fake_extract_page(image, *, pre_rectified=None, on_partial_blocks=None):
        await asyncio.sleep(0.06)
        assert on_partial_blocks is not None
        on_partial_blocks(0, chunk0_blocks, 520)
        await asyncio.sleep(0.38)
        paper, page, crops = build_freeform_page_from_lines(all_blocks, warped, page_w, page_h)
        tpl = TemplatePage(
            paper=paper,
            page=page,
            image=cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY),
            points=np.empty((0, 2), np.float32),
            descriptors=np.empty((0, 61), np.uint8),
        )
        return FreeformMatch(template=tpl, homography=np.eye(3), crops=crops, ocr_source="mock")

    engine.page_ocr.extract_page = fake_extract_page

    cid = "cap_prefetch_1"
    started = perf_counter()
    engine.captures[cid] = {
        "image": warped,
        "match": None,
        "pre_rectified": (warped, np.eye(3), np.zeros((4, 2), np.float32), page_w, page_h),
        "timings_ms": {"capture": 5.0, "match": 1.0},
        "started": started,
        "grade_started": False,
    }
    session.data["captures"][cid] = {"capture_id": cid}

    await engine.match_and_grade(cid, True)

    first_verdict_ms = engine.captures[cid]["timings_ms"]["first_verdict"]
    # 串行总耗时约为 OCR(440) + HWR(140) + Cloud(240) = 820ms；并发预跑应显著低于 650ms
    assert first_verdict_ms < 650.0, f"expected overlapped first_verdict < 650ms, got {first_verdict_ms}"
    # 3 道题各自只跑一次 HWR 和一次云端判题（Q1 由预热直接命中，无重复调用）
    assert len(hwr_calls) == 3
    assert len(stream_calls) == 3
    verdicts = [e for e in events if isinstance(e, dict) and e.get("type") == "question.verdict"]
    assert len(verdicts) == 3
    assert all(v["status"] == "right" for v in verdicts)
    await engine.close()


async def test_prefetch_drops_slot_and_falls_back_when_stem_changes():
    warped, page_w, page_h, chunk0_blocks, _ = _make_math_page_and_blocks()
    hwr_calls = []
    stream_calls = []

    async def fake_recognize(blocks, qtype, *, freeform=False):
        hwr_calls.append(qtype)
        return "B", False

    async def fake_stream(messages, **kwargs):
        stream_calls.append(messages[-1]["content"])
        yield '{"status":"right","model_answer":"B","student_display":"B"}\n'

    prefetcher = FreeformPrefetcher(
        warped, page_w, page_h,
        SimpleNamespace(recognize=fake_recognize),
        SimpleNamespace(stream=fake_stream),
    )
    prefetcher.on_partial_blocks(0, chunk0_blocks, 520)
    await asyncio.sleep(0.05)

    assert "1" in prefetcher._slots
    # 题干因跨块合并发生大幅变更（相似度 < 0.92）
    changed_q1 = {
        "id": "q1_final",
        "number": "1",
        "type": "choice",
        "stem": "1. Compute 2 + 3 + 100 * 50 and find the remainder modulo 7 = (   )",
        "options": ["A. 4", "B. 5", "C. 6", "D. 7"],
        "has_diagram": False,
    }
    assert prefetcher.take(changed_q1, {"is_blank": False}) is None
    assert "1" not in prefetcher._slots

    # 结构变更（选项数变化或 has_diagram 变化）也必须丢弃
    prefetcher2 = FreeformPrefetcher(
        warped, page_w, page_h,
        SimpleNamespace(recognize=fake_recognize),
        SimpleNamespace(stream=fake_stream),
    )
    prefetcher2.on_partial_blocks(0, chunk0_blocks, 520)
    await asyncio.sleep(0.05)
    diag_q1 = {
        "id": "q1_diag",
        "number": "1",
        "type": "choice",
        "stem": "1. Compute 2 + 3 = ( )",
        "options": ["A. 4", "B. 5", "C. 6", "D. 7"],
        "has_diagram": True,
    }
    assert prefetcher2.take(diag_q1, {"is_blank": False}) is None

    await prefetcher.close()
    await prefetcher2.close()


async def test_engine_falls_back_to_fresh_grading_on_stem_mismatch():
    warped, page_w, page_h, chunk0_blocks, chunk1_blocks = _make_math_page_and_blocks()
    settings = Settings(_env_file=None, tts_provider="mock", freeform_ocr_enabled=True)
    session = Session(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace(stream=None))

    seen_stems = []

    async def fake_recognize(blocks, qtype, *, freeform=False):
        return "B", False

    async def fake_stream(messages, **kwargs):
        seen_stems.append(messages[-1]["content"])
        yield '{"status":"right","model_answer":"B","student_display":"B"}\n'

    engine.hwr.recognize = fake_recognize
    engine.clients.stream = fake_stream

    from app.vision.matcher import TemplatePage
    from app.vision.page_ocr import FreeformMatch

    async def fake_extract_page(image, *, pre_rectified=None, on_partial_blocks=None):
        on_partial_blocks(0, chunk0_blocks, 520)
        await asyncio.sleep(0.05)
        final_blocks = [
            chunk0_blocks[0],
            {"box": [78, 128, 560, 148], "text": "and find the remainder modulo 7"},
            *chunk0_blocks[1:],
            *chunk1_blocks,
        ]
        paper, page, crops = build_freeform_page_from_lines(final_blocks, warped, page_w, page_h)
        tpl = TemplatePage(
            paper=paper, page=page, image=cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY),
            points=np.empty((0, 2), np.float32), descriptors=np.empty((0, 61), np.uint8),
        )
        return FreeformMatch(template=tpl, homography=np.eye(3), crops=crops, ocr_source="mock")

    engine.page_ocr.extract_page = fake_extract_page
    cid = "cap_fallback"
    engine.captures[cid] = {
        "image": warped, "match": None,
        "pre_rectified": (warped, np.eye(3), np.zeros((4, 2), np.float32), page_w, page_h),
        "timings_ms": {"capture": 1.0, "match": 1.0}, "started": perf_counter(), "grade_started": False,
    }
    session.data["captures"][cid] = {"capture_id": cid}

    await engine.match_and_grade(cid, True)
    assert any("remainder modulo 7" in s for s in seen_stems)
    await engine.close()


async def test_prefetch_close_cancels_all_untaken_tasks_cleanly():
    warped, page_w, page_h, chunk0_blocks, _ = _make_math_page_and_blocks()
    cancelled = asyncio.Event()
    started = asyncio.Event()

    async def blocking_recognize(blocks, qtype, *, freeform=False):
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "B", False

    async def fake_stream(messages, **kwargs):
        yield '{"status":"right"}\n'

    prefetcher = FreeformPrefetcher(
        warped, page_w, page_h,
        SimpleNamespace(recognize=blocking_recognize),
        SimpleNamespace(stream=fake_stream),
    )
    prefetcher.on_partial_blocks(0, chunk0_blocks, 520)
    await asyncio.wait_for(started.wait(), timeout=1.0)

    handle = prefetcher._slots["1"]
    assert handle.task is not None and not handle.task.done()

    await prefetcher.close()
    assert cancelled.is_set()
    assert handle.task.cancelled() or handle.task.done()
    assert not prefetcher._slots
    assert not prefetcher._seg_tasks


async def test_prefetch_skips_page_with_leading_reading_passage():
    page_w, page_h = 1000, 1400
    warped = np.full((page_h, page_w, 3), 248, np.uint8)
    cv2.putText(warped, "B", (380, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)

    passage_blocks = [
        {"box": [485, 40, 515, 70], "text": "A"},
        {"box": [80, 90, 900, 125], "text": "Last summer, my family went to a small village in the mountains."},
        {"box": [80, 140, 900, 175], "text": "We stayed there for five days and learned how to cook local food."},
        {"box": [80, 190, 900, 225], "text": "The people were very friendly and showed us around the old farm."},
        {"box": [80, 270, 720, 305], "text": "21. How long did the family stay in the village? (   )"},
        {"box": [95, 320, 620, 355], "text": "A. Three days.   B. Five days.   C. Seven days."},
        {"box": [80, 410, 720, 445], "text": "22. What did they learn to do there? (   )"},
        {"box": [95, 460, 620, 495], "text": "A. Swim.   B. Cook.   C. Paint."},
    ]

    hwr_called = []
    stream_called = []

    async def fake_recognize(*args, **kwargs):
        hwr_called.append(True)
        return "B", False

    async def fake_stream(*args, **kwargs):
        stream_called.append(True)
        yield '{"status":"right"}\n'

    prefetcher = FreeformPrefetcher(
        warped, page_w, page_h,
        SimpleNamespace(recognize=fake_recognize),
        SimpleNamespace(stream=fake_stream),
    )
    prefetcher.on_partial_blocks(0, passage_blocks, 560)
    await asyncio.sleep(0.06)

    assert prefetcher._has_leading_passage is True
    assert not prefetcher._slots
    assert not hwr_called
    assert not stream_called
    assert prefetcher.take({"number": "21", "type": "choice", "stem": "21. How long..."}, {"is_blank": False}) is None
    await prefetcher.close()
