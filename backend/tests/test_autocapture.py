import asyncio
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import FIXTURE
from synth_capture import synthesize

from app.config import Settings
from app.engine import Engine
from app.state import Session
from app.vision.autocapture import AutoDetector, answer_fingerprint, same_answers
from app.vision.matcher import TemplateLibrary
from app.vision.stability import DetectionConfig, Stability


def paper():
    image = np.full((400, 600, 3), 45, np.uint8)
    cv2.rectangle(image, (130, 40), (470, 360), (215, 215, 215), -1)
    for y in range(70, 340, 22):
        cv2.putText(image, "ABCD 1234 example", (150, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1)
    return image


def feed(detector, frames, start=0):
    hits = []
    for index, frame in enumerate(frames):
        state, image = detector.update(frame, start + index / 15)
        if image is not None:
            hits.append(index)
    return hits, state


def test_still_once_and_global_light_change():
    d = Stability()
    image = paper()
    hits, _ = feed(d, [image] * 30)
    assert len(hits) == 1
    lighter = cv2.add(image, np.full_like(image, 10))
    assert not feed(d, [lighter] * 30, 2)[0]


def test_slow_motion_must_finish_before_capture():
    image = paper()
    frames = [cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, 0]]), (600, 400), borderValue=(45, 45, 45))
              for x in range(-100, 1, 2)]
    d = Stability()
    moving, _ = feed(d, frames)
    settled, _ = feed(d, [frames[-1]] * 20, len(frames) / 15)
    assert not moving
    assert len(settled) == 1


def test_remove_replace_and_minor_occlusion():
    image = paper()
    d = Stability()
    assert len(feed(d, [image] * 20)[0]) == 1
    hand = image.copy()
    cv2.rectangle(hand, (220, 140), (380, 260), (110, 110, 110), -1)
    assert not feed(d, [hand] * 4 + [image] * 20, 2)[0]
    blank = np.full_like(image, 45)
    feed(d, [blank] * 7, 4)
    assert len(feed(d, [image] * 20, 5)[0]) == 1  # 页面内容去重由后面的共同校验负责


def test_blank_blur_and_manual_lock_reset():
    d = Stability()
    assert not feed(d, [np.full((400, 600, 3), 240, np.uint8)] * 25)[0]
    image = paper()
    d.lock(image)
    assert not feed(d, [image] * 25, 2)[0]
    d.reset()
    assert len(feed(d, [image] * 25, 4)[0]) == 1
    blurry = cv2.GaussianBlur(image, (61, 61), 20)
    d.reset()
    assert not feed(d, [blurry] * 25)[0]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    lib = TemplateLibrary(tmp_path_factory.mktemp("templates"), FIXTURE)
    lib.load()
    return lib


@pytest.fixture(scope="module")
def examples():
    return (synthesize(FIXTURE, seed=1, angle=0)[0],
            synthesize(FIXTURE, seed=1, angle=8)[0],
            synthesize(FIXTURE, seed=1, angle=0, answers={"2": "A"})[0])


def test_same_page_rotation_but_modified_answer_is_new(library, examples):
    signatures = [answer_fingerprint(image, library.match(image)) for image in examples]
    assert same_answers(signatures[0], signatures[0])
    assert same_answers(signatures[0], signatures[1])
    assert not same_answers(signatures[0], signatures[2])


def test_unknown_page_is_rejected_and_retried_not_locked():
    calls = []
    library = SimpleNamespace(match=lambda image: calls.append(1))
    d = AutoDetector(library, replace(DetectionConfig(), retry_seconds=1))
    image = paper()
    for index in range(60):
        state, captured, match = d.step(image, index / 15)
        assert captured is None and match is None
    assert 1 < len(calls) < 5
    assert state["reason"] in ("unmatched", "settling")


async def test_manual_and_auto_reuse_do_not_add_questions(library, examples):
    settings = Settings(_env_file=None)
    session = Session(settings)
    engine = Engine(settings, session, None, library, SimpleNamespace())
    first = await engine.capture(examples[0], grade=False)
    await asyncio.gather(*list(engine.tasks.values()))
    before = len(session.data["questions"])
    again = await engine.capture(examples[1], grade=False, source="auto")
    assert again["capture_id"] == first["capture_id"] and again["reused"]
    assert len(session.data["questions"]) == before
    assert len(engine.captures) == 1
    changed = await engine.capture(examples[2], grade=False)
    await asyncio.gather(*list(engine.tasks.values()))
    assert changed["capture_id"] != first["capture_id"]
    assert len(engine.captures) == 2
    await engine.close()


async def test_auto_mode_change_resets_detector():
    settings = Settings(_env_file=None)
    engine = Engine(settings, Session(settings), None, None, SimpleNamespace())
    engine.stability.lock(paper())
    await engine.reset_detector()
    assert engine.stability.state == "idle" and engine.stability.reference is None


def test_hand_present_blocks_settling_and_waits_for_stable_after_leave():
    d = Stability()
    clean = paper()
    with_hand = clean.copy()
    # 模拟伸入纸面边缘的手部肤色区域（BGR 对应 YCrCb Cr~150, Cb~110, HSV S~115）
    cv2.rectangle(with_hand, (125, 160), (245, 290), (95, 130, 175), -1)
    hits, state = feed(d, [with_hand] * 20)
    assert hits == []
    assert state["hand_present"] is True
    assert state["reason"] == "hand_present"
    assert state["progress"] == 0.0

    # 手离开后应经过离场缓冲 + 稳帧延迟，前 ~0.75s 内不会过早抢拍，完全放稳后再触发
    early_hits, _ = feed(d, [clean] * 12, start=2.0)
    assert early_hits == []
    after_hits, after_state = feed(d, [clean] * 12, start=2.0 + 12 / 15)
    assert len(after_hits) == 1
    assert after_state["hand_present"] is False


def test_warm_wooden_desk_background_does_not_trigger_hand_present():
    d = Stability()
    img = np.full((400, 600, 3), (55, 115, 175), np.uint8)
    cv2.rectangle(img, (130, 40), (470, 360), (215, 215, 215), -1)
    for y in range(70, 340, 22):
        cv2.putText(img, "ABCD 1234 example", (150, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1)
    hits, state = feed(d, [img] * 20)
    assert len(hits) == 1
    assert state["hand_present"] is False


def test_low_light_adaptive_paper_detection():
    dark = np.full((400, 600, 3), 55, np.uint8)
    cv2.rectangle(dark, (130, 40), (470, 360), (115, 115, 115), -1)
    for y in range(70, 340, 22):
        cv2.putText(dark, "ABCD 1234 example", (150, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1)
    d = Stability()
    hits, state = feed(d, [dark] * 20)
    assert state["paper_ratio"] > 0.22
    assert len(hits) == 1

    uniform_dark_desk = np.full((400, 600, 3), 120, np.uint8)
    d2 = Stability()
    hits2, state2 = feed(d2, [uniform_dark_desk] * 20)
    assert hits2 == []
    assert state2["paper_ratio"] == 0.0
    assert state2["reason"] == "waiting_paper"


def test_brief_mid_placement_pause_does_not_prematurely_trigger():
    image = paper()
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 24], [0, 1, 0]]), (600, 400), borderValue=(45, 45, 45))
    d = Stability()
    # 放下中途停顿 0.55s（8 帧 @ 15fps），随后再微调位置并真正放稳
    early_hits, _ = feed(d, [shifted] * 9, start=0.0)
    assert early_hits == []
    final_hits, final_state = feed(d, [image] * 20, start=9 / 15)
    assert len(final_hits) == 1
    assert final_state["stability"] == "locked"


def test_minor_shadow_drift_while_locked_does_not_retrigger():
    image = paper()
    d = Stability()
    assert len(feed(d, [image] * 20, start=0.0)[0]) == 1
    # 模拟锁定时纸角约 5% 区域出现轻微阴影/亮度漂移（幅度 < change_delta 且面积 < change_ratio）
    drifted = image.copy()
    drifted[40:140, 130:250] = np.clip(drifted[40:140, 130:250].astype(np.int16) - 18, 0, 255).astype(np.uint8)
    hits, state = feed(d, [drifted] * 25, start=2.0)
    assert hits == []
    assert state["stability"] == "locked"


def test_small_edge_skin_speckle_does_not_flicker_hand_present():
    image = paper()
    speckle = image.copy()
    # 纸边 14x14px 暖色噪点（远小于真实手掌），不应误判为手部遮挡
    cv2.rectangle(speckle, (132, 160), (146, 174), (95, 130, 175), -1)
    d = Stability()
    hits, state = feed(d, [speckle] * 20)
    assert len(hits) == 1
    assert state["hand_present"] is False


def test_freeform_rejects_partial_paper_and_low_content_with_specific_reasons():
    empty_lib = SimpleNamespace(match=lambda _img: None)
    # 1) 仅一角入镜（paper_ratio ~ 0.24 < 0.30）
    partial = np.full((400, 600, 3), 45, np.uint8)
    cv2.rectangle(partial, (360, 40), (595, 300), (220, 220, 220), -1)
    for y in range(70, 280, 22):
        cv2.putText(partial, "ABCD 1234", (375, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1)
    det_partial = AutoDetector(empty_lib, DetectionConfig(), allow_freeform=True)
    last_state = {}
    for idx in range(25):
        last_state, cand, _ = det_partial.step(partial, idx / 15)
        assert cand is None
    assert last_state["reason"] == "incomplete_page"

    # 2) 空白纸面（面积足够、清晰度由边框提供但中心几乎无文字边缘）
    sparse = np.full((400, 600, 3), 45, np.uint8)
    cv2.rectangle(sparse, (100, 30), (500, 370), (225, 225, 225), -1)
    cv2.putText(sparse, "1.", (125, 68), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2)
    det_sparse = AutoDetector(empty_lib, DetectionConfig(), allow_freeform=True)
    last_state = {}
    for idx in range(25):
        last_state, cand, _ = det_sparse.step(sparse, idx / 15)
        assert cand is None
    assert last_state["reason"] in ("low_content", "blurry")


async def test_in_flight_freeform_capture_deduplicates_before_ocr_completes():
    settings = Settings(_env_file=None, tts_provider="mock", freeform_ocr_enabled=True, freeform_only=True)
    session = Session(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace())
    release = asyncio.Event()
    ocr_calls = 0

    async def slow_extract(image, **kwargs):
        nonlocal ocr_calls
        ocr_calls += 1
        await release.wait()
        return None

    engine.page_ocr.extract_page = slow_extract
    img = paper()
    first = await engine.capture(img, grade=False, source="auto")
    # 在第一次整页 OCR 尚未返回前再次触发同画面抓拍，应直接复用而不重复发起第二路 OCR
    second = await engine.capture(img, grade=False, source="auto")
    assert second["reused"] is True
    assert second["capture_id"] == first["capture_id"]
    release.set()
    await asyncio.gather(*list(engine.tasks.values()), return_exceptions=True)
    assert ocr_calls == 1
    await engine.close()

