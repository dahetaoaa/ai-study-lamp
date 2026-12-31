"""Regression tests for freeform AutoDetector filtering and paper_rectify geometry/deskew."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.vision.autocapture import AutoDetector
from app.vision.matcher import TemplateLibrary, project, quad
from app.vision.paper_rectify import (
    OCR_MAX_LONG_EDGE,
    detect_paper_quad,
    estimate_text_line_skew,
    order_quad,
    rectify_paper,
    resize_for_ocr,
)
from app.vision.stability import DetectionConfig

ROOT = Path(__file__).resolve().parents[2]
CORPUS = Path(os.environ.get("VIDEO_CASES_ROOT", ROOT / "data/video_testset/recordings_20261117"))
REC_DIR = ROOT / "data/capture_recordings"


def _make_exam_frame(*, with_text: bool = True, text_skew_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    paper = np.full((1400, 1000, 3), 245, dtype=np.uint8)
    if with_text:
        for y in range(120, 1260, 70):
            cv2.putText(
                paper,
                f"1. Example printed question line y={y} A.1 B.2 C.3 D.4",
                (80, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (30, 30, 30),
                2,
            )
    if abs(text_skew_deg) > 1e-3:
        # 仅旋转纸内印刷文字，使纸张外框保持正矩形而内部文字产生倾角，验证二次精校
        r = cv2.getRotationMatrix2D((500.0, 700.0), -text_skew_deg, 1.0)
        paper = cv2.warpAffine(paper, r, (1000, 1400), borderValue=(245, 245, 245))
    src = np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]])
    dst = np.float32([[520, 50], [1340, 80], [1390, 1020], [480, 995]])
    h_p2c = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(paper, h_p2c, (1920, 1080), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
    return img, dst


def test_autocapture_default_disables_freeform_and_filters_blank_transition():
    empty_lib = SimpleNamespace(match=lambda _img: None)
    default_det = AutoDetector(empty_lib, DetectionConfig())
    assert default_det.allow_freeform is False

    # 1) 轻微失焦/无文字的空白纸过渡帧与 2) 满屏纯白无文字纸面均必须被 freeform 过滤
    blank_paper_center = np.full((1080, 1920, 3), 240, dtype=np.uint8)
    blank_paper_center[:, :120] = 42
    blank_paper_center[:, -120:] = 42
    blur_frame, _ = _make_exam_frame(with_text=True)
    blur_frame = cv2.GaussianBlur(blur_frame, (41, 41), 12.0)
    for bad_frame in (blank_paper_center, blur_frame):
        det = AutoDetector(empty_lib, DetectionConfig(), allow_freeform=True)
        triggers = []
        for idx in range(25):
            state, cand, _ = det.step(bad_frame, idx / 15.0)
            if cand is not None:
                triggers.append(state)
        assert triggers == []

    # 放入有清晰印刷文字的试卷帧，应正常放行 freeform
    text_frame, _ = _make_exam_frame(with_text=True)
    det2 = AutoDetector(empty_lib, DetectionConfig(), allow_freeform=True)
    hits = []
    for idx in range(25):
        state, cand, _ = det2.step(text_frame, idx / 15.0)
        if cand is not None:
            hits.append(state)
    assert len(hits) == 1
    assert hits[0]["mode"] == "freeform"
    assert hits[0]["edge_ratio"] >= 0.006


def test_rectify_paper_deskew_and_homography_roundtrip():
    skewed_img, _ = _make_exam_frame(with_text=True, text_skew_deg=4.5)
    warped, h_page_to_cam, _, dst_w, dst_h = rectify_paper(skewed_img)

    assert dst_w == 1400
    assert 1750 <= dst_h <= 2150

    res_skew, n_lines = estimate_text_line_skew(warped)
    assert n_lines >= 6
    assert abs(res_skew) < 0.6

    ocr_img, _ = resize_for_ocr(warped)
    assert max(ocr_img.shape[:2]) == OCR_MAX_LONG_EDGE

    h_cam_to_page = np.linalg.inv(h_page_to_cam)
    pts_page = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h], [321.5, 654.25]])
    pts_cam = np.float32(project(pts_page, h_page_to_cam))
    pts_back = np.float32(project(pts_cam, h_cam_to_page))
    rt_err = float(np.max(np.linalg.norm(pts_page - pts_back, axis=1)))
    assert rt_err < 0.01


def _poly_iou(q1: np.ndarray, q2: np.ndarray, h: int, w: int) -> tuple[float, float]:
    m1 = np.zeros((h, w), np.uint8)
    m2 = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m1, [np.int32(np.round(q1))], 1)
    cv2.fillPoly(m2, [np.int32(np.round(q2))], 1)
    inter = float(np.count_nonzero(m1 & m2))
    union = float(np.count_nonzero(m1 | m2))
    a1 = float(np.count_nonzero(m1))
    return inter / max(1.0, union), inter / max(1.0, a1)


@pytest.mark.skipif(not CORPUS.exists(), reason="用户视频样本未随源码提交")
def test_real_captures_rectify_accuracy_and_deskew():
    gt_lib = TemplateLibrary(ROOT / "data/templates")
    gt_lib.load()
    cases = sorted(CORPUS.glob("rec_*/cap_*.json"))
    assert len(cases) == 9
    for jpath in cases:
        img = cv2.imread(str(jpath.with_suffix(".jpg")))
        h, w = img.shape[:2]
        m = gt_lib.match(img)
        assert m is not None
        tpl_w, tpl_h = m.template.image.shape[1], m.template.image.shape[0]
        gt_q = order_quad(np.float32(project(quad([0, 0, tpl_w, tpl_h]), m.homography)))
        left_slot_q = np.float32(project(quad([0, 0, 110, tpl_h]), m.homography))

        warped, h_page_to_cam, q, dst_w, dst_h = rectify_paper(img)
        assert dst_w == 1400
        assert 1750 <= dst_h <= 2150

        res_skew, _ = estimate_text_line_skew(warped)
        assert abs(res_skew) < 0.6, (jpath.name, res_skew)

        h_cam_to_page = np.linalg.inv(h_page_to_cam)
        pts_page = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h], [555.5, 1111.1]])
        pts_back = np.float32(project(project(pts_page, h_page_to_cam), h_cam_to_page))
        assert float(np.max(np.linalg.norm(pts_page - pts_back, axis=1))) < 0.01

        warped_cam_q = order_quad(np.float32(project(quad([0, 0, dst_w, dst_h]), h_page_to_cam)))
        iou, _ = _poly_iou(gt_q, warped_cam_q, h, w)
        _, left_cov = _poly_iou(left_slot_q, warped_cam_q, h, w)
        assert iou >= 0.90, (jpath.name, iou)
        assert left_cov >= 0.995, (jpath.name, left_cov)

        q_det, _ = detect_paper_quad(img)
        assert q_det.shape == (4, 2)


def test_rectify_paper_lateral_lighting_gradient_clipped_edge():
    h, w = 1920, 1080
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (95, 115, 130)
    paper = np.full((1400, 1000, 3), 240, dtype=np.uint8)
    for y in range(120, 1280, 75):
        cv2.putText(paper, f"6. Question line y={y}", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2)
        cv2.putText(paper, "( B )", (820, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2)
    src = np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]])
    dst = np.float32([[110, 220], [1079, 225], [1065, 1590], [85, 1570]])
    h_p2c = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(paper, h_p2c, (w, h), dst=img, borderMode=cv2.BORDER_TRANSPARENT)

    xs = np.linspace(1.0, 0.56, w, dtype=np.float32)[None, :, None]
    dip = 1.0 - 0.12 * np.exp(-0.5 * ((np.arange(w, dtype=np.float32) - 760.0) / 55.0) ** 2)[None, :, None]
    shaded = np.clip(img.astype(np.float32) * xs * dip, 0, 255).astype(np.uint8)

    warped, h_page_to_cam, q_det, dst_w, dst_h = rectify_paper(shaded)
    assert dst_w == 1400
    assert 1750 <= dst_h <= 2050
    warped_cam_q = order_quad(np.float32(project(quad([0, 0, dst_w, dst_h]), h_page_to_cam)))
    iou, rec = _poly_iou(dst, warped_cam_q, h, w)
    assert iou >= 0.90 and rec >= 0.98
    assert float(q_det[:, 0].max()) >= w * 0.97

    h_cam_to_page = np.linalg.inv(h_page_to_cam)
    right_bracket_cam = np.float32(project(quad([810, 800, 130, 60]), h_p2c))
    right_bracket_warped = np.float32(project(right_bracket_cam, h_cam_to_page))
    assert float(right_bracket_warped[:, 0].min()) >= 0.0
    assert float(right_bracket_warped[:, 0].max()) <= float(dst_w)


@pytest.mark.skipif(not CORPUS.exists(), reason="用户视频样本未随源码提交")
def test_real_replay_triggers_rectify_accuracy_and_deskew():
    gt_lib = TemplateLibrary(ROOT / "data/templates")
    gt_lib.load()
    cases = sorted(CORPUS.glob("baseline_rec_*/capture_*.jpg"))
    assert len(cases) == 9
    ious = []
    for ipath in cases:
        img = cv2.imread(str(ipath))
        h, w = img.shape[:2]
        m = gt_lib.match(img)
        assert m is not None
        tpl_w, tpl_h = m.template.image.shape[1], m.template.image.shape[0]
        gt_q = order_quad(np.float32(project(quad([0, 0, tpl_w, tpl_h]), m.homography)))

        warped, h_page_to_cam, _, dst_w, dst_h = rectify_paper(img)
        assert dst_w == 1400
        assert 1750 <= dst_h <= 2150
        res_skew, _ = estimate_text_line_skew(warped)
        assert abs(res_skew) < 0.6, (ipath.name, res_skew)

        warped_cam_q = order_quad(np.float32(project(quad([0, 0, dst_w, dst_h]), h_page_to_cam)))
        iou, _ = _poly_iou(gt_q, warped_cam_q, h, w)
        ious.append(iou)
        assert iou >= 0.89, (ipath.name, iou)
        if ipath.name == "capture_000086.jpg":
            assert iou >= 0.90, iou
            h_tpl_to_warped = np.linalg.inv(h_page_to_cam) @ m.homography
            for qitem in m.template.page["questions"]:
                aa = qitem["answer_areas"][0]["bbox"]
                pts = np.float32(project(quad(aa), h_tpl_to_warped))
                assert float(pts[:, 0].min()) >= 0.0 and float(pts[:, 0].max()) <= float(dst_w)
                assert float(pts[:, 1].min()) >= 0.0 and float(pts[:, 1].max()) <= float(dst_h)
    assert float(np.mean(ious)) >= 0.915


@pytest.mark.skipif(not (REC_DIR / "rec_7267479ca145/video.avi").exists(), reason="录制视频未随源码提交")
def test_real_video_replay_zero_spurious_triggers(tmp_path):
    gt_lib = TemplateLibrary(ROOT / "data/templates")
    gt_lib.load()
    empty_lib = TemplateLibrary(tmp_path, None)
    empty_lib.load()

    expected_pages = {"rec_5422b97b81b3": 5, "rec_7267479ca145": 4}
    for clip, expected_count in expected_pages.items():
        cap = cv2.VideoCapture(str(REC_DIR / clip / "video.avi"))
        frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
        meta = [json.loads(ln) for ln in (REC_DIR / clip / "frames.jsonl").read_text().splitlines() if ln.strip()]

        for allow_freeform in (True, False):
            lib = empty_lib if allow_freeform else gt_lib
            det = AutoDetector(lib, DetectionConfig(), allow_freeform=allow_freeform)
            gt_pages = set()
            triggers = 0
            spurious = 0
            for idx, frame in enumerate(frames):
                now = float(meta[idx]["t"]) if idx < len(meta) else idx / 15.0
                _, cand, matched = det.step(frame, now)
                if cand is not None:
                    triggers += 1
                    gm = matched if matched is not None else gt_lib.match(cand)
                    if gm is None:
                        spurious += 1
                    else:
                        gt_pages.add((gm.template.paper["paper_id"], gm.template.page["page_no"]))
                    det.stability.lock(cand)
            assert spurious == 0, (clip, allow_freeform)
            assert triggers == expected_count, (clip, allow_freeform, triggers)
            assert len(gt_pages) == expected_count, (clip, allow_freeform, gt_pages)


def test_enhance_rectified_for_display_preserves_shape_and_sharpens():
    from app.vision.paper_rectify import enhance_rectified_for_display

    img = np.full((320, 240, 3), 232, dtype=np.uint8)
    # 模拟右侧台灯渐变阴影 + 模糊黑字 + 红色批注笔迹
    grad = np.linspace(0, 45, 240, dtype=np.float32)[None, :, None]
    img = np.clip(img.astype(np.float32) - grad, 0, 255).astype(np.uint8)
    cv2.putText(img, "x^2 - 3x = 0", (24, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.line(img, (30, 210), (180, 210), (40, 45, 210), 3, cv2.LINE_AA)
    blur_in = cv2.GaussianBlur(img, (3, 3), 0.9)

    out = enhance_rectified_for_display(blur_in)
    assert out.shape == blur_in.shape and out.dtype == np.uint8

    lap_in = float(cv2.Laplacian(cv2.cvtColor(blur_in, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_out = float(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_out > lap_in * 1.15, (lap_in, lap_out)
    # 红色手写笔迹仍保持红色通道高于蓝色通道
    red_px = out[210, 100]
    assert int(red_px[2]) > int(red_px[0]) + 40


@pytest.mark.asyncio
async def test_capture_serves_rectified_sharpened_display_and_aligned_coords(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch

    from app.config import Settings
    from app.engine import Engine
    from app.state import Session
    from app.vision.page_ocr import FreeformMatch

    settings = Settings(
        _env_file=None,
        camera_backend="mock",
        auto_capture=False,
        freeform_only=True,
        freeform_ocr_enabled=True,
        tts_provider="mock",
        templates_dir=tmp_path,
    )
    session = Session(settings)
    engine = Engine(settings, session, camera=None, library=None, clients=SimpleNamespace())

    raw_cam = np.full((720, 1280, 3), 50, dtype=np.uint8)
    warped = np.full((600, 420, 3), 235, dtype=np.uint8)
    cv2.putText(warped, "1. 2x=6", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    fake_h_page_to_cam = np.array([[1.2, 0.1, 300.0], [-0.05, 1.1, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fake_rect = (warped, fake_h_page_to_cam, np.zeros((4, 2), dtype=np.float32), 420, 600)

    tpl = SimpleNamespace(
        paper={"paper_id": "free_1", "title": "自由抓拍", "subject": "math", "passages": {}},
        page={
            "page_no": 1,
            "width_px": 420,
            "height_px": 600,
            "questions": [
                {
                    "id": "q1",
                    "number": "1",
                    "type": "fill",
                    "stem": "2x=6",
                    "bbox": [20, 80, 260, 90],
                    "answer_areas": [{"bbox": [180, 90, 80, 60]}],
                }
            ],
        },
    )

    async def fake_extract_page(image, **kwargs):
        return FreeformMatch(template=tpl, homography=fake_h_page_to_cam, crops={}, ocr_source="mock")

    engine.page_ocr.extract_page = fake_extract_page

    with patch("app.engine.rectify_paper", return_value=fake_rect):
        res = await engine.capture(raw_cam, grade=False, source="manual")
        cid = res["capture_id"]
        await engine.tasks[cid]

    assert res["width"] == 420 and res["height"] == 600
    decoded = cv2.imdecode(np.frombuffer(engine.captures[cid]["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (600, 420)
    cap_state = session.data["captures"][cid]
    assert cap_state["image_width"] == 420 and cap_state["image_height"] == 600
    assert np.allclose(cap_state["homography"], np.eye(3))
    assert np.allclose(cap_state["page_quad"], [[0, 0], [420, 0], [420, 600], [0, 600]])
    q_state = next(iter(session.data["questions"].values()))
    assert np.allclose(q_state["quad"], [[20, 80], [280, 80], [280, 170], [20, 170]])
    await engine.close()


def _rotate_expand_with_matrix(
    img: np.ndarray, angle_deg: float, border_value: tuple[int, int, int] = (0, 0, 0)
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    cos_a, sin_a = abs(float(m[0, 0])), abs(float(m[0, 1]))
    nw, nh = round(h * sin_a + w * cos_a), round(h * cos_a + w * sin_a)
    m[0, 2] += nw * 0.5 - w * 0.5
    m[1, 2] += nh * 0.5 - h * 0.5
    rotated = cv2.warpAffine(img, m, (nw, nh), borderValue=border_value)
    return rotated, np.vstack([m, [0.0, 0.0, 1.0]]).astype(np.float64)


def _orientation_error_deg(h_page_to_cam: np.ndarray, h_src_to_cam: np.ndarray, sw: float, sh: float) -> float:
    h_src_to_page = np.linalg.inv(h_page_to_cam) @ h_src_to_cam
    pts = np.asarray(project([[0.0, sh * 0.5], [sw, sh * 0.5]], h_src_to_page), dtype=np.float64)
    return float(np.degrees(np.arctan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])))


@pytest.mark.parametrize("angle_deg", [0, 37, 90, 135, 180, 225, 270, 323])
def test_rectify_paper_arbitrary_angles_and_black_padding(angle_deg: int):
    img, dst_q = _make_exam_frame(with_text=True)
    h_src = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]]), dst_q
    ).astype(np.float64)
    rot, m_rot = _rotate_expand_with_matrix(img, angle_deg, border_value=(0, 0, 0))

    warped, h_page_to_cam, _, dst_w, dst_h = rectify_paper(rot)
    assert dst_w == 1400
    assert 1750 <= dst_h <= 2150

    err = _orientation_error_deg(h_page_to_cam, m_rot @ h_src, 1000.0, 1400.0)
    assert abs(err) < 2.5, (angle_deg, err)
    res_skew, _ = estimate_text_line_skew(warped)
    assert abs(res_skew) < 0.8, (angle_deg, res_skew)

    pts_page = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h], [410.0, 920.0]])
    pts_back = np.float32(project(project(pts_page, h_page_to_cam), np.linalg.inv(h_page_to_cam)))
    assert float(np.max(np.linalg.norm(pts_page - pts_back, axis=1))) < 0.01


def test_rectify_paper_perspective_closeup_and_landscape():
    paper = np.full((1400, 1000, 3), 245, dtype=np.uint8)
    for idx, y in enumerate(range(120, 1260, 72)):
        cv2.putText(
            paper,
            f"{idx + 1}. Solve x^2 - {idx + 2}x = 0" if idx % 2 else f"{idx + 1}. Question y={y} A.1 B.2 C.3",
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (25, 25, 25),
            2,
        )

    # 1) 强透视梯形 + 135° 旋转
    h_persp = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]]),
        np.float32([[560, 260], [1040, 275], [1230, 1300], [370, 1280]]),
    ).astype(np.float64)
    canvas = np.full((1600, 1600, 3), (75, 85, 92), dtype=np.uint8)
    cv2.warpPerspective(paper, h_persp, (1600, 1600), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)
    m_rot = cv2.getRotationMatrix2D((800.0, 800.0), 135.0, 1.0)
    rot_persp = cv2.warpAffine(canvas, m_rot, (1600, 1600), borderValue=(75, 85, 92))
    m_rot3 = np.vstack([m_rot, [0.0, 0.0, 1.0]]).astype(np.float64)
    _, h_p2c, _, dw, dh = rectify_paper(rot_persp)
    assert abs(_orientation_error_deg(h_p2c, m_rot3 @ h_persp, 1000.0, 1400.0)) < 3.0
    gt_q = np.float32(project(quad([0, 0, 1000, 1400]), m_rot3 @ h_persp))
    wr_q = np.float32(project(quad([0, 0, dw, dh]), h_p2c))
    assert _poly_iou(gt_q, wr_q, 1600, 1600)[0] >= 0.90

    # 2) 无桌面边框的满屏近景旋转（65° / 245°）
    for ang in (65.0, 245.0):
        m_cu = cv2.getRotationMatrix2D((500.0, 700.0), ang, 1.0)
        cu = cv2.warpAffine(paper, m_cu, (1000, 1400), borderValue=(245, 245, 245))
        _, h_cu, _, _, _ = rectify_paper(cu)
        err = _orientation_error_deg(h_cu, np.vstack([m_cu, [0.0, 0.0, 1.0]]), 1000.0, 1400.0)
        assert abs(err) < 4.0, (ang, err)

    # 3) 真实横版试卷在 0°/90°/180°/270° 下均应保持横版正向
    lp = np.full((1000, 1400, 3), 245, dtype=np.uint8)
    for y in range(110, 900, 68):
        cv2.putText(
            lp,
            f"Section 1. Wide landscape question {y}: A. alpha B. beta C. gamma",
            (60, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (25, 25, 25),
            2,
        )
    bg = np.full((1800, 1800, 3), (60, 70, 75), dtype=np.uint8)
    bg[400:1400, 200:1600] = lp
    t_lp = np.array([[1.0, 0.0, 200.0], [0.0, 1.0, 400.0], [0.0, 0.0, 1.0]])
    for ang in (0.0, 90.0, 180.0, 270.0):
        m_l = cv2.getRotationMatrix2D((900.0, 900.0), ang, 1.0)
        rot_l = cv2.warpAffine(bg, m_l, (1800, 1800), borderValue=(60, 70, 75))
        _, h_l, _, lw, lh = rectify_paper(rot_l)
        assert lw > lh, (ang, lw, lh)
        assert abs(_orientation_error_deg(h_l, np.vstack([m_l, [0.0, 0.0, 1.0]]) @ t_lp, 1400.0, 1000.0)) < 3.0


def test_rectify_paper_heuristic_fallback_without_onnx(monkeypatch):
    monkeypatch.setenv("PAPER_ORIENTATION_MODEL", "/nonexistent/orientation.onnx")
    paper = np.full((1400, 1000, 3), 245, dtype=np.uint8)
    texts = [
        "1. Solve the quadratic equation below:",
        "A. 1",
        "2. Find the vertex coordinates of parabola y = (x + 1)^2.",
        "B. (-1, 0)",
        "3. Which expression has two distinct real roots in this test?",
        "C. x^2 - 4 = 0",
        "4. Short",
        "5. Another longer printed question line with varying right edge.",
        "D. none",
    ]
    for idx, txt in enumerate(texts):
        cv2.putText(paper, txt, (90, 160 + idx * 110), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)
    h, w = 1800, 1400
    bg = np.full((h, w, 3), 50, dtype=np.uint8)
    bg[200:1600, 200:1200] = paper
    t_src = np.array([[1.0, 0.0, 200.0], [0.0, 1.0, 200.0], [0.0, 0.0, 1.0]])

    _, h0, _, _, _ = rectify_paper(bg)
    assert abs(_orientation_error_deg(h0, t_src, 1000.0, 1400.0)) < 3.0

    rot180 = cv2.rotate(bg, cv2.ROTATE_180)
    m180 = np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])
    _, h180, _, _, _ = rectify_paper(rot180)
    assert abs(_orientation_error_deg(h180, m180 @ t_src, 1000.0, 1400.0)) < 3.0


@pytest.mark.skipif(not CORPUS.exists(), reason="用户视频样本未随源码提交")
def test_real_captures_arbitrary_angle_rectification():
    gt_lib = TemplateLibrary(ROOT / "data/templates")
    gt_lib.load()
    cases = sorted(CORPUS.glob("rec_*/cap_*.jpg"))
    assert len(cases) == 9
    for jpath in cases[:3]:
        img = cv2.imread(str(jpath))
        h, w = img.shape[:2]
        m = gt_lib.match(img)
        assert m is not None
        tw, th = float(m.template.image.shape[1]), float(m.template.image.shape[0])
        for ang, rc, m_rot in (
            (0, None, np.eye(3)),
            (90, cv2.ROTATE_90_CLOCKWISE, np.array([[0.0, -1.0, h - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])),
            (180, cv2.ROTATE_180, np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])),
            (270, cv2.ROTATE_90_COUNTERCLOCKWISE, np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1.0], [0.0, 0.0, 1.0]])),
        ):
            rot = img if rc is None else cv2.rotate(img, rc)
            _, h_p2c, _, dw, dh = rectify_paper(rot)
            assert dw == 1400 and 1750 <= dh <= 2150, (jpath.name, ang, dw, dh)
            err = _orientation_error_deg(h_p2c, m_rot @ m.homography, tw, th)
            assert abs(err) < 3.0, (jpath.name, ang, err)
            gt_q = np.float32(project(quad([0, 0, tw, th]), m_rot @ m.homography))
            wr_q = np.float32(project(quad([0, 0, dw, dh]), h_p2c))
            assert _poly_iou(gt_q, wr_q, rot.shape[0], rot.shape[1])[0] >= 0.89, (jpath.name, ang)

        for ang in (45, 135, 225, 315):
            rot, m_rot = _rotate_expand_with_matrix(img, ang, border_value=(0, 0, 0))
            _, h_p2c, _, dw, dh = rectify_paper(rot)
            assert dw == 1400 and 1750 <= dh <= 2150, (jpath.name, ang, dw, dh)
            err = _orientation_error_deg(h_p2c, m_rot @ m.homography, tw, th)
            assert abs(err) < 3.0, (jpath.name, ang, err)
            gt_q = np.float32(project(quad([0, 0, tw, th]), m_rot @ m.homography))
            wr_q = np.float32(project(quad([0, 0, dw, dh]), h_p2c))
            assert _poly_iou(gt_q, wr_q, rot.shape[0], rot.shape[1])[0] >= 0.89, (jpath.name, ang)


@pytest.mark.asyncio
async def test_engine_capture_and_note_serve_upright_rectified_display_from_rotated_input(tmp_path):
    from unittest.mock import AsyncMock

    from app.config import Settings
    from app.engine import Engine
    from app.state import Session

    settings = Settings(
        _env_file=None,
        camera_backend="mock",
        auto_capture=False,
        freeform_only=True,
        freeform_ocr_enabled=True,
        tts_provider="mock",
        templates_dir=tmp_path,
    )
    session = Session(settings)
    engine = Engine(settings, session, camera=None, library=None, clients=SimpleNamespace())
    engine.page_ocr.extract_page = AsyncMock(return_value=None)
    engine.page_ocr.extract_plain_text = AsyncMock(return_value=("", "mock"))

    img, _ = _make_exam_frame(with_text=True)
    rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    res = await engine.capture(rot90, grade=False, source="manual")
    cid = res["capture_id"]
    await engine.tasks[cid]
    assert res["width"] == 1400 and 1750 <= res["height"] <= 2150
    decoded = cv2.imdecode(np.frombuffer(engine.captures[cid]["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (res["height"], res["width"])

    note_res = await engine.capture_note(rot90, source="manual")
    nid = note_res["note_id"]
    await engine.note_tasks[nid]
    assert note_res["width"] == 1400 and 1750 <= note_res["height"] <= 2150
    note_decoded = cv2.imdecode(np.frombuffer(engine.note_captures[nid]["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    assert note_decoded.shape[:2] == (note_res["height"], note_res["width"])
    await engine.close()

