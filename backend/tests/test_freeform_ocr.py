import json
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.grading.client import ModelClients
from app.main import create_app


async def fake_warmup(self):
    self.health.update(hwr_vllm=True, ocr_vllm=False, cloud_llm=True)


async def fake_vlm_layout(self, base_url, model_name, headers, b64_url, timeout_s):
    return {
        "subject": "math",
        "title": "无模板随堂小测 · 一元二次方程",
        "passage": None,
        "questions": [
            {
                "number": "1",
                "type": "choice",
                "stem": "如图，抛物线 $y=x^2-2x-3$ 与 $x$ 轴的一个交点为 $(3,0)$，则另一个交点为（ ）（图略：顶点在第四象限）",
                "options": ["A. $(-1,0)$", "B. $(1,0)$", "C. $(-3,0)$", "D. $(0,-3)$"],
                "has_figure": True,
                "bbox": [80, 110, 900, 320],
                "answer_bbox": [610, 120, 720, 185],
                "student_handwriting": "A",
                "is_blank": False,
            },
            {
                "number": "2",
                "type": "fill",
                "stem": "用因式分解法解方程 $x(x-2)=0$ 的两个根是 ______。",
                "options": None,
                "has_figure": False,
                "bbox": [80, 360, 900, 520],
                "answer_bbox": [520, 390, 760, 460],
                "student_handwriting": "",
                "is_blank": True,
            },
        ],
    }


async def fake_hwr(self, blocks, qtype, *, freeform=False):
    if qtype == "choice":
        return "A", False
    return "", False


async def fake_judge_stream(self, messages, **context):
    content = messages[-1]["content"]
    if isinstance(content, list):
        text_part = next(part["text"] for part in content if part.get("type") == "text")
        req = json.loads(text_part)
    else:
        req = json.loads(content)
    if req["未作答"]:
        yield json.dumps({"status": "blank", "model_answer": "x_1=0, x_2=2", "student_display": ""}) + "\n"
        yield "本题考查因式分解法，令每个因式为 0 得 $x_1=0, x_2=2$。"
    else:
        ans = req["学生作答"] or "A"
        yield json.dumps({"status": "right", "model_answer": ans, "student_display": ans}) + "\n"
        yield f"由对称轴 $x=1$ 可知答案选 {ans}。"


def make_untemplated_exam_image():
    # 深色桌面背景 + 倾斜白色试卷 + 几何示意图 + 模拟文字横条
    img = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    paper = np.full((1200, 860, 3), 245, dtype=np.uint8)
    for y in range(90, 980, 48):
        cv2.line(paper, (70, y), (780, y), (45, 45, 45), 2)
    # 模拟几何图框
    cv2.circle(paper, (660, 260), 65, (60, 60, 60), 2)
    src = np.float32([[0, 0], [860, 0], [860, 1200], [0, 1200]])
    dst = np.float32([[520, 60], [1360, 85], [1400, 1010], [490, 995]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(paper, H, (1920, 1080), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
    return warped


def test_freeform_untemplated_paper_end_to_end(tmp_path):
    # templates_dir 为空目录，模拟撤掉所有预设模板！
    app = create_app(
        Settings(
            _env_file=None,
            camera_backend="mock",
            auto_capture=False,
            tts_provider="mock",
            templates_dir=tmp_path,
            freeform_ocr_enabled=True,
        )
    )
    image = make_untemplated_exam_image()
    payload = cv2.imencode(".jpg", image)[1].tobytes()

    with (
        patch.object(ModelClients, "warmup", fake_warmup),
        patch("app.vision.page_ocr.PageOCRClient._call_vlm_layout", fake_vlm_layout),
        patch("app.grading.hwr_client.HWRClient.recognize", fake_hwr),
        patch.object(ModelClients, "stream", fake_judge_stream),
        TestClient(app) as client,
    ):
        assert client.get("/api/templates").json()["papers"] == []
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "session.snapshot"
            r = client.post(
                "/api/debug/inject-image",
                files={"file": ("untemplated.jpg", payload, "image/jpeg")},
                data={"grade": "true"},
            )
            assert r.status_code == 200
            events = []
            for _ in range(200):
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "page.grade_done":
                    break
            types = [e["type"] for e in events]
            assert "page.unmatched" not in types
            assert "page.matched" in types
            matched = next(e for e in events if e["type"] == "page.matched")
            assert matched["mode"] == "freeform"
            assert len(matched["questions"]) == 2
            done = next(e for e in events if e["type"] == "page.grade_done")
            assert done["total"] == 2
            assert done["right_count"] == 1
            assert done["blank_count"] == 1


def test_parallel_spotting_chunking_and_engine_ink_gate_skip(tmp_path):
    import asyncio
    import base64
    from unittest.mock import AsyncMock

    from app.grading.client import ModelClients
    from app.vision.page_ocr import PageOCRClient, merge_chunk_blocks

    # 构造接近真实竖版 A4 的图像（>=16 行有效文字带），含第 1 题手写 "B"、中部说明行、第 2 题空白横线
    img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    paper = np.full((1400, 1000, 3), 245, dtype=np.uint8)
    cv2.putText(paper, "1. Equation x^2=1 (   )", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
    cv2.putText(paper, "B", (435, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 3)
    cv2.putText(paper, "A. 1   B. -1   C. 0   D. 2", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    for idx_ln, y_ln in enumerate(range(250, 1140, 58)):
        cv2.putText(paper, f"Reading line {idx_ln + 1}: sample text content", (110, y_ln), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.putText(paper, "2. Fill blank:", (100, 1220), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
    cv2.line(paper, (340, 1230), (520, 1230), (30, 30, 30), 2)
    src = np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]])
    dst = np.float32([[480, 40], [1420, 50], [1440, 1030], [460, 1020]])
    H = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(paper, H, (1920, 1080), dst=img, borderMode=cv2.BORDER_TRANSPARENT)

    from app.vision.page_ocr import SPOTTING_OVERLAP_HALF_PX, find_equal_ink_splits, rectify_paper

    warped_ref, _, _, pw_ref, ph_ref = rectify_paper(img)
    splits_ref = find_equal_ink_splits(warped_ref, num_chunks=4)
    assert len(splits_ref) == 3
    bounds_ref = [
        (0, min(ph_ref, splits_ref[0] + SPOTTING_OVERLAP_HALF_PX)),
        (max(0, splits_ref[0] - SPOTTING_OVERLAP_HALF_PX), min(ph_ref, splits_ref[1] + SPOTTING_OVERLAP_HALF_PX)),
        (max(0, splits_ref[1] - SPOTTING_OVERLAP_HALF_PX), min(ph_ref, splits_ref[2] + SPOTTING_OVERLAP_HALF_PX)),
        (max(0, splits_ref[2] - SPOTTING_OVERLAP_HALF_PX), ph_ref),
    ]

    def _to_chunk_loc_y(warped_y: float, ci: int) -> int:
        cy0, cy1 = bounds_ref[ci]
        return max(0, min(995, int(round((warped_y - cy0) * 1000.0 / max(1, cy1 - cy0)))))

    from app.vision.page_ocr import _resize_chunk_for_spotting

    expected_hs = [
        _resize_chunk_for_spotting(warped_ref[cy0:cy1, :])[2] for cy0, cy1 in bounds_ref
    ]

    captured_payloads = []

    class FakeResp:
        def __init__(self, text):
            self._text = text

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._text}}]}

    async def fake_post(url, json=None, timeout=None, **kwargs):
        captured_payloads.append(json)
        b64 = json["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        chunk_mat = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        ch = chunk_mat.shape[0]
        ci = min(range(4), key=lambda k: abs(ch - expected_hs[k]))
        if ci == 0:
            y1a, y1b = _to_chunk_loc_y(130, 0), _to_chunk_loc_y(175, 0)
            yo1, yo2 = _to_chunk_loc_y(205, 0), _to_chunk_loc_y(250, 0)
            seam_y = _to_chunk_loc_y(splits_ref[0] - 10, 0)
            txt = (
                f"1. Equation x^2=1 (   )<|LOC_100|><|LOC_{y1a}|><|LOC_490|><|LOC_{y1b}|><|LOC_490|><|LOC_{y1b + 3}|><|LOC_100|><|LOC_{y1a + 3}|>\n"
                f"B<|LOC_430|><|LOC_{y1a}|><|LOC_465|><|LOC_{y1b}|><|LOC_465|><|LOC_{y1b + 3}|><|LOC_430|><|LOC_{y1a + 3}|>\n"
                f"A. 1   B. -1   C. 0   D. 2<|LOC_120|><|LOC_{yo1}|><|LOC_650|><|LOC_{yo2}|><|LOC_650|><|LOC_{yo2 + 3}|><|LOC_120|><|LOC_{yo1 + 3}|>\n"
                f"Shared seam line<|LOC_120|><|LOC_{seam_y - 20}|><|LOC_500|><|LOC_{seam_y}|><|LOC_500|><|LOC_{seam_y + 2}|><|LOC_120|><|LOC_{seam_y - 18}|>"
            )
            return FakeResp(txt)
        if ci == 3:
            q2_top = _to_chunk_loc_y(1220 * (ph_ref / 1400.0) - 30, 3)
            q2_bot = _to_chunk_loc_y(1220 * (ph_ref / 1400.0) + 18, 3)
            txt = (
                f"2. Fill blank:<|LOC_100|><|LOC_{q2_top}|><|LOC_320|><|LOC_{q2_bot}|><|LOC_320|><|LOC_{q2_bot + 3}|><|LOC_100|><|LOC_{q2_top + 3}|>"
            )
            return FakeResp(txt)
        if ci == 1:
            seam_y2 = _to_chunk_loc_y(splits_ref[0] - 10, 1)
            txt = (
                f"Shared seam line<|LOC_120|><|LOC_{seam_y2 - 20}|><|LOC_500|><|LOC_{seam_y2}|><|LOC_500|><|LOC_{seam_y2 + 2}|><|LOC_120|><|LOC_{seam_y2 - 18}|>"
            )
            return FakeResp(txt)
        return FakeResp("")

    settings = Settings(
        _env_file=None,
        templates_dir=tmp_path,
        ocr_model="PaddleOCR-VL-1.5",
        freeform_ocr_enabled=True,
        freeform_ocr_provider="ocr_vllm",
    )
    clients = ModelClients(settings)
    clients.health["ocr_vllm"] = True
    clients.http.post = AsyncMock(side_effect=fake_post)

    async def _run():
        try:
            ocr_client = PageOCRClient(clients)
            match = await ocr_client.extract_page(img)
            return match
        finally:
            await clients.http.aclose()

    match = asyncio.run(_run())
    assert match is not None
    assert match.ocr_source == "ocr_vllm:PaddleOCR-VL-1.5"
    assert len(captured_payloads) == 4
    for pl in captured_payloads:
        assert pl["max_tokens"] == 1200
        b64 = pl["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        chunk_mat = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        assert chunk_mat.shape[1] == 980
        assert chunk_mat.shape[0] % 28 == 0
        assert chunk_mat.shape[0] * chunk_mat.shape[1] <= 1_000_000

    # 验证 merge_chunk_blocks 保留 poly 与 raw_text 并对重叠行去重
    merged = merge_chunk_blocks(
        [
            (0, 1000, [{"box": [100, 940, 400, 980], "poly": [[100, 940], [400, 940], [400, 980], [100, 980]], "text": "Shared seam line", "raw_text": "Shared seam line"}]),
            (900, 1980, [{"box": [100, 40, 400, 80], "poly": [[100, 40], [400, 40], [400, 80], [100, 80]], "text": "Shared seam", "raw_text": "Shared seam"}]),
        ],
        1400,
        1980,
    )
    assert len(merged) == 1
    assert merged[0]["text"] == "Shared seam line"
    assert merged[0]["raw_text"] == "Shared seam line"
    assert merged[0]["poly"][0][1] == 940.0

    # 验证 Engine.grade_question 在 freeform 下跳过 is_blank=True 的 HWR 调用并融合选择题
    qs = match.template.page["questions"]
    assert len(qs) == 2
    assert match.crops[qs[1]["id"]]["is_blank"] is True

    app = create_app(
        Settings(
            _env_file=None,
            camera_backend="mock",
            auto_capture=False,
            tts_provider="mock",
            templates_dir=tmp_path,
            freeform_ocr_enabled=True,
        )
    )
    hwr_calls = []

    async def counting_hwr(self, blocks, qtype, *, freeform=False):
        hwr_calls.append((qtype, freeform))
        return "", True  # 模拟 HWR 不确定，测试 merge_freeform_choice_result 融合 pre_ocr_handwriting

    async def fake_extract_page(self, _img):
        # 确保第 1 题非空白且有置信手写 B，第 2 题明确空白
        q0, q1 = qs[0], qs[1]
        match.crops[q0["id"]]["is_blank"] = False
        match.crops[q0["id"]]["pre_ocr_handwriting"] = "B"
        match.crops[q0["id"]]["pre_ocr_confident"] = True
        match.crops[q1["id"]]["is_blank"] = True
        return match

    payload = cv2.imencode(".jpg", img)[1].tobytes()
    with (
        patch.object(ModelClients, "warmup", fake_warmup),
        patch("app.vision.page_ocr.PageOCRClient.extract_page", fake_extract_page),
        patch("app.grading.hwr_client.HWRClient.recognize", counting_hwr),
        patch.object(ModelClients, "stream", fake_judge_stream),
        TestClient(app) as client,
    ):
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "session.snapshot"
            r = client.post(
                "/api/debug/inject-image",
                files={"file": ("freeform_parallel.jpg", payload, "image/jpeg")},
                data={"grade": "true"},
            )
            assert r.status_code == 200
            events = []
            for _ in range(200):
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "page.grade_done":
                    break
            assert len(hwr_calls) == 1
            assert hwr_calls[0] == ("choice", True)
            verdicts = [e for e in events if e["type"] == "question.verdict"]
            assert any(v["student_display"] == "B" and v["status"] == "right" for v in verdicts)
            done = next(e for e in events if e["type"] == "page.grade_done")
            assert done["right_count"] == 1
            assert done["blank_count"] == 1


def test_spotting_repetition_guard_and_retry(tmp_path):
    """验证 Spotting 复读检测及单块触发 length/复读后的降宽/penalty 重试。"""
    import asyncio
    import base64
    from unittest.mock import AsyncMock

    from app.grading.client import ModelClients
    from app.vision.page_ocr import PageOCRClient, has_spotting_repetition

    # 1. 合法的 10 行树状图坐标块（文本相同但各有不同 LOC 坐标）不能误判为复读
    valid_diagram = "\n".join(
        f"\\( \\alpha \\)<|LOC_{100 + i * 30}|><|LOC_400|><|LOC_{120 + i * 30}|><|LOC_400|>"
        f"<|LOC_{120 + i * 30}|><|LOC_420|><|LOC_{100 + i * 30}|><|LOC_420|>"
        for i in range(10)
    )
    assert has_spotting_repetition(valid_diagram) is False

    # 2. 下标自增无坐标循环（x_1 .. x_8）与 finish_reason=length 均应判定为复读
    loop_txt = "8. 表格题<|LOC_100|><|LOC_100|><|LOC_300|><|LOC_100|><|LOC_300|><|LOC_130|><|LOC_100|><|LOC_130|>\n"
    loop_txt += "\n".join(f"\\( x_{i} \\)" for i in range(1, 8))
    assert has_spotting_repetition(loop_txt) is True
    assert (
        has_spotting_repetition(
            "1. 正常行<|LOC_10|><|LOC_10|><|LOC_20|><|LOC_10|><|LOC_20|><|LOC_20|><|LOC_10|><|LOC_20|>",
            finish_reason="length",
        )
        is True
    )

    # 3. 构造四段不同水平位置标识的竖版试卷图，验证默认 batch=4 下仅 chunk 0 触发复读后单独重试
    warped = np.full((1940, 1400, 3), 245, dtype=np.uint8)
    for y in range(120, 400, 45):
        cv2.line(warped, (80, y), (300, y), (50, 50, 50), 3)  # 左栏标记 chunk 0
    for y in range(560, 860, 45):
        cv2.line(warped, (420, y), (640, y), (50, 50, 50), 3)  # 左中栏标记 chunk 1
    for y in range(1020, 1320, 45):
        cv2.line(warped, (760, y), (980, y), (50, 50, 50), 3)  # 右中栏标记 chunk 2
    for y in range(1460, 1780, 45):
        cv2.line(warped, (1100, y), (1320, y), (50, 50, 50), 3)  # 右栏标记 chunk 3

    chunk0_calls = {"n": 0}
    other_calls = {"n": 0}

    class FakeResp:
        def __init__(self, text, finish_reason="stop"):
            self._text = text
            self._finish = finish_reason

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._text}, "finish_reason": self._finish}]}

    async def fake_post(url, json=None, timeout=None, **kwargs):
        b64 = json["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        chunk_mat = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        cw = chunk_mat.shape[1]
        in_c0 = (chunk_mat[:, int(cw * 0.05) : int(cw * 0.22)] < 150).any()
        in_c1 = (chunk_mat[:, int(cw * 0.30) : int(cw * 0.46)] < 150).any()
        in_c2 = (chunk_mat[:, int(cw * 0.54) : int(cw * 0.70)] < 150).any()
        if in_c0:
            chunk0_calls["n"] += 1
            if json.get("repetition_penalty") is None and chunk_mat.shape[1] == 980:
                return FakeResp(loop_txt, finish_reason="length")
            assert json.get("repetition_penalty") == 1.02
            assert chunk_mat.shape[1] == 840
            return FakeResp(
                "8. 选择题（ ）<|LOC_120|><|LOC_100|><|LOC_500|><|LOC_100|><|LOC_500|><|LOC_140|><|LOC_120|><|LOC_140|>\n"
                "A. 1 B. 2 C. 3 D. 4<|LOC_140|><|LOC_160|><|LOC_600|><|LOC_160|><|LOC_600|><|LOC_200|><|LOC_140|><|LOC_200|>",
                finish_reason="stop",
            )
        other_calls["n"] += 1
        if in_c1:
            return FakeResp(
                "9. 第二题（ ）<|LOC_120|><|LOC_200|><|LOC_500|><|LOC_200|><|LOC_500|><|LOC_240|><|LOC_120|><|LOC_240|>\n"
                "A. 1 B. 2 C. 3 D. 4<|LOC_140|><|LOC_260|><|LOC_600|><|LOC_260|><|LOC_600|><|LOC_300|><|LOC_140|><|LOC_300|>",
                finish_reason="stop",
            )
        if in_c2:
            return FakeResp(
                "10. 第三题（ ）<|LOC_120|><|LOC_200|><|LOC_500|><|LOC_200|><|LOC_500|><|LOC_240|><|LOC_120|><|LOC_240|>\n"
                "A. 1 B. 2 C. 3 D. 4<|LOC_140|><|LOC_260|><|LOC_600|><|LOC_260|><|LOC_600|><|LOC_300|><|LOC_140|><|LOC_300|>",
                finish_reason="stop",
            )
        return FakeResp(
            "11. 填空题<|LOC_120|><|LOC_200|><|LOC_500|><|LOC_200|><|LOC_500|><|LOC_240|><|LOC_120|><|LOC_240|>",
            finish_reason="stop",
        )

    settings = Settings(_env_file=None, templates_dir=tmp_path, ocr_model="PaddleOCR-VL-1.5", freeform_ocr_enabled=True)
    clients = ModelClients(settings)
    clients.http.post = AsyncMock(side_effect=fake_post)

    async def _run():
        try:
            ocr_client = PageOCRClient(clients)
            return await ocr_client._call_ocr_vllm("", warped, 1400, 1940)
        finally:
            await clients.http.aclose()

    paper, page, crops = asyncio.run(_run())
    assert chunk0_calls["n"] == 2
    assert other_calls["n"] == 3
    assert page is not None
    nums = [str(q["number"]) for q in page["questions"]]
    assert nums == ["8", "9", "10", "11"]


def test_equal_ink_splits_pre_rectified_and_table_recognition(tmp_path):
    """验证 find_equal_ink_splits、pre_rectified 透传、指纹复用、向后兼容及局部 Table Recognition Markdown 还原。"""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.grading.client import ModelClients
    from app.vision.page_ocr import (
        PageOCRClient,
        find_equal_ink_splits,
        freeform_fingerprint,
        freeform_fingerprint_from_warped,
        rectify_paper,
    )

    # 1. 构造含二维闭合表格的试卷（上方标题，中间 2x8 表格在第 8 题内，下方第 9 题）
    paper = np.full((1800, 1400, 3), 245, dtype=np.uint8)
    cv2.putText(paper, "8. Table question:", (140, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    # 2x8 闭合表格框 (x=180..1060, y=200..320)
    cv2.rectangle(paper, (180, 200), (1060, 320), (25, 25, 25), 2)
    cv2.line(paper, (180, 260), (1060, 260), (25, 25, 25), 2)
    for col_x in range(290, 1060, 110):
        cv2.line(paper, (col_x, 200), (col_x, 320), (25, 25, 25), 2)
    cv2.putText(paper, "9. Another text line", (140, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.putText(paper, "10. Bottom text line", (140, 1550), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)

    splits3 = find_equal_ink_splits(paper, num_chunks=3)
    assert len(splits3) == 2
    assert 0 < splits3[0] < splits3[1] < 1800
    assert find_equal_ink_splits(paper, num_chunks=1) == []

    # 2. 验证 pre_rectified 透传与 freeform_fingerprint_from_warped 一致性
    img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    src = np.float32([[0, 0], [1400, 0], [1400, 1800], [0, 1800]])
    dst = np.float32([[480, 40], [1420, 50], [1440, 1030], [460, 1020]])
    H = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(paper, H, (1920, 1080), dst=img, borderMode=cv2.BORDER_TRANSPARENT)

    rect_res = rectify_paper(img)
    fp_img = freeform_fingerprint(img)
    fp_warped = freeform_fingerprint_from_warped(rect_res[0])
    assert len(fp_img) == len(fp_warped) == 16
    assert all(np.array_equal(a, b) for a, b in zip(fp_img, fp_warped))

    # 3. 验证 extract_page(pre_rectified=...) 跳过 rectify_paper，并在检测到闭合表格时触发 Table Recognition
    calls = []

    class FakeResp:
        def __init__(self, text):
            self._text = text

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._text}, "finish_reason": "stop"}]}

    async def fake_post(url, json=None, timeout=None, **kwargs):
        prompt_txt = json["messages"][0]["content"][1]["text"]
        calls.append(prompt_txt)
        if prompt_txt == "Table Recognition:":
            return FakeResp(
                "<fcel>x<fcel>\\(\\cdots\\)<fcel>-2<fcel>-1<fcel>0<fcel>1<fcel>2<fcel>\\(\\cdots\\)<nl>"
                "<fcel>y<fcel>\\(\\cdots\\)<fcel>m<fcel>-2<fcel>-2<fcel>0<fcel>4<fcel>\\(\\cdots\\)<nl>"
            )
        # 仅在第一次 chunk 返回全部文本（单 chunk 测试 ocr_parallel_chunks=1）
        return FakeResp(
            "8. 已知下表:<|LOC_100|><|LOC_80|><|LOC_400|><|LOC_80|><|LOC_400|><|LOC_105|><|LOC_100|><|LOC_105|>\n"
            "x ... -2 -1 0 1 2 ...<|LOC_130|><|LOC_115|><|LOC_740|><|LOC_115|><|LOC_740|><|LOC_140|><|LOC_130|><|LOC_140|>\n"
            "y ... m -2 -2 0 4 ...<|LOC_130|><|LOC_145|><|LOC_740|><|LOC_145|><|LOC_740|><|LOC_170|><|LOC_130|><|LOC_170|>\n"
            "求 m 值<|LOC_100|><|LOC_180|><|LOC_300|><|LOC_180|><|LOC_300|><|LOC_205|><|LOC_100|><|LOC_205|>\n"
            "9. 第二题计算 x+1=2<|LOC_100|><|LOC_560|><|LOC_450|><|LOC_560|><|LOC_450|><|LOC_600|><|LOC_100|><|LOC_600|>"
        )

    settings = Settings(
        _env_file=None,
        templates_dir=tmp_path,
        ocr_model="PaddleOCR-VL-1.5",
        freeform_ocr_enabled=True,
        freeform_ocr_provider="ocr_vllm",
    )
    # 模拟 ocr_parallel_chunks=1 向后兼容
    ns_settings = SimpleNamespace(**settings.model_dump(), ocr_parallel_chunks=1)
    clients = ModelClients(settings)
    clients.settings = ns_settings
    clients.health["ocr_vllm"] = True
    clients.http.post = AsyncMock(side_effect=fake_post)

    # 传入手绘正放原图 paper 作为 pre_rectified（避免透视缩放模糊表格细线）
    pre_rect = (paper, np.eye(3, dtype=np.float32), None, 1400, 1800)

    async def _run():
        try:
            ocr_client = PageOCRClient(clients)
            with patch("app.vision.page_ocr.rectify_paper", side_effect=AssertionError("should not call rectify_paper")):
                return await ocr_client.extract_page(img, pre_rectified=pre_rect)
        finally:
            await clients.http.aclose()

    match = asyncio.run(_run())
    assert match is not None
    assert calls == ["Spotting:", "Table Recognition:"]
    qs = {str(q["number"]): q for q in match.template.page["questions"]}
    assert qs["8"]["has_diagram"] is True
    assert "| x | $\\cdots$ | -2 | -1 | 0 | 1 | 2 | $\\cdots$ |" in qs["8"]["stem"]
    assert "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |" in qs["8"]["stem"]
    assert "| y | $\\cdots$ | m | -2 | -2 | 0 | 4 | $\\cdots$ |" in qs["8"]["stem"]
    assert "求 m 值" in qs["8"]["stem"]
    assert qs["9"]["has_diagram"] is False


def test_single_line_tail_repetition_early_stop_and_retry(tmp_path):
    """验证未换行尾行超长/连续重复字符早停，以及流式 SSE 无换行复读立即断流并重试。"""
    import asyncio
    import base64

    from app.grading.client import ModelClients
    from app.vision.page_ocr import (
        PageOCRClient,
        _cleanup_spotting_blocks_for_segmenter,
        has_spotting_repetition,
    )

    # 1. has_spotting_repetition 对未换行尾行实时检测（含短周期 2~12 字符循环早停，普通 15 字符下划线不误杀）
    assert has_spotting_repetition("1. 填空 " + "_" * 15, partial=True) is False
    assert has_spotting_repetition("1. 填空 " + "_" * 24, partial=True) is True
    assert has_spotting_repetition("1. 填空 " + "-" * 24, partial=True) is True
    assert has_spotting_repetition(' " ' * 12, partial=True) is True
    assert has_spotting_repetition("".join(f"w{i} " for i in range(60)), partial=True) is False
    assert has_spotting_repetition("".join(f"w{i} " for i in range(70)) + "<|LOC_10|>", partial=True) is False

    # 2. _cleanup_spotting_blocks_for_segmenter 保留 HTML 实体反转义并还原窄框 `$ > $` 及同行丢点首选项
    cleaned = _cleanup_spotting_blocks_for_segmenter(
        [
            {"box": [0, 0, 100, 30], "text": "x &lt; 2 &amp; y &gt; 0"},
            {"box": [980, 100, 994, 126], "text": "$ > $"},
            {"box": [130, 200, 200, 224], "text": "A电动"},
            {"box": [310, 200, 380, 224], "text": "B.冲刷"},
        ]
    )
    assert cleaned[0]["text"] == "x < 2 & y > 0"
    assert cleaned[1]["text"] == ")"
    assert cleaned[2]["text"] == "A. 电动"

    # 3. 流式 SSE 连续吐出未换行下划线复读时立即早停并走降宽+penalty重试
    warped = np.full((800, 1000, 3), 245, dtype=np.uint8)
    for y in range(100, 720, 100):
        cv2.putText(warped, f"1. Line {y}", (100, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)

    stream_calls: list[dict] = []
    chunks_consumed_first_call = {"n": 0}

    class FakeStreamResp:
        def __init__(self, lines, track_count=False):
            self._lines = lines
            self._track = track_count

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for ln in self._lines:
                if self._track:
                    chunks_consumed_first_call["n"] += 1
                yield ln

    def fake_stream(method, url, json=None, timeout=None, **kwargs):
        stream_calls.append(json)
        b64 = json["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        mat = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if json.get("repetition_penalty") is None:
            assert mat.shape[1] == 980
            deltas = ["1. 填空题 ", "________", "________", "________", "________", "________", "________"]
            lines = [
                f'data: {json_mod.dumps({"choices": [{"delta": {"content": d}}]})}'
                for d in deltas
            ]
            lines.append("data: [DONE]")
            return FakeStreamResp(lines, track_count=True)
        assert json.get("repetition_penalty") == 1.02
        assert mat.shape[1] == 840
        ok_txt = "1. 填空题 ______<|LOC_100|><|LOC_100|><|LOC_600|><|LOC_100|><|LOC_600|><|LOC_140|><|LOC_100|><|LOC_140|>"
        return FakeStreamResp(
            [
                f'data: {json_mod.dumps({"choices": [{"delta": {"content": ok_txt}, "finish_reason": "stop"}]})}',
                "data: [DONE]",
            ]
        )

    from types import SimpleNamespace

    json_mod = json
    settings = Settings(
        _env_file=None,
        templates_dir=tmp_path,
        ocr_model="PaddleOCR-VL-1.6",
        freeform_ocr_enabled=True,
    )
    clients = ModelClients(settings)
    clients.settings = SimpleNamespace(**settings.model_dump(), ocr_parallel_chunks=1)
    clients.http.stream = fake_stream

    async def _run():
        try:
            ocr_client = PageOCRClient(clients)
            return await ocr_client._call_ocr_vllm("", warped, 1000, 800)
        finally:
            await clients.http.aclose()

    paper, page, crops = asyncio.run(_run())
    assert len(stream_calls) == 2
    # 首条在第 4 个 delta（累计 24 个 '_'，命中连续字符复读）处即中断，未消费完后面 3 个 chunk 与 [DONE]
    assert chunks_consumed_first_call["n"] == 4
    assert page is not None
    assert len(page["questions"]) == 1
    assert page["questions"][0]["number"] == "1"


def test_batch4_line_width_splits_and_short_page_downgrade():
    """验证 batch=4 行宽×分段行权重均衡切分、边缘残片过滤及短页/稀疏页自动降级。"""
    from app.vision.page_ocr import _effective_spotting_chunks, find_equal_ink_splits, merge_chunk_blocks

    # 1. 上半区为高字标题+少行宽段落，下半区为密集三栏小字选项时，splits[2] 应向三栏选项区适当下移
    paper = np.full((1960, 1400, 3), 245, dtype=np.uint8)
    cv2.putText(paper, "BIG EXAM TITLE", (260, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 4)
    for y in range(240, 1000, 80):
        cv2.putText(paper, "1. Single column stem line text here", (120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    for y in range(1060, 1860, 42):
        for cx in (130, 520, 910):
            cv2.putText(paper, "A. opt", (cx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 2)

    splits4 = find_equal_ink_splits(paper, num_chunks=4)
    assert len(splits4) == 3
    assert 0 < splits4[0] < splits4[1] < splits4[2] < 1960
    assert _effective_spotting_chunks(paper, 4) == 4

    # 2. 短页/稀疏页（有效文字行数 < 16 或有效高度较短）自动降级为 2/3/1 块
    sparse_mid = np.full((1500, 1400, 3), 245, dtype=np.uint8)
    for i in range(13):
        cv2.putText(sparse_mid, f"Line {i}", (120, 140 + i * 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    assert _effective_spotting_chunks(sparse_mid, 4) == 3

    short_page = np.full((1100, 1400, 3), 245, dtype=np.uint8)
    for i in range(10):
        cv2.putText(short_page, f"Line {i}", (120, 100 + i * 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    assert _effective_spotting_chunks(short_page, 4) == 2

    tiny_page = np.full((800, 1400, 3), 245, dtype=np.uint8)
    assert _effective_spotting_chunks(tiny_page, 4) == 1

    # 3. merge_chunk_blocks 过滤紧贴内部裁剪边缘 (<=4px) 的残片误识
    merged = merge_chunk_blocks(
        [
            (0, 890, [{"box": [520, 872, 548, 889], "text": "12"}]),
            (760, 1600, [{"box": [200, 120, 560, 150], "text": "5. Question ( B )"}]),
        ],
        1400,
        1600,
    )
    assert [m["text"] for m in merged] == ["5. Question ( B )"]


def test_clipped_left_margin_english_listening_questions_split_cleanly():
    """左边缘裁掉题号与 'A.' 的英语听力/选择题页，应按引导语与选项行逐题切分且识别为英语。"""
    from app.vision.freeform_segmenter import build_freeform_page_from_lines

    warped = np.full((1600, 1200, 3), 248, dtype=np.uint8)
    lines = [
        {"box": [10, 80, 900, 115], "text": "对话 听下面七段对话，从每小题所给的 A、B、C 三个选项中选出正确答案"},
        {"box": [180, 125, 420, 155], "text": "(每段对话读两遍)"},
        {"box": [10, 170, 380, 200], "text": "对话，回答第6小题。"},
        {"box": [10, 215, 480, 245], "text": "the girl in yellow?"},
        {"box": [10, 260, 160, 290], "text": "ndy."},
        {"box": [320, 260, 500, 290], "text": "B. Nancy."},
        {"box": [660, 260, 820, 290], "text": "C. Jane."},
        {"box": [10, 320, 420, 350], "text": "段对话，回答第10、11小题。"},
        {"box": [10, 365, 500, 395], "text": "ere are the speakers?"},
        {"box": [10, 410, 960, 440], "text": "In a supermarket. B. Around the corner. C. Next to the bank."},
        {"box": [10, 465, 680, 495], "text": "at may the woman buy in the main shopping street?"},
        {"box": [10, 510, 880, 540], "text": "Some drinks. B. Some books. C. Some fruit."},
    ]
    paper, page, _ = build_freeform_page_from_lines(lines, warped, 1200, 1600)
    assert paper["subject"] == "en"
    qs = page["questions"]
    assert [q["number"] for q in qs] == ["6", "10", "11"]
    assert all(q["type"] == "choice" for q in qs)
    assert all(q["section"] == "听力理解" for q in qs)
    assert qs[0]["options"] == ["A. ndy.", "B. Nancy.", "C. Jane."]
    assert qs[1]["options"] == ["A. In a supermarket.", "B. Around the corner.", "C. Next to the bank."]
    assert qs[2]["options"] == ["A. Some drinks.", "B. Some books.", "C. Some fruit."]


def test_cloze_qno_matches_latex_underline_from_paddleocr_vl_18():
    from app.vision.freeform_segmenter import _find_cloze_qno_span, _sub_cloze_qno

    line = r'ground. $\underline{40}$ unforgettable experience! Feel $\underline{ 42 }$ now and $43$.'
    span = _find_cloze_qno_span(line, "40")
    assert span is not None and line[span[0] : span[1]] == r"$\underline{40}$"
    assert _sub_cloze_qno(line, "40", "__40__").startswith("ground. __40__ unforgettable")
    assert _sub_cloze_qno(line, "42", "__42__").find("Feel __42__ now") > 0
    assert _sub_cloze_qno(line, "43", "__43__").endswith("and __43__.")



