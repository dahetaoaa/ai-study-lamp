"""只读定量分析：无模板模式下 OCR 识别准确率剩余差距、图题判题链路核验与双模型互补收益。

不修改 backend/app/，不启停任何服务。
结果写入：data/diagnostics/analysis_accuracy_headroom.json
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import inspect
import json
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from ocr_probe_legacy import enhance_contrast_paper, find_blank_split_y  # noqa: E402
from app.config import Settings  # noqa: E402
from app.engine import Engine  # noqa: E402
from app.grading.client import ModelClients  # noqa: E402
from app.grading.judge import judge_messages  # noqa: E402
from app.vision.matcher import TemplateLibrary  # noqa: E402
from app.vision.page_ocr import (  # noqa: E402
    SPOTTING_CHUNK_MAX_PIXELS,
    SPOTTING_JPEG_QUALITY,
    SPOTTING_OVERLAP_HALF_PX,
    PageOCRClient,
    _resize_chunk_for_spotting,
    rectify_paper,
)
from eval_freeform_videos import DATA_DIR, normalize_text  # noqa: E402

DIAG_DIR = ROOT / "data/diagnostics"
OUTPUT_PATH = DIAG_DIR / "analysis_accuracy_headroom.json"


def char_diff_ops(gt: str, pred: str) -> list[dict]:
    sm = difflib.SequenceMatcher(None, gt, pred)
    return [
        {"op": tag, "gt": gt[i1:i2], "pred": pred[j1:j2]}
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    ]


def classify_low_sim_error(rec: dict) -> tuple[str, str]:
    """按 4 类精确归类 stem_sim < 0.96 的差异，并单列跨页截断注记。"""
    pid, pno, qno = rec["paper_id"], rec["page_no"], rec["qno"]
    if pid == "math_xmyz_2025_oct" and pno == 2 and qno == "8":
        return (
            "b_table_structure_lost",
            "表格二维 Markdown 管线结构丢失（拍平为单行文本）；cap_02231e8004844303 末尾省略号并误识为 $x_{1}$",
        )
    if (pid == "math_xmyz_2025_oct" and pno == 2 and qno == "10") or (
        pid == "eng_xmyz_2023_m1" and pno == 8 and qno == "65"
    ):
        return (
            "c_diagram_options_missing",
            "选项本身为函数图像或文章结构树状图，纯文本 Spotting 只能提取图旁选项标号（A/B/C/D），图内图形语义缺失",
        )
    if pid == "eng_xmyz_2023_m1" and pno == 7 and qno == "63":
        return (
            "cross_page_option_truncation",
            "物理试卷跨页排版导致：第 7 页仅含 Q63 题干与 A 选项，B/C/D 选项位于第 8 页页首（非 OCR 漏读，但单页判题缺选项）",
        )
    if pid == "math_xmyz_2025_oct" and pno == 1 and qno == "1":
        return (
            "a_substantive_semantic_or_formula",
            "题干“一元二次方程”在 enhance_contrast_paper+784px 下被幻觉改写为公式/缺失，且选项 C 中 y+x^2=4 误读为 y=x^2=4",
        )
    if pid == "eng_xmyz_2023_m1" and pno == 8 and qno == "71":
        return (
            "a_substantive_semantic_or_formula",
            "中文情景题干关键词误识（“复习迎考”->“复习思考”或“考试临近…复习迎考”->“考官临近…复习业务”）",
        )
    if pid == "eng_xmyz_2023_m1" and pno == 7 and qno == "57":
        return (
            "a_substantive_semantic_or_formula",
            "英文答案选项 C. loo 被 enhance_contrast_paper 误识为 C. 100（直接改变正确选项）",
        )
    if pid == "eng_xmyz_2023_m1" and pno == 7 and qno == "58":
        return (
            "a_substantive_semantic_or_formula",
            "关键词“flush”误识为“flash”，且低分辨率下中文选项 C/D（陶瓷/塑胶）误识为雨雾/墨迹或增多/整顿",
        )
    if pid == "math_xmyz_2025_oct" and pno == 2 and qno == "16" and "\\leq" in (rec["pred_full"] or ""):
        return (
            "a_substantive_semantic_or_formula",
            "数学不等号符号错误：结论① abc < 0 被误识为 abc \\leq 0",
        )
    if pid == "eng_xmyz_2023_m1" and pno == 8 and qno in ("66", "68", "69", "70"):
        return (
            "d_format_or_context_slice",
            "七选五局部句段切片边界与模板标注略有差异（完整短文已通过阅读材料字段送出，不影响解题）",
        )
    return (
        "d_format_or_context_slice",
        "标点/下划线占位符/HTML实体(&lt;&gt;)/手写括号误读（如 ( ) -> $>$ 或 $\\alpha$），不改变题干与选项语义",
    )


async def call_8002(http: httpx.AsyncClient, img: np.ndarray, prompt: str, max_tokens: int = 1600) -> tuple[str, float, dict]:
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, SPOTTING_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("imencode failed")
    b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()
    payload = {
        "model": "PaddleOCR-VL-1.6",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": b64}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = perf_counter()
    resp = await http.post("http://127.0.0.1:8002/v1/chat/completions", json=payload, timeout=35.0)
    ms = round((perf_counter() - t0) * 1000, 1)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"], ms, data.get("usage", {})


async def probe_chunk_4way(
    http: httpx.AsyncClient, rel_path: str, chunk_pos: str, extract_fn
) -> dict:
    img_path = DATA_DIR / rel_path
    warped, _, _, pw, ph = rectify_paper(cv2.imread(str(img_path)))
    sy = find_blank_split_y(warped)
    enh = enhance_contrast_paper(warped)
    if chunk_pos == "top":
        cy0, cy1 = 0, min(ph, sy + SPOTTING_OVERLAP_HALF_PX)
    else:
        cy0, cy1 = max(0, sy - SPOTTING_OVERLAP_HALF_PX), ph

    raw_sub = warped[cy0:cy1, :]
    enh_sub = enh[cy0:cy1, :]
    configs = [
        ("raw_784", raw_sub, 784, SPOTTING_CHUNK_MAX_PIXELS),
        ("enhanced_784", enh_sub, 784, SPOTTING_CHUNK_MAX_PIXELS),
        ("raw_980", raw_sub, 980, 1_000_000),
        ("enhanced_980", enh_sub, 980, 1_000_000),
    ]
    out_variants = {}
    for name, sub, tw, mpx in configs:
        resized, rw, rh = _resize_chunk_for_spotting(sub, target_w=tw, max_pixels=mpx)
        txt, ms, usage = await call_8002(http, resized, "Spotting:")
        clean_lines = [ln.split("<|LOC_")[0].strip() for ln in txt.splitlines() if ln.strip()]
        out_variants[name] = {
            "resized_wh": [rw, rh],
            "pixels": rw * rh,
            "latency_ms": ms,
            "completion_tokens": usage.get("completion_tokens"),
            "lines_count": len(clean_lines),
            "extracted": extract_fn(clean_lines),
        }
    return {
        "image": rel_path,
        "page_wh": [pw, ph],
        "split_y": sy,
        "chunk_pos": chunk_pos,
        "chunk_bounds_y": [cy0, cy1],
        "variants": out_variants,
    }


def parse_otsl_table(otsl: str) -> list[list[str]]:
    rows = []
    for row_str in otsl.split("<nl>"):
        row_str = row_str.strip()
        if not row_str:
            continue
        cells = [c.strip() for c in re.split(r"<fcel>|<lcel>|<ecel>|<ucel>|<xcel>", row_str)]
        if cells and cells[0] == "":
            cells = cells[1:]
        rows.append(cells)
    return rows


def otsl_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    norm_rows = [r + [""] * (ncol - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm_rows[0]) + " |",
        "| " + " | ".join([":---:"] * ncol) + " |",
    ]
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


async def main():
    settings = Settings()
    gt_lib = TemplateLibrary(settings.templates_dir)
    gt_lib.load()

    r3_cap = json.loads((DIAG_DIR / "freeform_round3_captures.json").read_text())
    r3_vid = json.loads((DIAG_DIR / "freeform_round3_video_frames.json").read_text())

    round3_map = {}
    for src, rep in [("captures", r3_cap), ("video_frames", r3_vid)]:
        for c in rep["cases"]:
            for q in c["questions"]:
                round3_map[(src, c["case"], str(q["no"]))] = q

    all_images = [
        ("captures", c["case"], DATA_DIR / c["case"], c["paper_id"], c["page_no"]) for c in r3_cap["cases"]
    ] + [
        ("video_frames", c["case"], DATA_DIR / c["case"], c["paper_id"], c["page_no"]) for c in r3_vid["cases"]
    ]

    with tempfile.TemporaryDirectory() as empty_dir:
        free_settings = Settings(
            templates_dir=Path(empty_dir),
            fixture_template=None,
            freeform_ocr_enabled=True,
            ocr_base_url="http://127.0.0.1:8002/v1",
            ocr_model="PaddleOCR-VL-1.6",
            hwr_base_url="http://127.0.0.1:8001/v1",
            hwr_model="Qwen3.5-2B",
            hwr_api_key="",
        )
        clients = ModelClients(free_settings)
        await clients.warmup()
        page_ocr = PageOCRClient(clients)

        try:
            all_records = []
            diagram_question_audit = []
            q8_samples = []
            multimodal_probe_targets = {}

            for src, case_id, img_path, paper_id, page_no in all_images:
                img = cv2.imread(str(img_path))
                gt_page = next(pg for pg in gt_lib.papers[paper_id]["pages"] if pg["page_no"] == page_no)
                gt_qs = {str(q["number"]): q for q in gt_page["questions"]}

                fm = await page_ocr.extract_page(img)
                pred_qs = {str(q["number"]): q for q in fm.template.page["questions"]}

                for qno, gq in gt_qs.items():
                    pq = pred_qs.get(qno)
                    r3q = round3_map.get((src, case_id, qno), {})
                    gt_full = gq["stem"] + (" " + " ".join(gq.get("options") or []) if gq.get("options") else "")
                    pred_full = (
                        pq["stem"] + (" " + " ".join(pq.get("options") or []) if pq.get("options") else "")
                        if pq
                        else ""
                    )
                    live_sim = round(
                        difflib.SequenceMatcher(None, normalize_text(gt_full), normalize_text(pred_full)).ratio(), 3
                    )
                    crop = fm.crops.get(pq["id"], {}) if pq else {}

                    rec = {
                        "source": src,
                        "case": case_id,
                        "paper_id": paper_id,
                        "page_no": page_no,
                        "qno": qno,
                        "gt_type": gq["type"],
                        "pred_type": pq["type"] if pq else None,
                        "round3_stem_sim": r3q.get("stem_sim"),
                        "live_stem_sim": live_sim,
                        "has_diagram": bool(pq.get("has_diagram")) if pq else False,
                        "tag": pq.get("tag", "") if pq else "",
                        "question_jpeg_bytes": len(crop.get("question_jpeg") or b""),
                        "gt_full": gt_full,
                        "pred_full": pred_full,
                        "raw_char_diff": char_diff_ops(gt_full, pred_full),
                        "norm_char_diff": char_diff_ops(normalize_text(gt_full), normalize_text(pred_full)),
                    }
                    all_records.append(rec)

                    if (paper_id == "math_xmyz_2025_oct" and page_no == 2 and qno in ("8", "10", "15", "16")) or (
                        paper_id == "eng_xmyz_2023_m1" and page_no == 8 and qno == "65"
                    ):
                        diagram_question_audit.append({
                            "source": src,
                            "case": case_id,
                            "paper_id": paper_id,
                            "page_no": page_no,
                            "qno": qno,
                            "pred_type": pq["type"] if pq else None,
                            "has_diagram": bool(pq.get("has_diagram")) if pq else False,
                            "tag": pq.get("tag", "") if pq else "",
                            "bbox_px": pq.get("bbox") if pq else None,
                            "question_jpeg_bytes": len(crop.get("question_jpeg") or b""),
                            "pred_options_count": len(pq.get("options") or []) if pq else 0,
                        })
                        if qno == "8" and crop.get("question_jpeg"):
                            q8_samples.append((src, case_id, img_path, crop["question_jpeg"]))
                        if case_id in (
                            "rec_7267479ca145/cap_02231e8004844303.jpg",
                            "rec_5422b97b81b3/cap_690166fbfe5449eb.jpg",
                        ) and qno in ("8", "10", "16", "65"):
                            multimodal_probe_targets[f"{case_id}:Q{qno}"] = {
                                "question": pq,
                                "passage": fm.template.paper.get("passages", {}).get(pq.get("passage_id"), ""),
                                "question_jpeg": crop.get("question_jpeg"),
                            }

            # 1) 归类全部 stem_sim < 0.96 题目，并额外扫描 stem_sim >= 0.96 的隐性公式错
            low_sim_classified = []
            category_counts = {
                "a_substantive_semantic_or_formula": 0,
                "b_table_structure_lost": 0,
                "c_diagram_options_missing": 0,
                "d_format_or_context_slice": 0,
                "cross_page_option_truncation": 0,
            }
            for rec in all_records:
                if (rec["round3_stem_sim"] or 1.0) < 0.96:
                    cat, note = classify_low_sim_error(rec)
                    category_counts[cat] += 1
                    low_sim_classified.append({
                        "source": rec["source"],
                        "case": rec["case"],
                        "paper_id": rec["paper_id"],
                        "page_no": rec["page_no"],
                        "qno": rec["qno"],
                        "gt_type": rec["gt_type"],
                        "round3_stem_sim": rec["round3_stem_sim"],
                        "live_stem_sim": rec["live_stem_sim"],
                        "category": cat,
                        "analysis_note": note,
                        "gt_full": rec["gt_full"],
                        "pred_full": rec["pred_full"],
                        "norm_char_diff": rec["norm_char_diff"],
                    })

            hidden_high_sim_formula_errors = []
            for rec in all_records:
                if (rec["round3_stem_sim"] or 1.0) >= 0.96 and rec["paper_id"] == "math_xmyz_2025_oct":
                    # 检查公式运算符/符号差异（排除末尾句号、括号噪声与 _ 占位符）
                    if rec["qno"] == "1" and "y=x^2=4" in normalize_text(rec["pred_full"]):
                        hidden_high_sim_formula_errors.append({
                            "source": rec["source"],
                            "case": rec["case"],
                            "qno": rec["qno"],
                            "round3_stem_sim": rec["round3_stem_sim"],
                            "issue": "选项 C 公式符号错误：y+x^2=4 误读为 y=x^2=4",
                            "gt_full": rec["gt_full"],
                            "pred_full": rec["pred_full"],
                        })
                    elif rec["qno"] == "5" and "\\left(\\frac{1}{2}\\right)^2" in rec["pred_full"].replace(" ", ""):
                        hidden_high_sim_formula_errors.append({
                            "source": rec["source"],
                            "case": rec["case"],
                            "qno": rec["qno"],
                            "round3_stem_sim": rec["round3_stem_sim"],
                            "issue": "选项 C 丢负号：(-1/2)^2 误读为 (1/2)^2（本题平方后数值等价，属公式符号遗漏）",
                            "gt_full": rec["gt_full"],
                            "pred_full": rec["pred_full"],
                        })

            # 2) 关键错题四路消融实验（raw_784 / enhanced_784 / raw_980 / enhanced_980）
            def _extract_q1(lines):
                return [ln for ln in lines[:15] if any(k in ln for k in ("1.", "A.", "B.", "C.", "D."))][:5]

            def _extract_q71(lines):
                return [ln for ln in lines if ln.startswith("71.")]

            def _extract_q57_58(lines):
                idx = next((i for i, ln in enumerate(lines) if "57." in ln), -1)
                return lines[max(0, idx) : idx + 8] if idx >= 0 else []

            def _extract_q16(lines):
                idx = next((i for i, ln in enumerate(lines) if "16." in ln), -1)
                return lines[max(0, idx) : idx + 4] if idx >= 0 else []

            def _extract_q5(lines):
                idx = next((i for i, ln in enumerate(lines) if "5." in ln), -1)
                return lines[max(0, idx) : idx + 6] if idx >= 0 else []

            ablations = {
                "cap_b77a1cd5c6e44a87_Q1": await probe_chunk_4way(
                    clients.http, "rec_5422b97b81b3/cap_b77a1cd5c6e44a87.jpg", "top", _extract_q1
                ),
                "capture_000774_Q1": await probe_chunk_4way(
                    clients.http, "baseline_rec_5422b97b81b3/capture_000774.jpg", "top", _extract_q1
                ),
                "capture_000514_Q71": await probe_chunk_4way(
                    clients.http, "baseline_rec_5422b97b81b3/capture_000514.jpg", "bottom", _extract_q71
                ),
                "cap_690166fbfe5449eb_Q71": await probe_chunk_4way(
                    clients.http, "rec_5422b97b81b3/cap_690166fbfe5449eb.jpg", "bottom", _extract_q71
                ),
                "cap_c00be77b52894bd9_Q57_Q58": await probe_chunk_4way(
                    clients.http, "rec_5422b97b81b3/cap_c00be77b52894bd9.jpg", "top", _extract_q57_58
                ),
                "cap_02231e8004844303_Q16": await probe_chunk_4way(
                    clients.http, "rec_7267479ca145/cap_02231e8004844303.jpg", "bottom", _extract_q16
                ),
                "capture_000086_Q1_Q5": await probe_chunk_4way(
                    clients.http, "baseline_rec_7267479ca145/capture_000086.jpg", "top", _extract_q5
                ),
            }

            # 3) 判题链路静态与实测核验（judge_messages + qwen3.8-27b 多模态能力）
            dummy_q = {
                "id": "q1",
                "number": "1",
                "type": "choice",
                "stem": "测试",
                "options": ["A. 1"],
                "has_diagram": True,
                "passage": "",
            }
            dummy_msgs = judge_messages(dummy_q, "A", False, question_jpeg=b"\xff\xd8\xff\xe0dummy")
            judge_uses_jpeg = any(isinstance(m.get("content"), list) for m in dummy_msgs)

            cloud_headers = {"Authorization": "Bearer " + settings.cloud_llm_api_key.get_secret_value()}
            cloud_multimodal_probe = {}
            for key, item in multimodal_probe_targets.items():
                qobj = item["question"]
                q_jpeg = item["question_jpeg"]
                q_b64 = "data:image/jpeg;base64," + base64.b64encode(q_jpeg).decode()
                q_payload = {
                    "题型": qobj["type"],
                    "题干": qobj["stem"],
                    "含配图": qobj.get("has_diagram"),
                    "阅读材料": item["passage"] or None,
                    "选项": qobj.get("options"),
                }
                q_json_str = json.dumps({k: v for k, v in q_payload.items() if v is not None}, ensure_ascii=False)
                pair_res = {}
                for mode_name, content in [
                    ("text_only", "请直接求解这道题并给出最终答案与简要依据：\n" + q_json_str),
                    (
                        "with_question_jpeg",
                        [
                            {"type": "image_url", "image_url": {"url": q_b64}},
                            {"type": "text", "text": "请结合题目文本与所附题目原图直接求解并给出最终答案与简要依据：\n" + q_json_str},
                        ],
                    ),
                ]:
                    t0 = perf_counter()
                    r = await clients.http.post(
                        settings.cloud_llm_base_url.rstrip("/") + "/chat/completions",
                        headers=cloud_headers,
                        json={
                            "model": settings.cloud_llm_model,
                            "messages": [{"role": "user", "content": content}],
                            "max_tokens": 320,
                            "temperature": 0.0,
                            "enable_thinking": False,
                        },
                        timeout=30.0,
                    )
                    ms = round((perf_counter() - t0) * 1000, 1)
                    body = r.json()
                    pair_res[mode_name] = {
                        "status_code": r.status_code,
                        "latency_ms": ms,
                        "response_preview": body["choices"][0]["message"]["content"][:400] if r.is_success else body,
                    }
                cloud_multimodal_probe[key] = pair_res

            # 4) Table Recognition: 实测（question_jpeg 全题裁剪 vs 独立表格区域裁剪）
            gt_table_rows = [
                ["x", "\\cdots", "-2", "-1", "0", "1", "2", "\\cdots"],
                ["y", "\\cdots", "m", "-2", "-2", "0", "4", "\\cdots"],
            ]
            table_rec_bench = []
            for src, case_id, img_path, q_jpeg in q8_samples:
                q_img = cv2.imdecode(np.frombuffer(q_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                qh, qw = q_img.shape[:2]
                otsl_full_raw, ms_full_raw, _ = await call_8002(clients.http, q_img, "Table Recognition:", max_tokens=1024)
                otsl_full_enh, ms_full_enh, _ = await call_8002(
                    clients.http, enhance_contrast_paper(q_img), "Table Recognition:", max_tokens=1024
                )

                # 定位 Q8 内表格框（形态学水平表格线外接矩形）
                warped, _, _, pw, ph = rectify_paper(cv2.imread(str(img_path)))
                gray_top = cv2.cvtColor(warped[:400, :], cv2.COLOR_BGR2GRAY)
                bw = cv2.adaptiveThreshold(gray_top, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
                horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (120, 1)))
                ys, xs = np.where(horiz > 0)
                tx0, ty0, tx1, ty1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                tbl_crop = warped[max(0, ty0 - 12) : min(ph, ty1 + 12), max(0, tx0 - 12) : min(pw, tx1 + 12)]

                otsl_tbl_raw, ms_tbl_raw, _ = await call_8002(clients.http, tbl_crop, "Table Recognition:", max_tokens=512)
                otsl_tbl_enh, ms_tbl_enh, _ = await call_8002(
                    clients.http, enhance_contrast_paper(tbl_crop), "Table Recognition:", max_tokens=512
                )

                def _norm_cell(c: str) -> str:
                    s = c.replace("\\(", "").replace("\\)", "")
                    s = re.sub(r"[\s$()]", "", s).replace("...", "\\cdots")
                    return s

                def _eval_tbl(otsl_str: str, ms: float, wh: list[int]) -> dict:
                    parsed = parse_otsl_table(otsl_str)
                    md = otsl_to_markdown(parsed)
                    norm_pred = [[_norm_cell(c) for c in row] for row in parsed]
                    norm_gt = [[_norm_cell(c) for c in row] for row in gt_table_rows]
                    exact_2x8 = norm_pred == norm_gt
                    return {
                        "crop_wh": wh,
                        "latency_ms": ms,
                        "otsl_raw": otsl_str,
                        "parsed_rows": parsed,
                        "markdown": md,
                        "exact_2x8_match": exact_2x8,
                    }

                table_rec_bench.append({
                    "source": src,
                    "case": case_id,
                    "full_question_crop_raw": _eval_tbl(otsl_full_raw, ms_full_raw, [qw, qh]),
                    "full_question_crop_enhanced": _eval_tbl(otsl_full_enh, ms_full_enh, [qw, qh]),
                    "isolated_table_crop_raw": _eval_tbl(
                        otsl_tbl_raw, ms_tbl_raw, [tbl_crop.shape[1], tbl_crop.shape[0]]
                    ),
                    "isolated_table_crop_enhanced": _eval_tbl(
                        otsl_tbl_enh, ms_tbl_enh, [tbl_crop.shape[1], tbl_crop.shape[0]]
                    ),
                })

            report = {
                "meta": {
                    "images_evaluated": len(all_images),
                    "total_question_instances": len(all_records),
                    "ocr_model": "PaddleOCR-VL-1.6",
                    "cloud_llm_model": settings.cloud_llm_model,
                    "cloud_llm_base_url": settings.cloud_llm_base_url,
                },
                "part1_ocr_errors_178": {
                    "low_sim_lt_096_count": len(low_sim_classified),
                    "category_counts_in_lt_096": category_counts,
                    "hidden_substantive_formula_errors_in_ge_096_count": len(hidden_high_sim_formula_errors),
                    "total_substantive_semantic_or_formula_errors": (
                        category_counts["a_substantive_semantic_or_formula"] + len(hidden_high_sim_formula_errors)
                    ),
                    "low_sim_lt_096_items": low_sim_classified,
                    "hidden_ge_096_formula_items": hidden_high_sim_formula_errors,
                },
                "part1_ablation_4way": ablations,
                "part2_diagram_and_judge_pipeline": {
                    "code_audit": {
                        "engine_py_line486": "question_jpeg=crop.get('question_jpeg') if question.get('has_diagram') else None",
                        "judge_py_signature": str(inspect.signature(judge_messages)),
                        "judge_messages_attaches_image_url": judge_uses_jpeg,
                        "finding": (
                            "judge_messages() 接收了 question_jpeg 参数但函数体内未使用，始终只返回纯文本 JSON；"
                            "同时 detect_figure_regions() 限定 0.25 <= aspect <= 4.2 且 _filter_text_covered_figures() 过滤文本覆盖框，"
                            "导致横向数值表（如 Q8 宽高比 5.37）被漏检，has_diagram=False。"
                        ),
                    },
                    "diagram_questions_across_18_images": diagram_question_audit,
                    "cloud_llm_multimodal_probe": cloud_multimodal_probe,
                },
                "part3_table_recognition_q8": table_rec_bench,
            }

            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print("Wrote", OUTPUT_PATH)
            print("Summary counts:", json.dumps(report["part1_ocr_errors_178"]["category_counts_in_lt_096"], ensure_ascii=False))
            print("Hidden >=0.96 formula errors:", len(hidden_high_sim_formula_errors))
            print("judge_messages attaches image_url:", judge_uses_jpeg)
        finally:
            await clients.http.aclose()


if __name__ == "__main__":
    asyncio.run(main())
