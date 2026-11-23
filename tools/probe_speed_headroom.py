"""只读全链路延迟拆解与提速空间实测脚本（不修改服务代码、不启停服务）。

测量内容：
1. 端到端全链路逐毫秒拆解（3 张代表图：数学手写 p1、英语单选 p3、英语完形 p4）：
   - rectify_paper 耗时
   - enhance_contrast_paper + find_blank_split_y + 分块 resize & JPEG 编码耗时
   - 8002 PaddleOCR-VL-1.6 上/下半块流式 TTFT、decode 耗时、completion_tokens、实际吞吐、负载均衡差
   - freeform_segmenter + freeform_ink_gate CPU 耗时
   - 8001 Qwen3.5-2B HWR 耗时（并发与单题）
   - 云端阶段（读取 untemplated_video_e2e.json + 实测 1 次真实云端 judge）及流水线流式化（Pipeline Streaming）收益估算
2. 已开启 CUDA Graph 的 8002 上 4 种进一步压缩耗时方案实测：
   - 方案 1：按累计墨迹行等分（Equal-Ink-Split）batch=2 / batch=3 / batch=4（60px 重叠去重）
   - 方案 2：紧裁白边 + resize (784 vs 728 vs 672) + JPEG quality (85 vs 75 vs 65) 对 TTFT 与总耗时影响
   - 方案 3：8002 / 8001 服务端 vLLM 配置潜力（config.json、logs、tokenizer `<|LOC_>` 重复率与 n-gram 命中率统计）
   - 方案 4：Stability 检测等待时间（DetectionConfig）与真实录制视频回放延迟空间

输出：/home/ubur/dahetao/data/diagnostics/analysis_speed_headroom.json
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import json
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import httpx
import numpy as np
from transformers import AutoTokenizer

ROOT = Path("/home/ubur/dahetao")
sys.path.insert(0, str(ROOT / "backend"))

from ocr_probe_legacy import enhance_contrast_paper, find_blank_split_y  # noqa: E402
from app.config import Settings  # noqa: E402
from app.grading.client import ModelClients  # noqa: E402
from app.grading.hwr_client import _FREEFORM_PROMPT, parse_recognition  # noqa: E402
from app.grading.judge import FirstLineParser, judge_messages  # noqa: E402
from app.vision.autocapture import AutoDetector  # noqa: E402
from app.vision.freeform_segmenter import (  # noqa: E402
    _parse_paddle_vl_blocks,
    build_freeform_page_from_lines,
)
from app.vision.matcher import TemplateLibrary, project, quad  # noqa: E402
from app.vision.page_ocr import (  # noqa: E402
    SPOTTING_CHUNK_MAX_PIXELS,
    SPOTTING_CHUNK_TARGET_W,
    SPOTTING_JPEG_QUALITY,
    SPOTTING_OVERLAP_HALF_PX,
    _align28,
    _resize_chunk_for_spotting,
    has_spotting_repetition,
    merge_chunk_blocks,
    rectify_paper,
)
from app.vision.stability import DetectionConfig  # noqa: E402

OCR_URL = "http://127.0.0.1:8002/v1/chat/completions"
OCR_MODEL = "PaddleOCR-VL-1.6"
HWR_URL = "http://127.0.0.1:8001/v1/chat/completions"
HWR_MODEL = "Qwen3.5-2B"

TEST_IMAGES = [
    ("math_p1", ROOT / "data/video_testset/recordings_20261117/rec_7267479ca145/cap_47d2afe7e71746d1.jpg"),
    ("eng_p3", ROOT / "data/video_testset/recordings_20261117/rec_5422b97b81b3/cap_4397220d78bc4056.jpg"),
    ("eng_p4", ROOT / "data/video_testset/recordings_20261117/rec_5422b97b81b3/cap_9ec44c6d75bc4b42.jpg"),
]

OUT_PATH = ROOT / "data/diagnostics/analysis_speed_headroom.json"
E2E_REF_PATH = ROOT / "data/diagnostics/untemplated_video_e2e.json"


# ---------------------------------------------------------------------------
# 文本归一与评测（与 exp_ocr_speed_parallel.py 同口径）
# ---------------------------------------------------------------------------

def normalize_text(s: str) -> str:
    s = re.sub(r"\s+", "", s or "")
    s = s.replace("（", "(").replace("）", ")").replace("．", ".").replace("，", ",").replace("：", ":")
    s = re.sub(r"[_＿]{2,}", "_", s)
    s = s.replace("$", "")
    return s.lower()


def normalize_formula(s: str) -> str:
    s = re.sub(r"\s+", "", s or "")
    s = s.replace("\\left", "").replace("\\right", "").replace("（", "(").replace("）", ")")
    return s


def extract_math_segments(text: str) -> str:
    segs = re.findall(r"\$([^$]+)\$", text or "")
    if segs:
        return "".join(normalize_formula(x) for x in segs)
    return normalize_formula(text or "")


def evaluate_blocks(
    blocks: list[dict[str, Any]],
    warped: np.ndarray,
    pw: int,
    ph: int,
    gt_qs: dict[str, dict],
    gt_boxes_warped: dict[str, list[float]],
    is_math: bool,
) -> dict[str, Any]:
    _, pred_page, _ = build_freeform_page_from_lines(blocks, warped, pw, ph)
    pred_qs = {str(q["number"]): q for q in pred_page["questions"]}
    matched = [n for n in gt_qs if n in pred_qs]
    recall = round(len(matched) / max(1, len(gt_qs)), 4)
    prec = round(len(matched) / max(1, len(pred_qs)), 4)
    f1 = round((2 * recall * prec / (recall + prec)) if (recall + prec) > 0 else 0.0, 4)

    stem_sims = []
    formula_sims = []
    ious = []
    for n in matched:
        gq, pq = gt_qs[n], pred_qs[n]
        gt_full = gq["stem"] + (" " + " ".join(gq.get("options") or []) if gq.get("options") else "")
        pred_full = pq["stem"] + (" " + " ".join(pq.get("options") or []) if pq.get("options") else "")
        stem_sims.append(difflib.SequenceMatcher(None, normalize_text(gt_full), normalize_text(pred_full)).ratio())
        if is_math:
            f_gt = extract_math_segments(gt_full)
            f_pr = extract_math_segments(pred_full)
            if f_gt:
                formula_sims.append(difflib.SequenceMatcher(None, f_gt, f_pr).ratio())
        if n in gt_boxes_warped:
            bx = pq["bbox"]
            pb = [bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3]]
            gb = gt_boxes_warped[n]
            ix0, iy0 = max(pb[0], gb[0]), max(pb[1], gb[1])
            ix1, iy1 = min(pb[2], gb[2]), min(pb[3], gb[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            a1 = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            a2 = max(1.0, (gb[2] - gb[0]) * (gb[3] - gb[1]))
            ious.append(inter / (a1 + a2 - inter))

    return {
        "gt_q_count": len(gt_qs),
        "pred_q_count": len(pred_qs),
        "matched_q_count": len(matched),
        "missing_nums": [n for n in gt_qs if n not in pred_qs],
        "extra_nums": [n for n in pred_qs if n not in gt_qs],
        "q_recall": recall,
        "q_precision": prec,
        "q_f1": f1,
        "mean_stem_sim": round(float(np.mean(stem_sims)) if stem_sims else 0.0, 4),
        "mean_formula_char_acc": round(float(np.mean(formula_sims)) if formula_sims else 0.0, 4) if is_math else None,
        "bbox_mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def prepare_case_gt(gt_lib: TemplateLibrary, ipath: Path) -> dict[str, Any]:
    img = cv2.imread(str(ipath))
    gt_match = gt_lib.match(img)
    warped, h_page_to_cam, _, pw, ph = rectify_paper(img)
    h_cam_to_page = np.linalg.inv(h_page_to_cam)
    h_tpl_to_warped = h_cam_to_page @ gt_match.homography

    gt_qs = {str(q["number"]): q for q in gt_match.template.page["questions"]}
    gt_boxes_warped = {}
    for n, gq in gt_qs.items():
        if gt_match.template.paper["paper_id"] == "eng_xmwgy_2024_mid" and gt_match.template.page["page_no"] == 4 and int(n) >= 36:
            continue
        pts = np.float32(project(quad(gq["bbox"]), h_tpl_to_warped))
        gt_boxes_warped[n] = [
            float(np.clip(pts[:, 0].min(), 0, pw)),
            float(np.clip(pts[:, 1].min(), 0, ph)),
            float(np.clip(pts[:, 0].max(), 0, pw)),
            float(np.clip(pts[:, 1].max(), 0, ph)),
        ]
    return {
        "img": img,
        "warped": warped,
        "pw": pw,
        "ph": ph,
        "gt_qs": gt_qs,
        "gt_boxes_warped": gt_boxes_warped,
    }


# ---------------------------------------------------------------------------
# 图像处理辅助：白边紧裁 + 按累计墨迹行等分
# ---------------------------------------------------------------------------

def tight_crop_margins(warped: np.ndarray, pad: int = 24) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 16)
    mx, my = max(4, int(w * 0.012)), max(4, int(h * 0.012))
    bw[:my, :] = 0
    bw[-my:, :] = 0
    bw[:, :mx] = 0
    bw[:, -mx:] = 0
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    ys, xs = np.where(bw > 0)
    if len(xs) < 200:
        return warped, (0, 0, w, h)
    x0 = max(0, int(np.percentile(xs, 0.2)) - pad)
    x1 = min(w, int(np.percentile(xs, 99.8)) + pad)
    y0 = max(0, int(np.percentile(ys, 0.2)) - pad)
    y1 = min(h, int(np.percentile(ys, 99.8)) + pad)
    if (x1 - x0) < w * 0.45 or (y1 - y0) < h * 0.45:
        return warped, (0, 0, w, h)
    return warped[y0:y1, x0:x1], (x0, y0, x1, y1)


def compute_row_ink_profile(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 16)
    x_l, x_r = int(w * 0.03), int(w * 0.97)
    my = max(4, int(h * 0.015))
    bw[:my, :] = 0
    bw[-my:, :] = 0
    row_ink = (bw[:, x_l:x_r] > 0).sum(axis=1).astype(np.float32)
    row_smooth = cv2.GaussianBlur(row_ink.reshape(-1, 1), (1, 15), 0).flatten()
    return row_ink, row_smooth


def find_equal_ink_split_ys(img: np.ndarray, num_chunks: int, snap_frac: float = 0.07) -> tuple[list[int], list[float]]:
    """按累计墨迹行等分并在理想点 ±snap_frac 内吸附到行间最干净空白带。"""
    h, w = img.shape[:2]
    row_ink, row_smooth = compute_row_ink_profile(img)
    total_ink = float(row_ink.sum())
    if total_ink <= 10.0:
        splits = [int(round(h * k / num_chunks)) for k in range(1, num_chunks)]
        return splits, [round(1.0 / num_chunks, 3)] * num_chunks

    cum = np.cumsum(row_ink)
    splits: list[int] = []
    prev_y = 60
    snap_px = max(40, int(h * snap_frac))
    for k in range(1, num_chunks):
        target_ink = total_ink * (k / float(num_chunks))
        ideal_y = int(np.searchsorted(cum, target_ink))
        lo = max(prev_y + 60, ideal_y - snap_px)
        hi = min(h - 60 * (num_chunks - k), ideal_y + snap_px)
        if hi <= lo:
            best_y = max(prev_y + 60, min(h - 60 * (num_chunks - k), ideal_y))
        else:
            sub = row_smooth[lo:hi]
            min_v = float(sub.min())
            cand = np.where(sub <= min_v + max(2.0, w * 0.002))[0]
            if len(cand) > 0:
                breaks = np.where(np.diff(cand) > 3)[0]
                segs = np.split(cand, breaks + 1)
                best_seg = max(segs, key=lambda s: (len(s), -abs((s.mean() + lo) - ideal_y)))
                best_y = int(round(lo + best_seg.mean()))
            else:
                best_y = int(lo + np.argmin(sub))
        splits.append(best_y)
        prev_y = best_y

    # 计算实际各分段（不含重叠）的墨迹占比
    pts = [0] + splits + [h]
    shares = [round(float(row_ink[pts[i]:pts[i + 1]].sum()) / total_ink, 4) for i in range(num_chunks)]
    return splits, shares


# ---------------------------------------------------------------------------
# 8002 流式 Spotting 调用（精确测 TTFT、decode、line-by-line SSE 时间戳）
# ---------------------------------------------------------------------------

def encode_spotting_chunk(
    chunk_img: np.ndarray,
    *,
    target_w: int = SPOTTING_CHUNK_TARGET_W,
    max_pixels: int = SPOTTING_CHUNK_MAX_PIXELS,
    jpeg_quality: int = SPOTTING_JPEG_QUALITY,
) -> tuple[str, int, int, int]:
    resized, tw, th = _resize_chunk_for_spotting(chunk_img, target_w=target_w, max_pixels=max_pixels)
    ok, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    raw_bytes = enc.tobytes()
    b64_url = "data:image/jpeg;base64," + base64.b64encode(raw_bytes).decode()
    return b64_url, tw, th, len(raw_bytes)


async def call_spotting_stream(
    client: httpx.AsyncClient,
    b64_url: str,
    *,
    max_tokens: int = 1600,
    record_lines: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": b64_url}},
                    {"type": "text", "text": "Spotting:"},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = perf_counter()
    ttft_ms: float | None = None
    buf: list[str] = []
    line_events: list[dict[str, Any]] = []
    finish_reason: str | None = None
    prompt_tokens = 0
    completion_tokens = 0
    aborted = False
    line_acc = ""

    async with client.stream("POST", OCR_URL, json=payload, timeout=60.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                prompt_tokens = int(obj["usage"].get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(obj["usage"].get("completion_tokens") or completion_tokens)
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta", {}).get("content") or ""
            if delta:
                now_ms = (perf_counter() - t0) * 1000.0
                if ttft_ms is None:
                    ttft_ms = now_ms
                buf.append(delta)
                if record_lines:
                    line_acc += delta
                    while "\n" in line_acc:
                        completed_ln, line_acc = line_acc.split("\n", 1)
                        if completed_ln.strip():
                            line_events.append({
                                "t_ms": round(now_ms, 2),
                                "line_idx": len(line_events),
                                "text": completed_ln.strip(),
                            })
                if "\n" in delta and has_spotting_repetition("".join(buf), partial=True):
                    aborted = True
                    break

    total_ms = (perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    decode_ms = max(0.01, total_ms - ttft_ms)
    raw_text = "".join(buf)
    if record_lines and line_acc.strip():
        line_events.append({
            "t_ms": round(total_ms, 2),
            "line_idx": len(line_events),
            "text": line_acc.strip(),
        })
    return {
        "raw_text": raw_text,
        "ttft_ms": round(ttft_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tok_per_s": round(completion_tokens / (decode_ms / 1000.0), 1) if completion_tokens else 0.0,
        "overall_tok_per_s": round(completion_tokens / max(0.001, total_ms / 1000.0), 1) if completion_tokens else 0.0,
        "finish_reason": finish_reason,
        "aborted": aborted,
        "line_events": line_events if record_lines else None,
    }


async def call_hwr_single(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    blocks: list[dict],
    qtype: str,
) -> dict[str, Any]:
    prompt = f"{_FREEFORM_PROMPT}\n题型：{qtype}。各图为同一题的答题区。"
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b in blocks:
        content.append({
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b["jpeg"]).decode()},
        })
    payload = {
        "model": HWR_MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 600,
        "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "enable_thinking": False,
    }
    t_wait0 = perf_counter()
    async with sem:
        queue_wait_ms = (perf_counter() - t_wait0) * 1000.0
        t0 = perf_counter()
        resp = await client.post(HWR_URL, json=payload, timeout=25.0)
        resp.raise_for_status()
        ms = (perf_counter() - t0) * 1000.0
        data = resp.json()
        ch = data["choices"][0]
        raw, low = parse_recognition(ch["message"]["content"], qtype, ch.get("finish_reason"), freeform=True)
        usage = data.get("usage") or {}
        return {
            "latency_ms": round(ms, 2),
            "queue_wait_ms": round(queue_wait_ms, 2),
            "raw": raw,
            "low": low,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }


# ---------------------------------------------------------------------------
# Part 1: 端到端全链路逐毫秒拆解 + 云端 Judge 实测 + Streaming 收益
# ---------------------------------------------------------------------------

async def profile_e2e_breakdown(
    http: httpx.AsyncClient,
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== [Part 1] 端到端全链路逐毫秒拆解（3 张代表图） ===")
    hwr_sem = asyncio.Semaphore(8)
    page_results: dict[str, Any] = {}
    math_p1_for_cloud: dict[str, Any] | None = None

    for label, _ in TEST_IMAGES:
        c = cases[label]
        img = c["img"]
        is_math = label == "math_p1"

        # 1. rectify_paper
        t0 = perf_counter()
        warped, _, _, pw, ph = rectify_paper(img)
        rectify_ms = (perf_counter() - t0) * 1000.0

        # 2. enhance_contrast_paper + find_blank_split_y + chunk resize & jpeg encode
        t1 = perf_counter()
        split_y = find_blank_split_y(warped)
        split_ms = (perf_counter() - t1) * 1000.0

        t2 = perf_counter()
        enhanced = enhance_contrast_paper(warped)
        enhance_ms = (perf_counter() - t2) * 1000.0

        bounds = [
            (0, min(ph, split_y + SPOTTING_OVERLAP_HALF_PX)),
            (max(0, split_y - SPOTTING_OVERLAP_HALF_PX), ph),
        ]
        t3 = perf_counter()
        encoded_chunks = []
        for ci, (cy0, cy1) in enumerate(bounds):
            b64_url, tw, th, jb = encode_spotting_chunk(
                enhanced[cy0:cy1, :],
                target_w=SPOTTING_CHUNK_TARGET_W,
                max_pixels=SPOTTING_CHUNK_MAX_PIXELS,
                jpeg_quality=SPOTTING_JPEG_QUALITY,
            )
            encoded_chunks.append((ci, cy0, cy1, b64_url, tw, th, jb))
        prep_encode_ms = (perf_counter() - t3) * 1000.0

        # 3. 8002 PaddleOCR-VL-1.6 batch=2 stream=True (with line timestamps)
        t4 = perf_counter()
        res_top, res_bot = await asyncio.gather(
            call_spotting_stream(http, encoded_chunks[0][3], max_tokens=1600, record_lines=True),
            call_spotting_stream(http, encoded_chunks[1][3], max_tokens=1600, record_lines=True),
        )
        ocr_wall_ms = (perf_counter() - t4) * 1000.0

        # 4. freeform_segmenter + freeform_ink_gate CPU 耗时
        t5 = perf_counter()
        parsed_chunks = []
        for (ci, cy0, cy1, _, _, _, _), res in zip(encoded_chunks, (res_top, res_bot)):
            c_blocks = _parse_paddle_vl_blocks(res["raw_text"], pw, cy1 - cy0)
            parsed_chunks.append((cy0, cy1, c_blocks))
        merged_blocks = merge_chunk_blocks(parsed_chunks, pw, ph, dedup_overlap=True)
        parse_merge_ms = (perf_counter() - t5) * 1000.0

        t6 = perf_counter()
        paper, page, crops = build_freeform_page_from_lines(merged_blocks, warped, pw, ph)
        seg_ink_ms = (perf_counter() - t6) * 1000.0

        # 5. 8001 Qwen3.5-2B HWR 耗时
        questions = [q for q in page["questions"] if q["type"] != "listening"]
        hwr_tasks = []
        hwr_q_meta = []
        for q in questions:
            crop = crops[q["id"]]
            if not crop.get("is_blank") and crop.get("blocks"):
                hwr_q_meta.append((q, crop))
                hwr_tasks.append(call_hwr_single(http, hwr_sem, crop["blocks"], q["type"]))

        t7 = perf_counter()
        hwr_res_list = await asyncio.gather(*hwr_tasks) if hwr_tasks else []
        hwr_wall_ms = (perf_counter() - t7) * 1000.0

        hwr_by_qid = {}
        for (q, _), hr in zip(hwr_q_meta, hwr_res_list):
            hwr_by_qid[q["id"]] = hr

        metrics = evaluate_blocks(merged_blocks, warped, pw, ph, c["gt_qs"], c["gt_boxes_warped"], is_math)

        # SSE 流式首题出字时刻估计（top chunk 第 2 题开头或第 1 题末行到达时刻）
        first_q_ready_ms = None
        second_q_ready_ms = None
        q_start_count = 0
        for ev in res_top["line_events"] or []:
            txt_clean = re.sub(r"<\|[^>]+?\|>", "", ev["text"]).strip()
            if re.match(r"^\d{1,3}\s*[.．、,，]", txt_clean):
                q_start_count += 1
                if q_start_count == 2 and first_q_ready_ms is None:
                    first_q_ready_ms = ev["t_ms"]
                elif q_start_count == 3 and second_q_ready_ms is None:
                    second_q_ready_ms = ev["t_ms"]
        if first_q_ready_ms is None and res_top["line_events"]:
            first_q_ready_ms = res_top["total_ms"]

        total_local_ms = rectify_ms + split_ms + enhance_ms + prep_encode_ms + ocr_wall_ms + parse_merge_ms + seg_ink_ms + hwr_wall_ms
        imbalance_ms = abs(res_top["total_ms"] - res_bot["total_ms"])
        imbalance_tok = abs(res_top["completion_tokens"] - res_bot["completion_tokens"])

        page_data = {
            "page_wh": [pw, ph],
            "split_y": split_y,
            "rectify_ms": round(rectify_ms, 2),
            "split_ms": round(split_ms, 2),
            "enhance_ms": round(enhance_ms, 2),
            "prep_encode_ms": round(prep_encode_ms, 2),
            "pre_ocr_total_ms": round(rectify_ms + split_ms + enhance_ms + prep_encode_ms, 2),
            "ocr_8002": {
                "wall_ms": round(ocr_wall_ms, 2),
                "imbalance_ms": round(imbalance_ms, 2),
                "imbalance_tokens": imbalance_tok,
                "slower_chunk": "top" if res_top["total_ms"] >= res_bot["total_ms"] else "bot",
                "total_completion_tokens": res_top["completion_tokens"] + res_bot["completion_tokens"],
                "aggregate_tok_per_s": round(
                    (res_top["completion_tokens"] + res_bot["completion_tokens"]) / max(0.001, ocr_wall_ms / 1000.0), 1
                ),
                "top": {
                    "wh": [encoded_chunks[0][4], encoded_chunks[0][5]],
                    "jpeg_kb": round(encoded_chunks[0][6] / 1024.0, 1),
                    "ttft_ms": res_top["ttft_ms"],
                    "decode_ms": res_top["decode_ms"],
                    "total_ms": res_top["total_ms"],
                    "prompt_tokens": res_top["prompt_tokens"],
                    "completion_tokens": res_top["completion_tokens"],
                    "decode_tok_per_s": res_top["decode_tok_per_s"],
                    "overall_tok_per_s": res_top["overall_tok_per_s"],
                    "raw_text": res_top["raw_text"],
                    "first_q_sse_ready_ms": first_q_ready_ms,
                    "second_q_sse_ready_ms": second_q_ready_ms,
                },
                "bot": {
                    "wh": [encoded_chunks[1][4], encoded_chunks[1][5]],
                    "jpeg_kb": round(encoded_chunks[1][6] / 1024.0, 1),
                    "ttft_ms": res_bot["ttft_ms"],
                    "decode_ms": res_bot["decode_ms"],
                    "total_ms": res_bot["total_ms"],
                    "prompt_tokens": res_bot["prompt_tokens"],
                    "completion_tokens": res_bot["completion_tokens"],
                    "decode_tok_per_s": res_bot["decode_tok_per_s"],
                    "overall_tok_per_s": res_bot["overall_tok_per_s"],
                    "raw_text": res_bot["raw_text"],
                },
            },
            "parse_merge_ms": round(parse_merge_ms, 2),
            "segmenter_ink_gate_ms": round(seg_ink_ms, 2),
            "hwr_8001": {
                "total_questions": len(questions),
                "blank_skipped": len(questions) - len(hwr_tasks),
                "hwr_called": len(hwr_tasks),
                "wall_ms": round(hwr_wall_ms, 2),
                "per_question": [
                    {
                        "no": q["number"],
                        "qtype": q["type"],
                        "latency_ms": hr["latency_ms"],
                        "queue_wait_ms": hr["queue_wait_ms"],
                        "raw": hr["raw"],
                        "prompt_tokens": hr["prompt_tokens"],
                        "completion_tokens": hr["completion_tokens"],
                    }
                    for (q, _), hr in zip(hwr_q_meta, hwr_res_list)
                ],
            },
            "total_local_ms": round(total_local_ms, 2),
            "accuracy": metrics,
        }
        page_results[label] = page_data

        if label == "math_p1":
            math_p1_for_cloud = {
                "questions": questions,
                "crops": crops,
                "hwr_by_qid": hwr_by_qid,
                "local_before_cloud_ms": total_local_ms,
            }

        print(
            f"  [{label:7s}] rectify={rectify_ms:5.1f}ms | split+enh+enc={split_ms+enhance_ms+prep_encode_ms:5.1f}ms | "
            f"OCR={ocr_wall_ms:6.1f}ms (top={res_top['total_ms']:.0f}ms/{res_top['completion_tokens']}t, "
            f"bot={res_bot['total_ms']:.0f}ms/{res_bot['completion_tokens']}t, diff={imbalance_ms:.0f}ms) | "
            f"seg+ink={parse_merge_ms+seg_ink_ms:4.1f}ms | HWR={hwr_wall_ms:5.1f}ms ({len(hwr_tasks)}/{len(questions)}q) | "
            f"local_total={total_local_ms:6.1f}ms"
        )

    # 读取 untemplated_video_e2e.json 参考基线
    e2e_ref = json.loads(E2E_REF_PATH.read_text(encoding="utf-8")) if E2E_REF_PATH.exists() else {}

    # 实测 1 次真实云端 judge（针对 math_p1 全部题目）
    cloud_live: dict[str, Any] = {}
    if math_p1_for_cloud is not None:
        settings = Settings()
        clients = ModelClients(settings)
        try:
            qs = math_p1_for_cloud["questions"]
            crops = math_p1_for_cloud["crops"]
            hwr_by_qid = math_p1_for_cloud["hwr_by_qid"]

            async def _judge_one(q: dict[str, Any]) -> dict[str, Any]:
                crop = crops[q["id"]]
                hr = hwr_by_qid.get(q["id"])
                raw = hr["raw"] if hr else (crop.get("pre_ocr_handwriting") or "")
                low = hr["low"] if hr else False
                blank = bool(crop.get("is_blank")) or (not raw.strip() and not low)
                messages = judge_messages(
                    q,
                    raw,
                    blank,
                    low_confidence=low,
                    question_jpeg=crop.get("question_jpeg") if q.get("has_diagram") else None,
                )
                parser = FirstLineParser()
                t_q0 = perf_counter()
                ttft_ms = None
                verdict_ms = None
                verdict_data = None
                explained = ""
                async for chunk in clients.stream(messages, question_uid=q["id"]):
                    now_ms = (perf_counter() - t_q0) * 1000.0
                    if ttft_ms is None:
                        ttft_ms = now_ms
                    data, text = parser.feed(chunk)
                    if data and verdict_ms is None:
                        verdict_ms = now_ms
                        verdict_data = data
                    if text:
                        explained += text
                data = parser.finish()
                if data and verdict_ms is None:
                    verdict_ms = (perf_counter() - t_q0) * 1000.0
                    verdict_data = data
                done_ms = (perf_counter() - t_q0) * 1000.0
                return {
                    "no": q["number"],
                    "ttft_ms": round(ttft_ms or done_ms, 2),
                    "first_line_verdict_ms": round(verdict_ms or done_ms, 2),
                    "explain_done_ms": round(done_ms, 2),
                    "status": (verdict_data or {}).get("status"),
                    "student_raw": raw,
                    "explain_chars": len(explained),
                }

            t_c0 = perf_counter()
            q_cloud_res = await asyncio.gather(*(_judge_one(q) for q in qs))
            cloud_first_verdict_ms = min(r["first_line_verdict_ms"] for r in q_cloud_res)
            cloud_all_verdicts_ms = max(r["first_line_verdict_ms"] for r in q_cloud_res)
            cloud_all_explanations_ms = (perf_counter() - t_c0) * 1000.0
            local_ms = math_p1_for_cloud["local_before_cloud_ms"]

            cloud_live = {
                "page": "math_p1",
                "model": settings.cloud_llm_model,
                "base_url": settings.cloud_llm_base_url,
                "cloud_concurrency": settings.cloud_concurrency,
                "question_count": len(qs),
                "cloud_only": {
                    "first_verdict_ms": round(cloud_first_verdict_ms, 2),
                    "all_verdicts_ms": round(cloud_all_verdicts_ms, 2),
                    "all_explanations_ms": round(cloud_all_explanations_ms, 2),
                },
                "e2e_composed_ms": {
                    "local_before_cloud_ms": round(local_ms, 2),
                    "first_verdict_ms": round(local_ms + cloud_first_verdict_ms, 2),
                    "all_verdicts_ms": round(local_ms + cloud_all_verdicts_ms, 2),
                    "all_explanations_ms": round(local_ms + cloud_all_explanations_ms, 2),
                },
                "per_question": q_cloud_res,
            }
            print(
                f"  [Cloud Live math_p1] cloud_first_verdict={cloud_first_verdict_ms:.1f}ms | "
                f"cloud_all_verdicts={cloud_all_verdicts_ms:.1f}ms | cloud_done={cloud_all_explanations_ms:.1f}ms | "
                f"E2E_first_verdict={local_ms + cloud_first_verdict_ms:.1f}ms | E2E_all_done={local_ms + cloud_all_explanations_ms:.1f}ms"
            )
        finally:
            await clients.http.aclose()

    # 流式逐题流水线化（Pipeline Streaming）对 first_verdict 的收益测算
    cloud_fv_ref = cloud_live.get("cloud_only", {}).get("first_verdict_ms", 700.0)
    streaming_analysis: dict[str, Any] = {}
    for label, pdata in page_results.items():
        pre_ms = pdata["pre_ocr_total_ms"]
        ocr_wall = pdata["ocr_8002"]["wall_ms"]
        top_ms = pdata["ocr_8002"]["top"]["total_ms"]
        first_q_sse = pdata["ocr_8002"]["top"]["first_q_sse_ready_ms"] or top_ms
        seg_ms = pdata["parse_merge_ms"] + pdata["segmenter_ink_gate_ms"]
        hwr_wall = pdata["hwr_8001"]["wall_ms"]
        q1_hwr_ms = (
            pdata["hwr_8001"]["per_question"][0]["latency_ms"]
            if pdata["hwr_8001"]["per_question"]
            else 0.0
        )

        serial_fv = pre_ms + ocr_wall + seg_ms + hwr_wall + cloud_fv_ref
        # 方案 A：Top chunk 一完成即对上半页做 segmenter + Q1~3 HWR + Cloud Judge（不等 bot chunk）
        top_chunk_fv = pre_ms + top_ms + (seg_ms * 0.5) + q1_hwr_ms + cloud_fv_ref
        # 方案 B：SSE 流式一旦吐出第 1 题完整行（见第 2 题开头），立即单题切分 + HWR + Cloud Judge
        sse_q1_fv = pre_ms + first_q_sse + 2.0 + q1_hwr_ms + cloud_fv_ref

        streaming_analysis[label] = {
            "serial_first_verdict_ms": round(serial_fv, 1),
            "chunk_streaming_first_verdict_ms": round(top_chunk_fv, 1),
            "chunk_streaming_saved_ms": round(serial_fv - top_chunk_fv, 1),
            "sse_q1_streaming_first_verdict_ms": round(sse_q1_fv, 1),
            "sse_q1_streaming_saved_ms": round(serial_fv - sse_q1_fv, 1),
            "first_q_sse_ready_ms": first_q_sse,
            "top_chunk_ms": top_ms,
            "ocr_wall_ms": ocr_wall,
            "q1_hwr_ms": q1_hwr_ms,
            "cloud_first_verdict_ms_used": cloud_fv_ref,
        }
        print(
            f"  [Pipeline Streaming {label:7s}] 串行={serial_fv:.0f}ms -> "
            f"Top块流式={top_chunk_fv:.0f}ms (-{serial_fv - top_chunk_fv:.0f}ms) | "
            f"SSE单题流式={sse_q1_fv:.0f}ms (-{serial_fv - sse_q1_fv:.0f}ms)"
        )

    return {
        "pages": page_results,
        "untemplated_video_e2e_ref": e2e_ref,
        "cloud_live_math_p1": cloud_live,
        "pipeline_streaming_analysis": streaming_analysis,
    }


# ---------------------------------------------------------------------------
# Part 2 - 方案 1：Equal-Ink-Split batch=2 / 3 / 4 并发压测
# ---------------------------------------------------------------------------

async def run_scheme1_equal_ink_batch(
    http: httpx.AsyncClient,
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== [Scheme 1] 按累计墨迹行等分 batch=1/2/3/4 并发实测 (CUDA Graph 8002) ===")
    modes = [
        ("batch1_full_784w", "full", 1, 0),
        ("batch2_blank_ov120_prod", "blank", 2, 120),
        ("batch2_equal_ink_ov60", "equal_ink", 2, 60),
        ("batch3_equal_ink_ov60", "equal_ink", 3, 60),
        ("batch4_equal_ink_ov60", "equal_ink", 4, 60),
    ]
    runs: list[dict[str, Any]] = []

    for label, _ in TEST_IMAGES:
        c = cases[label]
        warped, pw, ph = c["warped"], c["pw"], c["ph"]
        is_math = label == "math_p1"
        enhanced = enhance_contrast_paper(warped)

        for mode_name, split_kind, n_chunks, overlap_px in modes:
            if n_chunks == 1:
                b64_url, tw, th, jb = encode_spotting_chunk(
                    enhanced, target_w=784, max_pixels=878080, jpeg_quality=85
                )
                t0 = perf_counter()
                res = await call_spotting_stream(http, b64_url, max_tokens=2800)
                wall_ms = (perf_counter() - t0) * 1000.0
                blocks = _parse_paddle_vl_blocks(res["raw_text"], pw, ph)
                metrics = evaluate_blocks(blocks, warped, pw, ph, c["gt_qs"], c["gt_boxes_warped"], is_math)
                row = {
                    "mode": mode_name,
                    "label": label,
                    "n_chunks": 1,
                    "overlap_px": 0,
                    "ink_shares": [1.0],
                    "wall_ms": round(wall_ms, 2),
                    "chunk_ttft_ms": [res["ttft_ms"]],
                    "chunk_decode_ms": [res["decode_ms"]],
                    "chunk_total_ms": [res["total_ms"]],
                    "chunk_prompt_tokens": [res["prompt_tokens"]],
                    "chunk_completion_tokens": [res["completion_tokens"]],
                    "chunk_decode_tok_per_s": [res["decode_tok_per_s"]],
                    "chunk_whs": [[tw, th]],
                    "total_prompt_tokens": res["prompt_tokens"],
                    "total_completion_tokens": res["completion_tokens"],
                    "aggregate_tok_per_s": round(res["completion_tokens"] / max(0.001, wall_ms / 1000.0), 1),
                    "imbalance_ms": 0.0,
                    "imbalance_tokens": 0,
                    "aborted_chunks": int(res["aborted"]),
                    **metrics,
                }
            else:
                if split_kind == "blank":
                    splits = [find_blank_split_y(warped)]
                    row_ink, _ = compute_row_ink_profile(warped)
                    tot_ink = max(1.0, float(row_ink.sum()))
                    ink_shares = [
                        round(float(row_ink[:splits[0]].sum()) / tot_ink, 4),
                        round(float(row_ink[splits[0]:].sum()) / tot_ink, 4),
                    ]
                else:
                    splits, ink_shares = find_equal_ink_split_ys(warped, n_chunks)

                half_ov = overlap_px // 2
                bounds = []
                prev_y = 0
                for sy in splits:
                    bounds.append((max(0, prev_y - half_ov), min(ph, sy + half_ov)))
                    prev_y = sy
                bounds.append((max(0, prev_y - half_ov), ph))

                encoded = [
                    encode_spotting_chunk(
                        enhanced[cy0:cy1, :],
                        target_w=784,
                        max_pixels=SPOTTING_CHUNK_MAX_PIXELS,
                        jpeg_quality=85,
                    )
                    for cy0, cy1 in bounds
                ]
                t0 = perf_counter()
                resps = await asyncio.gather(
                    *(call_spotting_stream(http, enc[0], max_tokens=1600) for enc in encoded)
                )
                wall_ms = (perf_counter() - t0) * 1000.0

                parsed_chunks = []
                for (cy0, cy1), r in zip(bounds, resps):
                    c_blocks = _parse_paddle_vl_blocks(r["raw_text"], pw, cy1 - cy0)
                    parsed_chunks.append((cy0, cy1, c_blocks))
                merged = merge_chunk_blocks(parsed_chunks, pw, ph, dedup_overlap=(overlap_px > 0))
                metrics = evaluate_blocks(merged, warped, pw, ph, c["gt_qs"], c["gt_boxes_warped"], is_math)

                tot_p = sum(r["prompt_tokens"] for r in resps)
                tot_c = sum(r["completion_tokens"] for r in resps)
                t_list = [r["total_ms"] for r in resps]
                c_list = [r["completion_tokens"] for r in resps]
                row = {
                    "mode": mode_name,
                    "label": label,
                    "n_chunks": n_chunks,
                    "overlap_px": overlap_px,
                    "split_ys": splits,
                    "chunk_bounds": bounds,
                    "ink_shares": ink_shares,
                    "wall_ms": round(wall_ms, 2),
                    "chunk_ttft_ms": [r["ttft_ms"] for r in resps],
                    "chunk_decode_ms": [r["decode_ms"] for r in resps],
                    "chunk_total_ms": t_list,
                    "chunk_prompt_tokens": [r["prompt_tokens"] for r in resps],
                    "chunk_completion_tokens": c_list,
                    "chunk_decode_tok_per_s": [r["decode_tok_per_s"] for r in resps],
                    "chunk_whs": [[e[1], e[2]] for e in encoded],
                    "total_prompt_tokens": tot_p,
                    "total_completion_tokens": tot_c,
                    "aggregate_tok_per_s": round(tot_c / max(0.001, wall_ms / 1000.0), 1),
                    "imbalance_ms": round(max(t_list) - min(t_list), 2),
                    "imbalance_tokens": max(c_list) - min(c_list),
                    "aborted_chunks": sum(1 for r in resps if r["aborted"]),
                    **metrics,
                }

            runs.append(row)
            print(
                f"  [{label:7s}] {mode_name:24s} | wall={row['wall_ms']:6.1f}ms | "
                f"tok={row['chunk_completion_tokens']} (sum={row['total_completion_tokens']}, agg={row['aggregate_tok_per_s']:5.1f}t/s) | "
                f"imb={row['imbalance_ms']:5.1f}ms | F1={metrics['q_f1']:.3f} stem={metrics['mean_stem_sim']:.3f} iou={metrics['bbox_mean_iou']:.3f}"
            )

    summary = {}
    for m_name, _, _, _ in modes:
        items = [r for r in runs if r["mode"] == m_name]
        math_f = [r["mean_formula_char_acc"] for r in items if r["mean_formula_char_acc"] is not None]
        summary[m_name] = {
            "n_cases": len(items),
            "avg_wall_ms": round(float(np.mean([r["wall_ms"] for r in items])), 1),
            "avg_imbalance_ms": round(float(np.mean([r["imbalance_ms"] for r in items])), 1),
            "avg_imbalance_tokens": round(float(np.mean([r["imbalance_tokens"] for r in items])), 1),
            "avg_total_completion_tokens": round(float(np.mean([r["total_completion_tokens"] for r in items])), 1),
            "avg_aggregate_tok_per_s": round(float(np.mean([r["aggregate_tok_per_s"] for r in items])), 1),
            "avg_q_recall": round(float(np.mean([r["q_recall"] for r in items])), 4),
            "avg_q_f1": round(float(np.mean([r["q_f1"] for r in items])), 4),
            "avg_stem_sim": round(float(np.mean([r["mean_stem_sim"] for r in items])), 4),
            "avg_bbox_iou": round(float(np.mean([r["bbox_mean_iou"] for r in items])), 4),
            "math_formula_char_acc": round(float(np.mean(math_f)), 4) if math_f else None,
        }
    base_b2 = summary["batch2_blank_ov120_prod"]["avg_wall_ms"]
    for v in summary.values():
        v["speedup_vs_prod_b2"] = round(base_b2 / max(1.0, v["avg_wall_ms"]), 3)

    return {"summary": summary, "runs": runs}


# ---------------------------------------------------------------------------
# Part 2 - 方案 2：紧裁白边 + resize (784/728/672) + JPEG quality 对 TTFT 影响
# ---------------------------------------------------------------------------

async def run_scheme2_crop_resize_jpeg(
    http: httpx.AsyncClient,
    cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("\n=== [Scheme 2] 白边紧裁 + resize 尺寸 (784/728/672) + JPEG quality (85/75/65) ===")
    # A. 单整页模式下隔离 TTFT 与视觉 prompt_tokens 变化
    single_configs = [
        ("full_uncrop_w784_q85", False, 784, 85, False),
        ("full_tight_w784_q85", True, 784, 85, False),
        ("full_tight_samedpi_q85", True, 784, 85, True),
        ("full_tight_w728_q85", True, 728, 85, False),
        ("full_tight_w672_q85", True, 672, 85, False),
        ("full_tight_w784_q75", True, 784, 75, False),
        ("full_tight_w784_q65", True, 784, 65, False),
    ]
    # B. batch=2 (equal_ink_ov60) 生产并发模式下实测墙钟加速与精度
    batch2_configs = [
        ("b2_uncrop_w784_q85", False, 784, 85, False),
        ("b2_tight_samedpi_q85", True, 784, 85, True),
        ("b2_tight_w784_q85", True, 784, 85, False),
        ("b2_tight_w728_q85", True, 728, 85, False),
        ("b2_tight_w672_q85", True, 672, 85, False),
        ("b2_tight_w728_q75", True, 728, 75, False),
    ]

    single_runs: list[dict[str, Any]] = []
    batch2_runs: list[dict[str, Any]] = []

    for label, _ in TEST_IMAGES:
        c = cases[label]
        warped, pw, ph = c["warped"], c["pw"], c["ph"]
        is_math = label == "math_p1"
        tight_img, (cx0, cy0, cx1, cy1) = tight_crop_margins(warped, pad=24)
        crop_w, crop_h = cx1 - cx0, cy1 - cy0
        area_saved_pct = round((1.0 - (crop_w * crop_h) / max(1, pw * ph)) * 100.0, 1)

        # Single-request configs
        for cfg_name, do_tight, tw_req, jq, same_dpi in single_configs:
            src = tight_img if do_tight else warped
            sw, sh = (crop_w, crop_h) if do_tight else (pw, ph)
            ox0, oy0 = (cx0, cy0) if do_tight else (0, 0)
            enh = enhance_contrast_paper(src)
            eff_tw = _align28(sw * (tw_req / float(pw))) if (do_tight and same_dpi) else tw_req
            max_px = int((tw_req / 784.0) ** 2 * 878080)
            t_enc = perf_counter()
            b64_url, ow, oh, jb = encode_spotting_chunk(enh, target_w=eff_tw, max_pixels=max_px, jpeg_quality=jq)
            enc_ms = (perf_counter() - t_enc) * 1000.0
            res = await call_spotting_stream(http, b64_url, max_tokens=2800)
            blocks = _parse_paddle_vl_blocks(res["raw_text"], sw, sh)
            if do_tight:
                for b in blocks:
                    b["box"] = [b["box"][0] + ox0, b["box"][1] + oy0, b["box"][2] + ox0, b["box"][3] + oy0]
                    if "poly" in b:
                        b["poly"] = [[p[0] + ox0, p[1] + oy0] for p in b["poly"]]
            metrics = evaluate_blocks(blocks, warped, pw, ph, c["gt_qs"], c["gt_boxes_warped"], is_math)
            row = {
                "config": cfg_name,
                "label": label,
                "tight_crop": do_tight,
                "same_dpi": same_dpi,
                "crop_area_saved_pct": area_saved_pct if do_tight else 0.0,
                "ocr_wh": [ow, oh],
                "ocr_pixels": ow * oh,
                "jpeg_kb": round(jb / 1024.0, 1),
                "encode_ms": round(enc_ms, 2),
                "ttft_ms": res["ttft_ms"],
                "decode_ms": res["decode_ms"],
                "total_ms": res["total_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "decode_tok_per_s": res["decode_tok_per_s"],
                **metrics,
            }
            single_runs.append(row)
            print(
                f"  [Single {label:7s}] {cfg_name:23s} ({ow}x{oh}, {row['jpeg_kb']:4.1f}KB) | "
                f"TTFT={res['ttft_ms']:5.1f}ms dec={res['decode_ms']:6.1f}ms tot={res['total_ms']:6.1f}ms | "
                f"p={res['prompt_tokens']:4d} c={res['completion_tokens']:4d} | F1={metrics['q_f1']:.3f} stem={metrics['mean_stem_sim']:.3f}"
            )

        # Batch=2 configs
        for cfg_name, do_tight, tw_req, jq, same_dpi in batch2_configs:
            src = tight_img if do_tight else warped
            sw, sh = (crop_w, crop_h) if do_tight else (pw, ph)
            ox0, oy0 = (cx0, cy0) if do_tight else (0, 0)
            enh = enhance_contrast_paper(src)
            splits, _ = find_equal_ink_split_ys(src, 2)
            half_ov = 30
            bounds = [(0, min(sh, splits[0] + half_ov)), (max(0, splits[0] - half_ov), sh)]
            eff_tw = _align28(sw * (tw_req / float(pw))) if (do_tight and same_dpi) else tw_req
            max_px = int((tw_req / 784.0) ** 2 * SPOTTING_CHUNK_MAX_PIXELS)

            t_enc = perf_counter()
            encoded = [
                encode_spotting_chunk(enh[y0:y1, :], target_w=eff_tw, max_pixels=max_px, jpeg_quality=jq)
                for y0, y1 in bounds
            ]
            enc_ms = (perf_counter() - t_enc) * 1000.0
            t0 = perf_counter()
            resps = await asyncio.gather(
                *(call_spotting_stream(http, e[0], max_tokens=1600) for e in encoded)
            )
            wall_ms = (perf_counter() - t0) * 1000.0

            parsed_chunks = []
            for (y0, y1), r in zip(bounds, resps):
                c_blocks = _parse_paddle_vl_blocks(r["raw_text"], sw, y1 - y0)
                parsed_chunks.append((y0, y1, c_blocks))
            merged = merge_chunk_blocks(parsed_chunks, sw, sh, dedup_overlap=True)
            if do_tight:
                for b in merged:
                    b["box"] = [b["box"][0] + ox0, b["box"][1] + oy0, b["box"][2] + ox0, b["box"][3] + oy0]
                    if "poly" in b:
                        b["poly"] = [[p[0] + ox0, p[1] + oy0] for p in b["poly"]]
            metrics = evaluate_blocks(merged, warped, pw, ph, c["gt_qs"], c["gt_boxes_warped"], is_math)

            row = {
                "config": cfg_name,
                "label": label,
                "tight_crop": do_tight,
                "chunk_whs": [[e[1], e[2]] for e in encoded],
                "total_jpeg_kb": round(sum(e[3] for e in encoded) / 1024.0, 1),
                "encode_ms": round(enc_ms, 2),
                "wall_ms": round(wall_ms, 2),
                "chunk_ttft_ms": [r["ttft_ms"] for r in resps],
                "chunk_decode_ms": [r["decode_ms"] for r in resps],
                "total_prompt_tokens": sum(r["prompt_tokens"] for r in resps),
                "total_completion_tokens": sum(r["completion_tokens"] for r in resps),
                **metrics,
            }
            batch2_runs.append(row)
            print(
                f"  [Batch2 {label:7s}] {cfg_name:22s} ({encoded[0][1]}x{encoded[0][2]}+{encoded[1][1]}x{encoded[1][2]}) | "
                f"TTFT={row['chunk_ttft_ms']} wall={wall_ms:6.1f}ms | "
                f"p={row['total_prompt_tokens']:4d} c={row['total_completion_tokens']:4d} | F1={metrics['q_f1']:.3f} stem={metrics['mean_stem_sim']:.3f}"
            )

    def _agg(runs: list[dict], key_lat: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        cfgs = list(dict.fromkeys(r["config"] for r in runs))
        for cfg in cfgs:
            items = [r for r in runs if r["config"] == cfg]
            math_f = [r["mean_formula_char_acc"] for r in items if r["mean_formula_char_acc"] is not None]
            entry: dict[str, Any] = {
                "n_cases": len(items),
                f"avg_{key_lat}": round(float(np.mean([r[key_lat] for r in items])), 1),
                "avg_encode_ms": round(float(np.mean([r["encode_ms"] for r in items])), 2),
                "avg_q_f1": round(float(np.mean([r["q_f1"] for r in items])), 4),
                "avg_stem_sim": round(float(np.mean([r["mean_stem_sim"] for r in items])), 4),
                "avg_bbox_iou": round(float(np.mean([r["bbox_mean_iou"] for r in items])), 4),
                "math_formula_char_acc": round(float(np.mean(math_f)), 4) if math_f else None,
            }
            if key_lat == "total_ms":
                entry["avg_ttft_ms"] = round(float(np.mean([r["ttft_ms"] for r in items])), 1)
                entry["avg_decode_ms"] = round(float(np.mean([r["decode_ms"] for r in items])), 1)
                entry["avg_prompt_tokens"] = round(float(np.mean([r["prompt_tokens"] for r in items])), 1)
                entry["avg_completion_tokens"] = round(float(np.mean([r["completion_tokens"] for r in items])), 1)
                entry["avg_jpeg_kb"] = round(float(np.mean([r["jpeg_kb"] for r in items])), 1)
            else:
                entry["avg_ttft_ms"] = round(float(np.mean([max(r["chunk_ttft_ms"]) for r in items])), 1)
                entry["avg_total_prompt_tokens"] = round(float(np.mean([r["total_prompt_tokens"] for r in items])), 1)
                entry["avg_total_completion_tokens"] = round(float(np.mean([r["total_completion_tokens"] for r in items])), 1)
                entry["avg_total_jpeg_kb"] = round(float(np.mean([r["total_jpeg_kb"] for r in items])), 1)
            out[cfg] = entry
        return out

    return {
        "single_summary": _agg(single_runs, "total_ms"),
        "batch2_summary": _agg(batch2_runs, "wall_ms"),
        "single_runs": single_runs,
        "batch2_runs": batch2_runs,
    }


# ---------------------------------------------------------------------------
# Part 2 - 方案 3：8002/8001 模型配置、vLLM 日志分析与 Spotting token N-gram 命中率统计
# ---------------------------------------------------------------------------

def analyze_scheme3_vllm_and_spec_decode(e2e_pages: dict[str, Any]) -> dict[str, Any]:
    print("\n=== [Scheme 3] vLLM 模型精度、日志检查与 Spotting N-gram 重复模式实测 ===")
    ocr_cfg = json.loads((ROOT / "models/PaddleOCR-VL-1.6/config.json").read_text(encoding="utf-8"))
    hwr_cfg = json.loads((ROOT / "models/Qwen3.5-2B/config.json").read_text(encoding="utf-8"))

    ocr_log = (ROOT / "deploy/logs/ocr.log").read_text(encoding="utf-8", errors="ignore")
    hwr_log = (ROOT / "deploy/logs/hwr.log").read_text(encoding="utf-8", errors="ignore")

    # 从 ocr.log 提取关键配置与运行指标
    ocr_log_facts = {
        "vllm_version": next(iter(re.findall(r"version\s+([0-9.]+)", ocr_log)), "unknown"),
        "dtype": next(iter(re.findall(r"dtype=(torch\.\w+)", ocr_log)), "unknown"),
        "quantization": next(iter(re.findall(r"quantization=(\w+)", ocr_log)), "None"),
        "enforce_eager": next(iter(re.findall(r"enforce_eager=(\w+)", ocr_log)), "unknown"),
        "cudagraph_mode": next(iter(re.findall(r"'cudagraph_mode':\s*<([^>]+)>", ocr_log)), "unknown"),
        "model_memory_gib": next(iter(re.findall(r"Model loading took ([0-9.]+) GiB", ocr_log)), "unknown"),
        "kv_cache_tokens": next(iter(re.findall(r"GPU KV cache size:\s*([0-9,]+) tokens", ocr_log)), "unknown"),
        "max_kv_usage_pct_observed": max(
            [float(x) for x in re.findall(r"GPU KV cache usage:\s*([0-9.]+)%", ocr_log)] or [0.0]
        ),
        "rotary_jit_warning": "Triton kernel JIT compilation during inference: rotary_kernel" in ocr_log,
    }

    # 用真实 PaddleOCR-VL-1.6 tokenizer 统计 Spotting 输出中的 <|LOC_xxx|> 占比与 N-gram 命中率
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/PaddleOCR-VL-1.6"))
    loc_token_stats: dict[str, Any] = {}
    all_chunk_token_seqs: list[list[int]] = []

    for label, pdata in e2e_pages.items():
        for side in ("top", "bot"):
            raw = pdata["ocr_8002"][side]["raw_text"]
            ids = tok.encode(raw, add_special_tokens=False)
            all_chunk_token_seqs.append(ids)
            toks_str = [tok.decode([i]) for i in ids]
            loc_cnt = sum(1 for t in toks_str if t.startswith("<|LOC_"))
            # 统计单请求内自回归历史 N-gram 匹配命中率（对应 vLLM NgramGPUSpeculator: prompt+已生成前缀）
            # 若最后 n 个 token 在前面出现过，则可触发投机草稿；统计下一个 token（或前 k 个）匹配命中率
            hit_stats = {}
            for n in (2, 3, 4, 5):
                matches = 0
                exact_next1 = 0
                exact_next3_matched_tokens = 0
                total_steps = max(0, len(ids) - n - 1)
                seen: dict[tuple[int, ...], int] = {}
                for pos in range(len(ids) - 1):
                    if pos >= n:
                        gram = tuple(ids[pos - n : pos])
                        if gram in seen:
                            matches += 1
                            prev_next_pos = seen[gram]
                            if ids[prev_next_pos] == ids[pos]:
                                exact_next1 += 1
                            # 连续 3 token 接受数
                            for d in range(3):
                                if pos + d < len(ids) and prev_next_pos + d < pos and ids[prev_next_pos + d] == ids[pos + d]:
                                    exact_next3_matched_tokens += 1
                                else:
                                    break
                        # 更新为最新位置（与 _ngram_scan_kernel rightmost-pos 一致）
                        seen[gram] = pos
                hit_stats[f"n={n}"] = {
                    "trigger_rate": round(matches / max(1, total_steps), 4),
                    "next1_accept_rate_on_trigger": round(exact_next1 / max(1, matches), 4),
                    "overall_next1_accept_rate": round(exact_next1 / max(1, total_steps), 4),
                    "avg_accepted_len_on_trigger_k3": round(exact_next3_matched_tokens / max(1, matches), 3),
                }

            loc_token_stats[f"{label}_{side}"] = {
                "total_tokens": len(ids),
                "loc_tokens": loc_cnt,
                "loc_token_ratio": round(loc_cnt / max(1, len(ids)), 4),
                "ngram_in_request": hit_stats,
            }

    # 跨请求语料库（模拟 vLLM SuffixSpeculator cross-request corpus）命中统计
    cross_corpus: dict[tuple[int, ...], int] = {}
    corpus_tokens: list[int] = []
    cross_hits_n4 = 0
    cross_accept_k4 = 0
    cross_steps = 0
    for ids in all_chunk_token_seqs:
        offset = len(corpus_tokens)
        corpus_tokens.extend(ids)
        for pos in range(4, len(ids) - 1):
            gram = tuple(ids[pos - 4 : pos])
            cross_steps += 1
            if gram in cross_corpus:
                cross_hits_n4 += 1
                ref_pos = cross_corpus[gram]
                for d in range(4):
                    if pos + d < len(ids) and ref_pos + d < len(corpus_tokens) and corpus_tokens[ref_pos + d] == ids[pos + d]:
                        cross_accept_k4 += 1
                    else:
                        break
        for pos in range(4, len(ids) - 4):
            cross_corpus[tuple(ids[pos - 4 : pos])] = offset + pos

    # 验证 vLLM SpeculativeConfig 参数能力（在 .venv-vllm 检查）
    vllm_spec_support = {
        "vllm_version": ocr_log_facts["vllm_version"],
        "ngram_supported": True,
        "ngram_cli": '--speculative-config \'{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}\'',
        "ngram_implementation": "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator (Triton GPU kernel, scans prompt+generated history)",
        "suffix_supported": True,
        "suffix_cli": '--speculative-config \'{"method":"suffix","num_speculative_tokens":6,"suffix_decoding_max_tree_depth":16}\'',
        "suffix_implementation": "vllm.v1.worker.gpu.spec_decode.suffix.speculator.SuffixSpeculator (cross-request device corpus + adaptive verification)",
        "qwen3_5_2b_mtp_weights_present": True,
        "qwen3_5_2b_mtp_cli": '--speculative-config \'{"method":"mtp","num_speculative_tokens":1}\'',
    }

    avg_loc_ratio = round(float(np.mean([v["loc_token_ratio"] for v in loc_token_stats.values()])), 4)
    avg_n2_trig = round(float(np.mean([v["ngram_in_request"]["n=2"]["trigger_rate"] for v in loc_token_stats.values()])), 4)
    avg_n2_acc = round(float(np.mean([v["ngram_in_request"]["n=2"]["overall_next1_accept_rate"] for v in loc_token_stats.values()])), 4)
    avg_n3_trig = round(float(np.mean([v["ngram_in_request"]["n=3"]["trigger_rate"] for v in loc_token_stats.values()])), 4)
    avg_n3_acc = round(float(np.mean([v["ngram_in_request"]["n=3"]["overall_next1_accept_rate"] for v in loc_token_stats.values()])), 4)

    print(
        f"  PaddleOCR-VL-1.6: dtype={ocr_cfg.get('torch_dtype')}, model_mem={ocr_log_facts['model_memory_gib']}GiB, "
        f"cudagraph={ocr_log_facts['cudagraph_mode']}, max_kv_used={ocr_log_facts['max_kv_usage_pct_observed']}%"
    )
    print(
        f"  Spotting 输出 <|LOC_xxx|> 占比={avg_loc_ratio*100:.1f}% | "
        f"单请求内 n=2 触发={avg_n2_trig*100:.1f}% next1命中={avg_n2_acc*100:.1f}% | "
        f"n=3 触发={avg_n3_trig*100:.1f}% next1命中={avg_n3_acc*100:.1f}% | "
        f"跨请求语料(n=4)触发={cross_hits_n4/max(1,cross_steps)*100:.1f}%"
    )

    return {
        "paddleocr_vl_config": {
            "architectures": ocr_cfg.get("architectures"),
            "torch_dtype": ocr_cfg.get("torch_dtype"),
            "hidden_size": ocr_cfg.get("hidden_size"),
            "num_hidden_layers": ocr_cfg.get("num_hidden_layers"),
            "num_attention_heads": ocr_cfg.get("num_attention_heads"),
            "num_key_value_heads": ocr_cfg.get("num_key_value_heads"),
            "vocab_size": ocr_cfg.get("vocab_size"),
            "vision_hidden_size": (ocr_cfg.get("vision_config") or {}).get("hidden_size"),
            "vision_layers": (ocr_cfg.get("vision_config") or {}).get("num_hidden_layers"),
        },
        "qwen3_5_2b_config": {
            "architectures": hwr_cfg.get("architectures"),
            "dtype": (hwr_cfg.get("text_config") or {}).get("dtype"),
            "num_hidden_layers": (hwr_cfg.get("text_config") or {}).get("num_hidden_layers"),
            "mtp_num_hidden_layers": (hwr_cfg.get("text_config") or {}).get("mtp_num_hidden_layers"),
            "linear_attention_layers": sum(
                1 for t in (hwr_cfg.get("text_config") or {}).get("layer_types", []) if t == "linear_attention"
            ),
            "full_attention_layers": sum(
                1 for t in (hwr_cfg.get("text_config") or {}).get("layer_types", []) if t == "full_attention"
            ),
        },
        "ocr_log_facts": ocr_log_facts,
        "hwr_log_dtype": next(iter(re.findall(r"dtype=(torch\.\w+)", hwr_log)), "unknown"),
        "hwr_log_cudagraph": next(iter(re.findall(r"'cudagraph_mode':\s*<([^>]+)>", hwr_log)), "unknown"),
        "spotting_loc_summary": {
            "avg_loc_token_ratio": avg_loc_ratio,
            "avg_n2_trigger_rate": avg_n2_trig,
            "avg_n2_overall_next1_accept_rate": avg_n2_acc,
            "avg_n3_trigger_rate": avg_n3_trig,
            "avg_n3_overall_next1_accept_rate": avg_n3_acc,
            "cross_request_n4_trigger_rate": round(cross_hits_n4 / max(1, cross_steps), 4),
            "cross_request_n4_avg_accept_k4": round(cross_accept_k4 / max(1, cross_hits_n4), 3),
        },
        "spotting_per_chunk_token_stats": loc_token_stats,
        "vllm_speculative_support": vllm_spec_support,
    }


# ---------------------------------------------------------------------------
# Part 2 - 方案 4：Stability 检测等待时间与真实录像回放空间
# ---------------------------------------------------------------------------

def analyze_scheme4_stability() -> dict[str, Any]:
    print("\n=== [Scheme 4] 稳定检测等待时间 (DetectionConfig) 与录像回放实测 ===")
    cfg_default = DetectionConfig()
    rec_dirs = [
        ("rec_7267479ca145", ROOT / "data/capture_recordings/rec_7267479ca145"),
        ("rec_5422b97b81b3", ROOT / "data/capture_recordings/rec_5422b97b81b3"),
    ]
    sim_configs = [0.55, 0.35, 0.25]
    rec_reports: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        empty_lib = TemplateLibrary(Path(tmp_dir), None)
        empty_lib.load()

        for rec_name, rdir in rec_dirs:
            video_path = rdir / "video.avi"
            frames_jsonl = rdir / "frames.jsonl"
            if not video_path.exists():
                continue
            meta = [json.loads(ln) for ln in frames_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cap = cv2.VideoCapture(str(video_path))
            frames: list[tuple[float, np.ndarray]] = []
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = float(meta[idx]["t"]) if idx < len(meta) else idx / 15.0
                frames.append((t, frame))
                idx += 1
            cap.release()

            per_settle: dict[str, Any] = {}
            for ss in sim_configs:
                det = AutoDetector(empty_lib, DetectionConfig(stable_seconds=ss), allow_freeform=True)
                settling_start_t: float | None = None
                triggers = []
                step_cpu_ms = []
                for f_idx, (t, fr) in enumerate(frames):
                    t0 = perf_counter()
                    state, cand, _ = det.step(fr, t)
                    step_cpu_ms.append((perf_counter() - t0) * 1000.0)
                    if state.get("stability") == "settling" and settling_start_t is None:
                        settling_start_t = t
                    elif state.get("stability") in ("idle", "rejected"):
                        settling_start_t = None
                    if cand is not None:
                        wait_s = (t - settling_start_t) if settling_start_t is not None else ss
                        triggers.append({
                            "frame": f_idx,
                            "t": round(t, 3),
                            "settling_wait_ms": round(wait_s * 1000.0, 1),
                            "sharpness": state.get("sharpness"),
                            "paper_ratio": state.get("paper_ratio"),
                            "edge_ratio": state.get("edge_ratio"),
                        })
                        settling_start_t = None
                per_settle[f"stable_seconds={ss}"] = {
                    "trigger_count": len(triggers),
                    "avg_step_cpu_ms": round(float(np.mean(step_cpu_ms)), 2),
                    "p95_step_cpu_ms": round(float(np.percentile(step_cpu_ms, 95)), 2),
                    "triggers": triggers,
                }
            rec_reports[rec_name] = {
                "total_frames": len(frames),
                "duration_s": round(frames[-1][0] - frames[0][0], 2) if len(frames) >= 2 else 0.0,
                "simulations": per_settle,
            }
            t_55 = per_settle["stable_seconds=0.55"]["triggers"]
            t_35 = per_settle["stable_seconds=0.35"]["triggers"]
            t_25 = per_settle["stable_seconds=0.25"]["triggers"]
            print(
                f"  [{rec_name}] frames={len(frames)} | "
                f"0.55s->{len(t_55)}次(wait={[x['settling_wait_ms'] for x in t_55]}, sharp={[x['sharpness'] for x in t_55]}) | "
                f"0.35s->{len(t_35)}次(wait={[x['settling_wait_ms'] for x in t_35]}) | "
                f"0.25s->{len(t_25)}次(wait={[x['settling_wait_ms'] for x in t_25]})"
            )

    return {
        "current_config": {
            "stable_seconds": cfg_default.stable_seconds,
            "rearm_seconds": cfg_default.rearm_seconds,
            "motion_threshold": cfg_default.motion_threshold,
            "change_ratio": cfg_default.change_ratio,
            "change_delta": cfg_default.change_delta,
            "min_sharpness": cfg_default.min_sharpness,
            "freeform_min_sharpness_gate": 120.0,
            "monitor_poll_fps": 15,
            "frame_interval_ms": 66.7,
            "frames_window": 3,
        },
        "recordings_replay": rec_reports,
    }


async def main() -> None:
    gt_lib = TemplateLibrary(ROOT / "data/templates")
    gt_lib.load()
    cases = {label: prepare_case_gt(gt_lib, path) for label, path in TEST_IMAGES}

    async with httpx.AsyncClient() as http:
        # Warmup 8002 + 8001
        w_warped = cases["math_p1"]["warped"]
        w_b64, _, _, _ = encode_spotting_chunk(enhance_contrast_paper(w_warped[:900, :]), target_w=784, max_pixels=520000)
        await call_spotting_stream(http, w_b64, max_tokens=32)

        w_sub = w_warped[200:350, 200:700]
        _, w_enc = cv2.imencode(".jpg", w_sub, [cv2.IMWRITE_JPEG_QUALITY, 85])
        await call_hwr_single(http, asyncio.Semaphore(8), [{"jpeg": w_enc.tobytes()}], "choice")

        part1 = await profile_e2e_breakdown(http, cases)
        scheme1 = await run_scheme1_equal_ink_batch(http, cases)
        scheme2 = await run_scheme2_crop_resize_jpeg(http, cases)
        scheme3 = analyze_scheme3_vllm_and_spec_decode(part1["pages"])
        scheme4 = analyze_scheme4_stability()

    report = {
        "meta": {
            "ocr_url": OCR_URL,
            "ocr_model": OCR_MODEL,
            "hwr_url": HWR_URL,
            "hwr_model": HWR_MODEL,
            "test_images": {label: str(path) for label, path in TEST_IMAGES},
        },
        "part1_e2e_breakdown": part1,
        "part2_schemes": {
            "scheme1_equal_ink_batch": scheme1,
            "scheme2_crop_resize_jpeg": scheme2,
            "scheme3_vllm_config_and_spec_decode": scheme3,
            "scheme4_stability_detection": scheme4,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
