"""视觉到批改的异步编排；CPU重活均进入线程池。"""

import asyncio
import inspect
import re
import time
from collections import OrderedDict
from time import perf_counter
from uuid import uuid4

import cv2
import httpx
import numpy as np

from app.grading.bank import QuestionBank, enrich_question_from_bank, infer_question_section
from app.grading.hwr_client import HWRClient, merge_freeform_choice_result
from app.grading.judge import (
    JUDGE_RESPONSE_FORMAT,
    FirstLineParser,
    explain_with_bank_messages,
    judge_messages,
    local_bank_verdict,
    reconcile_verdict,
)
from app.grading.variant import check_variant_answer, parse_answer_roots
from app.knowledge.service import get_node_mastery
from app.notes import (
    NOTE_EVAL_RESPONSE_FORMAT,
    blank_note_evaluation,
    note_eval_messages,
    parse_note_evaluation,
)
from app.telemetry import elapsed, log, timing
from app.vision.annotations import annotation_geometry
from app.vision.autocapture import AutoDetector, answer_fingerprint, page_key, same_answers
from app.vision.companion import CompanionMonitor
from app.vision.cropper import crop_answers
from app.vision.matcher import project, quad
from app.vision.page_ocr import PageOCRClient, freeform_fingerprint_from_warped
from app.vision.paper_rectify import enhance_rectified_for_display, rectify_paper
from app.vision.stability import DetectionConfig
from app.vision.streaming_pipeline import FreeformPrefetcher


def _prepare_display_image(image, match, pre_rectified):
    """生成供前端 UI 展示的拉正锐化作业图及对应标注投影矩阵。"""
    if pre_rectified is not None and pre_rectified[0] is not None and pre_rectified[0].size:
        display_img = enhance_rectified_for_display(pre_rectified[0])
        return display_img, np.eye(3, dtype=np.float64), True
    if match is not None and getattr(match, "homography", None) is not None:
        page = match.template.page
        pw, ph = int(page["width_px"]), int(page["height_px"])
        if pw > 0 and ph > 0:
            try:
                inv_h = np.linalg.inv(np.asarray(match.homography, dtype=np.float64))
                warped = cv2.warpPerspective(image, inv_h, (pw, ph), borderValue=(255, 255, 255))
                display_img = enhance_rectified_for_display(warped)
                return display_img, np.eye(3, dtype=np.float64), True
            except (np.linalg.LinAlgError, cv2.error):
                pass
    return image, None, False


def _extract_page_kwargs(extract_fn, pre_rect, on_partial):
    kwargs = {}
    try:
        params = inspect.signature(extract_fn).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (ValueError, TypeError):
        params, accepts_var_kw = {}, False
    if pre_rect is not None and (accepts_var_kw or "pre_rectified" in params):
        kwargs["pre_rectified"] = pre_rect
    if on_partial is not None and (accepts_var_kw or "on_partial_blocks" in params):
        kwargs["on_partial_blocks"] = on_partial
    return kwargs


class Engine:
    def __init__(
        self,
        settings,
        session,
        camera,
        library,
        clients,
        mistakes=None,
        voice=None,
        companion=None,
    ):
        self.settings, self.session, self.camera = settings, session, camera
        self.library, self.clients = library, clients
        self.mistakes = mistakes
        self.voice = voice
        self.question_bank = QuestionBank.from_library(library)
        self.hwr = HWRClient(clients)
        self.page_ocr = PageOCRClient(clients)
        self.captures = OrderedDict()
        self.tasks: dict[str, asyncio.Task] = {}
        self.note_captures = OrderedDict()
        self.note_tasks: dict[str, asyncio.Task] = {}
        self.detector = AutoDetector(
            None if getattr(settings, "freeform_only", False) else library,
            DetectionConfig.from_settings(settings),
            allow_freeform=getattr(settings, "freeform_ocr_enabled", True),
        )
        self.stability = self.detector.stability
        self.detector_lock = asyncio.Lock()
        self.recorder = None
        self.last_detection_at = 0.0
        self.detection_state = {"reason": "starting"}
        self.monitor_task = None
        self.capture_lock = asyncio.Lock()
        self.companion = companion or CompanionMonitor(
            settings,
            session=session,
            clients=clients,
            voice=voice,
            is_hwr_busy=self._is_hwr_busy,
        )

    def _is_hwr_busy(self) -> bool:
        return bool(self.tasks or self.note_tasks or self.capture_lock.locked())

    def set_voice(self, voice):
        self.voice = voice
        self.companion.set_voice(voice)

    async def start(self):
        self.monitor_task = asyncio.create_task(self.monitor())

    async def close(self):
        tasks = (
            list(self.tasks.values())
            + list(self.note_tasks.values())
            + ([self.monitor_task] if self.monitor_task else [])
        )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.companion.close()

    def spawn(self, capture_id, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks[capture_id] = task

        def finish(done):
            if self.tasks.get(capture_id) is done:
                self.tasks.pop(capture_id, None)
            if not done.cancelled() and done.exception():
                log.error("批改任务异常：%s", type(done.exception()).__name__)

        task.add_done_callback(finish)

    def spawn_note(self, note_id, coroutine):
        task = asyncio.create_task(coroutine)
        self.note_tasks[note_id] = task

        def finish(done):
            if self.note_tasks.get(note_id) is done:
                self.note_tasks.pop(note_id, None)
            if not done.cancelled() and done.exception():
                log.error("笔记检查任务异常：%s", type(done.exception()).__name__)

        task.add_done_callback(finish)

    async def reset_detector(self):
        async with self.detector_lock:
            self.stability.reset()

    async def clear_recognized_questions(self) -> dict:
        """清空当前会话已识别的作业题目与抓拍缓存，保留陪伴监测、笔记、背词与持久化错题本。"""
        async with self.capture_lock:
            pending_tasks = list(self.tasks.values())
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self.tasks.clear()

            prefetchers = []
            for cap in self.captures.values():
                for key in ("prefetcher", "_active_prefetcher"):
                    pf = cap.pop(key, None)
                    if pf is not None:
                        prefetchers.append(pf)
            self.captures.clear()
            for pf in prefetchers:
                await pf.close()

            cleared_q_uids = set((self.session.data.get("questions") or {}).keys())
            cleared_captures = len(self.session.data.get("captures") or {})
            self.session.data["captures"] = {}
            self.session.data["questions"] = {}
            self.session.data["active_capture_id"] = None
            self.session.data["selected_question_uid"] = None

            threads = self.session.data.get("threads") or {}
            self.session.data["threads"] = {"all": list(threads.get("all") or [])}
            if threads.get("assistant"):
                self.session.data["threads"]["assistant"] = list(threads["assistant"])

            variants = self.session.data.get("variants")
            if isinstance(variants, dict) and cleared_q_uids:
                self.session.data["variants"] = {
                    vid: v for vid, v in variants.items()
                    if v.get("source_question_uid") not in cleared_q_uids
                }

            async with self.detector_lock:
                _, _, frame = await asyncio.to_thread(self.camera.latest_packet)
                if frame is not None and self.session.data.get("mode", {}).get("auto_capture"):
                    self.stability.lock(frame)
                else:
                    self.stability.reset()

            if (
                self.voice is not None
                and self.session.data.get("mode", {}).get("voice_target") != "vocab"
                and (self.voice.is_playing or (self.voice.task is not None and not self.voice.task.done()))
            ):
                await self.voice.interrupt("clear_questions")

            await self.session.emit(self.session.snapshot())
            return {
                "ok": True,
                "cleared_questions": len(cleared_q_uids),
                "cleared_captures": cleared_captures,
            }

    async def monitor(self):
        last_emit, last_companion_emit, last_seq = 0, 0.0, -1
        last_reason = None
        last_recording = None
        while True:
            start = perf_counter()
            try:
                enabled = self.session.data["mode"]["auto_capture"]
                seq, frame_ts, frame = await asyncio.to_thread(self.camera.latest_packet)
                cam_backend = self.camera.backend
                stall_limit = 3.0 if cam_backend == "browser" else 1.0
                capture, match = None, None
                if not enabled:
                    state = {"stability": "idle", "reason": "paused", "progress": 0}
                elif cam_backend == "mock" and self.settings.camera_backend != "mock":
                    state = {"stability": "idle", "reason": "no_camera", "progress": 0}
                elif not frame_ts or start - frame_ts > stall_limit:
                    state = {"stability": "idle", "reason": "camera_stalled", "progress": 0}
                elif seq != last_seq:
                    is_notes = self.session.data["mode"].get("capture_target") == "notes"
                    async with self.detector_lock:
                        state, capture, match = await asyncio.to_thread(
                            self.detector.step, frame, frame_ts, skip_template=is_notes
                        )
                    if self.recorder:
                        self.recorder.note("detector", camera_sequence=seq, frame_t=frame_ts, **state)
                else:
                    state = self.detection_state
                last_seq = seq
                self.detection_state = state
                self.last_detection_at = perf_counter()
                if state.get("reason") != last_reason:
                    last_reason = state.get("reason")
                    log.info("自动抓拍状态：%s", state)

                comp_camera_ok = not (
                    (cam_backend == "mock" and self.settings.camera_backend != "mock")
                    or not frame_ts
                    or start - frame_ts > stall_limit
                )
                prev_companion = self.companion.state_payload()
                prev_comp_status = prev_companion["status"]
                prev_phone = prev_companion["phone_present"]
                await asyncio.to_thread(
                    self.companion.observe,
                    frame,
                    state,
                    now=start,
                    camera_available=comp_camera_ok,
                )
                comp_state = self.companion.state_payload()
                self.session.data["companion"] = comp_state
                if comp_camera_ok and (
                    self.camera.backend != "mock" or getattr(self.camera, "injected", None) is not None
                ):
                    self.companion.maybe_schedule_check(frame, now=start)
                comp_changed = (
                    comp_state["status"] != prev_comp_status
                    or comp_state["phone_present"] != prev_phone
                )
                if start - last_companion_emit >= 1.0 or (comp_changed and last_companion_emit > 0):
                    await self.session.emit({"type": "companion.state", **comp_state})
                    last_companion_emit = start
                elif last_companion_emit == 0.0:
                    last_companion_emit = start

                if capture is not None:
                    if self.session.data["mode"].get("capture_target") == "notes":
                        await self.capture_note(capture, source="auto")
                    else:
                        await self.capture(capture, self.session.data["mode"]["auto_grade"],
                                           source="auto", match=match, match_checked=True)
                if self.recorder:
                    recording = self.recorder.status()
                    signature = (recording.get("id"), recording["status"], recording.get("duration_ms", 0) // 1000)
                    if signature != last_recording:
                        last_recording = signature
                        await self.session.emit({"type": "recording.state", **recording})
                if start - last_emit >= 0.2:
                    await self.session.emit({
                        "type": "camera.state",
                        "status": "mock" if cam_backend == "mock" else "streaming",
                        "backend": cam_backend,
                        **self.detection_state,
                    })
                    last_emit = start
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — 监控异常必须可见且不能永久停掉自动检测
                log.exception("自动抓拍循环异常")
                self.detection_state = {"stability": "idle", "reason": "detector_error", "progress": 0}
                await self.session.emit({"type": "camera.state", "status": "error", **self.detection_state})
                await asyncio.sleep(0.5)
            await asyncio.sleep(max(0.005, 1 / 15 - (perf_counter() - start)))

    async def capture(self, image=None, grade=True, *, source="manual", match=None, match_checked=False):
        async with self.capture_lock:
            started = perf_counter()
            if image is None:
                image = await asyncio.to_thread(self.camera.latest)
            if image is None or image.size == 0:
                raise ValueError("没有可抓拍图像")
            match_start = perf_counter()
            if getattr(self.settings, "freeform_only", False):
                match = None
            elif not match_checked:
                match = await asyncio.to_thread(self.library.match, image) if self.library else None
            match_ms = self.detection_state.get("match_ms", 0) if match_checked else elapsed(match_start)
            pre_rectified = None
            if match:
                fingerprint = await asyncio.to_thread(answer_fingerprint, image, match)
            elif getattr(self.settings, "freeform_ocr_enabled", True):
                pre_rectified = await asyncio.to_thread(rectify_paper, image)
                fingerprint = await asyncio.to_thread(freeform_fingerprint_from_warped, pre_rectified[0])
            else:
                fingerprint = None
            async with self.detector_lock:
                self.stability.lock(image)
            if match or fingerprint:
                for old_id, old in reversed(self.captures.items()):
                    in_flight = old_id in self.tasks
                    if not old.get("match") and not in_flight:
                        continue
                    if match:
                        if old.get("freeform") or not old.get("match") or page_key(old["match"]) != page_key(match):
                            continue
                    elif not old.get("freeform"):
                        continue
                    if not await asyncio.to_thread(same_answers, fingerprint, old.get("fingerprint", [])):
                        continue
                    self.captures.move_to_end(old_id)
                    self.detection_state = {**self.detection_state, "stability": "locked", "reason": "duplicate"}
                    await self.session.emit({"type": "capture.reused", "capture_id": old_id, "source": source})
                    if self.recorder:
                        ref_match = match or old.get("match")
                        pk = page_key(ref_match) if ref_match else (None, None)
                        self.recorder.note("capture.reused", capture_id=old_id, source=source,
                                           paper_id=pk[0], page_no=pk[1])
                    result = self.session.data["captures"].get(old_id, {}).get("grade_result", {})
                    if grade and old_id not in self.tasks and (not old["grade_started"] or result.get("error_uids")):
                        old["grade_started"] = False
                        self.spawn(old_id, self.grade(old_id))
                    w, h = old.get("display_size") or (old["image"].shape[1], old["image"].shape[0])
                    return {"capture_id": old_id, "image_url": f"/api/captures/{old_id}.jpg",
                            "width": w, "height": h, "reused": True}
            display_image, display_homography, is_rectified_display = await asyncio.to_thread(
                _prepare_display_image, image, match, pre_rectified
            )
            ok, encoded = await asyncio.to_thread(cv2.imencode, ".jpg", display_image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise ValueError("图像编码失败")
            capture_id = "cap_" + uuid4().hex[:16]
            height, width = display_image.shape[:2]
            url = f"/api/captures/{capture_id}.jpg"
            cap = {
                "image": image,
                "jpeg": encoded.tobytes(),
                "display_size": (width, height),
                "display_homography": display_homography,
                "rectified_display": is_rectified_display,
                "match": match,
                "freeform": match is None and bool(getattr(self.settings, "freeform_ocr_enabled", True)),
                "fingerprint": fingerprint,
                "pre_rectified": pre_rectified,
                "timings_ms": {"capture": elapsed(started), "match": match_ms},
                "started": started,
                "grade_started": False,
            }
            self.captures[capture_id] = cap
            while len(self.captures) > 20:
                old_id, _ = self.captures.popitem(last=False)
                task = self.tasks.get(old_id)
                if task:
                    task.cancel()
                self.session.data["captures"].pop(old_id, None)
                old_questions = [
                    k for k, v in self.session.data["questions"].items() if v["capture_id"] == old_id
                ]
                for key in old_questions:
                    self.session.data["questions"].pop(key, None)
            timing("capture", cap["timings_ms"]["capture"], capture_id=capture_id)
            await self.session.emit(
                {
                    "type": "capture.taken",
                    "capture_id": capture_id,
                    "image_url": url,
                    "image_width": width,
                    "image_height": height,
                    "ts": time.strftime("%H:%M:%S"),
                    "captured_at": time.time(),
                    "source": source,
                }
            )
            if self.recorder:
                self.recorder.note("capture.taken", capture_id=capture_id, source=source,
                                   paper_id=page_key(match)[0] if match else None,
                                   page_no=page_key(match)[1] if match else None)
            self.spawn(capture_id, self.match_and_grade(capture_id, grade))
            return {"capture_id": capture_id, "image_url": url, "width": width, "height": height}

    async def match_and_grade(self, capture_id, grade):
        cap = self.captures[capture_id]
        prefetcher = None
        try:
            match = cap["match"]
            timing("match", cap["timings_ms"].get("match", 0), capture_id=capture_id)
            if match is None and getattr(self.settings, "freeform_ocr_enabled", True):
                await self.session.timeline("detect", "未命中入库模板，正在执行整页 OCR 与图题切分…")
                pre_rect = cap.get("pre_rectified")
                if grade:
                    if pre_rect is not None:
                        warped_img, _, _, pw, ph = pre_rect
                    else:
                        warped_img = cap["image"]
                        ph, pw = warped_img.shape[:2]
                    prefetcher = FreeformPrefetcher(
                        warped_img,
                        pw,
                        ph,
                        self.hwr,
                        self.clients,
                        question_bank=self.question_bank if getattr(self.settings, "question_bank_enabled", True) else None,
                    )
                kwargs = _extract_page_kwargs(
                    self.page_ocr.extract_page,
                    pre_rect,
                    prefetcher.on_partial_blocks if prefetcher is not None else None,
                )
                try:
                    free = await self.page_ocr.extract_page(cap["image"], **kwargs)
                except TypeError as exc:
                    if "on_partial_blocks" in str(exc) and "on_partial_blocks" in kwargs:
                        kwargs.pop("on_partial_blocks")
                        free = await self.page_ocr.extract_page(cap["image"], **kwargs)
                    elif "pre_rectified" in str(exc) and "pre_rectified" in kwargs:
                        kwargs.pop("pre_rectified")
                        free = await self.page_ocr.extract_page(cap["image"], **kwargs)
                    else:
                        raise
                if free is not None:
                    match = free
                    cap["freeform"] = True
                    cap["pre_crops"] = free.crops
                    cap["timings_ms"]["page_ocr_source"] = free.ocr_source
                    if prefetcher is not None:
                        cap["prefetcher"] = prefetcher
            if prefetcher is not None:
                await prefetcher.seal()
            if match is None:
                await self.session.emit(
                    {"type": "page.unmatched", "capture_id": capture_id, "reason": "no_page"}
                )
                await self.session.timeline("alert", "未能从画面识别到有效试卷题目，请调整纸张位置或光线后重拍")
                return
            cap["match"] = match
            mode_name = "freeform" if cap.get("freeform") else "template"
            page, paper = match.template.page, match.template.paper
            # 命中内置题库单题检索（无模板 OCR 识别出的单题，若与题库高置信匹配，自动补全标准答案、考点与跨页上下文）
            if cap.get("freeform") and getattr(self.settings, "question_bank_enabled", True) and self.question_bank.entries:
                enriched_qs = []
                bank_hits = 0
                for q in page["questions"]:
                    entry = self.question_bank.lookup(q, subject=paper.get("subject"))
                    if entry is not None:
                        q = enrich_question_from_bank(q, entry)
                        bank_hits += 1
                    enriched_qs.append(q)
                page["questions"] = enriched_qs
                cap["timings_ms"]["bank_hits"] = bank_hits
            display_w, display_h_px = cap.get("display_size") or (cap["image"].shape[1], cap["image"].shape[0])
            display_h = cap.get("display_homography")
            if display_h is not None:
                pw, ph = max(1, int(page["width_px"])), max(1, int(page["height_px"]))
                if pw != display_w or ph != display_h_px:
                    proj_h = np.diag([display_w / pw, display_h_px / ph, 1.0]).astype(np.float64)
                else:
                    proj_h = display_h
            else:
                proj_h = match.homography
            cap["projection_homography"] = proj_h
            width, height = display_w, display_h_px
            items = []
            for q in page["questions"]:
                geometry = annotation_geometry(q, proj_h, page["width_px"], page["height_px"])
                q_quad = project(quad(q["bbox"]), proj_h)
                pts = np.array(q_quad)
                low, high = pts.min(axis=0), pts.max(axis=0)
                uid = q["id"]
                # 同一道题重复抓拍保留历史，不覆盖历史页的识别与讲解。
                if uid in self.session.data["questions"]:
                    uid = f"{uid}@{capture_id}"
                q_passage = q.get("passage") or paper.get("passages", {}).get(q.get("passage_id"), "")
                items.append(
                    {
                        "question_uid": uid,
                        "template_question_id": q["id"],
                        "capture_id": capture_id,
                        "no": str(q["number"]),
                        "qtype": q["type"],
                        "section": infer_question_section(q, subject=paper.get("subject")),
                        "short_stem": q["stem"][:80],
                        "stem": q["stem"],
                        "options": q.get("options"),
                        "tag": q.get("tag", ""),
                        "passage_id": q.get("passage_id"),
                        "passage": q_passage,
                        "bank_matched": bool(q.get("bank_matched") or not cap.get("freeform")),
                        "bank_question_id": q.get("bank_question_id", ""),
                        "variant_id": q.get("variant_id", ""),
                        "status": "judging" if grade and q["type"] != "listening" else "idle",
                        "quad": q_quad,
                        "bbox": [
                            float(low[0]),
                            float(low[1]),
                            float(high[0] - low[0]),
                            float(high[1] - low[1]),
                        ],
                        **geometry,
                        "answer_quads": [
                            project(quad(a["bbox"]), proj_h) for a in q.get("answer_areas", [])
                        ],
                    }
                )
            cap["items"] = {item["template_question_id"]: item for item in items}
            await self.session.emit(
                {
                    "type": "page.matched",
                    "capture_id": capture_id,
                    "mode": mode_name,
                    "paper_id": paper["paper_id"],
                    "paper_title": paper["title"],
                    "subject": paper["subject"],
                    "page_no": page["page_no"],
                    "image_width": width,
                    "image_height": height,
                    "homography": proj_h.tolist(),
                    "page_quad": project(quad([0, 0, page["width_px"], page["height_px"]]), proj_h),
                    "questions": items,
                }
            )
            await self.session.timeline("detect", f"检测到 {paper['title']} · 第{page['page_no']}页")
            if grade:
                await self.grade(capture_id)
        except (cv2.error, ValueError, KeyError) as error:
            await self.session.error("VISION_FAILED", "图像处理失败，请重新抓拍", capture_id=capture_id)
            log.warning("视觉处理失败：%s", type(error).__name__)
        finally:
            if prefetcher is not None and not cap.get("grade_started"):
                cap.pop("prefetcher", None)
                await prefetcher.close()

    async def grade_current(self):
        cid = self.session.data["active_capture_id"]
        if not cid or cid not in self.captures:
            await self.session.error("NO_CAPTURE", "请先抓拍试卷")
            return
        if cid in self.tasks:
            await self.session.error("GRADE_BUSY", "页面仍在处理，请稍后再试")
            return
        cap = self.captures[cid]
        if cap["match"] is None:
            self.spawn(cid, self.match_and_grade(cid, True))
        else:
            result = self.session.data["captures"].get(cid, {}).get("grade_result", {})
            if result.get("error_uids"):
                cap["grade_started"] = False
            self.spawn(cid, self.grade(cid))

    async def grade(self, capture_id):
        cap = self.captures[capture_id]
        if cap["grade_started"]:
            return
        cap["grade_started"] = True
        cap["verdict_count"] = 0
        prefetcher = cap.pop("prefetcher", None)
        if prefetcher is not None:
            cap["_active_prefetcher"] = prefetcher
        completed = False
        try:
            match = cap["match"]
            start = perf_counter()
            if cap.get("freeform") and cap.get("pre_crops"):
                crops = cap["pre_crops"]
            else:
                crops = await asyncio.to_thread(crop_answers, cap["image"], match)
            cap["timings_ms"]["crop"] = elapsed(start)
            timing("crop", elapsed(start), capture_id=capture_id)
            questions = [q for q in match.template.page["questions"] if q["type"] != "listening"]
            for q in questions:
                row = self.session.data["questions"][cap["items"][q["id"]]["question_uid"]]
                row.update(status="judging", explain_text="", board_steps=[])
            await self.session.emit(self.session.snapshot())
            cap["question_count"] = len(questions)
            question_crops = [crops[q["id"]] for q in questions]
            question_tasks = [asyncio.create_task(self.grade_question(capture_id, q, crop))
                              for q, crop in zip(questions, question_crops)]
            try:
                results = await asyncio.gather(*question_tasks)
            finally:
                for task in question_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*question_tasks, return_exceptions=True)
            cap["timings_ms"]["all_explanations"] = elapsed(cap["started"])
            scored = [(q, r) for q, r in zip(questions, results) if q["type"] != "writing"]
            right = sum(r == "right" for _, r in scored)
            blank = sum(r == "blank" for _, r in scored)
            errors = [cap["items"][q["id"]]["question_uid"] for q, r in zip(questions, results) if r is None]
            wrong = [cap["items"][q["id"]]["question_uid"] for q, r in scored if r == "wrong"]
            uncertain = [cap["items"][q["id"]]["question_uid"] for q, r in zip(questions, results) if r == "uncertain"]
            summary = f"{len(scored)}道计分题，对了{right}道，{len(wrong)}道需订正，{blank}道未作答。"
            if uncertain:
                summary += f"{len(uncertain)}道待确认，暂不判对错。"
            if len(questions) > len(scored):
                summary += f"另有{len(questions) - len(scored)}道写作题只作点评，不计对错。"
            if errors:
                summary += f"{len(errors)}道识别或判题失败，可重新抓拍重试。"
            await self.session.emit(
                {
                    "type": "page.grade_done",
                    "capture_id": capture_id,
                    "paper_id": match.template.paper["paper_id"],
                    "page_no": match.template.page["page_no"],
                    "total": len(scored),
                    "right_count": right,
                    "wrong_uids": wrong,
                    "blank_count": blank,
                    "summary_text": summary,
                    "timings_ms": dict(cap["timings_ms"]),
                    "error_uids": errors,
                    "uncertain_uids": uncertain,
                }
            )
            await self.session.timeline("alert" if errors or uncertain else "ok", summary)
            completed = True
            # 释放高清数组与校正结果占用，JPEG供历史浏览；保留当前20张原图支持重批。
        finally:
            if not completed:
                cap["grade_started"] = False
            cap.pop("_active_prefetcher", None)
            if prefetcher is not None:
                await prefetcher.close()

    def _resolve_variant_for_question(self, question: dict, item: dict) -> tuple[str, dict]:
        """检查当前批改题目是否对应会话中已注册的变式练习题；若命中但尚未补全答案，顺带从动态题库补齐。"""
        variants = self.session.data.get("variants") or {}
        if not variants:
            return "", question

        for cand in (
            question.get("variant_id"),
            item.get("variant_id"),
            question.get("bank_question_id"),
            question.get("id"),
        ):
            vid = str(cand or "").strip()
            if vid and vid in variants:
                return vid, question

        if getattr(self.settings, "question_bank_enabled", True) and self.question_bank.entries:
            hit = self.question_bank.lookup(question)
            if hit is not None and hit.variant_id and hit.variant_id in variants:
                enriched = enrich_question_from_bank(question, hit)
                item["variant_id"] = hit.variant_id
                item["bank_question_id"] = hit.question_id
                if hit.tag and not item.get("tag"):
                    item["tag"] = hit.tag
                return hit.variant_id, enriched

        explicit_src = str(question.get("source_question_uid") or question.get("variant_source_uid") or "").strip()
        if explicit_src:
            for vid, v_rec in reversed(list(variants.items())):
                if v_rec.get("source_question_uid") == explicit_src:
                    return vid, question

        return "", question

    async def apply_variant_outcome(
        self,
        variant_id: str,
        status: str,
        *,
        student_answer: str = "",
        mastery_before: int | None = None,
    ) -> dict:
        """统一执行变式题判分后的状态落盘、WS广播、时间线提醒、知识图谱掌握度提升与错题遗忘曲线推进。"""
        variants = self.session.data.get("variants") or {}
        variant = variants.get(variant_id)
        if not variant or status not in ("right", "wrong"):
            return {}

        was_already_right = bool(variant.get("review_applied") or variant.get("status") == "right")
        subj = str(variant.get("subject") or "math")
        tag = str(variant.get("tag") or "")
        if mastery_before is None:
            mastery_before = get_node_mastery(subj, tag, self.session.data)["mastery"]

        updated = {
            **variant,
            "status": status,
            "student_answer": str(student_answer or "").strip(),
            "review_applied": was_already_right or status == "right",
            "graded_at": round(time.time(), 2),
        }
        self.session.data.setdefault("variants", {})[variant_id] = updated
        node_after = get_node_mastery(subj, tag, self.session.data)
        mastery_after = node_after["mastery"]
        updated["mastery_before"] = mastery_before
        updated["mastery_after"] = mastery_after
        updated["mastery_node_key"] = node_after["node_key"]

        await self.session.emit({"type": "variant.updated", **updated, "variant": updated})

        mistake_record = None
        if status == "right" and not was_already_right:
            tag_label = tag or "当前考点"
            await self.session.timeline("ok", f"变式题判定正确 · {tag_label} 掌握度上升")
            if self.mistakes is not None:
                mid = str(variant.get("source_mistake_id") or "").strip()
                if not mid and variant.get("source_question_uid"):
                    src_q = self.session.data.get("questions", {}).get(variant["source_question_uid"])
                    if src_q:
                        found = await asyncio.to_thread(
                            self.mistakes.find_mistake_for_question,
                            src_q,
                            subject=subj,
                        )
                        if found:
                            mid = found["mistake_id"]
                if mid and await asyncio.to_thread(self.mistakes.get_mistake, mid) is not None:
                    mistake_record = await asyncio.to_thread(
                        self.mistakes.review,
                        mid,
                        "correct",
                        user_answer=student_answer,
                    )
                    summary = await asyncio.to_thread(self.mistakes.summary_payload)
                    await self.session.emit({"type": "mistakes.updated", **summary})

        return {
            "variant": updated,
            "mastery_before": mastery_before,
            "mastery_after": mastery_after,
            "node": node_after,
            "mistake_record": mistake_record,
        }

    async def grade_question(self, cid, question, crop):
        cap = self.captures[cid]
        item = cap["items"][question["id"]]
        if cap.get("match") and "primary_area_index" in crop:
            match = cap["match"]
            page = match.template.page
            proj_h = cap.get("projection_homography")
            if proj_h is None:
                proj_h = match.homography
            item.update(annotation_geometry(
                question, proj_h, page["width_px"], page["height_px"],
                crop.get("primary_area_index", 0), crop.get("ink_bbox"),
            ))
        question = {**question, "passage": item.get("passage", "")}
        matched_variant_id, question = self._resolve_variant_for_question(question, item)
        uid = item["question_uid"]
        if matched_variant_id and uid in self.session.data.get("questions", {}):
            self.session.data["questions"][uid]["variant_id"] = matched_variant_id
            if question.get("tag") and not self.session.data["questions"][uid].get("tag"):
                self.session.data["questions"][uid]["tag"] = question["tag"]
        context = {"capture_id": cid, "question_uid": uid}
        raw, low, blank = "", False, crop["is_blank"]
        verdict_status = None
        explained = ""
        verdict_data = None
        recorded_mistake_id = None

        async def verdict(data, source):
            nonlocal verdict_status, verdict_data, recorded_mistake_id
            if verdict_status is not None:
                return
            if low:
                data = {**data, "status": "uncertain", "error_note": "手写识别不确定，请确认作答内容。"}
            elif blank:
                data = {**data, "status": "blank", "student_display": ""}
            elif question["type"] == "writing" and data["status"] != "uncertain":
                data = {**data, "status": "blank"}
            verdict_data, verdict_status = data, data["status"]
            elapsed_ms = elapsed(cap["started"])
            if "first_verdict" not in cap["timings_ms"]:
                cap["timings_ms"]["first_verdict"] = elapsed_ms
                timing("first_verdict", elapsed_ms, capture_id=cid)
            cap["timings_ms"]["all_verdicts"] = elapsed_ms
            cap["verdict_count"] += 1
            if cap["verdict_count"] == cap["question_count"]:
                timing("all_verdicts", elapsed_ms, capture_id=cid)
            timing("verdict", elapsed_ms, **context)
            answer_quads = item["answer_quads"]
            index = item.get("primary_area_index", 0)
            area_quad = answer_quads[min(index, len(answer_quads) - 1)] if answer_quads else None
            error_quad = (item.get("ink_quad") or area_quad) if verdict_status == "wrong" else None
            # 展示模型实时求出的答案，不再将模板答案作为正确答案发送给前端。
            reference = data.get("model_answer") or ""
            variant_mastery_before = None
            if matched_variant_id and verdict_status in ("right", "wrong"):
                v_rec = (self.session.data.get("variants") or {}).get(matched_variant_id)
                if v_rec:
                    variant_mastery_before = get_node_mastery(
                        str(v_rec.get("subject") or "math"),
                        str(v_rec.get("tag") or ""),
                        self.session.data,
                    )["mastery"]
            await self.session.emit(
                {
                    "type": "question.verdict",
                    **context,
                    "status": verdict_status,
                    "is_blank": blank,
                    "source": source,
                    "student_display": data.get("student_display") or raw,
                    "model_answer": data.get("model_answer"),
                    "reference_display": reference,
                    "tag": question.get("tag", ""),
                    "variant_id": matched_variant_id or "",
                    "mark_pos": item["mark_pos"],
                    "mark_quad": item.get("mark_quad"),
                    "primary_area_index": item.get("primary_area_index", 0),
                    "error_quad": error_quad,
                    "error_note": data.get("error_note"),
                    "error_step_desc": data.get("error_step_desc"),
                    "step_diagnosis": data.get("step_diagnosis"),
                }
            )
            if verdict_status == "wrong" and self.mistakes is not None and not matched_variant_id:
                subj = (
                    self.session.data.get("captures", {}).get(cid, {}).get("subject")
                    or (cap["match"].template.paper.get("subject") if cap.get("match") else None)
                    or question.get("subject")
                    or "math"
                )
                rec = await asyncio.to_thread(
                    self.mistakes.record_wrong_question,
                    question,
                    subject=subj,
                    student_answer=data.get("student_display") or raw,
                    model_answer=data.get("model_answer") or reference,
                    error_note=data.get("error_note") or "",
                    error_step_desc=data.get("error_step_desc") or "",
                    explain_text=explained or question.get("analysis") or "",
                    board_steps=data.get("board_steps") or [],
                )
                recorded_mistake_id = rec["mistake_id"]
                summary = await asyncio.to_thread(self.mistakes.summary_payload)
                await self.session.emit({"type": "mistakes.updated", **summary})
            if matched_variant_id and verdict_status in ("right", "wrong"):
                await self.apply_variant_outcome(
                    matched_variant_id,
                    verdict_status,
                    student_answer=data.get("student_display") or raw,
                    mastery_before=variant_mastery_before,
                )

        prefetcher = cap.get("_active_prefetcher") or cap.get("prefetcher")
        handle = None
        try:
            start = perf_counter()
            if prefetcher is not None and cap.get("freeform"):
                handle = prefetcher.take(question, crop)
            if handle is not None:
                await handle.hwr_done.wait()
                if handle.hwr_error is not None:
                    raise handle.hwr_error
                raw, low, blank = handle.raw, handle.low, handle.blank
                hwr_ms = handle.hwr_ms
            else:
                if cap.get("freeform"):
                    # 无模板模式下：经 ink gate 确认空白时直接 0ms 跳过 HWR；非空白则跑 HWR 并在选择题下融合 Spotting 预提取结果
                    if crop.get("is_blank"):
                        raw, low, blank = "", False, True
                    else:
                        pre_hw = (crop.get("pre_ocr_handwriting") or "").strip()
                        if crop.get("blocks"):
                            raw, low = await self.hwr.recognize(crop["blocks"], question["type"], freeform=True)
                            if question["type"] == "choice":
                                raw, low = merge_freeform_choice_result(
                                    raw,
                                    low,
                                    pre_hw,
                                    ink_pixels=crop.get("clean_ink_pixels", 0),
                                    pre_ocr_confident=crop.get("pre_ocr_confident", False),
                                )
                            elif not raw.strip() and pre_hw:
                                raw, low = pre_hw, False
                            blank = not raw.strip() and not low
                        else:
                            raw, low = pre_hw, False
                            blank = not raw
                elif not blank:
                    raw, low = await self.hwr.recognize(crop["blocks"], question["type"])
                    blank = not raw.strip() and not low
                hwr_ms = elapsed(start)
            cap["timings_ms"].setdefault("hwr", {})[uid] = hwr_ms
            timing("hwr", hwr_ms, **context)
            await self.session.emit(
                {
                    "type": "question.ocr",
                    **context,
                    "is_blank": blank,
                    "student_raw": raw,
                    "student_lines": [
                        {"text": line, "latex": None, "low_confidence": low, "quad": None}
                        for line in raw.splitlines()
                    ],
                }
            )
            if blank and not low and question["type"] != "writing":
                await verdict({"status": "blank", "student_display": ""}, "local")
            else:
                use_bank = bool(getattr(self.settings, "question_bank_enabled", True)) and bool(
                    question.get("reference_answer") not in (None, "", [])
                )
                bank_instant = (
                    local_bank_verdict(question, raw, blank=blank, low_confidence=low)
                    if use_bank
                    else None
                )
                if (
                    bank_instant is None
                    and use_bank
                    and matched_variant_id
                    and not blank
                    and not low
                    and raw.strip()
                ):
                    v_rec = (self.session.data.get("variants") or {}).get(matched_variant_id)
                    if v_rec:
                        chk = check_variant_answer(v_rec, raw)
                        if chk["correct"] or (
                            v_rec.get("subject") == "math"
                            and parse_answer_roots(raw) is not None
                            and parse_answer_roots(v_rec.get("answer")) is not None
                        ):
                            bank_instant = {
                                "status": chk["status"],
                                "model_answer": chk["model_answer"],
                                "student_display": chk["student_display"],
                                "error_note": chk["error_note"],
                                "board_steps": [],
                            }
                if bank_instant is not None:
                    # 题库秒判路径：先 0ms 立即在画面上画出红勾/红叉，再用标准答案驱动云端真流式产出讲解。
                    await verdict(bank_instant, "bank")
                    if handle is not None and handle.explain_only:
                        while True:
                            kind, payload = await handle.queue.get()
                            if kind == "done":
                                break
                            if kind == "error":
                                raise payload
                            if payload and not explained:
                                payload = payload.lstrip()
                            if payload:
                                explained += payload
                                await self.session.emit({"type": "question.explain_delta", **context, "delta": payload})
                    else:
                        if handle is not None:
                            await handle.cancel()
                            handle = None
                        messages = explain_with_bank_messages(
                            question,
                            raw,
                            bank_instant,
                            question_jpeg=crop.get("question_jpeg") if question.get("has_diagram") else None,
                        )
                        async for chunk in self.clients.stream(messages, **context):
                            if chunk and not explained:
                                chunk = chunk.lstrip()
                            if chunk:
                                explained += chunk
                                await self.session.emit({"type": "question.explain_delta", **context, "delta": chunk})
                else:
                    parser = FirstLineParser()

                    async def _consume_chunk(chunk):
                        nonlocal explained
                        data, text = parser.feed(chunk)
                        if data:
                            data = reconcile_verdict(data, question, raw, blank=blank, low=low)
                            inline_exp = data.pop("_explanation", None)
                            await verdict(data, "cloud_llm")
                            if inline_exp and not explained:
                                explained = inline_exp
                                await self.session.emit({"type": "question.explain_delta", **context, "delta": inline_exp})
                        if text and not explained:
                            text = text.lstrip()
                        if text:
                            explained += text
                            await self.session.emit({"type": "question.explain_delta", **context, "delta": text})

                    if handle is not None and not handle.explain_only:
                        while True:
                            kind, payload = await handle.queue.get()
                            if kind == "done":
                                break
                            if kind == "error":
                                raise payload
                            await _consume_chunk(payload)
                    else:
                        if handle is not None:
                            await handle.cancel()
                            handle = None
                        messages = judge_messages(
                            question,
                            raw,
                            blank,
                            low_confidence=low,
                            question_jpeg=crop.get("question_jpeg") if question.get("has_diagram") else None,
                            include_bank_answer=use_bank,
                        )
                        async for chunk in self.clients.stream(messages, **context):
                            await _consume_chunk(chunk)
                    data = parser.finish()
                    if data:
                        data = reconcile_verdict(data, question, raw, blank=blank, low=low)
                        inline_exp = data.pop("_explanation", None)
                        await verdict(data, "cloud_llm")
                        if inline_exp and not explained:
                            explained = inline_exp
                            await self.session.emit({"type": "question.explain_delta", **context, "delta": inline_exp})
        except (TimeoutError, httpx.TimeoutException):
            if verdict_status is not None:
                await self.session.error("EXPLANATION_FAILED", "判定已保留，讲解生成超时", **context)
            else:
                await self.session.error(
                    "CLOUD_LLM_TIMEOUT" if raw or blank else "HWR_TIMEOUT", "模型响应超时，请重试", **context
                )
        except Exception as error:  # 单题失败不得中断其他题目并留下后台 gather 任务。
            log.warning("题目处理失败 %s：%s", uid, type(error).__name__)
            if verdict_status is not None:
                await self.session.error("EXPLANATION_FAILED", "判定已保留，讲解暂不可用", **context)
            else:
                await self.session.error("MODEL_RESPONSE_ERROR", "识别或判题服务暂不可用，请重试", **context)
        finally:
            if handle is not None:
                await handle.cancel()
        if verdict_status is None:
            # 空白是真实可确定的状态；网络失败不能把其他学生答案伪判为错误。
            if blank:
                await verdict({"status": "blank", "student_display": ""}, "local")
            else:
                self.session.data["questions"][uid]["status"] = "idle"
        board_steps = (verdict_data or {}).get("board_steps", [])
        if (
            verdict_status == "wrong"
            and self.mistakes is not None
            and recorded_mistake_id
            and (explained or board_steps)
        ):
            await asyncio.to_thread(
                self.mistakes.update_explanation,
                recorded_mistake_id,
                explain_text=explained,
                board_steps=board_steps,
            )
            summary = await asyncio.to_thread(self.mistakes.summary_payload)
            await self.session.emit({"type": "mistakes.updated", **summary})
        await self.session.emit(
            {
                "type": "question.explain_done",
                **context,
                "full_text": explained,
                "board_steps": board_steps,
            }
        )
        return verdict_status

    async def capture_note(self, image=None, *, source="manual"):
        """抓拍课堂笔记页面，去重后异步执行 OCR 正文提取与预设模板评估打分。"""
        async with self.capture_lock:
            started = perf_counter()
            if image is None:
                image = await asyncio.to_thread(self.camera.latest)
            if image is None or image.size == 0:
                raise ValueError("没有可抓拍图像")
            pre_rectified = await asyncio.to_thread(rectify_paper, image)
            fingerprint = await asyncio.to_thread(freeform_fingerprint_from_warped, pre_rectified[0])
            async with self.detector_lock:
                self.stability.lock(image)
            if fingerprint:
                for old_id, old in reversed(self.note_captures.items()):
                    if not await asyncio.to_thread(same_answers, fingerprint, old.get("fingerprint", [])):
                        continue
                    self.note_captures.move_to_end(old_id)
                    self.detection_state = {**self.detection_state, "stability": "locked", "reason": "duplicate"}
                    await self.session.emit({"type": "note.reused", "note_id": old_id, "source": source})
                    cur_status = self.session.data["notes"].get(old_id, {}).get("status")
                    if cur_status == "failed" and old_id not in self.note_tasks:
                        self.spawn_note(old_id, self._process_note(old_id))
                    w, h = old.get("display_size") or (old["image"].shape[1], old["image"].shape[0])
                    return {
                        "note_id": old_id,
                        "image_url": f"/api/notes/{old_id}.jpg",
                        "width": w,
                        "height": h,
                        "reused": True,
                    }

            display_image, _, _ = await asyncio.to_thread(
                _prepare_display_image, image, None, pre_rectified
            )
            ok, encoded = await asyncio.to_thread(cv2.imencode, ".jpg", display_image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise ValueError("图像编码失败")
            note_id = "note_" + uuid4().hex[:14]
            height, width = display_image.shape[:2]
            url = f"/api/notes/{note_id}.jpg"
            self.note_captures[note_id] = {
                "image": image,
                "jpeg": encoded.tobytes(),
                "display_size": (width, height),
                "fingerprint": fingerprint,
                "pre_rectified": pre_rectified,
                "started": started,
                "timings_ms": {"capture": elapsed(started)},
            }
            while len(self.note_captures) > 20:
                old_id, _ = self.note_captures.popitem(last=False)
                task = self.note_tasks.get(old_id)
                if task:
                    task.cancel()
                self.session.data["notes"].pop(old_id, None)
            timing("note_capture", self.note_captures[note_id]["timings_ms"]["capture"], note_id=note_id)
            await self.session.emit(
                {
                    "type": "note.captured",
                    "note_id": note_id,
                    "image_url": url,
                    "image_width": width,
                    "image_height": height,
                    "ts": time.strftime("%H:%M:%S"),
                    "captured_at": time.time(),
                    "source": source,
                    "status": "ocr",
                    "ocr_text": "",
                }
            )
            await self.session.timeline("detect", "已抓拍笔记页面，正在提取正文…")
            self.spawn_note(note_id, self._process_note(note_id))
            return {"note_id": note_id, "image_url": url, "width": width, "height": height}

    async def _process_note(self, note_id: str):
        cap = self.note_captures.get(note_id)
        if cap is None:
            return
        try:
            ocr_started = perf_counter()
            ocr_text, ocr_source = await self.page_ocr.extract_plain_text(
                cap["image"], pre_rectified=cap.get("pre_rectified")
            )
            cap["timings_ms"]["ocr"] = elapsed(ocr_started)
            await self.session.emit(
                {
                    "type": "note.ocr_done",
                    "note_id": note_id,
                    "ocr_text": ocr_text,
                    "ocr_source": ocr_source,
                    "status": "evaluating",
                }
            )

            eval_started = perf_counter()
            if len(re.sub(r"\s+", "", ocr_text)) < 4:
                result = blank_note_evaluation(ocr_text)
            else:
                messages = note_eval_messages(ocr_text)
                raw_out = ""
                try:
                    async for chunk in self.clients.stream(
                        messages,
                        max_tokens=1200,
                        response_format=NOTE_EVAL_RESPONSE_FORMAT,
                        temperature=0.2,
                        note_id=note_id,
                    ):
                        raw_out += chunk
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (400, 422):
                        raw_out = ""
                        async for chunk in self.clients.stream(
                            messages, max_tokens=1200, temperature=0.2, note_id=note_id
                        ):
                            raw_out += chunk
                    else:
                        raise
                result = parse_note_evaluation(raw_out)
            cap["timings_ms"]["eval"] = elapsed(eval_started)
            cap["timings_ms"]["total"] = elapsed(cap["started"])
            await self.session.emit(
                {
                    "type": "note.evaluated",
                    "note_id": note_id,
                    "status": "done",
                    "timings_ms": dict(cap["timings_ms"]),
                    **result,
                }
            )
            await self.session.timeline(
                "ok",
                f"笔记检查完成 · {result['detected_topic']} · {result['score']}分（{result['grade']}）",
            )
        except asyncio.CancelledError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            log.warning("笔记检查超时 %s", note_id)
            await self.session.emit(
                {
                    "type": "note.failed",
                    "note_id": note_id,
                    "status": "failed",
                    "error_message": "笔记评估响应超时，请点击重新抓拍",
                }
            )
            await self.session.error("NOTE_EVAL_TIMEOUT", "笔记检查超时，请重试")
        except Exception as exc:  # noqa: BLE001
            log.warning("笔记检查失败 %s：%s", note_id, type(exc).__name__)
            await self.session.emit(
                {
                    "type": "note.failed",
                    "note_id": note_id,
                    "status": "failed",
                    "error_message": "笔记识别或评估暂不可用，请重试",
                }
            )
            await self.session.error("NOTE_EVAL_FAILED", "笔记识别或评估暂不可用，请重试")
