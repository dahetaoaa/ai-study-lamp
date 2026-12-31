"""FastAPI单进程入口：HTTP、单条多路WS、静态前端。"""

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Literal

import cv2
import httpx
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import ROOT, Settings
from app.engine import Engine
from app.grading.client import ModelClients
from app.grading.printer import print_variant_receipt
from app.grading.variant import (
    VariantVerificationError,
    check_variant_answer,
    generate_verified_variant,
)
from app.knowledge.service import get_overview_payload, get_subject_graph, normalize_term
from app.mistakes import HomeworkMistakeStore
from app.mistakes.store import normalize_subject
from app.notes import NOTE_TEMPLATE
from app.state import Session
from app.vision.camera import Camera
from app.vision.matcher import TemplateLibrary
from app.vision.posture import ISSUE_META, PostureSession, PostureThresholds, create_posture_engine
from app.vision.recorder import Recorder, RecordingError
from app.vocab import VocabController
from app.voice.controller import VoiceController
from app.voice.vad import SileroVAD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
# HTTP请求日志可能包含代理参数，禁用第三方逐请求INFO输出。
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class RecordingRequest(BaseModel):
    label: str = Field(default="", max_length=100)


class SnapshotRequest(BaseModel):
    grade: bool = True


class MistakeReviewRequest(BaseModel):
    result: str = Field(..., min_length=1, max_length=32)
    user_answer: str = Field(default="", max_length=2000)


class CompanionConfigRequest(BaseModel):
    enabled: bool | None = None
    voice_enabled: bool | None = None


class VariantGenerateRequest(BaseModel):
    question_uid: str | None = Field(default=None, max_length=120)
    mistake_id: str | None = Field(default=None, max_length=120)
    tag: str | None = Field(default=None, max_length=200)
    stem: str | None = Field(default=None, max_length=4000)
    subject: Literal["math", "en"] | None = None
    qtype: Literal["choice", "fill", "math", "text"] | None = None
    options: list[Annotated[str, Field(max_length=2000)]] | None = Field(default=None, max_length=8)
    error_note: str | None = Field(default=None, max_length=500)
    error_step_desc: str | None = Field(default=None, max_length=500)
    auto_print: bool = False


class VariantCheckRequest(BaseModel):
    user_answer: str = Field(..., min_length=1, max_length=2000)


def decode_image(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0] * image.shape[1] > 24_000_000:
        raise ValueError("图像无效或像素过大")
    return image


def create_app(settings=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        cv2.setNumThreads(settings.opencv_threads)
        app.state.session = Session(settings)
        app.state.library = TemplateLibrary(settings.templates_dir, settings.fixture_template)
        await asyncio.to_thread(app.state.library.load)
        app.state.clients = ModelClients(settings)
        app.state.camera = Camera(settings)
        mistakes_path = settings.homework_mistakes_path
        if mistakes_path is None and settings.templates_dir != ROOT / "data/templates":
            mistakes_path = settings.templates_dir / "homework_mistakes.json"
        app.state.mistakes = HomeworkMistakeStore(mistakes_path)
        app.state.session.data["mistakes_review"] = await asyncio.to_thread(
            app.state.mistakes.summary_payload
        )
        app.state.engine = Engine(
            settings,
            app.state.session,
            app.state.camera,
            app.state.library,
            app.state.clients,
            mistakes=app.state.mistakes,
        )
        app.state.recorder = Recorder(settings, app.state.camera, app.state.engine.stability.parameters())
        app.state.engine.recorder = app.state.recorder
        app.state.voice = VoiceController(settings, app.state.session, app.state.clients)
        app.state.engine.set_voice(app.state.voice)
        app.state.voice.companion_state_provider = app.state.engine.companion.state_payload
        app.state.vocab = VocabController(app.state.session, app.state.voice)
        app.state.voice.vocab_handler = app.state.vocab.submit_answer
        app.state.voice.vocab_context_provider = app.state.vocab.current_asr_context
        app.state.stream_count = 0
        app.state.resized_cache = {}
        app.state.posture_engine = create_posture_engine(settings)
        app.state.camera.start()
        await asyncio.gather(app.state.clients.warmup(), app.state.voice.stt.warmup())
        if settings.tts_warmup:
            # 完整短句走真实流式路径，模型加载/CUDA graph捕获不落到首次对话。
            await app.state.voice.tts.warmup()
        await app.state.engine.start()
        try:
            yield
        finally:
            await app.state.engine.close()
            await app.state.vocab.close()
            try:
                await asyncio.to_thread(app.state.recorder.stop, "shutdown")
            except RecordingError:
                logging.getLogger(__name__).exception("录制退出未完成")
            await app.state.voice.close()
            await asyncio.to_thread(app.state.posture_engine.close)
            await asyncio.to_thread(app.state.camera.stop)
            await app.state.clients.http.aclose()

    app = FastAPI(title="AI学习台灯", lifespan=lifespan)

    @app.get("/api/health")
    async def health():
        state = app.state
        frame = state.camera.frame
        models = {
            **state.clients.health,
            "stt": state.voice.stt.available,
            "tts": state.voice.tts.available,
            "vad": SileroVAD().available and all(not v.vad.failed for v in state.voice.inputs),
        }
        return {
            "ok": all(models[k] for k in ("hwr_vllm", "cloud_llm", "stt", "tts", "vad"))
            and bool(state.engine.monitor_task and not state.engine.monitor_task.done())
            and state.engine.detection_state.get("reason") not in ("detector_error", "no_camera", "camera_stalled"),
            "platform": sys.platform,
            "camera": {
                "ok": state.camera.thread.is_alive(),
                "backend": state.camera.backend,
                "res": [frame.shape[1], frame.shape[0]],
            },
            "auto_detection": {
                "running": bool(state.engine.monitor_task and not state.engine.monitor_task.done()),
                "enabled": state.session.data["mode"]["auto_capture"],
                "state": state.engine.detection_state,
            },
            "models": models,
            "templates_count": len(state.library.papers),
            "details": {
                "ocr_vllm": f"{settings.ocr_model} (Spotting:) 线上常驻整页无模板OCR与题框提取" if models.get("ocr_vllm") else "未开启独立OCR服务时自动回退多模态VLM",
                "freeform_ocr_enabled": settings.freeform_ocr_enabled,
                "freeform_only": settings.freeform_only,
                "question_bank_enabled": settings.question_bank_enabled,
                "question_bank_size": len(state.engine.question_bank.entries),
                "voice": "TTS可由TTS_WARMUP启动预热；失败标红但保留文字服务。远程STT不在后端加载。",
                "tts_warmed": state.voice.tts.warmed,
                "tts_warmup_ms": state.voice.tts.warmup_ms,
                "tts_provider": settings.tts_provider,
                "tts_sample_rate": state.voice.tts.sample_rate,
                "tts_speed": settings.tts_speed,
                "tts_voice_mode": (
                    state.voice.tts.prompt_cache.get("mode", "continuation")
                    if state.voice.tts.prompt_cache is not None else
                    "voice_design" if settings.tts_provider == "voxcpm2" else settings.tts_provider
                ),
                "voice_loaded": {
                    "stt": state.voice.stt.model is not None,
                    "tts": state.voice.tts.model is not None,
                },
                "posture": {
                    "available": state.posture_engine.available,
                    **state.posture_engine.model_info,
                },
            },
        }

    @app.get("/api/templates")
    async def templates():
        return {
            "papers": [
                {
                    "paper_id": p["paper_id"],
                    "title": p["title"],
                    "subject": p["subject"],
                    "page_count": len(p["pages"]),
                    "question_count": sum(len(pg["questions"]) for pg in p["pages"]),
                }
                for p in app.state.library.papers.values()
            ]
        }

    @app.get("/api/templates/{paper_id}")
    async def template(paper_id: str):
        if paper_id not in app.state.library.papers:
            raise HTTPException(404, "模板不存在")
        return app.state.library.papers[paper_id]

    @app.get("/api/session/state")
    async def session_state():
        app.state.session.data["recording"] = app.state.recorder.status()
        app.state.session.data["companion"] = app.state.engine.companion.state_payload()
        app.state.session.data["mistakes_review"] = await asyncio.to_thread(
            app.state.mistakes.summary_payload
        )
        return app.state.session.snapshot()

    @app.get("/api/companion/state")
    async def companion_state():
        state = app.state.engine.companion.state_payload()
        app.state.session.data["companion"] = state
        return state

    @app.post("/api/companion/config")
    async def companion_config(body: CompanionConfigRequest):
        state = app.state.engine.companion.set_config(
            enabled=body.enabled,
            voice_enabled=body.voice_enabled,
        )
        await app.state.session.emit({"type": "companion.state", **state})
        return {"ok": True, **state, "companion": state}

    @app.post("/api/companion/trigger-phone")
    async def companion_trigger_phone():
        state = await app.state.engine.companion.trigger_phone_alert(source="manual")
        return {"ok": True, **state, "companion": state}

    @app.post("/api/questions/clear")
    async def clear_recognized_questions():
        return await app.state.engine.clear_recognized_questions()

    @app.get("/api/knowledge/overview")
    async def knowledge_overview(term: str | None = Query(None)):
        if term is not None:
            app.state.session.data["learning_term"] = normalize_term(term)
        app.state.session.data["companion"] = app.state.engine.companion.state_payload()
        mr_stats = await asyncio.to_thread(app.state.mistakes.stats)
        cur_mr = app.state.session.data.get("mistakes_review")
        if isinstance(cur_mr, dict):
            cur_mr.update(mr_stats)
        else:
            app.state.session.data["mistakes_review"] = {"items": [], **mr_stats}
        return get_overview_payload(app.state.session.data, term=term)

    @app.get("/api/knowledge/graph/{subject}")
    async def knowledge_graph(subject: str, term: str | None = Query(None)):
        if subject not in ("math", "en"):
            raise HTTPException(404, "不支持的学科图谱")
        if term is not None:
            app.state.session.data["learning_term"] = normalize_term(term)
        return get_subject_graph(subject, app.state.session.data, term=term)

    @app.get("/api/vocab/catalog")
    async def vocab_catalog():
        cat = app.state.vocab.bank.catalog()
        cat["mistakes"] = app.state.vocab.mistakes.list_mistakes()
        cat["mistakes_count"] = app.state.vocab.mistakes.count()
        return cat

    @app.get("/api/vocab/unit/{unit_id}")
    async def vocab_unit(unit_id: str):
        if unit_id == "mistakes":
            words = app.state.vocab.mistakes.list_mistakes()
            return {"unit_id": "mistakes", "label": "单词错题本", "words": words}
        if unit_id not in app.state.vocab.bank.units:
            raise HTTPException(404, "单元不存在")
        label, words = app.state.vocab.bank.unit_words(unit_id)
        return {"unit_id": unit_id, "label": label, "words": words}

    @app.get("/api/vocab/mistakes")
    async def vocab_mistakes():
        return {
            "mistakes": app.state.vocab.mistakes.list_mistakes(),
            "count": app.state.vocab.mistakes.count(),
        }

    @app.delete("/api/vocab/mistakes/{word_key}")
    async def vocab_delete_mistake(word_key: str):
        await app.state.vocab.remove_mistake(word_key)
        return {"ok": True, "count": app.state.vocab.mistakes.count()}

    @app.get("/api/mistakes")
    async def list_homework_mistakes(
        filter: str = Query("all"),
        subject: str = Query("all"),
    ):
        flt = filter.strip().lower()
        subj = subject.strip().lower()
        if flt not in ("due", "all", "mastered", "active"):
            raise HTTPException(400, "filter 参数仅支持 due | all | mastered")
        if subj not in ("all", "math", "en"):
            raise HTTPException(400, "subject 参数仅支持 all | math | en")
        items, stats, overall = await asyncio.to_thread(
            app.state.mistakes.list_payload,
            filter_mode=flt,
            subject=subj,
        )
        app.state.session.data["mistakes_review"] = overall
        return {
            "items": items,
            "filter": flt,
            "subject": subj,
            **stats,
            "stats": stats,
            "overall_stats": {
                "due_count": overall["due_count"],
                "active_count": overall["active_count"],
                "mastered_count": overall["mastered_count"],
                "freshness_pct": overall["freshness_pct"],
            },
        }

    @app.post("/api/mistakes/{mistake_id}/review")
    async def review_homework_mistake(mistake_id: str, body: MistakeReviewRequest):
        try:
            record = await asyncio.to_thread(
                app.state.mistakes.review_mistake,
                mistake_id,
                body.result,
                user_answer=body.user_answer,
            )
        except KeyError as exc:
            raise HTTPException(404, "错题记录不存在") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        summary = await asyncio.to_thread(app.state.mistakes.summary_payload)
        await app.state.session.emit({"type": "mistakes.updated", **summary})
        stats = {
            "due_count": summary["due_count"],
            "active_count": summary["active_count"],
            "mastered_count": summary["mastered_count"],
            "freshness_pct": summary["freshness_pct"],
        }
        return {
            "ok": True,
            "item": record,
            "record": record,
            **stats,
            "stats": stats,
        }

    @app.delete("/api/mistakes/{mistake_id}")
    async def delete_homework_mistake(mistake_id: str):
        removed = await asyncio.to_thread(app.state.mistakes.remove_mistake, mistake_id)
        if not removed:
            raise HTTPException(404, "错题记录不存在")
        summary = await asyncio.to_thread(app.state.mistakes.summary_payload)
        await app.state.session.emit({"type": "mistakes.updated", **summary})
        stats = {
            "due_count": summary["due_count"],
            "active_count": summary["active_count"],
            "mastered_count": summary["mastered_count"],
            "freshness_pct": summary["freshness_pct"],
        }
        return {"ok": True, "mistake_id": mistake_id, **stats, "stats": stats}

    @app.get("/api/variants")
    async def list_variants(
        question_uid: str | None = Query(None),
        subject: str | None = Query(None),
    ):
        variants_map = app.state.session.data.get("variants") or {}
        items = list(variants_map.values())
        if question_uid:
            items = [v for v in items if v.get("source_question_uid") == question_uid]
        if subject is not None:
            subj = subject.strip().lower()
            if subj not in ("math", "en"):
                raise HTTPException(400, "subject 参数仅支持 math | en")
            items = [v for v in items if v.get("subject") == subj]
        return {"items": items, "variants": items, "count": len(items)}

    @app.post("/api/variants/generate")
    async def generate_variant(body: VariantGenerateRequest):
        session_data = app.state.session.data
        source_payload: dict = {}

        if body.question_uid:
            q = (session_data.get("questions") or {}).get(body.question_uid)
            if q is None and not body.stem and not body.mistake_id:
                raise HTTPException(404, "原题不存在")
            if q is not None:
                cap = (session_data.get("captures") or {}).get(q.get("capture_id"), {})
                subj = normalize_subject(
                    body.subject or cap.get("subject") or q.get("subject"),
                    str(q.get("stem") or q.get("short_stem") or ""),
                )
                matched_mk = await asyncio.to_thread(
                    app.state.mistakes.find_mistake_for_question,
                    q,
                    subject=subj,
                )
                source_payload = {
                    "question_uid": body.question_uid,
                    "mistake_id": body.mistake_id or (matched_mk["mistake_id"] if matched_mk else ""),
                    "subject": subj,
                    "qtype": body.qtype or q.get("qtype") or q.get("type") or "fill",
                    "stem": body.stem or q.get("stem") or q.get("short_stem") or "",
                    "options": body.options if body.options is not None else q.get("options"),
                    "tag": body.tag or q.get("tag") or "",
                    "student_display": q.get("student_display") or q.get("student_raw") or "",
                    "error_note": body.error_note or q.get("error_note") or "",
                    "error_step_desc": body.error_step_desc or q.get("error_step_desc") or "",
                }

        if not source_payload and body.mistake_id:
            mk = await asyncio.to_thread(app.state.mistakes.get_mistake, body.mistake_id)
            if mk is None:
                raise HTTPException(404, "错题记录不存在")
            source_payload = {
                "question_uid": body.question_uid or "",
                "mistake_id": mk["mistake_id"],
                "subject": body.subject or mk["subject"],
                "qtype": body.qtype or mk.get("qtype") or "fill",
                "stem": body.stem or mk.get("stem") or "",
                "options": body.options if body.options is not None else mk.get("options"),
                "tag": body.tag or mk.get("tag") or "",
                "student_answer": mk.get("student_answer") or "",
                "error_note": body.error_note or mk.get("error_note") or "",
                "error_step_desc": body.error_step_desc or mk.get("error_step_desc") or "",
            }

        if not source_payload:
            if not (body.stem or body.tag):
                raise HTTPException(400, "请提供 question_uid、mistake_id、题干或考点标签")
            subj = normalize_subject(body.subject, str(body.stem or body.tag or ""))
            source_payload = {
                "question_uid": body.question_uid or "",
                "mistake_id": body.mistake_id or "",
                "subject": subj,
                "qtype": body.qtype or ("choice" if body.options else "fill"),
                "stem": body.stem or f"请围绕考点「{body.tag}」出一道典型练习题",
                "options": body.options,
                "tag": body.tag or "",
                "error_note": body.error_note or "",
                "error_step_desc": body.error_step_desc or "",
            }

        try:
            variant = await generate_verified_variant(source_payload, app.state.clients)
        except VariantVerificationError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (httpx.HTTPError, TimeoutError) as exc:
            raise HTTPException(502, "变式题模型服务暂不可用，请稍后重试") from exc

        if app.state.session.data is not session_data:
            raise HTTPException(409, "会话已重置，请重新生成变式题")

        print_result = None
        if body.auto_print:
            print_result = await asyncio.to_thread(
                print_variant_receipt,
                variant,
                settings.thermal_printer_device,
            )
            variant["printed"] = bool(print_result["printed"])
            variant["print_mode"] = print_result["mode"]

        if app.state.session.data is not session_data:
            raise HTTPException(409, "会话已重置，请重新生成变式题")
        app.state.engine.question_bank.register_dynamic(variant)
        await app.state.session.emit({"type": "variant.created", **variant, "variant": variant})
        await app.state.session.timeline("grade", f"已生成同考点变式题 · {variant['tag']}（{variant['verified_by']} 验算通过）")
        return {
            "ok": True,
            "variant_id": variant["variant_id"],
            "variant": variant,
            "print_result": print_result,
        }

    @app.post("/api/variants/{variant_id}/print")
    async def print_variant(variant_id: str):
        variants_map = app.state.session.data.get("variants") or {}
        variant = variants_map.get(variant_id)
        if variant is None:
            raise HTTPException(404, "变式题不存在")
        print_result = await asyncio.to_thread(
            print_variant_receipt,
            variant,
            settings.thermal_printer_device,
        )
        current = (app.state.session.data.get("variants") or {}).get(variant_id)
        if current is None:
            raise HTTPException(409, "会话已重置，变式题已过期")
        updated = {
            **current,
            "printed": bool(current.get("printed") or print_result["printed"]),
            "print_mode": print_result["mode"],
        }
        await app.state.session.emit({"type": "variant.updated", **updated, "variant": updated})
        return {
            "ok": True,
            "variant_id": variant_id,
            **print_result,
            "variant": updated,
        }

    @app.post("/api/variants/{variant_id}/check")
    async def check_variant(variant_id: str, body: VariantCheckRequest):
        variants_map = app.state.session.data.get("variants") or {}
        variant = variants_map.get(variant_id)
        if variant is None:
            raise HTTPException(404, "变式题不存在")
        try:
            check_res = check_variant_answer(variant, body.user_answer)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        outcome = await app.state.engine.apply_variant_outcome(
            variant_id,
            check_res["status"],
            student_answer=check_res["student_display"],
        )
        updated = outcome.get("variant") or variant
        return {
            "ok": True,
            "variant_id": variant_id,
            "status": check_res["status"],
            "correct": check_res["correct"],
            "student_answer": check_res["student_display"],
            "answer": updated["answer"],
            "answer_display": updated["answer_display"],
            "error_note": check_res["error_note"],
            "variant": updated,
            "mastery_before": outcome.get("mastery_before"),
            "mastery_after": outcome.get("mastery_after"),
            "node": outcome.get("node"),
            "mistake_updated": outcome.get("mistake_record"),
        }

    async def recording_call(fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except RecordingError as error:
            raise HTTPException(error.status, str(error)) from error

    def recording_origin(request):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "录制操作只允许来自当前页面")

    @app.get("/api/debug/recordings")
    async def recordings():
        return {"state": app.state.recorder.status(), "clips": await recording_call(app.state.recorder.list)}

    @app.post("/api/debug/recordings/start")
    async def recording_start(body: RecordingRequest, request: Request):
        recording_origin(request)
        result = await recording_call(app.state.recorder.start, body.label)
        app.state.recorder.note("initial_state", mode=dict(app.state.session.data["mode"]),
                                detection=dict(app.state.engine.detection_state))
        await app.state.session.emit({"type": "recording.state", **result})
        return result

    @app.post("/api/debug/recordings/stop")
    async def recording_stop(body: RecordingRequest, request: Request):
        recording_origin(request)
        result = await recording_call(app.state.recorder.stop)
        await app.state.session.emit({"type": "recording.state", **result})
        return result

    @app.post("/api/debug/recordings/mark")
    async def recording_mark(body: RecordingRequest, request: Request):
        recording_origin(request)
        return await recording_call(app.state.recorder.mark)

    @app.get("/api/debug/recordings/{record_id}/{name}")
    async def recording_file(record_id: str, name: str):
        path = await recording_call(app.state.recorder.file, record_id, name)
        return FileResponse(path, filename=f"{record_id}-{name}", headers={"Cache-Control": "no-store"})

    @app.post("/api/camera/snapshot")
    async def snapshot(body: SnapshotRequest):
        return await app.state.engine.capture(grade=body.grade)

    @app.post("/api/camera/capture")
    async def capture_browser_frame(
        file: UploadFile = File(...),
        grade: bool = Form(True),
        target: Literal["homework", "notes"] = Form("homework"),
    ):
        data = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "图片不能超过20MB")
        try:
            image = await asyncio.to_thread(decode_image, data)
        except (ValueError, cv2.error):
            raise HTTPException(400, "请上传有效的JPG或PNG图片")
        if target == "notes":
            return await app.state.engine.capture_note(image, source="manual")
        return await app.state.engine.capture(image, grade, source="manual")

    @app.post("/api/debug/inject-image")
    async def inject(file: UploadFile = File(...), grade: bool = Form(True)):
        data = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "图片不能超过20MB")
        try:
            image = await asyncio.to_thread(decode_image, data)
        except (ValueError, cv2.error):
            raise HTTPException(400, "请上传有效的JPG或PNG图片")
        if app.state.camera.backend == "mock":
            await asyncio.to_thread(app.state.camera.inject, image)
        return await app.state.engine.capture(image, grade)

    @app.get("/api/captures/{capture_id}.jpg")
    async def capture_image(capture_id: str):
        cap = app.state.engine.captures.get(capture_id)
        if cap is None:
            raise HTTPException(404, "抓拍已过期或不存在")
        return Response(
            cap["jpeg"],
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/api/notes/template")
    async def notes_template():
        return NOTE_TEMPLATE

    @app.post("/api/notes/capture")
    async def notes_capture():
        try:
            return await app.state.engine.capture_note(source="manual")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/notes/upload")
    async def notes_upload(file: UploadFile = File(...)):
        data = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "图片不能超过20MB")
        try:
            image = await asyncio.to_thread(decode_image, data)
        except (ValueError, cv2.error):
            raise HTTPException(400, "请上传有效的JPG或PNG图片")
        if app.state.camera.backend == "mock":
            await asyncio.to_thread(app.state.camera.inject, image)
        return await app.state.engine.capture_note(image, source="upload")

    @app.get("/api/notes/{note_id}.jpg")
    async def note_image(note_id: str):
        cap = app.state.engine.note_captures.get(note_id)
        if cap is None:
            raise HTTPException(404, "笔记抓拍已过期或不存在")
        return Response(
            cap["jpeg"],
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    def resize_jpeg(jpeg, width):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        resized = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])))
        return cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()

    @app.get("/api/camera/stream")
    async def stream(
        request: Request, fps: int = Query(20, ge=1, le=20), width: int = Query(1280, ge=320, le=1920)
    ):
        if app.state.stream_count >= 6:
            raise HTTPException(429, "同时开启的相机预览路数已达上限（6路）")
        app.state.stream_count += 1

        async def frames():
            last = -1
            try:
                while not await request.is_disconnected():
                    seq, jpeg = app.state.camera.preview()
                    if seq != last and jpeg:
                        if width != 1280:
                            key = (seq, width)
                            task = app.state.resized_cache.get(key)
                            if task is None:
                                task = asyncio.create_task(asyncio.to_thread(resize_jpeg, jpeg, width))
                                app.state.resized_cache[key] = task
                            jpeg = await asyncio.shield(task)
                            app.state.resized_cache = {
                                k: v for k, v in app.state.resized_cache.items() if k[0] >= seq - 2
                            }
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                        last = seq
                    await asyncio.sleep(1 / fps)
            finally:
                app.state.stream_count -= 1

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def handle_json(ws, data, voice_input):
        session, engine, voice = app.state.session, app.state.engine, app.state.voice
        typ = data.get("type")
        if typ == "session.set_mode":
            mode = session.data["mode"]
            was_auto = mode["auto_capture"]
            was_target = mode.get("capture_target", "homework")
            for key in ("auto_capture", "auto_grade"):
                if key in data and isinstance(data[key], bool):
                    mode[key] = data[key]
            if data.get("capture_target") in ("homework", "notes"):
                mode["capture_target"] = data["capture_target"]
            if data.get("voice_target") in ("chat", "vocab", "assistant"):
                mode["voice_target"] = voice_input.page_target = data["voice_target"]
            if isinstance(data.get("assistant_enabled"), bool):
                voice_input.assistant_enabled = data["assistant_enabled"]
            if mode["auto_capture"] != was_auto or mode.get("capture_target") != was_target:
                await engine.reset_detector()
            if data.get("voice_mode") in ("vad", "ptt", "off"):
                mode["voice_mode"] = data["voice_mode"]
            if "companion_enabled" in data and isinstance(data["companion_enabled"], bool):
                session.data["companion"] = engine.companion.set_config(enabled=data["companion_enabled"])
            if "companion_voice_enabled" in data and isinstance(data["companion_voice_enabled"], bool):
                session.data["companion"] = engine.companion.set_config(
                    voice_enabled=data["companion_voice_enabled"]
                )
            await session.emit(session.snapshot())
        elif typ == "vocab.start":
            session.data["mode"]["voice_target"] = voice_input.page_target = "vocab"
            await app.state.vocab.start(
                mode=str(data.get("mode") or "shadow"),
                source=str(data.get("source") or "en_9_u5"),
                count=int(data.get("count") or 12),
                speak=bool(data.get("speak", True)),
            )
        elif typ == "vocab.stop":
            await app.state.vocab.stop()
        elif typ == "vocab.answer":
            await app.state.vocab.submit_answer(str(data.get("text") or ""), speak=bool(data.get("speak", True)))
        elif typ == "vocab.speak":
            pidx = data.get("phrase_index")
            await app.state.vocab.speak_current(phrase_index=int(pidx) if isinstance(pidx, int) else None)
        elif typ == "vocab.next":
            await app.state.vocab.next_word(speak=bool(data.get("speak", True)))
        elif typ == "vocab.skip":
            await app.state.vocab.reveal_or_skip(speak=bool(data.get("speak", True)))
        elif typ == "vocab.remove_mistake":
            await app.state.vocab.remove_mistake(str(data.get("word_key") or ""))
        elif typ == "camera.capture":
            await engine.capture(grade=bool(data.get("grade", True)))
        elif typ == "notes.capture":
            await engine.capture_note(source="manual")
        elif typ == "notes.select":
            nid = data.get("note_id")
            if nid is not None and nid not in session.data["notes"]:
                await session.error("UNKNOWN_NOTE", "笔记记录不存在")
                return
            session.data["active_note_id"] = nid
            await session.emit(session.snapshot())
        elif typ == "session.grade_current":
            await engine.grade_current()
        elif typ == "session.clear_questions":
            await engine.clear_recognized_questions()
        elif typ == "session.reset":
            await engine.close()
            await voice.interrupt("reset")
            await app.state.vocab.close()
            seq = session.data["turn_seq"]
            session.reset()
            session.data["turn_seq"] = seq
            app.state.vocab._init_state()
            session.data["mistakes_review"] = await asyncio.to_thread(
                app.state.mistakes.summary_payload
            )
            engine.captures.clear()
            engine.note_captures.clear()
            engine.question_bank.clear_dynamic()
            engine.companion.reset()
            session.data["companion"] = engine.companion.state_payload()
            await engine.reset_detector()
            await engine.start()
            session.data["recording"] = app.state.recorder.status()
            await session.emit(session.snapshot())
        elif typ == "question.select":
            uid = data.get("question_uid")
            if uid is not None and uid not in session.data["questions"]:
                await session.error("UNKNOWN_QUESTION", "题目不存在")
                return
            session.data["selected_question_uid"] = uid
            if uid:
                session.data["active_capture_id"] = session.data["questions"][uid]["capture_id"]
            await session.emit(session.snapshot())
        elif typ == "chat.send":
            client_id = data.get("client_msg_id")
            if client_id and any(
                m.get("client_msg_id") == client_id
                for thread in session.data["threads"].values()
                for m in thread
            ):
                return
            await voice.chat(
                data.get("text", ""),
                data.get("scope", "all"),
                data.get("question_uid"),
                bool(data.get("speak", True)),
                client_msg_id=client_id,
            )
        elif typ == "chat.stop":
            if data.get("turn_seq") == session.data["turn_seq"]:
                await voice.interrupt("stop")
        elif typ == "voice.mic":
            if data.get("active") is False:
                await voice_input.submit(None)
        elif typ == "voice.ptt":
            if isinstance(data.get("active"), bool):
                # 打断在接收协程立即执行，不排在音频推理之后。
                if data["active"] and session.data["mode"]["voice_mode"] == "ptt" and voice.is_playing:
                    await voice.interrupt("barge_in")
                    voice_input.ptt_barged = True
                await voice_input.submit(data["active"])
        elif typ == "voice.playback_state":
            if data.get("turn_seq") == session.data["turn_seq"]:
                voice_input.playing = bool(data.get("playing"))
                if not voice_input.playing:
                    from time import perf_counter

                    voice.playback_until = perf_counter() + 0.25
        else:
            await session.error("UNKNOWN_EVENT", "未知控制事件")

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        await ws.accept()
        peer = app.state.session.connect(ws)
        sender = asyncio.create_task(app.state.session.sender(peer))
        voice_input = app.state.voice.new_input()

        async def receive():
            while True:
                packet = await ws.receive()
                if packet["type"] == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    await voice_input.submit(packet["bytes"])
                elif packet.get("text") is not None:
                    try:
                        data = json.loads(packet["text"])
                        if not isinstance(data, dict):
                            raise ValueError("不是对象")
                        await handle_json(ws, data, voice_input)
                    except (ValueError, TypeError):
                        await app.state.session.error("INVALID_EVENT", "控制消息格式无效")

        receiver = asyncio.create_task(receive())
        try:
            done, _ = await asyncio.wait([sender, receiver], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError, TimeoutError, asyncio.CancelledError):
            pass
        finally:
            # TestClient/ASGI服务器可能取消整个连接作用域，清理必须屏蔽外层取消。
            import anyio

            with anyio.CancelScope(shield=True):
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)
                app.state.session.peers.discard(peer)
                await voice_input.close()

    @app.websocket("/ws/camera")
    async def camera_ingest_websocket(ws: WebSocket):
        await ws.accept()
        stream_id = app.state.camera.begin_browser_stream()
        await app.state.engine.reset_detector()
        await ws.send_json({"type": "camera.ready", "stream_id": stream_id, "backend": "browser"})
        try:
            while True:
                packet = await ws.receive()
                if packet["type"] == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    data = packet["bytes"]
                    if not data or len(data) > 8 * 1024 * 1024:
                        await ws.send_json({"type": "camera.error", "message": "图像帧无效或超过 8MB"})
                        continue
                    try:
                        image = await asyncio.to_thread(decode_image, data)
                    except (ValueError, cv2.error):
                        await ws.send_json({"type": "camera.error", "message": "图像解码失败"})
                        continue
                    seq = app.state.camera.push_browser_frame(stream_id, image)
                    if seq is None:
                        await ws.send_json({"type": "camera.superseded", "message": "已有新的摄像头连接接管"})
                        break
                    await ws.send_json(
                        {
                            "type": "camera.ack",
                            "seq": seq,
                            "width": int(image.shape[1]),
                            "height": int(image.shape[0]),
                            "state": dict(app.state.engine.detection_state),
                        }
                    )
                elif packet.get("text") is not None:
                    try:
                        msg = json.loads(packet["text"])
                    except ValueError:
                        continue
                    if isinstance(msg, dict) and msg.get("type") == "ping":
                        await ws.send_json({"type": "pong"})
        except (WebSocketDisconnect, RuntimeError, TimeoutError, asyncio.CancelledError):
            pass
        finally:
            import anyio

            with anyio.CancelScope(shield=True):
                if app.state.camera.end_browser_stream(stream_id):
                    await app.state.engine.reset_detector()

    @app.get("/posture")
    async def posture_page():
        page = ROOT / "frontend/posture.html"
        if not page.is_file():
            raise HTTPException(404, "坐姿检测页面不存在")
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/api/posture/info")
    async def posture_info():
        engine = app.state.posture_engine
        return {
            "available": engine.available,
            "engine": engine.model_info,
            "thresholds": asdict(PostureThresholds()),
            "issues": ISSUE_META,
        }

    @app.post("/api/posture/analyze")
    async def posture_analyze(file: Annotated[UploadFile, File(...)]):
        raw = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(413, "上传图像过大")
        try:
            image = decode_image(raw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        engine = app.state.posture_engine
        if not engine.available:
            raise HTTPException(503, "坐姿检测模型尚未就绪")
        det = await asyncio.to_thread(engine.analyze_frame, image)
        session = PostureSession(PostureThresholds(hold_seconds=0.0))
        payload = session.update(det)
        return {"ok": True, "engine": engine.model_info, **payload}

    @app.websocket("/ws/posture")
    async def posture_websocket(
        ws: WebSocket,
        sync: bool = Query(False),
        hold: float | None = Query(None),
    ):
        await ws.accept()
        engine = app.state.posture_engine
        video_stream = engine.open_video_stream()
        thresholds = PostureThresholds()
        if hold is not None:
            thresholds.update({"hold_seconds": hold})
        elif sync:
            thresholds.update({"hold_seconds": settings.companion_posture_hold_seconds})
        posture_session = PostureSession(thresholds)
        companion = app.state.engine.companion

        async def release_posture():
            if sync and companion.release_posture_source(posture_session):
                await companion.set_posture_inactive()

        await ws.send_json(
            {
                "type": "posture.ready",
                "available": engine.available,
                "engine": engine.model_info,
                "thresholds": asdict(posture_session.thresholds),
                "issues": ISSUE_META,
            }
        )
        try:
            while True:
                packet = await ws.receive()
                if packet["type"] == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    data = packet["bytes"]
                    if not data or len(data) > 4 * 1024 * 1024:
                        continue
                    try:
                        image = decode_image(data)
                    except ValueError:
                        await ws.send_json({"type": "posture.error", "message": "图像解码失败"})
                        continue
                    try:
                        det = await asyncio.to_thread(video_stream.analyze_frame, image)
                    except RuntimeError as exc:
                        await ws.send_json({"type": "posture.error", "message": str(exc)})
                        continue
                    payload = posture_session.update(det)
                    if sync and companion.claim_posture_source(posture_session, payload["person_present"]):
                        await companion.record_posture_observation(payload)
                    await ws.send_json(payload)
                elif packet.get("text") is not None:
                    try:
                        msg = json.loads(packet["text"])
                    except ValueError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    mtype = msg.get("type")
                    if mtype == "calibrate":
                        posture_session.start_calibration(float(msg.get("duration_s", 1.5)))
                        await ws.send_json(
                            {
                                "type": "posture.ack",
                                "action": "calibrate",
                                "baseline": posture_session.baseline.to_dict(),
                            }
                        )
                    elif mtype == "idle":
                        posture_session.pause()
                        await release_posture()
                    elif mtype == "clear_baseline":
                        posture_session.clear_baseline()
                        await ws.send_json(
                            {
                                "type": "posture.ack",
                                "action": "clear_baseline",
                                "baseline": posture_session.baseline.to_dict(),
                            }
                        )
                    elif mtype == "reset_stats":
                        posture_session.reset_stats()
                        await ws.send_json({"type": "posture.ack", "action": "reset_stats"})
                    elif mtype == "set_thresholds":
                        patch = msg.get("thresholds")
                        if isinstance(patch, dict):
                            posture_session.thresholds.update(patch)
                        await ws.send_json(
                            {
                                "type": "posture.ack",
                                "action": "set_thresholds",
                                "thresholds": asdict(posture_session.thresholds),
                            }
                        )
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass
        finally:
            await release_posture()
            await asyncio.to_thread(video_stream.close)

    # /api与/ws必须先注册，最后挂载静态根目录；无frontend也能独立启动。
    template_assets = ROOT / "data/templates"
    if template_assets.is_dir():
        app.mount("/data/templates", StaticFiles(directory=template_assets), name="template-assets")
    frontend = ROOT / "frontend"
    if frontend.is_dir():

        class FrontendFiles(StaticFiles):
            """前端走 ETag 协商缓存：每次都校验，代码更新后浏览器不会跑旧模块；未改动时仍是 304。"""

            def file_response(self, *args, **kwargs):
                response = super().file_response(*args, **kwargs)
                response.headers["Cache-Control"] = "no-cache"
                return response

        app.mount("/", FrontendFiles(directory=frontend, html=True), name="frontend")
    else:

        @app.get("/")
        async def empty_frontend():
            return HTMLResponse(
                '<!doctype html><html lang="zh"><meta charset="utf-8"><title>AI学习台灯</title><p>后端已启动，前端目录尚未就绪。</p></html>'
            )

    return app


app = create_app()
