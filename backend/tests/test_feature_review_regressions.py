"""Regression cases for the three feature commits' review fixes."""
import asyncio
import json
import os
import stat
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

from app.config import Settings
from app.engine import Engine
from app.grading.bank import QuestionBank
from app.grading.printer import _write_device_nonblocking, build_escpos_bytes, print_variant_receipt
from app.grading.variant import (
    _sanitize_candidate, VariantVerificationError, answers_equivalent,
    generate_verified_variant, parse_answer_roots, safe_parse_math_expr,
    solve_sympy_real_roots, verify_candidate_with_sympy,
)
from app.knowledge.service import get_subject_graph
from app.main import create_app, VariantGenerateRequest
from app.mistakes.store import HomeworkMistakeStore, compute_freshness_pct
from app.state import Session
from app.vision.companion import CompanionMonitor
from app.voice.controller import VoiceController


@pytest.mark.parametrize("expression", [
    "9**9**9", "2**1000000000", "x**100000", "sqrt(2, 3)",
    "x.__class__", "1/0", "(1,2)", "(" * 200 + "1" + ")" * 200,
])
def test_math_parser_rejects_unbounded_or_non_arithmetic_input(expression):
    assert safe_parse_math_expr(expression) is None


def test_math_budget_root_edges_and_exact_comparison():
    assert parse_answer_roots("±" * 100 + "1") is None
    assert parse_answer_roots("sqrt(-1)") is None
    assert solve_sympy_real_roots("x^2+1=0") == set()
    assert solve_sympy_real_roots("((x+1)^12+1)^12=0") is None
    assert answers_equivalent("1/2, -sqrt(2)", "-√2, 0.5", qtype="fill")
    assert not answers_equivalent("0", "0.0000000001", qtype="fill")


def test_verifier_checks_visible_equation_and_preserves_parentheses():
    candidate = {"stem": "解方程 x^2=9", "sympy_equation": "x^2=4", "qtype": "fill", "answer": "-2,2"}
    assert verify_candidate_with_sympy(candidate)[0] is False
    candidate.update(stem="解方程 (x-2)^2=2(x-2)", sympy_equation=None, answer="2,4")
    assert verify_candidate_with_sympy(candidate)[0] is True
    candidate.update(stem="求方程 x^2=9 的正根", sympy_equation="x^2=9", answer="3")
    assert verify_candidate_with_sympy(candidate)[0] is None


@pytest.mark.parametrize("patch", [
    {"options": ["A. one", "A. two", "C. three"]},
    {"answer": "H"}, {"answer_display": "B. two"},
])
def test_choice_candidate_requires_coherent_labels_and_display(patch):
    candidate = {"stem": "Choose the missing word.", "qtype": "choice", "options": ["A. one", "B. two", "C. three"], "answer": "A", "answer_display": "A. one", **patch}
    with pytest.raises(VariantVerificationError):
        _sanitize_candidate(candidate, {}, "en")


@pytest.mark.asyncio
async def test_malformed_independent_verifier_retries_then_returns_validation_error():
    async def stream(messages, **kwargs):
        if kwargs["stage"] == "variant_generate":
            yield json.dumps({"stem": "The ring is ___ of silver.", "qtype": "fill", "answer": "made"})
        else:
            yield "not JSON"
    with pytest.raises(VariantVerificationError):
        await generate_verified_variant({"subject": "en", "stem": "Another sentence."}, SimpleNamespace(stream=stream), max_retries=1)


def test_printer_rejects_symlinks_and_nondevices_without_touching_files(tmp_path):
    target = tmp_path / "important"
    target.write_bytes(b"original")
    link = tmp_path / "lp0"
    link.symlink_to(target)
    assert not print_variant_receipt({"stem": "practice"}, link)["printed"]
    assert target.read_bytes() == b"original"
    assert not _write_device_nonblocking(Path("/dev/sda"), b"bad")[0]
    assert b"hello\x1bp" not in build_escpos_bytes("hello\x1bp")


def test_printer_nonblocking_partial_write_and_close(monkeypatch):
    from app.grading import printer
    monkeypatch.setattr(printer, "os", SimpleNamespace(**vars(os)))
    monkeypatch.setattr(printer, "select", SimpleNamespace(select=printer.select.select))
    chunks = []
    flags = []
    closed = []
    monkeypatch.setattr(printer.os, "open", lambda path, mode: flags.append(mode) or 42)
    monkeypatch.setattr(printer.os, "fstat", lambda fd: SimpleNamespace(st_mode=stat.S_IFCHR))
    monkeypatch.setattr(printer.select, "select", lambda *args: ([], [42], []))
    monkeypatch.setattr(printer.os, "write", lambda fd, data: chunks.append(bytes(data[:2])) or min(2, len(data)))
    monkeypatch.setattr(printer.os, "close", closed.append)
    assert _write_device_nonblocking(Path("/dev/usb/lp0"), b"abcde")[0]
    assert b"".join(chunks) == b"abcde" and closed == [42]
    assert flags[0] & os.O_NOFOLLOW and not flags[0] & os.O_TRUNC
    monkeypatch.setattr(printer.select, "select", lambda *args: ([], [], []))
    assert not _write_device_nonblocking(Path("/dev/usb/lp0"), b"x")[0]
    assert closed == [42, 42]


def test_mistake_identity_includes_options_passage_and_exponents(tmp_path):
    store = HomeworkMistakeStore(tmp_path / "mistakes.json")
    q = {"stem": "Which answer is correct?", "options": ["A. yes", "B. no"], "passage": "Story A"}
    a = store.record_wrong_question(q, subject="en")
    b = store.record_wrong_question({**q, "options": list(reversed(q["options"]))}, subject="en")
    c = store.record_wrong_question({**q, "passage": "Story B"}, subject="en")
    assert len({a["mistake_id"], b["mistake_id"], c["mistake_id"]}) == 3
    store.record_wrong_question({"stem": "解方程 x²=4"}, model_answer="2,-2")
    store.record_wrong_question({"stem": "解方程 x2=4"}, model_answer="2")
    assert len(store.list_mistakes()) == 5
    loaded = HomeworkMistakeStore(store.path)
    assert loaded.record_wrong_question(q, subject="en")["mistake_id"] == a["mistake_id"]
    assert loaded.get_mistake(a["mistake_id"])["wrong_count"] == 2
    zero = loaded.record_wrong_question({"stem": "求方程 x+1=1 的解", "reference_answer": 0})
    assert zero["model_answer"] == "0"
    assert compute_freshness_pct([{"stage": 0, "next_review_at": 0}], now=86400 * 10) == 10


def test_dynamic_bank_does_not_confuse_superscript_with_digit():
    bank = QuestionBank([])
    bank.register_dynamic({"variant_id": "var_x", "stem": "解方程 x²=4", "answer": "-2,2", "qtype": "fill"})
    assert bank.lookup({"stem": "解方程 x2=4", "type": "fill"}) is None
    assert bank.lookup({"stem": "解方程 x^2=4", "type": "fill"}).variant_id == "var_x"
    bank.clear_dynamic()
    assert not bank.entries


@pytest.mark.asyncio
async def test_variant_repeated_corrections_only_advance_review_once(tmp_path):
    settings = Settings(_env_file=None)
    session = Session(settings)
    mistakes = HomeworkMistakeStore(tmp_path / "m.json")
    rec = mistakes.record_wrong_question({"stem": "解方程 x^2=4"})
    engine = Engine(settings, session, None, None, None, mistakes=mistakes)
    session.data["variants"]["var_a"] = {"variant_id": "var_a", "subject": "math", "tag": "因式分解法", "status": "pending", "source_mistake_id": rec["mistake_id"]}
    for status in ["right", "right", "wrong", "right"]:
        await engine.apply_variant_outcome("var_a", status)
    assert mistakes.get_mistake(rec["mistake_id"])["review_count"] == 1


def test_graph_counts_variant_once_using_latest_result():
    data = {"captures": {}, "questions": {}, "variants": {"var_a": {"variant_id": "var_a", "subject": "math", "tag": "因式分解法", "status": "right"}}}
    for i in range(3):
        data["questions"][str(i)] = {"subject": "math", "variant_id": "var_a", "tag": "因式分解法", "status": "wrong" if i == 0 else "right"}
    def practice():
        graph = get_subject_graph("math", data)
        return next(s["session_practice"] for b in graph["books"] for ch in b["chapters"] for s in ch["sections"] if s["code"] == "21.2.3")
    assert practice()["total"] == practice()["right"] == practice()["variant_right"] == 1
    data["variants"]["var_a"]["status"] = "wrong"
    assert practice()["total"] == practice()["wrong"] == 1
    assert practice()["right"] == practice()["variant_right"] == 0


def endpoint(app, path):
    return next(route.endpoint for route in app.routes if getattr(route, "path", None) == path)


@pytest.mark.asyncio
async def test_generation_cannot_repopulate_reset_session(monkeypatch):
    app = create_app(Settings(_env_file=None))
    session = Session(Settings(_env_file=None))
    app.state.session = session
    app.state.clients = None
    app.state.engine = SimpleNamespace(question_bank=QuestionBank([]))
    async def generate(*args):
        session.reset()
        return {"variant_id": "var_old", "stem": "old"}
    monkeypatch.setattr("app.main.generate_verified_variant", generate)
    with pytest.raises(HTTPException) as err:
        await endpoint(app, "/api/variants/generate")(VariantGenerateRequest(stem="解方程 x=1"))
    assert err.value.status_code == 409
    assert not session.data["variants"] and not app.state.engine.question_bank.entries


@pytest.mark.asyncio
async def test_delayed_print_preserves_grade_and_does_not_resurrect_reset(monkeypatch):
    app = create_app(Settings(_env_file=None))
    session = Session(Settings(_env_file=None))
    app.state.session = session
    session.data["variants"]["var_a"] = {"variant_id": "var_a", "status": "pending"}
    def printer(*args):
        session.data["variants"]["var_a"] = {"variant_id": "var_a", "status": "right", "mastery_after": 80}
        return {"mode": "browser_receipt", "printed": False, "receipt_text": "receipt"}
    monkeypatch.setattr("app.main.print_variant_receipt", printer)
    res = await endpoint(app, "/api/variants/{variant_id}/print")("var_a")
    assert res["variant"]["status"] == "right" and res["variant"]["mastery_after"] == 80
    assert not res["variant"]["printed"]
    def reset_printer(*args):
        session.reset()
        return {"mode": "browser_receipt", "printed": False}
    monkeypatch.setattr("app.main.print_variant_receipt", reset_printer)
    with pytest.raises(HTTPException) as err:
        await endpoint(app, "/api/variants/{variant_id}/print")("var_a")
    assert err.value.status_code == 409 and session.data["variants"] == {}


@pytest.mark.asyncio
async def test_companion_reset_and_disable_invalidate_detection():
    mon = CompanionMonitor(Settings(_env_file=None), clients=SimpleNamespace())
    started, release = asyncio.Event(), asyncio.Event()
    async def detect(*args):
        started.set()
        await release.wait()
        return True, "local_vlm", False
    mon._detect_phone_local_vlm = detect
    for change in (mon.reset, lambda: (mon.set_config(enabled=False), mon.set_config(enabled=True))):
        started.clear(); release.clear()
        task = asyncio.create_task(mon.evaluate_phone_frame(np.zeros((8, 8, 3))))
        await started.wait()
        change(); release.set()
        await task
        assert mon.phone_streak == 0
    task = mon.maybe_schedule_check(np.zeros((8, 8, 3)))
    await mon.close()
    assert task.cancelled() or task.done()


@pytest.mark.asyncio
async def test_companion_manual_expiry_camera_loss_and_voice_truthfulness():
    mon = CompanionMonitor(Settings(_env_file=None), session=Session(Settings(_env_file=None)))
    await mon.trigger_phone_alert(now=0)
    assert "已先语音" not in mon.last_alert_text
    state = mon.observe(None, {"paper_ratio": .5}, now=9)
    assert not state["phone_present"]
    await mon.record_phone_observation(True, now=10)
    await mon.record_phone_observation(True, now=11)
    state = mon.observe(None, {"reason": "no_camera"}, camera_available=False, now=12)
    assert not state["phone_present"] and state["status"] == "no_camera"
    before = state["focused_seconds"]
    state = mon.observe(None, {"paper_ratio": .5}, now=100)
    assert state["focused_seconds"] == before


@pytest.mark.asyncio
async def test_monitor_privacy_ignores_proxy_and_does_not_follow_redirects(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://example.com:8080")
    monkeypatch.setenv("ALL_PROXY", "http://example.com:8080")
    mon = CompanionMonitor(Settings(_env_file=None), clients=SimpleNamespace())
    # The transport is built with trust_env=False even when proxy variables exist.
    factory = httpx.AsyncClient
    seen = []
    def client_factory(**kwargs):
        seen.append(kwargs)
        return factory(transport=httpx.MockTransport(lambda req: httpx.Response(307, headers={"location": "http://example.com/"})), **kwargs)
    monkeypatch.setattr("app.vision.companion.httpx.AsyncClient", client_factory)
    await mon.evaluate_phone_frame(np.zeros((16, 16, 3), dtype=np.uint8))
    assert seen == [{"trust_env": False, "follow_redirects": False}]
    await mon.close()


@pytest.mark.asyncio
async def test_reminder_never_interrupts_active_voice_at_handoff():
    voice = VoiceController.__new__(VoiceController)
    voice.chat_lock = asyncio.Lock()
    voice.inputs = set()
    voice.playing = True
    voice.task = None
    voice.interrupt = AsyncMock()
    assert await voice.speak_text("reminder", reason="companion_phone") is False
    voice.interrupt.assert_not_awaited()
    voice.playing = False
    async with voice.chat_lock:
        assert await voice.speak_text("reminder", reason="companion_phone") is False


def test_invalid_detector_setting_is_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, phone_detector_backend="typo")


def test_store_load_skips_malformed_record_and_save_failure_rolls_back(tmp_path, monkeypatch):
    store = HomeworkMistakeStore(tmp_path / "m.json")
    rec = store.record_wrong_question({"id": "tiny", "stem": "x=1"})
    raw = json.loads(store.path.read_text())
    raw["bad"] = {"mistake_id": "bad", "stage": "broken", "stem": "bad input"}
    store.path.write_text(json.dumps(raw))
    store = HomeworkMistakeStore(store.path)
    assert len(store.list_mistakes()) == 1
    assert store.record_wrong_question({"id": "tiny", "stem": "x=1"})["mistake_id"] == rec["mistake_id"]
    def fail_replace(*args):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError):
        store.review(rec["mistake_id"], "correct")
    assert store.get_mistake(rec["mistake_id"])["stage"] == 0
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_reset_during_frame_computation_discards_old_observation():
    mon = CompanionMonitor(Settings(_env_file=None))
    started, release = threading.Event(), threading.Event()
    def signals(frame):
        started.set()
        assert release.wait(2)
        return .5, True, 4
    mon._compute_frame_signals = signals
    task = asyncio.create_task(asyncio.to_thread(mon.observe, np.zeros((8, 8, 3)), now=100))
    assert await asyncio.to_thread(started.wait, 2)
    mon.reset()
    release.set()
    await task
    assert mon._last_observe_at is None
    assert mon.seated_seconds == 0


def test_session_reset_preserves_persistent_mistakes_and_clears_dynamic_bank(tmp_path):
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from app.grading.client import ModelClients
    async def warmup(self):
        pass
    settings = Settings(_env_file=None, camera_backend="mock", auto_capture=False, tts_provider="mock", templates_dir=tmp_path, homework_mistakes_path=tmp_path / "m.json")
    app = create_app(settings)
    with patch.object(ModelClients, "warmup", warmup), TestClient(app) as client:
        rec = app.state.mistakes.record_wrong_question({"stem": "解方程 x^2=4"})
        app.state.engine.question_bank.register_dynamic({"variant_id": "var_old", "stem": "解方程 x^2=9", "answer": "-3,3"})
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.send_json({"type": "session.reset"})
            for _ in range(40):
                event = ws.receive_json()
                if event["type"] == "session.snapshot":
                    break
            else:
                pytest.fail("reset snapshot missing")
            assert event["mistakes_review"]["items"][0]["mistake_id"] == rec["mistake_id"]
            assert event["variants"] == {}
            assert app.state.engine.question_bank.entries == []
            assert not app.state.engine.monitor_task.done()
        assert HomeworkMistakeStore(settings.homework_mistakes_path).get_mistake(rec["mistake_id"])


def test_receipt_power_format_does_not_change_exponent():
    from app.grading.printer import _clean_printable_math
    assert _clean_printable_math("x^20 + x**2") == "x^20 + x²"
    bank = QuestionBank([])
    bank.register_dynamic({"variant_id": "var_power", "stem": "解方程 x**2=4", "answer": "-2,2", "qtype": "fill"})
    assert bank.lookup({"stem": "解方程 x²=4", "type": "fill"}).variant_id == "var_power"


@pytest.mark.parametrize("payload", [{"subject": "biology"}, {"qtype": "invalid"}, {"options": ["x"] * 9}, {"options": ["x" * 2001]}])
def test_variant_request_rejects_unsupported_or_oversized_fields(payload):
    with pytest.raises(ValueError):
        VariantGenerateRequest(stem="practice question", **payload)


@pytest.mark.asyncio
async def test_variant_list_rejects_unknown_subject():
    app = create_app(Settings(_env_file=None))
    app.state.session = Session(Settings(_env_file=None))
    with pytest.raises(HTTPException) as err:
        await endpoint(app, "/api/variants")(question_uid=None, subject="biology")
    assert err.value.status_code == 400


@pytest.mark.asyncio
async def test_dual_verifier_does_not_accept_display_instead_of_primary_answer():
    from app.grading.variant import verify_with_dual_llm, check_variant_answer
    async def stream(*args, **kwargs):
        yield '{"answer": "made"}'
    candidate = {"stem": "The ring is ___ of silver.", "qtype": "fill", "answer": "make", "answer_display": "made"}
    assert not (await verify_with_dual_llm(candidate, SimpleNamespace(stream=stream), subject="en"))[0]
    assert not check_variant_answer({**candidate, "subject": "en"}, "made")["correct"]
    candidate.update(answer="made", answer_display="make")
    assert not (await verify_with_dual_llm(candidate, SimpleNamespace(stream=stream), subject="en"))[0]


@pytest.mark.asyncio
async def test_dual_verifier_rejects_multiple_choice_answers():
    from app.grading.variant import verify_with_dual_llm
    async def stream(*args, **kwargs):
        yield '{"answer": "A or B"}'
    candidate = {"stem": "Choose a word.", "qtype": "choice", "answer": "A", "options": ["A. a", "B. b", "C. c"]}
    assert not (await verify_with_dual_llm(candidate, SimpleNamespace(stream=stream), subject="en"))[0]


def test_root_display_latex_and_unknown_choice_distractors():
    assert answers_equivalent("2,4", r"$x_{1}=2,\; x_{2}=4$", qtype="fill")
    assert parse_answer_roots("∅（无实数根）") == set()
    candidate = {"stem": "解方程 x^2=9", "qtype": "choice", "answer": "A", "options": ["A. ±3", "B. 实数解为正负3", "C. 2", "D. 4"]}
    assert verify_candidate_with_sympy(candidate)[0] is None
    candidate.update(qtype="fill", answer="wrong", answer_display="-3,3")
    assert verify_candidate_with_sympy(candidate)[0] is False
