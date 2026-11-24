"""变式题生成、SymPy符号求根门禁、双模型盲解校验、动态题库回拍复批、热敏/浏览器小票与掌握度闭环单测。"""

from __future__ import annotations

import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.engine import Engine
from app.grading.bank import QuestionBank, enrich_question_from_bank
from app.grading.printer import build_receipt_text, print_variant_receipt
from app.grading.variant import (
    VariantVerificationError,
    answers_equivalent,
    generate_verified_variant,
    parse_answer_roots,
    root_sets_equal,
    safe_parse_math_expr,
    solve_sympy_real_roots,
    verify_candidate_with_sympy,
)
from app.knowledge.service import get_node_mastery, get_subject_graph, load_base_graphs
from app.main import create_app
from app.mistakes import HomeworkMistakeStore
from app.state import Session


class _RecSession(Session):
    def __init__(self, settings):
        super().__init__(settings)
        self.emitted: list[dict] = []

    async def emit(self, event):
        if isinstance(event, dict):
            self.emitted.append(event)
        await super().emit(event)


def test_sympy_equation_parsing_and_root_set_verification():
    # 1. x² = 3x -> {0, 3}（典型丢根陷阱题）
    roots_1 = solve_sympy_real_roots("x² = 3x")
    expected_1 = parse_answer_roots("x₁=0, x₂=3")
    assert roots_1 is not None and expected_1 is not None
    assert root_sets_equal(roots_1, expected_1)
    assert not root_sets_equal(roots_1, parse_answer_roots("x=3"))

    # 2. (x-2)² = 2(x-2) -> {2, 4}
    roots_2 = solve_sympy_real_roots("(x-2)² = 2(x-2)")
    expected_2 = parse_answer_roots("2, 4")
    assert roots_2 is not None and expected_2 is not None
    assert root_sets_equal(roots_2, expected_2)
    assert answers_equivalent("2, 4", "x₁ = 4 或 x₂ = 2", qtype="fill", subject="math")
    assert not answers_equivalent("2, 4", "4", qtype="fill", subject="math")

    # 3. 选择题与填空题候选验算门禁：正确解集通过，漏根答案严格拦截
    ok_cand = {
        "stem": "方程 $(x-2)^2 = 2(x-2)$ 的解为（ ）",
        "qtype": "choice",
        "options": ["A. x=4", "B. x=2", "C. x₁=2, x₂=4", "D. x₁=-2, x₂=4"],
        "answer": "C",
        "answer_display": "C. x₁=2, x₂=4",
        "sympy_equation": "(x-2)**2 = 2*(x-2)",
    }
    ok, detail = verify_candidate_with_sympy(ok_cand)
    assert ok is True
    assert "2" in detail and "4" in detail

    wrong_cand = {**ok_cand, "answer": "A", "answer_display": "A. x=4"}
    ok_bad, bad_detail = verify_candidate_with_sympy(wrong_cand)
    assert ok_bad is False
    assert "{2, 4}" in bad_detail

    # 4. 安全白名单校验：拒绝任何非数学标识符或注入表达式
    assert safe_parse_math_expr("__import__('os').system('id')") is None
    assert solve_sympy_real_roots("eval('1') = 1") is None

    # 5. 多变量赋值不混淆、含给定根的多等号题干不误拦截
    assert not answers_equivalent("a = 2, b = 3", "a = 3, b = 2", qtype="fill", subject="math")
    param_ok, _ = verify_candidate_with_sympy(
        {
            "stem": "若 $x=2$ 是方程 $x^2 - kx + 2 = 0$ 的一个根，求 $k$ 的值",
            "qtype": "fill",
            "options": [],
            "answer": "3",
            "answer_display": "k = 3",
            "sympy_equation": None,
        }
    )
    assert param_ok is None


@pytest.mark.asyncio
async def test_sympy_catches_wrong_llm_candidate_and_retries_until_valid():
    calls: list[list[dict]] = []

    async def fake_stream(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            # 第 1 次：模拟模型两边同除以 (x-2) 漏掉 x=2，给出错误答案 "4"
            yield json.dumps(
                {
                    "stem": "解方程：$(x-2)^2 = 2(x-2)$",
                    "qtype": "fill",
                    "options": [],
                    "answer": "4",
                    "answer_display": "x = 4",
                    "sympy_equation": "(x-2)**2 = 2*(x-2)",
                    "solution_steps": ["两边同除以 x-2 得 x-2=2，故 x=4"],
                    "trap_note": "注意移项提公因式，切勿直接约去含未知数因式",
                    "tag": "因式分解法",
                },
                ensure_ascii=False,
            )
        else:
            # 第 2 次：收到 SymPy 拦截反馈后，模型修正为完整双根 {2, 4}
            assert "未通过验算门禁" in messages[-1]["content"]
            yield json.dumps(
                {
                    "stem": "解方程：$(x-2)^2 = 2(x-2)$",
                    "qtype": "fill",
                    "options": [],
                    "answer": "2, 4",
                    "answer_display": "x₁ = 2, x₂ = 4",
                    "sympy_equation": "(x-2)**2 = 2*(x-2)",
                    "solution_steps": [
                        "移项得 $(x-2)^2 - 2(x-2) = 0$",
                        "提取公因式得 $(x-2)(x-4) = 0$",
                        "解得 $x_1 = 2, x_2 = 4$",
                    ],
                    "trap_note": "切勿在方程两边同除以 $(x-2)$ 导致漏掉根 $x=2$",
                    "tag": "因式分解法",
                },
                ensure_ascii=False,
            )

    source = {
        "question_uid": "q_orig_1",
        "subject": "math",
        "qtype": "fill",
        "stem": "解方程：$x^2 = 3x$",
        "tag": "因式分解法",
        "error_note": "两边同除 x 漏掉了根 x=0",
    }
    variant = await generate_verified_variant(source, SimpleNamespace(stream=fake_stream), max_retries=2)
    assert len(calls) == 2
    assert variant["verified"] is True
    assert variant["verified_by"] == "sympy"
    assert variant["answer"] == "2, 4"
    assert variant["source_question_uid"] == "q_orig_1"

    # 若所有重试均给出错误答案，必须抛出 VariantVerificationError 绝不放行错题
    async def always_wrong_stream(messages, **kwargs):
        yield json.dumps(
            {
                "stem": "解方程：$x^2 = 5x$",
                "qtype": "fill",
                "options": [],
                "answer": "5",
                "answer_display": "x = 5",
                "sympy_equation": "x**2 = 5*x",
                "solution_steps": ["x=5"],
                "trap_note": "防丢根",
                "tag": "因式分解法",
            },
            ensure_ascii=False,
        )

    with pytest.raises(VariantVerificationError):
        await generate_verified_variant(source, SimpleNamespace(stream=always_wrong_stream), max_retries=1)


@pytest.mark.asyncio
async def test_dual_llm_verification_for_english_choice_agree_retry_and_reject():
    stage_calls: list[tuple[str, str]] = []
    gen_count = 0

    async def fake_en_stream(messages, **kwargs):
        nonlocal gen_count
        stage = kwargs.get("stage", "")
        user_text = messages[-1]["content"]
        stage_calls.append((stage, user_text))

        if stage == "variant_generate":
            gen_count += 1
            if gen_count == 1:
                # 第 1 次命题模型误把答案标成 A，独立审题模型将算出 B -> 触发重试
                yield json.dumps(
                    {
                        "stem": "Paper ____ from wood in ancient China, and the skill spread widely.",
                        "qtype": "choice",
                        "options": ["A. makes", "B. was made", "C. made", "D. is making"],
                        "answer": "A",
                        "answer_display": "A. makes",
                        "sympy_equation": None,
                        "solution_steps": ["误判为主动"],
                        "trap_note": "注意 ancient China 过去时间与被动语态搭配",
                        "tag": "一般过去时的被动",
                    },
                    ensure_ascii=False,
                )
            else:
                yield json.dumps(
                    {
                        "stem": "These lanterns ____ of red silk by local artisans every festival.",
                        "qtype": "choice",
                        "options": ["A. make", "B. are made", "C. made", "D. were making"],
                        "answer": "B",
                        "answer_display": "B. are made",
                        "sympy_equation": None,
                        "solution_steps": ["lanterns 与 make 构成被动，every festival 用一般现在时 are made"],
                        "trap_note": "主语是物且含 by 短语，需用 am/is/are + 过去分词",
                        "tag": "一般现在时的被动语态",
                    },
                    ensure_ascii=False,
                )
        elif stage == "variant_dual_solve":
            # 验证盲解输入严格隔离：不含命题模型的 answer / solution_steps / trap_note
            blind_obj = json.loads(user_text)
            assert set(blind_obj.keys()) <= {"学科", "题型", "题干", "选项"}
            assert "answer" not in user_text and "solution_steps" not in user_text
            # 两次题目真解均为 B
            yield json.dumps({"reasoning": "Passive voice required -> B", "answer": "B"})

    en_source = {
        "question_uid": "en_q5",
        "subject": "en",
        "qtype": "choice",
        "stem": "The ring ____ of silver.",
        "options": ["A. make", "B. is made", "C. made", "D. making"],
        "tag": "一般现在时的被动语态",
        "error_note": "漏用被动语态助动词 be",
    }
    en_var = await generate_verified_variant(en_source, SimpleNamespace(stream=fake_en_stream), max_retries=2)
    assert gen_count == 2
    assert en_var["verified"] is True
    assert en_var["verified_by"] == "dual_llm"
    assert en_var["answer"] == "B"

    # 若独立盲解始终不一致，必须拒绝输出
    async def disagree_en_stream(messages, **kwargs):
        if kwargs.get("stage") == "variant_generate":
            yield json.dumps(
                {
                    "stem": "Tea ____ in many mountain villages in Fujian.",
                    "qtype": "choice",
                    "options": ["A. grows", "B. is grown", "C. grew", "D. growing"],
                    "answer": "C",
                    "answer_display": "C. grew",
                    "sympy_equation": None,
                    "solution_steps": ["..."],
                    "trap_note": "被动语态",
                    "tag": "一般现在时的被动语态",
                },
                ensure_ascii=False,
            )
        else:
            yield json.dumps({"reasoning": "Present passive -> B", "answer": "B"})

    with pytest.raises(VariantVerificationError):
        await generate_verified_variant(en_source, SimpleNamespace(stream=disagree_en_stream), max_retries=1)


def test_dynamic_question_bank_registration_and_printer_modes(tmp_path):
    bank = QuestionBank([])
    variant = {
        "variant_id": "var_demo001",
        "source_question_uid": "q_src_1",
        "subject": "math",
        "qtype": "math",
        "stem": "解方程：$(x - 3)^2 = 4(x - 3)$",
        "options": [],
        "answer": "3, 7",
        "answer_display": "x₁ = 3, x₂ = 7",
        "solution_steps": ["移项提公因式得 (x-3)(x-7)=0", "解得 x₁=3, x₂=7"],
        "trap_note": "切勿两边同除以 (x-3) 导致丢根 x=3",
        "tag": "因式分解法",
        "verified": True,
        "verified_by": "sympy",
        "created_at": 1_700_000_000.0,
    }
    bank.register_dynamic(variant)

    # 模拟小票打印后放回台灯下：OCR 题号变成 "1."、公式变成上标 ²、题型归为 fill，仍能精准命中动态题库
    ocr_from_slip = {
        "id": "freeform_p1_q1",
        "number": "1",
        "type": "fill",
        "stem": "1. 解方程：(x - 3)² = 4(x - 3)",
    }
    hit = bank.lookup(ocr_from_slip, subject="math")
    assert hit is not None
    assert hit.variant_id == "var_demo001"
    enriched = enrich_question_from_bank(ocr_from_slip, hit)
    assert enriched["variant_id"] == "var_demo001"
    assert enriched["reference_answer"] == "3, 7"
    assert enriched["tag"] == "因式分解法"

    # 参数不同的另一道方程绝不误匹配
    other_q = {"id": "freeform_p1_q2", "number": "2", "type": "fill", "stem": "2. 解方程：(x - 5)² = 4(x - 5)"}
    assert bank.lookup(other_q, subject="math") is None

    # 校验小票文本：绝不泄露答案与解析步骤
    receipt_txt = build_receipt_text(variant)
    assert "AI学伴 · 变式练习" in receipt_txt
    assert "因式分解法" in receipt_txt
    assert "(x - 3)² = 4(x - 3)" in receipt_txt
    assert "3, 7" not in receipt_txt
    assert "x₁ = 3, x₂ = 7" not in receipt_txt
    assert "移项提公因式" not in receipt_txt

    # 无硬件设备 -> browser_receipt 回退模式
    fallback_res = print_variant_receipt(variant, device_path="")
    assert fallback_res["printed"] is False
    assert fallback_res["mode"] == "browser_receipt"
    assert "AI学伴 · 变式练习" in fallback_res["receipt_text"]

    # Regular files are never printer devices: a bad setting must not truncate data.
    dev_file = tmp_path / "mock_lp0.bin"
    dev_file.write_bytes(b"preserve me")
    thermal_res = print_variant_receipt(variant, device_path=dev_file)
    assert thermal_res["printed"] is False
    assert thermal_res["mode"] == "browser_receipt"
    assert dev_file.read_bytes() == b"preserve me"
    from app.grading.printer import build_escpos_bytes
    raw_bytes = build_escpos_bytes(receipt_txt)
    assert raw_bytes.startswith(b"\x1b@\x1c&")
    assert raw_bytes.endswith(b"\x1dV\x01")
    decoded = raw_bytes[7:-4].decode("gb18030")
    assert "AI学伴 · 变式练习" in decoded
    assert "3, 7" not in decoded


@pytest.mark.asyncio
async def test_lamp_recapture_regrading_updates_variant_mastery_and_mistake_stage(tmp_path):
    load_base_graphs.cache_clear()
    mistakes = HomeworkMistakeStore(tmp_path / "mistakes.json")

    async def fake_explain_stream(messages, **kwargs):
        yield "移项提公因式得 $(x-3)(x-5)=0$，两根均完整写出，解答正确。"

    settings = Settings(_env_file=None, tts_provider="mock", question_bank_enabled=True)
    session = _RecSession(settings)
    engine = Engine(settings, session, None, None, SimpleNamespace(stream=fake_explain_stream), mistakes=mistakes)

    # 1. 原题 q1 做错并已收录进错题本（stage=0）
    orig_q = {
        "id": "q1",
        "question_uid": "q1",
        "capture_id": "cap_orig",
        "no": "1",
        "qtype": "fill",
        "type": "fill",
        "stem": "解方程：$x^2 = 3x$",
        "tag": "因式分解法",
        "status": "wrong",
    }
    session.data["captures"]["cap_orig"] = {"capture_id": "cap_orig", "subject": "math"}
    session.data["questions"]["q1"] = dict(orig_q)
    mk_rec = mistakes.record_wrong_question(
        orig_q,
        subject="math",
        student_answer="x=3",
        model_answer="x₁=0, x₂=3",
        error_note="漏掉 x=0",
        now=1_700_000_000.0,
    )
    assert mk_rec["stage"] == 0

    mastery_after_wrong = get_node_mastery("math", "因式分解法", session.data)["mastery"]

    # 2. 注册已验算变式题到 session 与动态题库
    variant = {
        "variant_id": "var_lamp_01",
        "source_question_uid": "q1",
        "source_mistake_id": mk_rec["mistake_id"],
        "subject": "math",
        "qtype": "fill",
        "stem": "解方程：$(x-3)^2 = 2(x-3)$",
        "options": [],
        "answer": "3, 5",
        "answer_display": "x₁=3, x₂=5",
        "solution_steps": ["(x-3)(x-5)=0 -> x₁=3, x₂=5"],
        "trap_note": "切勿约去 (x-3)",
        "tag": "因式分解法",
        "verified": True,
        "verified_by": "sympy",
        "verification_detail": "SymPy 实数根集验算通过：{3, 5}",
        "printed": True,
        "status": "pending",
        "created_at": 1_700_000_010.0,
    }
    engine.question_bank.register_dynamic(variant)
    await session.emit({"type": "variant.created", **variant, "variant": variant})

    # 3. 学生在小票上手写出完整两根 "x₁=5, x₂=3" 放回台灯下批改
    slip_item = {
        "question_uid": "slip_q1",
        "capture_id": "cap_slip",
        "answer_quads": [],
        "mark_pos": [10, 10],
    }
    session.data["captures"]["cap_slip"] = {"capture_id": "cap_slip", "subject": "math"}
    session.data["questions"]["slip_q1"] = {
        **slip_item,
        "no": "1",
        "qtype": "fill",
        "stem": "1. 解方程：(x-3)² = 2(x-3)",
        "tag": "因式分解法",
        "status": "judging",
    }
    engine.captures["cap_slip"] = {
        "items": {"slip_q1": slip_item},
        "started": perf_counter(),
        "timings_ms": {},
        "verdict_count": 0,
        "question_count": 1,
    }
    engine.hwr.recognize = AsyncMock(return_value=("x₁=5, x₂=3", False))

    ocr_q = {
        "id": "slip_q1",
        "type": "fill",
        "stem": "1. 解方程：(x-3)² = 2(x-3)",
    }
    status = await engine.grade_question("cap_slip", ocr_q, {"is_blank": False, "blocks": [{"jpeg": b"ink"}]})
    assert status == "right"
    assert session.data["variants"]["var_lamp_01"]["status"] == "right"

    # 验证发出 variant.updated 与掌握度上升时间线事件
    var_updates = [e for e in session.emitted if e.get("type") == "variant.updated"]
    assert var_updates and var_updates[-1]["status"] == "right"
    assert var_updates[-1]["mastery_after"] > var_updates[-1]["mastery_before"]
    tl_texts = [e["text"] for e in session.emitted if e.get("type") == "timeline.event"]
    assert any("变式题判定正确 · 因式分解法 掌握度上升" in t for t in tl_texts)

    # 验证知识图谱节点掌握度显著上升
    mastery_after_right = get_node_mastery("math", "因式分解法", session.data)["mastery"]
    assert mastery_after_right > mastery_after_wrong
    graph = get_subject_graph("math", session.data)
    sec_2123 = next(
        s for b in graph["books"] for ch in b["chapters"] for s in ch["sections"] if s["code"] == "21.2.3"
    )
    assert sec_2123["mastery"] == mastery_after_right
    assert sec_2123["session_practice"]["variant_right"] >= 1

    # 验证关联错题本遗忘曲线阶段自动推进 0 -> 1，且重复提交同道已答对变式题不会重复推进阶段
    updated_mk = mistakes.get_mistake(mk_rec["mistake_id"])
    assert updated_mk is not None
    assert updated_mk["stage"] == 1
    assert updated_mk["review_count"] == 1
    await engine.apply_variant_outcome("var_lamp_01", "right", student_answer="x₁=5, x₂=3")
    assert mistakes.get_mistake(mk_rec["mistake_id"])["stage"] == 1


def test_variant_http_endpoints_and_ws_sync(tmp_path):
    load_base_graphs.cache_clear()
    thermal_file = tmp_path / "escpos.out"
    thermal_file.write_bytes(b"")

    settings = Settings(
        _env_file=None,
        camera_backend="mock",
        auto_capture=False,
        tts_provider="mock",
        templates_dir=tmp_path,
        homework_mistakes_path=tmp_path / "hw_mistakes.json",
        thermal_printer_device="",
    )
    app = create_app(settings)

    async def fake_llm_stream(messages, **kwargs):
        yield json.dumps(
            {
                "stem": "方程 $(x - 4)^2 = 3(x - 4)$ 的解是（ ）",
                "qtype": "choice",
                "options": [
                    "A. x = 7",
                    "B. x = 4",
                    "C. x₁ = 4, x₂ = 7",
                    "D. x₁ = -4, x₂ = 7",
                ],
                "answer": "C",
                "answer_display": "C. x₁ = 4, x₂ = 7",
                "sympy_equation": "(x - 4)**2 = 3*(x - 4)",
                "solution_steps": [
                    "移项得 $(x-4)^2 - 3(x-4) = 0$",
                    "提公因式得 $(x-4)(x-7) = 0$，故 $x_1=4, x_2=7$",
                ],
                "trap_note": "警惕直接约去 (x-4) 导致漏根 x=4",
                "tag": "因式分解法",
            },
            ensure_ascii=False,
        )

    with TestClient(app) as client, patch.object(app.state.clients, "stream", side_effect=fake_llm_stream):
        # 先写入一道原错题，用于验证 generate -> check 整条闭环
        src_q = {
            "question_uid": "q_math_1",
            "capture_id": "cap_1",
            "no": "3",
            "qtype": "choice",
            "stem": "方程 (x-1)² = 2(x-1) 的解是（ ）",
            "options": ["A. x=3", "B. x=1", "C. x₁=1, x₂=3", "D. x=0"],
            "tag": "因式分解法",
            "status": "wrong",
            "student_display": "A",
            "error_note": "约分漏掉 x=1",
        }
        app.state.session.data["captures"]["cap_1"] = {"capture_id": "cap_1", "subject": "math"}
        app.state.session.data["questions"]["q_math_1"] = src_q
        mk = app.state.mistakes.record_wrong_question(
            src_q,
            subject="math",
            student_answer="A",
            model_answer="C",
            error_note="约分漏掉 x=1",
        )

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "session.snapshot"
            assert snap["variants"] == {}

            # 1. POST /api/variants/generate
            r_gen = client.post("/api/variants/generate", json={"question_uid": "q_math_1"})
            assert r_gen.status_code == 200
            gen_body = r_gen.json()
            assert gen_body["ok"] is True
            variant = gen_body["variant"]
            vid = variant["variant_id"]
            assert variant["verified"] is True
            assert variant["verified_by"] == "sympy"
            assert variant["status"] == "pending"
            assert variant["source_mistake_id"] == mk["mistake_id"]

            # 2. GET /api/variants
            r_list = client.get("/api/variants", params={"question_uid": "q_math_1"})
            assert r_list.status_code == 200
            assert r_list.json()["count"] == 1
            assert r_list.json()["items"][0]["variant_id"] == vid

            # 3. POST /api/variants/{id}/print（默认无硬件回退 browser_receipt）
            r_print = client.post(f"/api/variants/{vid}/print")
            assert r_print.status_code == 200
            pr_body = r_print.json()
            assert pr_body["mode"] == "browser_receipt"
            assert pr_body["printed"] is False
            assert "AI学伴 · 变式练习" in pr_body["receipt_text"]
            assert "x₁ = 4, x₂ = 7" in pr_body["receipt_text"]  # 选择题选项允许展示，但不能指明 C 是答案
            assert "正确答案" not in pr_body["receipt_text"]
            assert "参考答案" not in pr_body["receipt_text"]

            # 4. POST /api/variants/{id}/check：先错判一次，再答对提升掌握度并推进错题本阶段
            r_wrong = client.post(f"/api/variants/{vid}/check", json={"user_answer": "A"})
            assert r_wrong.status_code == 200
            assert r_wrong.json()["status"] == "wrong"
            assert r_wrong.json()["correct"] is False

            r_right = client.post(f"/api/variants/{vid}/check", json={"user_answer": "C"})
            assert r_right.status_code == 200
            chk_body = r_right.json()
            assert chk_body["status"] == "right"
            assert chk_body["correct"] is True
            assert chk_body["mastery_after"] > chk_body["mastery_before"]
            assert chk_body["mistake_updated"]["stage"] == 1

            # 校验 WS 实时收到了 variant.created 与 variant.updated
            ws_types = []
            for _ in range(8):
                ev = ws.receive_json()
                ws_types.append(ev["type"])
                if ev["type"] == "variant.updated" and ev.get("status") == "right":
                    break
            assert "variant.created" in ws_types
            assert "variant.updated" in ws_types
