"""作业错题本持久化、去重合并、遗忘曲线排程、Engine自动收录与HTTP/WS接口单测。"""

import json
from unittest.mock import patch

import cv2
from conftest import FIXTURE
from fastapi.testclient import TestClient
from synth_capture import synthesize

from app.config import Settings
from app.grading.client import ModelClients
from app.knowledge.service import get_overview_payload
from app.main import create_app
from app.mistakes import DAY_SECONDS, HomeworkMistakeStore, compute_freshness_pct


REQUIRED_FIELDS = {
    "mistake_id",
    "key",
    "subject",
    "no",
    "qtype",
    "stem",
    "options",
    "passage",
    "tag",
    "student_answer",
    "model_answer",
    "error_note",
    "error_step_desc",
    "explain_text",
    "board_steps",
    "wrong_count",
    "review_count",
    "stage",
    "last_wrong_at",
    "last_reviewed_at",
    "next_review_at",
    "mastered",
}


def test_store_persistence_deduplication_and_schema(tmp_path):
    store_file = tmp_path / "homework_mistakes.json"
    store = HomeworkMistakeStore(store_file)
    assert store.stats() == {
        "due_count": 0,
        "active_count": 0,
        "mastered_count": 0,
        "freshness_pct": 100,
    }

    t0 = 1_700_000_000.0
    q_math = {
        "id": "m_q1",
        "number": "1",
        "type": "choice",
        "stem": "1. 方程 x² - 1 = 0 的解是（ ）",
        "options": ["A. x₁=1, x₂=-1", "B. x=1", "C. x=-1", "D. x=0"],
        "tag": "平方根解方程",
    }
    rec1 = store.record_wrong_question(
        q_math,
        subject="math",
        student_answer="B",
        model_answer="A",
        error_note="漏掉负根 x=-1",
        explain_text="开平方得正负1两个实数根。",
        board_steps=[{"latex": "x=\\pm 1", "label": "直接开平方"}],
        now=t0,
    )
    assert REQUIRED_FIELDS.issubset(rec1.keys())
    assert rec1["wrong_count"] == 1
    assert rec1["review_count"] == 0
    assert rec1["stage"] == 0
    assert rec1["mastered"] is False
    assert rec1["is_due"] is True
    assert not store_file.with_suffix(".tmp").exists()
    assert store_file.is_file()

    # 同一道题在不同抓拍下再次做错（题干带细微空白/题号差异）：去重累加 wrong_count，不新增重复条目
    rec2 = store.record_wrong_question(
        {
            "id": "freeform_p1_q1",
            "number": "1",
            "type": "choice",
            "stem": "方程 $x² - 1 = 0$ 的解是（ ）",
            "options": q_math["options"],
            "tag": "平方根解方程",
        },
        subject="math",
        student_answer="C",
        model_answer="A",
        now=t0 + 60,
    )
    assert rec2["mistake_id"] == rec1["mistake_id"]
    assert rec2["wrong_count"] == 2
    assert rec2["student_answer"] == "C"
    assert len(store.list_mistakes()) == 1

    # 重新实例化验证磁盘持久化恢复
    reloaded = HomeworkMistakeStore(store_file)
    items = reloaded.list_mistakes(now=t0 + 60)
    assert len(items) == 1
    assert items[0]["mistake_id"] == rec1["mistake_id"]
    assert items[0]["wrong_count"] == 2
    assert items[0]["explain_text"] == "开平方得正负1两个实数根。"
    assert len(items[0]["board_steps"]) == 1


def test_spaced_repetition_intervals_and_freshness(tmp_path):
    store = HomeworkMistakeStore(tmp_path / "sr_mistakes.json")
    now = 1_700_000_000.0

    rec = store.record_wrong_question(
        {
            "id": "en_u5_q2",
            "number": "2",
            "type": "fill",
            "stem": "The ring is ____ (make) of silver.",
            "tag": "一般现在时的被动语态",
        },
        subject="en",
        student_answer="make",
        model_answer="made",
        error_note="被动语态需用过去分词 made",
        now=now,
    )
    mid = rec["mistake_id"]
    st0 = store.stats(now=now)
    assert st0["due_count"] == 1
    assert st0["active_count"] == 1
    assert st0["mastered_count"] == 0
    assert 0 <= st0["freshness_pct"] < 50

    # 第 1 次复习正确 -> stage 1 (+1 天)
    r1 = store.review_mistake(mid, "correct", user_answer="made", now=now)
    assert r1["stage"] == 1
    assert r1["review_count"] == 1
    assert r1["mastered"] is False
    assert r1["next_review_at"] == round(now + 1 * DAY_SECONDS, 2)
    assert r1["student_answer"] == "make"  # 保留原始作业错答供对照
    assert store.stats(now=now)["due_count"] == 0
    assert store.stats(now=now)["freshness_pct"] > st0["freshness_pct"]
    assert store.stats(now=now + DAY_SECONDS + 1)["due_count"] == 1

    # 第 2 次复习正确（支持中文“会做了”） -> stage 2 (+3 天)
    t1 = now + DAY_SECONDS + 10
    r2 = store.review_mistake(mid, "会做了", now=t1)
    assert r2["stage"] == 2
    assert r2["review_count"] == 2
    assert r2["next_review_at"] == round(t1 + 3 * DAY_SECONDS, 2)
    assert store.stats(now=t1 + 2 * DAY_SECONDS)["due_count"] == 0
    assert store.stats(now=t1 + 3 * DAY_SECONDS + 1)["due_count"] == 1

    # 第 3 次复习正确 -> stage 3 (+7 天)
    t2 = t1 + 3 * DAY_SECONDS + 10
    r3 = store.review_mistake(mid, "correct", now=t2)
    assert r3["stage"] == 3
    assert r3["review_count"] == 3
    assert r3["next_review_at"] == round(t2 + 7 * DAY_SECONDS, 2)
    assert store.stats(now=t2 + 6 * DAY_SECONDS)["due_count"] == 0
    assert store.stats(now=t2 + 7 * DAY_SECONDS + 1)["due_count"] == 1

    # 第 4 次复习正确 -> stage 4, mastered=True, 移出到期队列，保鲜度 100%
    t3 = t2 + 7 * DAY_SECONDS + 10
    r4 = store.review_mistake(mid, "correct", now=t3)
    assert r4["stage"] == 4
    assert r4["mastered"] is True
    assert r4["next_review_at"] is None
    st_mastered = store.stats(now=t3 + 30 * DAY_SECONDS)
    assert st_mastered == {
        "due_count": 0,
        "active_count": 0,
        "mastered_count": 1,
        "freshness_pct": 100,
    }
    assert store.list_mistakes(filter_mode="due", now=t3) == []
    assert len(store.list_mistakes(filter_mode="mastered", now=t3)) == 1

    # 复习答错（或“仍需巩固”） -> 重置 stage=0, wrong_count+1, mastered=False, 立即到期
    t4 = t3 + 100
    rw = store.review_mistake(mid, "wrong", now=t4)
    assert rw["stage"] == 0
    assert rw["mastered"] is False
    assert rw["wrong_count"] == 2
    assert rw["next_review_at"] == t4
    assert store.stats(now=t4)["due_count"] == 1
    assert compute_freshness_pct([rw], now=t4) < 50


async def _fake_warmup(self):
    self.health.update(hwr_vllm=True, cloud_llm=True)


async def _fake_hwr(self, blocks, qtype, **kwargs):
    # Fixture Q1 reference is B (right), Q2 reference is A (so B is wrong!), Q3 is blank in synth seed=1
    return "B", False


async def _fake_stream(self, messages, **context):
    value = json.loads(messages[-1]["content"])
    if "已判定结果" in value:
        yield f"本题考查{value.get('考点', '核心概念')}，正确答案为 {value['标准答案']}。"
        return
    answer = "B" if "下列方程是一元二次方程" in value["题干"] else "A"
    status = "blank" if value.get("未作答") else ("right" if value["学生作答"] == answer else "wrong")
    yield json.dumps(
        {
            "model_answer": answer,
            "status": status,
            "student_display": value["学生作答"],
            "error_note": "漏掉负根" if status == "wrong" else None,
        }
    ) + "\n"
    yield "请重点复习平方根的双解性质。"


def test_engine_auto_records_wrong_verdicts_and_http_endpoints(tmp_path):
    mistakes_file = tmp_path / "auto_mistakes.json"
    app = create_app(
        Settings(
            _env_file=None,
            camera_backend="mock",
            auto_capture=False,
            tts_provider="mock",
            templates_dir=tmp_path,
            fixture_template=FIXTURE,
            homework_mistakes_path=mistakes_file,
        )
    )
    image, _ = synthesize(FIXTURE, seed=1)
    payload = cv2.imencode(".jpg", image)[1].tobytes()

    with (
        patch.object(ModelClients, "warmup", _fake_warmup),
        patch("app.grading.hwr_client.HWRClient.recognize", _fake_hwr),
        patch.object(ModelClients, "stream", _fake_stream),
        TestClient(app) as client,
    ):
        # 初始无错题：不再使用硬编码 baseDue=4
        ov0 = client.get("/api/knowledge/overview").json()
        assert ov0["tasks"]["mistakes"]["due_count"] == 0
        assert ov0["student"]["mistake_freshness_pct"] == 100

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "session.snapshot"
            assert snap["mistakes_review"]["due_count"] == 0

            resp = client.post(
                "/api/debug/inject-image",
                files={"file": ("capture.jpg", payload, "image/jpeg")},
                data={"grade": "true"},
            )
            assert resp.status_code == 200

            seen_events = []
            for _ in range(400):
                ev = ws.receive_json()
                seen_events.append(ev)
                if ev["type"] == "page.grade_done":
                    break

            mk_events = [e for e in seen_events if e["type"] == "mistakes.updated"]
            assert len(mk_events) >= 1
            assert mk_events[-1]["due_count"] == 1
            assert mk_events[-1]["active_count"] == 1

            # GET /api/mistakes 验证自动入库结果与筛选参数
            r_due = client.get("/api/mistakes?filter=due&subject=math")
            assert r_due.status_code == 200
            due_data = r_due.json()
            assert due_data["due_count"] == 1
            assert len(due_data["items"]) == 1
            wrong_item = due_data["items"][0]
            assert wrong_item["subject"] == "math"
            assert wrong_item["student_answer"] == "B"
            assert "A" in wrong_item["model_answer"]
            assert wrong_item["explain_text"] != ""
            mid = wrong_item["mistake_id"]

            assert client.get("/api/mistakes?filter=due&subject=en").json()["items"] == []
            assert client.get("/api/mistakes?filter=invalid").status_code == 400
            assert client.get("/api/mistakes?subject=invalid").status_code == 400

            # Overview 实时反映真实错题数与记忆保鲜度
            ov1 = client.get("/api/knowledge/overview").json()
            assert ov1["tasks"]["mistakes"]["due_count"] == 1
            assert ov1["student"]["mistake_freshness_pct"] == due_data["freshness_pct"]

            # POST /api/mistakes/{id}/review 推进遗忘曲线并广播 mistakes.updated
            r_rev = client.post(
                f"/api/mistakes/{mid}/review",
                json={"result": "correct", "user_answer": "A"},
            )
            assert r_rev.status_code == 200
            rev_body = r_rev.json()
            assert rev_body["record"]["stage"] == 1
            assert rev_body["due_count"] == 0
            assert rev_body["active_count"] == 1
            assert rev_body["freshness_pct"] > due_data["freshness_pct"]

            ws_rev_ev = None
            for _ in range(20):
                ev = ws.receive_json()
                if ev["type"] == "mistakes.updated":
                    ws_rev_ev = ev
                    break
            assert ws_rev_ev is not None and ws_rev_ev["due_count"] == 0

            # 无效 ID / 参数校验
            assert client.post("/api/mistakes/not_exist/review", json={"result": "correct"}).status_code == 404
            assert client.post(f"/api/mistakes/{mid}/review", json={"result": "bad_val"}).status_code == 400

            # DELETE /api/mistakes/{id}
            r_del = client.delete(f"/api/mistakes/{mid}")
            assert r_del.status_code == 200
            assert r_del.json()["active_count"] == 0
            assert client.get("/api/mistakes").json()["items"] == []
            assert client.delete(f"/api/mistakes/{mid}").status_code == 404


def test_overview_graceful_fallback_without_mistakes_store():
    ov_empty = get_overview_payload(None)
    assert ov_empty["tasks"]["mistakes"]["due_count"] == 0
    assert ov_empty["student"]["mistake_freshness_pct"] == 100

    ov_with_mr = get_overview_payload(
        {
            "mistakes_review": {
                "items": [],
                "due_count": 3,
                "active_count": 5,
                "mastered_count": 2,
                "freshness_pct": 64,
            }
        }
    )
    assert ov_with_mr["tasks"]["mistakes"]["due_count"] == 3
    assert ov_with_mr["tasks"]["mistakes"]["active_count"] == 5
    assert ov_with_mr["tasks"]["mistakes"]["mastered_count"] == 2
    assert ov_with_mr["student"]["mistake_freshness_pct"] == 64


def test_store_concurrent_writes_are_thread_safe(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    store = HomeworkMistakeStore(tmp_path / "concurrent_mistakes.json")

    def _worker(idx: int):
        store.record_wrong_question(
            {"id": f"q_{idx}", "number": str(idx), "type": "fill", "stem": f"解方程 x + {idx} = {idx * 2}"},
            subject="math",
            student_answer="0",
            model_answer=str(idx),
        )
        return store.summary_payload()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(1, 25)))

    assert len(results) == 24
    assert len(store.list_mistakes()) == 24
