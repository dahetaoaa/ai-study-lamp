"""知识图谱聚合、学生当前进度投影与会话实时批改融合服务。"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_json(name: str) -> dict[str, Any]:
    path = HERE / name
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 将试卷题目的考点 tag 映射到知识图谱节点，实现批改结果实时联动知识图谱掌握度！
MATH_TAG_RULES: list[tuple[tuple[str, ...], str]] = [
    (("一元二次方程的定义", "一元二次方程的根"), "21.1"),
    (("直接开平方法", "配方法", "平方根"), "21.2.1"),
    (("判别式", "公式法"), "21.2.2"),
    (("因式分解法", "一元二次方程的解法"), "21.2.3"),
    (("韦达定理", "根与系数的关系"), "21.2.4"),
    (("一元二次方程的实际应用", "传播问题", "面积问题"), "21.3"),
    (("二次函数图象", "二次函数的图象", "顶点式", "对称性", "增减性", "开口大小", "平移", "待定系数法", "最值"), "22.1"),
    (("二次函数与坐标轴", "二次函数与一次函数", "抛物线与x轴"), "22.2"),
    (("二次函数实际应用", "最大利润", "二次函数综合"), "22.3"),
    (("中位数", "众数", "平均数"), "20.1"),
    (("方差", "波动"), "20.2"),
    (("旋转", "中心对称"), "23.1"),
    (("圆", "垂径", "圆周角", "切线"), "24.1"),
    (("概率", "随机事件"), "25.1"),
    (("反比例函数",), "26.1"),
    (("相似", "位似"), "27.2"),
    (("三角函数", "解直角三角形"), "28.1"),
    (("一元二次方程", "丢根", "求根", "解方程"), "21.2.3"),
    (("二次函数", "抛物线"), "22.1"),
]

EN_TAG_RULES: list[tuple[tuple[str, ...], str]] = [
    (("by + doing", "by hand", "询问学习", "学习方法"), "en_9_u1"),
    (("感叹句", "宾语从句引导词", "if 引导宾语从句", "节日"), "en_9_u2"),
    (("礼貌问路", "宾语从句语序", "疑问词+不定式", "校园场所"), "en_9_u3"),
    (("used to",), "en_9_u4"),
    (("被动语态", "一般现在时的被动", "传统非遗", "文化介绍", "made of", "made from"), "en_9_u5"),
    (("一般过去时的被动",), "en_9_u6"),
    (("情态动词",), "en_9_u7"),
    (("定语从句",), "en_9_u9"),
    (("现在完成", "过去分词"), "en_8b_u8"),
    (("条件状语从句", "一般将来时"), "en_8a_u10"),
    (("原因状语从句", "让步状语从句", "时间状语从句"), "en_8b_u6"),
    (("最高级", "比较级"), "en_8a_u4"),
    (("反身代词",), "en_8b_u1"),
    (("不定代词",), "en_8a_u1"),
    (("there be", "方位介词"), "en_7b_u8"),
    (("动名词", "动词不定式"), "en_8b_u2"),
    (("被动",), "en_9_u5"),
    (("宾语从句",), "en_9_u2"),
]

MATH_MACRO_SPECS: list[dict[str, Any]] = [
    {
        "macro_id": "mn_num",
        "title": "有理数与实数",
        "short_title": "有理数·实数",
        "domain": "数与代数",
        "lane": 0,
        "stage": 0,
        "pos": [95, 130],
        "chapter_nums": [1, 6],
        "summary": "正负数、数轴、绝对值与平方根立方根，完成从有理数到实数系的扩充。",
    },
    {
        "macro_id": "mn_alg",
        "title": "整式与因式分解",
        "short_title": "整式·因式分解",
        "domain": "数与代数",
        "lane": 0,
        "stage": 1,
        "pos": [255, 95],
        "chapter_nums": [2, 14],
        "summary": "合并同类项、幂的运算、乘法公式及提公因式与公式法因式分解。",
    },
    {
        "macro_id": "mn_lin_eq",
        "title": "一次方程与不等式",
        "short_title": "一次方程·不等式",
        "domain": "数与代数",
        "lane": 0,
        "stage": 1,
        "pos": [265, 225],
        "chapter_nums": [3, 8, 9],
        "summary": "一元一次方程、二元一次方程组消元思想与一元一次不等式组解集。",
    },
    {
        "macro_id": "mn_frac_rad",
        "title": "分式与二次根式",
        "short_title": "分式·二次根式",
        "domain": "数与代数",
        "lane": 0,
        "stage": 2,
        "pos": [445, 90],
        "chapter_nums": [15, 16],
        "summary": "分式通分约分、分式方程验根与最简二次根式化简运算。",
    },
    {
        "macro_id": "mn_coord_lin",
        "title": "坐标系与一次函数",
        "short_title": "坐标系·一次函数",
        "domain": "数与代数",
        "lane": 0,
        "stage": 2,
        "pos": [460, 235],
        "chapter_nums": [7, 19],
        "summary": "平面直角坐标系坐标特征、一次函数图象增减性与方程不等式数形结合。",
    },
    {
        "macro_id": "mn_quad_eq",
        "title": "一元二次方程",
        "short_title": "一元二次方程",
        "domain": "数与代数",
        "lane": 0,
        "stage": 3,
        "pos": [645, 115],
        "chapter_nums": [21],
        "summary": "配方法、求根公式、因式分解法、判别式与韦达定理及应用建模。",
    },
    {
        "macro_id": "mn_inv_fn",
        "title": "反比例函数",
        "short_title": "反比例函数",
        "domain": "数与代数",
        "lane": 0,
        "stage": 4,
        "pos": [665, 255],
        "chapter_nums": [26],
        "summary": "双曲线 k 的几何意义、象限增减性与一次函数交点综合。",
    },
    {
        "macro_id": "mn_quad_fn",
        "title": "二次函数",
        "short_title": "二次函数",
        "domain": "数与代数",
        "lane": 0,
        "stage": 5,
        "pos": [875, 165],
        "chapter_nums": [22],
        "summary": "抛物线顶点式、对称性、最值、与一元二次方程关系及代几压轴应用。",
    },
    {
        "macro_id": "mn_geo_base",
        "title": "相交平行与三角形",
        "short_title": "平行线·三角形",
        "domain": "图形与几何",
        "lane": 1,
        "stage": 0,
        "pos": [140, 395],
        "chapter_nums": [4, 5, 11],
        "summary": "线段与角、平行线判定性质、三角形三边关系与内外角倒角模型。",
    },
    {
        "macro_id": "mn_cong_sym",
        "title": "全等三角形与轴对称",
        "short_title": "全等·轴对称",
        "domain": "图形与几何",
        "lane": 1,
        "stage": 1,
        "pos": [345, 395],
        "chapter_nums": [12, 13],
        "summary": "SSS/SAS/ASA/AAS/HL 全等证明体系、角平分线、垂直平分线与等腰三角形。",
    },
    {
        "macro_id": "mn_pyth_quad",
        "title": "勾股定理与平行四边形",
        "short_title": "勾股·四边形",
        "domain": "图形与几何",
        "lane": 1,
        "stage": 2,
        "pos": [545, 395],
        "chapter_nums": [17, 18],
        "summary": "直角三角形三边勾股度量、平行四边形与矩形菱形正方形判定性质。",
    },
    {
        "macro_id": "mn_rot_circle",
        "title": "旋转与圆",
        "short_title": "旋转·圆",
        "domain": "图形与几何",
        "lane": 1,
        "stage": 4,
        "pos": [735, 395],
        "chapter_nums": [23, 24],
        "summary": "中心对称旋转变换、垂径定理、圆周角定理、切线判定与弧长扇形。",
    },
    {
        "macro_id": "mn_sim_trig",
        "title": "相似、三角函数与视图",
        "short_title": "相似·三角函数",
        "domain": "图形与几何",
        "lane": 1,
        "stage": 5,
        "pos": [905, 385],
        "chapter_nums": [27, 28, 29],
        "summary": "相似三角形比例模型、锐角正弦余弦正切解直角三角形及三视图。",
    },
    {
        "macro_id": "mn_stat_prob",
        "title": "统计分析与概率",
        "short_title": "统计·概率",
        "domain": "统计与概率",
        "lane": 2,
        "stage": 3,
        "pos": [545, 540],
        "chapter_nums": [10, 20, 25],
        "summary": "抽样直方图、平均数中位数众数方差及列表树状图求古典概型概率。",
    },
]

MATH_MACRO_EDGES: list[dict[str, str]] = [
    {"from": "mn_num", "to": "mn_alg", "rel": "字母代数化"},
    {"from": "mn_num", "to": "mn_lin_eq", "rel": "等式与不等式运算"},
    {"from": "mn_num", "to": "mn_coord_lin", "rel": "数轴拓展到平面坐标"},
    {"from": "mn_num", "to": "mn_stat_prob", "rel": "数据度量"},
    {"from": "mn_alg", "to": "mn_frac_rad", "rel": "整式扩充至分式根式"},
    {"from": "mn_alg", "to": "mn_quad_eq", "rel": "因式分解降次"},
    {"from": "mn_lin_eq", "to": "mn_coord_lin", "rel": "一次方程与直线"},
    {"from": "mn_lin_eq", "to": "mn_quad_eq", "rel": "一次升二次建模"},
    {"from": "mn_frac_rad", "to": "mn_quad_eq", "rel": "配方开根号"},
    {"from": "mn_frac_rad", "to": "mn_inv_fn", "rel": "分式函数化"},
    {"from": "mn_frac_rad", "to": "mn_pyth_quad", "rel": "二次根式边长计算"},
    {"from": "mn_coord_lin", "to": "mn_inv_fn", "rel": "函数图象分析"},
    {"from": "mn_coord_lin", "to": "mn_quad_fn", "rel": "一次升二次函数"},
    {"from": "mn_quad_eq", "to": "mn_quad_fn", "rel": "零点与抛物线交点"},
    {"from": "mn_quad_eq", "to": "mn_rot_circle", "rel": "垂径切线方程求解"},
    {"from": "mn_inv_fn", "to": "mn_quad_fn", "rel": "函数综合"},
    {"from": "mn_geo_base", "to": "mn_cong_sym", "rel": "倒角到全等证明"},
    {"from": "mn_cong_sym", "to": "mn_pyth_quad", "rel": "全等推导特殊四边形"},
    {"from": "mn_cong_sym", "to": "mn_rot_circle", "rel": "全等旋转模型"},
    {"from": "mn_pyth_quad", "to": "mn_coord_lin", "rel": "几何距离公式"},
    {"from": "mn_pyth_quad", "to": "mn_rot_circle", "rel": "垂径勾股计算"},
    {"from": "mn_pyth_quad", "to": "mn_sim_trig", "rel": "直角三角形边角比"},
    {"from": "mn_rot_circle", "to": "mn_sim_trig", "rel": "圆中相似模型"},
    {"from": "mn_quad_fn", "to": "mn_sim_trig", "rel": "代几综合压轴"},
]

EN_MACRO_META: dict[str, dict[str, Any]] = {
    "gc_morphology": {"short_title": "词法·构词", "domain": "词法与时态根基", "lane": 0, "stage": 0, "pos": [110, 175], "summary": "名词单复数、代词、冠词、介词方位与构词法基础。"},
    "gc_tenses": {"short_title": "八大核心时态", "domain": "词法与时态根基", "lane": 0, "stage": 1, "pos": [320, 125], "summary": "一般现在/过去/将来、现在/过去进行、现在/过去完成时标志与辨析。"},
    "gc_comparison": {"short_title": "比较级·最高级", "domain": "词法与时态根基", "lane": 0, "stage": 2, "pos": [330, 265], "summary": "形容词与副词原级、比较级、最高级规则变化及常见句式。"},
    "gc_modals": {"short_title": "情态动词·推测", "domain": "谓语与非谓语进阶", "lane": 1, "stage": 1, "pos": [290, 415], "summary": "can/must/should/may 义务许可及 must/might/can't 表推测。"},
    "gc_non_finite": {"short_title": "非谓语动词", "domain": "谓语与非谓语进阶", "lane": 1, "stage": 2, "pos": [525, 375], "summary": "动词不定式 to do、动名词 V-ing 作主宾表状补核心搭配。"},
    "gc_passive": {"short_title": "被动语态体系", "domain": "谓语与非谓语进阶", "lane": 1, "stage": 3, "pos": [565, 165], "summary": "am/is/are done、was/were done 及含情态动词的被动语态结构。"},
    "gc_special_sentences": {"short_title": "感叹·特殊句式", "domain": "复合从句与特殊句式", "lane": 2, "stage": 2, "pos": [510, 520], "summary": "There be、祈使句、What/How 感叹句与倒装强调基础。"},
    "gc_adverbial_clause": {"short_title": "状语从句", "domain": "复合从句与特殊句式", "lane": 2, "stage": 3, "pos": [745, 325], "summary": "if/unless 条件、when/while 时间（主将从现）及原因让步结果状语从句。"},
    "gc_object_clause": {"short_title": "宾语从句", "domain": "复合从句与特殊句式", "lane": 2, "stage": 4, "pos": [825, 160], "summary": "that/if/whether/wh- 引导词、陈述语序与主从时态呼应三要素。"},
    "gc_attributive_clause": {"short_title": "定语从句", "domain": "复合从句与特殊句式", "lane": 2, "stage": 5, "pos": [900, 445], "summary": "who/whom/whose/that/which 关系代词与关系副词修饰先行词。"},
}

EN_MACRO_EDGES: list[dict[str, str]] = [
    {"from": "gc_morphology", "to": "gc_tenses", "rel": "人称数与谓语一致"},
    {"from": "gc_morphology", "to": "gc_comparison", "rel": "形副词性延伸"},
    {"from": "gc_morphology", "to": "gc_modals", "rel": "助动词与情态基础"},
    {"from": "gc_morphology", "to": "gc_special_sentences", "rel": "基础句型构建"},
    {"from": "gc_tenses", "to": "gc_passive", "rel": "时态+be done融合"},
    {"from": "gc_tenses", "to": "gc_non_finite", "rel": "谓语与非谓语区分"},
    {"from": "gc_tenses", "to": "gc_adverbial_clause", "rel": "主将从现时态配合"},
    {"from": "gc_tenses", "to": "gc_object_clause", "rel": "主从时态呼应"},
    {"from": "gc_modals", "to": "gc_passive", "rel": "情态动词被动should be done"},
    {"from": "gc_modals", "to": "gc_object_clause", "rel": "Could委婉请求宾从"},
    {"from": "gc_comparison", "to": "gc_adverbial_clause", "rel": "the+比较级句式"},
    {"from": "gc_non_finite", "to": "gc_object_clause", "rel": "疑问词+to do互换"},
    {"from": "gc_non_finite", "to": "gc_attributive_clause", "rel": "分词短语与定从"},
    {"from": "gc_special_sentences", "to": "gc_object_clause", "rel": "感叹词与疑问词辨析"},
    {"from": "gc_adverbial_clause", "to": "gc_object_clause", "rel": "if条件与是否辨析"},
    {"from": "gc_passive", "to": "gc_attributive_clause", "rel": "被动修饰语转换"},
]


TERM_SPECS: dict[str, dict[str, Any]] = {
    "7a": {
        "term_id": "7a",
        "label": "七年级上册",
        "grade": "七年级",
        "term_label": "七年级上学期",
        "math_anchor": "3.2",
        "math_macro": "mn_lin_eq",
        "math_focus": "合并同类项与移项变号 · 一元一次方程规范求解",
        "en_anchor": "en_7a_u5",
        "en_macro": "gc_tenses",
        "en_focus": "实义动词一般现在时第三人称单数与 do / does 助动词",
    },
    "7b": {
        "term_id": "7b",
        "label": "七年级下册",
        "grade": "七年级",
        "term_label": "七年级下学期",
        "math_anchor": "8.2",
        "math_macro": "mn_lin_eq",
        "math_focus": "代入与加减消元法解二元一次方程组",
        "en_anchor": "en_7b_u6",
        "en_macro": "gc_tenses",
        "en_focus": "现在进行时 am / is / are + V-ing 结构与分词变化",
    },
    "8a": {
        "term_id": "8a",
        "label": "八年级上册",
        "grade": "八年级",
        "term_label": "八年级上学期",
        "math_anchor": "14.3",
        "math_macro": "mn_alg",
        "math_focus": "提公因式法与平方差、完全平方公式因式分解",
        "en_anchor": "en_8a_u10",
        "en_macro": "gc_adverbial_clause",
        "en_focus": "if 引导的条件状语从句（主将从现）与 should 提建议",
    },
    "8b": {
        "term_id": "8b",
        "label": "八年级下册",
        "grade": "八年级",
        "term_label": "八年级下学期",
        "math_anchor": "19.2",
        "math_macro": "mn_coord_lin",
        "math_focus": "一次函数 y = kx + b 图象增减性与解析式求解",
        "en_anchor": "en_8b_u8",
        "en_macro": "gc_tenses",
        "en_focus": "现在完成时 have / has + 过去分词与 already / yet 用法",
    },
    "9a": {
        "term_id": "9a",
        "label": "九年级上册",
        "grade": "九年级",
        "term_label": "九年级上学期 · 第 10 周",
        "math_anchor": "21.2.3",
        "math_macro": "mn_quad_eq",
        "math_focus": "提公因式与十字相乘法解方程 · 警惕两边同除含未知数因式导致丢根",
        "en_anchor": "en_9_u5",
        "en_macro": "gc_passive",
        "en_focus": "be made of / from / in 辨析 · 一般现在时被动语态 am/is/are + done",
    },
    "9b": {
        "term_id": "9b",
        "label": "九年级下册",
        "grade": "九年级",
        "term_label": "九年级下学期",
        "math_anchor": "27.2",
        "math_macro": "mn_sim_trig",
        "math_focus": "相似三角形判定定理与周长比、面积比性质应用",
        "en_anchor": "en_9_u12",
        "en_macro": "gc_tenses",
        "en_focus": "过去完成时 had + 过去分词表示“过去的过去”与从句衔接",
    },
}

DEFAULT_TERM = "9a"


def normalize_term(term: str | None) -> str:
    t = str(term or "").strip().lower()
    return t if t in TERM_SPECS else DEFAULT_TERM


def _det_mastery(seed_key: str, low: int, high: int) -> int:
    h = 2166136261
    for ch in seed_key:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return low + (h % (high - low + 1))


@lru_cache(maxsize=8)
def load_base_graphs(term: str = DEFAULT_TERM) -> dict[str, dict[str, Any]]:
    norm_term = normalize_term(term)
    g7 = _load_json("raw_math_g7.json").get("books", [])
    g89 = _load_json("raw_math_g8_g9.json").get("books", [])
    math_books = [*g7, *g89]

    en78 = _load_json("raw_en_g7_g8.json").get("books", [])
    en9_raw = _load_json("raw_en_g9.json")
    en9 = en9_raw.get("books", [])
    grammar_clusters = en9_raw.get("grammar_clusters", [])
    en_books = [*en78, *en9]

    return {
        "math": _build_math_graph(math_books, norm_term),
        "en": _build_en_graph(en_books, grammar_clusters, norm_term),
    }


def _build_math_graph(books: list[dict[str, Any]], term: str = DEFAULT_TERM) -> dict[str, Any]:
    spec = TERM_SPECS[normalize_term(term)]
    current_code = spec["math_anchor"]
    all_codes: list[str] = []
    for b in books:
        for ch in b.get("chapters", []):
            for sec in ch.get("sections", []):
                all_codes.append(sec["code"])

    cur_idx = all_codes.index(current_code) if current_code in all_codes else max(0, len(all_codes) - 1)
    code_set = set(all_codes)
    edges: list[dict[str, str]] = []
    lit_count = 0
    total_count = len(all_codes)

    enriched_books = copy.deepcopy(books)
    cur_book_info: dict[str, Any] = {}
    cur_ch_info: dict[str, Any] = {}
    cur_sec_info: dict[str, Any] = {}

    # 定位当前小节所在章号
    cur_ch_num = 21
    for b in enriched_books:
        for ch in b.get("chapters", []):
            if any(s.get("code") == current_code for s in ch.get("sections", [])):
                cur_ch_num = int(ch.get("num", 21))
                break

    seq = 0
    for b in enriched_books:
        b_lit = 0
        b_total = 0
        for ch in b.get("chapters", []):
            ch_lit = 0
            ch_mastery_sum = 0
            secs = ch.get("sections", [])
            is_cur_ch = int(ch.get("num", 0)) == cur_ch_num
            for i, sec in enumerate(secs):
                code = sec["code"]
                sec["node_id"] = f"math_{code}"
                sec["order"] = seq
                ew = sec.get("exam_weight")
                if isinstance(ew, (int, float)):
                    sec["exam_weight"] = "压轴常考" if ew >= 0.9 else "高频核心" if ew >= 0.75 else "基础必考"
                elif not ew:
                    sec["exam_weight"] = "核心考点"
                if seq < cur_idx:
                    sec["status"] = "mastered"
                    base_m = _det_mastery(code, 78, 97)
                    if ch.get("num") == 21 and current_code == "21.2.3":
                        base_m = {"21.1": 86, "21.2": 78, "21.2.1": 80, "21.2.2": 74}.get(code, 78)
                    sec["mastery"] = base_m
                    sec["today"] = is_cur_ch and (seq == cur_idx - 1)
                    lit_count += 1
                    b_lit += 1
                    ch_lit += 1
                elif seq == cur_idx:
                    sec["status"] = "learning"
                    sec["mastery"] = 68 if current_code == "21.2.3" else 72
                    sec["today"] = True
                    lit_count += 1
                    b_lit += 1
                    ch_lit += 1
                    cur_book_info = b
                    cur_ch_info = ch
                    cur_sec_info = sec
                elif is_cur_ch:
                    sec["status"] = "next"
                    sec["mastery"] = 25 if seq == cur_idx + 1 else 0
                    sec["today"] = False
                else:
                    sec["status"] = "locked"
                    sec["mastery"] = 0
                    sec["today"] = False

                ch_mastery_sum += sec["mastery"]
                b_total += 1
                seq += 1

                prereqs = [p for p in sec.get("prereqs", []) if p in code_set]
                if not prereqs and i > 0:
                    prereqs = [secs[i - 1]["code"]]
                sec["prereqs"] = prereqs
                for p in prereqs:
                    edges.append({"from": p, "to": code})

            ch["total_sections"] = len(secs)
            ch["lit_sections"] = ch_lit
            if is_cur_ch:
                ch["status"] = "learning"
                if current_code == "21.2.3":
                    ch["mastery"] = 74
                else:
                    lit_in_ch = [s["mastery"] for s in secs if s["status"] in ("mastered", "learning")]
                    ch["mastery"] = round(sum(lit_in_ch) / len(lit_in_ch)) if lit_in_ch else 72
                cur_ch_info = ch
            elif ch_lit == len(secs) and secs:
                ch["status"] = "mastered"
                ch["mastery"] = round(ch_mastery_sum / len(secs))
            else:
                ch["status"] = "locked"
                ch["mastery"] = 0
        b["total_sections"] = b_total
        b["lit_sections"] = b_lit
        b["progress_pct"] = round(b_lit * 100 / b_total) if b_total else 0

    pct = round(lit_count * 100 / total_count) if total_count else 70
    return {
        "subject": "math",
        "term": normalize_term(term),
        "term_label": spec["label"],
        "title": "初中数学",
        "en_title": "Mathematics",
        "publisher": "人教版 · 七年级上册 — 九年级下册",
        "current": {
            "term": normalize_term(term),
            "term_label": spec["label"],
            "book_id": cur_book_info.get("book_id", "math_9a"),
            "book_title": cur_book_info.get("title", "九年级上册"),
            "chapter_id": f"math_ch{cur_ch_info.get('num', 21)}",
            "chapter_no": cur_ch_info.get("no", "第二十一章"),
            "chapter_title": cur_ch_info.get("title", "一元二次方程"),
            "section_code": current_code,
            "section_title": cur_sec_info.get("title", "因式分解法"),
            "chapter_mastery": int(cur_ch_info.get("mastery", 74)),
            "today_focus": spec["math_focus"],
        },
        "stats": {
            "lit_nodes": lit_count,
            "total_nodes": total_count,
            "progress_pct": pct,
            "books_count": len(enriched_books),
            "chapters_count": sum(len(b.get("chapters", [])) for b in enriched_books),
            "domains": ["数与代数", "图形与几何", "统计与概率"],
        },
        "books": enriched_books,
        "edges": edges,
    }


def _build_en_graph(books: list[dict[str, Any]], grammar_clusters: list[dict[str, Any]], term: str = DEFAULT_TERM) -> dict[str, Any]:
    spec = TERM_SPECS[normalize_term(term)]
    current_uid = spec["en_anchor"]
    all_uids: list[str] = []
    for b in books:
        for u in b.get("units", []):
            all_uids.append(u["unit_id"])

    cur_idx = all_uids.index(current_uid) if current_uid in all_uids else max(0, len(all_uids) - 1)
    uid_set = set(all_uids)
    edges: list[dict[str, str]] = []
    lit_units = 0
    total_units = len(all_uids)
    lit_vocab = 0
    total_vocab = 0

    enriched_books = copy.deepcopy(books)
    cur_book_info: dict[str, Any] = {}
    cur_unit_info: dict[str, Any] = {}
    seq = 0
    prev_uid = None
    for b in enriched_books:
        b_lit = 0
        units = b.get("units", [])
        is_cur_book = any(u.get("unit_id") == current_uid for u in units)
        for u in units:
            uid = u["unit_id"]
            v_cnt = int(u.get("vocab_count", 28))
            total_vocab += v_cnt
            u["order"] = seq
            if seq < cur_idx:
                u["status"] = "mastered"
                u["mastery"] = _det_mastery(uid, 80, 96)
                u["today"] = seq == cur_idx - 1
                lit_units += 1
                b_lit += 1
                lit_vocab += v_cnt
            elif seq == cur_idx:
                u["status"] = "learning"
                u["mastery"] = 76
                u["today"] = True
                lit_units += 1
                b_lit += 1
                lit_vocab += round(v_cnt * 0.68)
                cur_book_info = b
                cur_unit_info = u
            elif is_cur_book and seq <= cur_idx + 2:
                u["status"] = "next"
                u["mastery"] = 20 if seq == cur_idx + 1 else 0
                u["today"] = False
            else:
                u["status"] = "locked"
                u["mastery"] = 0
                u["today"] = False

            prereqs = [p for p in u.get("prereqs", []) if p in uid_set and p != uid]
            if not prereqs and prev_uid:
                prereqs = [prev_uid]
            u["prereqs"] = prereqs
            for p in prereqs:
                edges.append({"from": p, "to": uid})

            prev_uid = uid
            seq += 1

        b["total_units"] = len(units)
        b["lit_units"] = b_lit
        b["progress_pct"] = round(b_lit * 100 / len(units)) if units else 0

    # 构建单元索引供语法专题集群计算掌握度
    unit_map = {u["unit_id"]: u for b in enriched_books for u in b.get("units", [])}
    enriched_clusters = copy.deepcopy(grammar_clusters)
    for gc in enriched_clusters:
        uids = [x for x in gc.get("unit_ids", []) if x in unit_map]
        gc["unit_ids"] = uids
        if uids:
            lit_in = [unit_map[x] for x in uids if unit_map[x]["status"] in ("mastered", "learning")]
            gc["lit_count"] = len(lit_in)
            gc["total_count"] = len(uids)
            gc["mastery"] = round(sum(unit_map[x]["mastery"] for x in uids) / len(uids))
            gc["active"] = current_uid in uids
        else:
            gc["lit_count"] = 0
            gc["total_count"] = 0
            gc["mastery"] = 0
            gc["active"] = False

    pct = round(lit_units * 100 / total_units) if total_units else 80
    norm_t = normalize_term(term)
    en_book_display = spec["label"] if norm_t in ("9a", "9b") else cur_book_info.get("title", "九年级全一册")
    return {
        "subject": "en",
        "term": norm_t,
        "term_label": spec["label"],
        "title": "初中英语",
        "en_title": "English",
        "publisher": "人教版 Go for it! · 七年级上册 — 九年级全一册",
        "current": {
            "term": norm_t,
            "term_label": spec["label"],
            "book_id": cur_book_info.get("book_id", "en_9"),
            "book_title": cur_book_info.get("title", "九年级全一册"),
            "display_book_title": en_book_display,
            "unit_id": current_uid,
            "unit_code": cur_unit_info.get("code", "Unit 5"),
            "unit_title": cur_unit_info.get("title", "What are the shirts made of?"),
            "grammar_focus": cur_unit_info.get("grammar_focus") or "一般现在时的被动语态 · 主将从现句法衔接",
            "featured_word": {
                "word": "glass",
                "phonetic": "/ɡlɑːs/",
                "pos": "n.",
                "meaning": "玻璃；玻璃杯",
                "phrase": "made of glass",
                "source": "九全 Unit 5",
            },
            "unit_mastery": int(cur_unit_info.get("mastery", 76)),
            "today_focus": spec["en_focus"],
        },
        "stats": {
            "lit_nodes": lit_units,
            "total_nodes": total_units,
            "progress_pct": pct,
            "vocab_learned": lit_vocab,
            "vocab_total": total_vocab,
            "books_count": len(enriched_books),
        },
        "books": enriched_books,
        "grammar_clusters": enriched_clusters,
        "edges": edges,
    }


def _attach_macro_graph(graph: dict[str, Any]) -> dict[str, Any]:
    subject = graph.get("subject")
    if subject == "math":
        ch_by_num: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for b in graph.get("books", []):
            for ch in b.get("chapters", []):
                ch_by_num[int(ch.get("num", 0))] = (b, ch)

        cur_sec = graph.get("current", {}).get("section_code", "21.2.3")
        current_macro_id = "mn_quad_eq"
        macro_nodes: list[dict[str, Any]] = []
        for spec in MATH_MACRO_SPECS:
            secs: list[dict[str, Any]] = []
            ch_titles: list[str] = []
            for num in spec["chapter_nums"]:
                pair = ch_by_num.get(num)
                if not pair:
                    continue
                b, ch = pair
                ch_titles.append(f"{ch.get('no', '')} {ch.get('title', '')}".strip())
                for s in ch.get("sections", []):
                    secs.append(
                        {
                            "key": s["code"],
                            "code": s["code"],
                            "title": s["title"],
                            "book_title": b.get("title", ""),
                            "chapter_title": ch.get("title", ""),
                            "status": s.get("status", "locked"),
                            "mastery": int(s.get("mastery", 0)),
                            "today": bool(s.get("today", False)),
                            "exam_weight": s.get("exam_weight", "核心考点"),
                            "key_points": list(s.get("key_points") or []),
                            "formulas": list(s.get("formulas") or []),
                            "session_practice": s.get("session_practice"),
                        }
                    )
            child_keys = [s["key"] for s in secs]
            if cur_sec in child_keys:
                current_macro_id = spec["macro_id"]
            lit_secs = [s for s in secs if s["status"] in ("mastered", "learning") or s["mastery"] > 0]
            lit_cnt = len(lit_secs)
            tot_cnt = len(secs)
            has_learning = any(s["status"] == "learning" for s in secs)
            has_next = any(s["status"] == "next" for s in secs)
            if has_learning:
                status = "learning"
            elif tot_cnt and lit_cnt == tot_cnt:
                status = "mastered"
            elif lit_cnt > 0 or has_next:
                status = "next"
            else:
                status = "locked"
            mastery = round(sum(s["mastery"] for s in lit_secs) / len(lit_secs)) if lit_secs else 0
            macro_nodes.append(
                {
                    "macro_id": spec["macro_id"],
                    "title": spec["title"],
                    "short_title": spec["short_title"],
                    "domain": spec["domain"],
                    "lane": spec["lane"],
                    "stage": spec["stage"],
                    "pos": list(spec["pos"]),
                    "summary": spec["summary"],
                    "chapters_label": " · ".join(ch_titles),
                    "status": status,
                    "mastery": mastery,
                    "lit_count": lit_cnt,
                    "total_count": tot_cnt,
                    "today": any(s["today"] for s in secs),
                    "child_keys": child_keys,
                    "children": secs,
                }
            )
        graph["macro_graph"] = {
            "lanes": [
                {"lane": 0, "title": "数与代数", "sub": "数式运算 → 方程不等式 → 三大函数"},
                {"lane": 1, "title": "图形与几何", "sub": "平行倒角 → 全等轴对称 → 四边形与圆 → 相似三角"},
                {"lane": 2, "title": "统计与概率", "sub": "数据抽样整理 → 集中与离散度量 → 随机概率"},
            ],
            "current_macro_id": current_macro_id,
            "nodes": macro_nodes,
            "edges": copy.deepcopy(MATH_MACRO_EDGES),
        }
        return graph

    # 英语：以 10 大语法与话题主干作为网状大节点，下辖跨册单元（小节）与语法/词汇细化点
    unit_lookup: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for b in graph.get("books", []):
        for u in b.get("units", []):
            unit_lookup[u["unit_id"]] = (b, u)

    cur_uid = graph.get("current", {}).get("unit_id", "en_9_u5")
    norm_t = normalize_term(graph.get("term") or graph.get("current", {}).get("term"))
    preferred_en_macro = TERM_SPECS[norm_t]["en_macro"]
    current_macro_id = preferred_en_macro
    covered_uids: set[str] = set()
    clusters = copy.deepcopy(graph.get("grammar_clusters") or [])
    for gc in clusters:
        covered_uids.update(gc.get("unit_ids") or [])
    # 确保全部 58 个单元都能从大节点展开访问，不遗漏任何教材单元
    uncovered = [uid for uid in unit_lookup if uid not in covered_uids]
    if uncovered and clusters:
        clusters[0]["unit_ids"] = list(dict.fromkeys([*(clusters[0].get("unit_ids") or []), *uncovered]))

    macro_nodes = []
    matched_macro_ids: list[str] = []
    for idx, gc in enumerate(clusters):
        cid = gc["cluster_id"]
        meta = EN_MACRO_META.get(
            cid,
            {
                "short_title": gc.get("title", cid)[:7],
                "domain": "谓语与非谓语进阶",
                "lane": idx % 3,
                "stage": min(5, idx // 2),
                "pos": [140 + (idx % 5) * 185, 160 + (idx // 5) * 240],
                "summary": gc.get("title", ""),
            },
        )
        children: list[dict[str, Any]] = []
        for uid in gc.get("unit_ids") or []:
            pair = unit_lookup.get(uid)
            if not pair:
                continue
            b, u = pair
            children.append(
                {
                    "key": uid,
                    "code": f"{b.get('title', '').replace('年级', '').replace('全一册', '全')} {u.get('code', '')}".strip(),
                    "title": u.get("grammar_focus") or u.get("cn_title") or u.get("title", ""),
                    "en_title": u.get("title", ""),
                    "cn_title": u.get("cn_title", ""),
                    "book_title": b.get("title", ""),
                    "status": u.get("status", "locked"),
                    "mastery": int(u.get("mastery", 0)),
                    "today": bool(u.get("today", False)),
                    "key_points": list(u.get("grammar_points") or []),
                    "key_vocab": list(u.get("key_vocab") or [])[:8],
                    "key_patterns": list(u.get("key_patterns") or []),
                    "session_practice": u.get("session_practice"),
                }
            )
        child_keys = [c["key"] for c in children]
        if cur_uid in child_keys:
            matched_macro_ids.append(cid)
        lit_children = [c for c in children if c["status"] in ("mastered", "learning") or c["mastery"] > 0]
        lit_cnt = len(lit_children)
        tot_cnt = len(children)
        has_learning = any(c["key"] == cur_uid or c["status"] == "learning" for c in children)
        if has_learning:
            status = "learning"
        elif tot_cnt and lit_cnt == tot_cnt:
            status = "mastered"
        elif lit_cnt > 0:
            status = "next"
        else:
            status = "locked"
        mastery = round(sum(c["mastery"] for c in lit_children) / len(lit_children)) if lit_children else 0
        macro_nodes.append(
            {
                "macro_id": cid,
                "title": gc.get("title", cid),
                "short_title": meta["short_title"],
                "domain": meta["domain"],
                "lane": meta["lane"],
                "stage": meta["stage"],
                "pos": list(meta["pos"]),
                "summary": meta["summary"],
                "chapters_label": f"关联跨册 {tot_cnt} 个教材单元",
                "status": status,
                "mastery": mastery,
                "lit_count": lit_cnt,
                "total_count": tot_cnt,
                "today": any(c["today"] or c["key"] == cur_uid for c in children),
                "child_keys": child_keys,
                "children": children,
            }
        )

    if preferred_en_macro in matched_macro_ids:
        current_macro_id = preferred_en_macro
    elif matched_macro_ids:
        current_macro_id = matched_macro_ids[0]

    graph["macro_graph"] = {
        "lanes": [
            {"lane": 0, "title": "词法与时态根基", "sub": "词性构词 → 八大核心时态 → 比较等级"},
            {"lane": 1, "title": "谓语与非谓语进阶", "sub": "情态动词推测 → 被动语态体系 → 非谓语动词"},
            {"lane": 2, "title": "复合从句与特殊句式", "sub": "特殊句式 → 状语从句 → 宾语从句 → 定语从句"},
        ],
        "current_macro_id": current_macro_id,
        "nodes": macro_nodes,
        "edges": copy.deepcopy(EN_MACRO_EDGES),
    }
    return graph


def match_question_node(subject: str, tag: str | None) -> str | None:
    if not tag:
        return None
    rules = MATH_TAG_RULES if subject == "math" else EN_TAG_RULES
    for keywords, node_key in rules:
        if any(k in tag for k in keywords):
            return node_key
    return None


def get_subject_graph(
    subject: str,
    session_data: dict[str, Any] | None = None,
    term: str | None = None,
) -> dict[str, Any]:
    norm_t = normalize_term(term or (session_data or {}).get("learning_term"))
    graphs = load_base_graphs(norm_t)
    if subject not in graphs:
        raise KeyError(subject)
    graph = copy.deepcopy(graphs[subject])
    if not session_data:
        return _attach_macro_graph(graph)

    # 融合当前会话实时批改题目与变式巩固练习，动态反映“今天刚做过哪些题、对错如何、掌握度提升”
    captures = session_data.get("captures", {})
    questions = session_data.get("questions", {})
    variants = session_data.get("variants", {})
    node_records: dict[str, dict[str, Any]] = {}
    counted_variant_ids: set[str] = set()

    for q in reversed(list(questions.values())):
        vid = str(q.get("variant_id") or q.get("bank_question_id") or "")
        # A variant's latest canonical result wins over every historical capture.
        # This also keeps an on-screen correction from retaining a stale paper verdict.
        if vid in variants:
            continue
        if vid.startswith("var_"):
            if vid in counted_variant_ids:
                continue
            counted_variant_ids.add(vid)
        cap = captures.get(q.get("capture_id"), {})
        q_sub = cap.get("subject") or q.get("subject")
        if q_sub != subject:
            continue
        node_key = match_question_node(subject, q.get("tag"))
        if not node_key:
            continue
        rec = node_records.setdefault(
            node_key,
            {"total": 0, "right": 0, "wrong": 0, "variant_right": 0, "questions": []},
        )
        status = q.get("status")
        if status in ("right", "wrong", "blank"):
            rec["total"] += 1
            if status == "right":
                rec["right"] += 1
            elif status == "wrong":
                rec["wrong"] += 1
            vid = str(q.get("variant_id") or "")
            if not vid:
                bqid = str(q.get("bank_question_id") or "")
                if bqid.startswith("var_"):
                    vid = bqid
            if vid:
                counted_variant_ids.add(vid)
                if status == "right":
                    rec["variant_right"] += 1
            rec["questions"].append(
                {
                    "question_uid": q.get("question_uid"),
                    "no": q.get("no"),
                    "status": status,
                    "tag": q.get("tag"),
                }
            )

    default_anchor = "21.2.3" if subject == "math" else "en_9_u5"
    for v in variants.values() if isinstance(variants, dict) else []:
        if not isinstance(v, dict) or v.get("subject") != subject:
            continue
        v_status = v.get("status")
        if v_status not in ("right", "wrong"):
            continue
        node_key = match_question_node(subject, v.get("tag")) or default_anchor
        rec = node_records.setdefault(
            node_key,
            {"total": 0, "right": 0, "wrong": 0, "variant_right": 0, "questions": []},
        )
        vid = str(v.get("variant_id") or "")
        if vid and vid in counted_variant_ids:
            # 台灯回拍已计入 questions 统计，这里仅确保变式攻克标记已记录，不重复累加题数
            if v_status == "right" and rec["variant_right"] == 0:
                rec["variant_right"] = 1
            continue
        rec["total"] += 1
        if v_status == "right":
            rec["right"] += 1
            rec["variant_right"] += 1
        else:
            rec["wrong"] += 1
        rec["questions"].append(
            {
                "question_uid": vid,
                "no": "变式",
                "status": v_status,
                "tag": v.get("tag"),
            }
        )

    if subject == "math" and node_records:
        for b in graph["books"]:
            for ch in b["chapters"]:
                ch_changed = False
                for sec in ch["sections"]:
                    rec = node_records.get(sec["code"])
                    if rec:
                        sec["session_practice"] = rec
                        sec["today"] = True
                        if sec["status"] == "locked":
                            sec["status"] = "learning"
                        if rec["total"]:
                            base_m = sec["mastery"]
                            acc = round(rec["right"] * 100 / rec["total"])
                            blended = round(base_m * 0.6 + acc * 0.4) if base_m else acc
                            v_right = rec.get("variant_right", 0)
                            if v_right > 0:
                                blended = min(100, max(blended + 6 * v_right, base_m + 5 * v_right))
                            sec["mastery"] = max(0, min(100, blended))
                            ch_changed = True
                if ch_changed and ch.get("sections"):
                    lit_secs = [s for s in ch["sections"] if s["status"] in ("mastered", "learning") or s.get("mastery", 0) > 0]
                    if lit_secs:
                        ch["mastery"] = round(sum(s["mastery"] for s in lit_secs) / len(lit_secs))
                        if ch.get("num") == 21:
                            graph["current"]["chapter_mastery"] = ch["mastery"]
    elif subject == "en" and node_records:
        for b in graph["books"]:
            for u in b["units"]:
                rec = node_records.get(u["unit_id"])
                if rec:
                    u["session_practice"] = rec
                    u["today"] = True
                    if u["status"] == "locked":
                        u["status"] = "learning"
                    if rec["total"]:
                        base_m = u["mastery"]
                        acc = round(rec["right"] * 100 / rec["total"])
                        blended = round(base_m * 0.6 + acc * 0.4) if base_m else acc
                        v_right = rec.get("variant_right", 0)
                        if v_right > 0:
                            blended = min(100, max(blended + 6 * v_right, base_m + 5 * v_right))
                        u["mastery"] = max(0, min(100, blended))
                        if u["unit_id"] == graph["current"].get("unit_id"):
                            graph["current"]["unit_mastery"] = u["mastery"]

    return _attach_macro_graph(graph)


def get_node_mastery(
    subject: str,
    tag: str | None,
    session_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """查询指定学科与考点对应的知识图谱节点及其当前掌握度。"""
    subj = "en" if subject == "en" else "math"
    node_key = match_question_node(subj, tag) or ("en_9_u5" if subj == "en" else "21.2.3")
    graph = get_subject_graph(subj, session_data)
    if subj == "math":
        for b in graph["books"]:
            for ch in b["chapters"]:
                for sec in ch["sections"]:
                    if sec["code"] == node_key:
                        return {
                            "node_key": node_key,
                            "title": sec.get("title", ""),
                            "mastery": int(sec.get("mastery", 0)),
                            "status": sec.get("status", "learning"),
                        }
    else:
        for b in graph["books"]:
            for u in b["units"]:
                if u["unit_id"] == node_key:
                    return {
                        "node_key": node_key,
                        "title": u.get("title", ""),
                        "mastery": int(u.get("mastery", 0)),
                        "status": u.get("status", "learning"),
                    }
    return {"node_key": node_key, "title": "", "mastery": 0, "status": "learning"}


def get_overview_payload(
    session_data: dict[str, Any] | None = None,
    term: str | None = None,
) -> dict[str, Any]:
    norm_t = normalize_term(term or (session_data or {}).get("learning_term"))
    spec = TERM_SPECS[norm_t]
    math_g = get_subject_graph("math", session_data, term=norm_t)
    en_g = get_subject_graph("en", session_data, term=norm_t)

    questions = list((session_data or {}).get("questions", {}).values())
    scored_qs = [q for q in questions if q.get("qtype") not in ("listening", "writing")]
    done_qs = [q for q in scored_qs if q.get("status") in ("right", "wrong", "blank")]
    wrong_qs = [q for q in scored_qs if q.get("status") == "wrong"]
    caps = list((session_data or {}).get("captures", {}).values())

    math_lit = math_g["stats"]["lit_nodes"]
    math_tot = math_g["stats"]["total_nodes"]
    en_lit = en_g["stats"]["lit_nodes"]
    en_tot = en_g["stats"]["total_nodes"]
    overall_lit_pct = (
        round((math_lit + en_lit) * 100 / (math_tot + en_tot)) if (math_tot + en_tot) else 74
    )

    notes_map = (session_data or {}).get("notes") or {}
    evaluated_notes = [n for n in notes_map.values() if isinstance(n, dict) and n.get("status") == "done" and isinstance(n.get("score"), (int, float))]
    latest_note_score = int(evaluated_notes[-1]["score"]) if evaluated_notes else 78

    mr = (session_data or {}).get("mistakes_review")
    if isinstance(mr, dict) and "due_count" in mr:
        due_count = int(mr.get("due_count", 0))
        active_count = int(mr.get("active_count", 0))
        mastered_count = int(mr.get("mastered_count", 0))
        freshness_pct = max(0, min(100, int(mr.get("freshness_pct", 100))))
    else:
        due_count = len(wrong_qs)
        active_count = len(wrong_qs)
        mastered_count = 0
        freshness_pct = 100 if not wrong_qs else max(25, 100 - len(wrong_qs) * 15)

    comp = (session_data or {}).get("companion") or {}
    comp_status = str(comp.get("status") or ("studying" if comp.get("enabled", True) else "paused"))
    focused_sec = max(0, int(comp.get("focused_seconds") or 0))
    seated_sec = max(0, int(comp.get("seated_seconds") or 0))
    comp_status_labels = {
        "studying": "专注学习中",
        "idle_pen": "停笔思考中",
        "phone_detected": "检测到手机",
        "away": "暂时离座",
        "no_camera": "未接入摄像头",
        "paused": "陪伴监测已暂停",
    }

    return {
        "student": {
            "name": "小宇",
            "grade": spec["grade"],
            "term": norm_t,
            "term_label": spec["term_label"],
            "streak_days": 23,
            "knowledge_lit_pct": overall_lit_pct,
            "mistake_freshness_pct": freshness_pct,
        },
        "companion": {
            "enabled": bool(comp.get("enabled", True)),
            "voice_enabled": bool(comp.get("voice_enabled", True)),
            "status": comp_status,
            "status_label": str(comp.get("status_label") or comp_status_labels.get(comp_status, "专注学习中")),
            "seated_seconds": seated_sec,
            "focused_seconds": focused_sec,
            "focused_minutes": focused_sec // 60,
            "phone_present": bool(comp.get("phone_present", False)),
            "phone_alert_count": int(comp.get("phone_alert_count") or 0),
            "privacy_note": str(comp.get("privacy_note") or "端侧本地识别 · 画面不出设备"),
        },
        "tasks": {
            "homework": {
                "done_pages": len(caps),
                "target_pages": 4,
                "questions_done": len(done_qs),
                "questions_total": len(scored_qs),
            },
            "notes": {"last_score": latest_note_score, "checked_count": len(evaluated_notes)},
            "vocab": {
                "recommend_count": 12,
                "unit": "九全 Unit 5",
                "mistakes_count": int(((session_data or {}).get("vocab") or {}).get("mistakes_count", 0)),
            },
            "mistakes": {
                "due_count": due_count,
                "active_count": active_count,
                "mastered_count": mastered_count,
                "freshness_pct": freshness_pct,
                "session_wrong": len(wrong_qs),
            },
        },
        "subjects": {
            "math": {
                "subject": "math",
                "no": "01",
                "title": math_g["title"],
                "en_title": math_g["en_title"],
                "publisher": math_g["publisher"],
                "current": math_g["current"],
                "stats": math_g["stats"],
            },
            "en": {
                "subject": "en",
                "no": "02",
                "title": en_g["title"],
                "en_title": en_g["en_title"],
                "publisher": en_g["publisher"],
                "current": en_g["current"],
                "stats": en_g["stats"],
            },
        },
    }
