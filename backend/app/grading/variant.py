"""同考点同易错点变式题生成与双层验算门禁（SymPy 符号求根 + 独立双模型盲解校验）。"""

from __future__ import annotations

import ast
import json
import re
import time
import unicodedata
from typing import Any
from uuid import uuid4

import httpx
import sympy
from sympy import Eq, FiniteSet, S, Symbol, nsimplify, simplify, solveset, sqrt
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    stringify_expr,
    standard_transformations,
)

from app.mistakes.store import normalize_subject
from app.telemetry import log

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_SAFE_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
    "Symbol": sympy.Symbol,
    "Add": sympy.Add,
    "Mul": sympy.Mul,
    "Pow": sympy.Pow,
    "sqrt": sympy.sqrt,
    "Abs": sympy.Abs,
    "pi": sympy.pi,
}

_VAR_NAMES = ("x", "y", "z", "t", "m", "n", "k", "a", "b", "c")
_LOCAL_SYMBOLS: dict[str, Any] = {
    **{name: Symbol(name, real=True) for name in _VAR_NAMES},
    "sqrt": sqrt,
    "Abs": sympy.Abs,
    "pi": sympy.pi,
}
_ALLOWED_IDENTIFIERS = set(_LOCAL_SYMBOLS.keys())

_SUPERSCRIPTS = str.maketrans(
    {
        "⁰": "^0",
        "¹": "^1",
        "²": "^2",
        "³": "^3",
        "⁴": "^4",
        "⁵": "^5",
        "⁶": "^6",
        "⁷": "^7",
        "⁸": "^8",
        "⁹": "^9",
        "⁻": "^-",
    }
)
_SUBSCRIPTS = str.maketrans(
    {
        "₀": "_0",
        "₁": "_1",
        "₂": "_2",
        "₃": "_3",
        "₄": "_4",
        "₅": "_5",
        "₆": "_6",
        "₇": "_7",
        "₈": "_8",
        "₉": "_9",
    }
)

_NON_ROOT_QUESTION_HINTS = (
    "判别式",
    "两根之和",
    "两根之积",
    "根与系数的关系",
    "二次项系数",
    "一次项系数",
    "常数项",
    "一般形式",
    "顶点坐标",
    "对称轴",
    "开口方向",
    "配方",
    "较大根",
    "较小根",
    "正根",
    "负根",
    "正实数根",
    "负实数根",
    "另一个根",
    "整数根",
)

_NO_REAL_ROOT_PATTERNS = re.compile(r"^(?:无实数根|无实根|无解|没有实数根|∅|empty|none)$", re.IGNORECASE)
_CHOICE_LETTER_RE = re.compile(r"^\s*([A-Ha-h])(?:[\s.、．:：)）]|$)")


class VariantVerificationError(ValueError):
    """变式题未通过 SymPy 或双模型独立验算门禁时抛出，绝不向学生输出可疑答案。"""


VARIANT_GEN_SYSTEM = (
    "你是经验丰富的初中数学与英语命题老师。请根据给定的原题（含题干、题型、考点与学生易错点），"
    "生成 1 道【同考点、保留完全相同易错陷阱、但更换具体数字/参数/语境】的高质量变式练习题。\n"
    "命题铁律：\n"
    "1. 必须与原题不是同一道题（必须修改方程系数/常数或英语句子情境），但核心解法与陷阱完全一致"
    "（例如原题陷阱是“两边同除含未知数因式导致丢根”，变式题也必须设计公因式不为0与为0两个根，如 (x-3)^2 = 4(x-3)）。\n"
    "2. 题干清晰严谨，数学公式使用简洁标准的书写（如 x² - 5x + 6 = 0 或 $(x-3)^2 = 4(x-3)$）。\n"
    "3. 选择题 qtype 为 \"choice\"，options 必须为 4 个带 A./B./C./D. 前缀的明确选项且有且仅有 1 个正确答案，"
    "answer 只填单个大写字母（如 \"C\"），answer_display 填完整展示（如 \"C. x₁=3, x₂=7\"）；"
    "填空题或计算解答题 options 填 []，answer 填简洁标准答案（多根用英文逗号分隔，如 \"3, 7\"），"
    "answer_display 填规范写法（如 \"x₁ = 3, x₂ = 7\"）。\n"
    "4. sympy_equation 字段规则：仅当本题最终所求答案直接是某个单变量代数方程的全部实数根时，"
    "填写纯 ASCII 方程（如 \"(x-3)**2 = 4*(x-3)\" 或 \"x**2 - 5*x + 6 = 0\"，未知数统一用 x）；"
    "若本题是英语题、几何题、函数性质题或求判别式/韦达定理表达式值，sympy_equation 必须填 null。\n"
    "5. solution_steps 给出 2 到 4 步简明推导步骤数组；trap_note 用一句话点明本题防错关键（20到45字）。\n"
    "6. 仅输出一个合法的 JSON 对象，不要附加代码块围栏或额外说明。"
)

VARIANT_GEN_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "variant_question",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "stem": {"type": "string"},
                "qtype": {"type": "string", "enum": ["choice", "fill", "math", "text"]},
                "options": {"type": "array", "items": {"type": "string"}},
                "answer": {"type": "string"},
                "answer_display": {"type": "string"},
                "sympy_equation": {"type": ["string", "null"]},
                "solution_steps": {"type": "array", "items": {"type": "string"}},
                "trap_note": {"type": "string"},
                "tag": {"type": "string"},
            },
            "required": [
                "stem",
                "qtype",
                "options",
                "answer",
                "answer_display",
                "sympy_equation",
                "solution_steps",
                "trap_note",
                "tag",
            ],
            "additionalProperties": False,
        },
    },
}

DUAL_SOLVE_SYSTEM = (
    "你是独立审题验算老师。请只根据给定的题干与选项独立严谨求解，不要猜测命题人意图。\n"
    "规则：\n"
    "1. 选择题 answer 只输出单个大写字母（如 \"A\"/\"B\"/\"C\"/\"D\"）；"
    "填空题或解答题直接输出最简最终答案（方程多解用英文逗号分隔，如 \"2, 4\"；英语填空只填所缺词形，如 \"made\"）。\n"
    "2. 若题目存在歧义、无唯一确定答案或选项全错，answer 填 \"INVALID\"。\n"
    "3. 仅输出 JSON：{\"reasoning\": \"简短验算过程\", \"answer\": \"最终答案\"}。"
)

DUAL_SOLVE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "independent_solve",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string"},
                "answer": {"type": "string"},
            },
            "required": ["reasoning", "answer"],
            "additionalProperties": False,
        },
    },
}


def extract_choice_letter(text: str | None) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).strip()
    if len(s) == 1 and s.upper() in "ABCDEFGH":
        return s.upper()
    m = _CHOICE_LETTER_RE.match(s)
    return m.group(1).upper() if m else ""


def _replace_latex_frac_and_sqrt(text: str) -> str:
    s = text
    for _ in range(6):
        s_next = re.sub(
            r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
            r"((\1)/(\2))",
            s,
        )
        s_next = re.sub(
            r"\\sqrt\s*\[([^{}\[\]]+)\]\s*\{([^{}]+)\}",
            r"((\2)**(1/(\1)))",
            s_next,
        )
        s_next = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s_next)
        if s_next == s:
            break
        s = s_next
    s = re.sub(r"√\s*\(([^()]+)\)", r"sqrt(\1)", s)
    s = re.sub(r"√\s*([0-9]+(?:\.[0-9]+)?|[a-zA-Z])", r"sqrt(\1)", s)
    return s


def _normalize_math_expr_text(raw: str) -> str:
    s = str(raw or "").translate(_SUPERSCRIPTS).translate(_SUBSCRIPTS)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("$", " ")
    s = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|qquad)\b", " ", s)
    s = re.sub(r"\\text\s*\{[^{}]*\}", " ", s)
    s = _replace_latex_frac_and_sqrt(s)
    s = (
        s.replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("**", "^")
    )
    s = s.replace("（", "(").replace("）", ")").replace("[", "(").replace("]", ")")
    return re.sub(r"\s+", " ", s).strip()


def safe_parse_math_expr(raw: str) -> sympy.Expr | None:
    """安全解析单个数学代数式/常数式（严禁 eval 任意代码，标识符严格白名单）。"""
    cleaned = _normalize_math_expr_text(raw)
    if not cleaned or len(cleaned) > 260 or "__" in cleaned:
        return None
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^().,\s]+", cleaned):
        return None
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned)
    for tok in tokens:
        if tok not in _ALLOWED_IDENTIFIERS:
            return None
    try:
        # Token transformations supply implicit multiplication, but never execute their
        # Python output. Interpret only this bounded arithmetic AST ourselves.
        tree = ast.parse(stringify_expr(cleaned, _LOCAL_SYMBOLS, _SAFE_GLOBALS, _TRANSFORMS), mode="eval")
        if len(list(ast.walk(tree))) > 160:
            return None

        def build(node, depth=0):
            if depth > 16:
                raise ValueError("expression too deep")
            if isinstance(node, ast.Name) and node.id in _LOCAL_SYMBOLS:
                value = _LOCAL_SYMBOLS[node.id]
                if not isinstance(value, sympy.Expr):
                    raise ValueError("bare function")
                return value
            if isinstance(node, ast.Constant) and type(node.value) in (int, float, str):
                text = str(node.value)
                if len(text) > 16 or not re.fullmatch(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+", text):
                    raise ValueError("invalid number")
                return sympy.Rational(text)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = build(node.operand, depth + 1)
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and len(node.args) == 1:
                value = build(node.args[0], depth + 1)
                if node.func.id in ("Integer", "Float") and value.is_Rational:
                    return value
                if node.func.id == "sqrt":
                    return sqrt(value)
                if node.func.id == "Abs":
                    return sympy.Abs(value)
                raise ValueError("invalid function")
            if not isinstance(node, ast.BinOp):
                raise ValueError("unsupported syntax")
            left, right = build(node.left, depth + 1), build(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.Pow):
                if not right.is_Rational or abs(right) > 12 or right.q > 12:
                    raise ValueError("exponent outside algebra budget")
                value = left ** right
            else:
                raise ValueError("invalid operator")
            if any(abs(p.exp) > 12 for p in value.atoms(sympy.Pow)) or sympy.count_ops(value) > 80:
                raise ValueError("expression outside algebra budget")
            if value.has(sympy.zoo, sympy.oo, -sympy.oo, sympy.nan):
                raise ValueError("non-finite expression")
            if any(abs(n.p).bit_length() > 64 or int(n.q).bit_length() > 64 for n in value.atoms(sympy.Rational)):
                raise ValueError("number outside algebra budget")
            return value

        return build(tree.body)
    except Exception:  # noqa: BLE001
        return None


def extract_equation_from_text(stem: str, sympy_equation: str | None = None) -> str | None:
    """优先采用显式 sympy_equation；未提供时仅在确认为求方程解的题干中提取单等号方程。"""
    if sympy_equation and str(sympy_equation).strip():
        eq_str = str(sympy_equation).strip()
        if eq_str.lower() not in ("null", "none") and eq_str.count("=") == 1:
            return eq_str

    text = str(stem or "").strip()
    if not text or any(hint in text for hint in _NON_ROOT_QUESTION_HINTS):
        return None
    # 题干含多个等号（如“若 x=2 是方程 x²-kx+2=0 的根”）通常不是直接求单方程实数根集，避免误截断首个等式
    if text.count("=") != 1:
        return None

    # 1) 优先提取 $...$ 内的方程
    for span in re.findall(r"\$([^$]+)\$", text):
        if span.count("=") == 1 and re.search(r"[xytmkab]", span, re.IGNORECASE):
            return span.strip()

    # 2) 从题干中提取形如 (x-2)² = 2(x-2) 或 x² - 5x + 6 = 0 的代数方程片段
    pre = text.translate(_SUPERSCRIPTS).translate(_SUBSCRIPTS)
    pre = unicodedata.normalize("NFKC", pre)
    m = re.search(
        r"([0-9a-zA-Z+\-*/^().,×÷·−\s√\\{}]+=[0-9a-zA-Z+\-*/^().,×÷·−\s√\\{}]+)",
        pre,
    )
    if not m:
        return None
    cand = m.group(1).strip(" ，,。.;；:：?？")
    # 剥离前导题号（如 "1. x^2 = 3x"）
    cand = re.sub(r"^\d{1,3}\s*[.、]\s*", "", cand).strip()
    if cand.count("=") == 1 and re.search(r"[xytmkab]", cand, re.IGNORECASE):
        return cand
    return None


def solve_sympy_real_roots(equation_text: str) -> set[sympy.Expr] | None:
    """用 SymPy 在实数域求解单变量方程，返回精确有限实数根集合；无法解析或非有限单变量方程返回 None。"""
    if not equation_text or equation_text.count("=") != 1:
        return None
    lhs_raw, rhs_raw = equation_text.split("=", 1)
    lhs = safe_parse_math_expr(lhs_raw)
    rhs = safe_parse_math_expr(rhs_raw)
    if lhs is None or rhs is None:
        return None
    # Only small rational algebraic equations enter the symbolic solver. More
    # general equations go to the independent verifier instead of unbounded solveset.
    def degree_budget(expr):
        if not expr.free_symbols:
            return 0
        if expr.is_Symbol:
            return 1
        if expr.is_Add:
            return max(degree_budget(a) for a in expr.args)
        if expr.is_Mul:
            return sum(degree_budget(a) for a in expr.args)
        if expr.is_Pow and expr.exp.is_Integer:
            return abs(int(expr.exp)) * degree_budget(expr.base)
        return 100

    if degree_budget(lhs) > 4 or degree_budget(rhs) > 4:
        return None
    diff = lhs - rhs
    symbols = sorted(diff.free_symbols, key=lambda s: s.name)
    if len(symbols) != 1:
        return None
    var = symbols[0]
    try:
        sol = solveset(Eq(lhs, rhs), var, domain=S.Reals)
    except Exception:  # noqa: BLE001
        return None
    if sol is S.EmptySet:
        return set()
    if isinstance(sol, FiniteSet):
        roots: set[sympy.Expr] = set()
        for item in sol:
            if getattr(item, "is_real", None) is False:
                continue
            roots.add(nsimplify(item, rational=True))
        return roots
    return None


def _expand_plus_minus(segment: str) -> list[str]:
    s = segment.replace("\\pm", "±").replace("+-", "±").replace("-+", "±")
    if "±" not in s:
        return [s]
    # 仅展开单处 ±，如 "±3" -> "+3", "-3"；"(3 ± sqrt(5))/2" -> "(3 + sqrt(5))/2", "(3 - sqrt(5))/2"
    head, tail = s.split("±", 1)
    expanded: list[str] = []
    for sign in ("+", "-"):
        joined = f"{head}{sign}{tail}"
        for sub in _expand_plus_minus(joined):
            expanded.append(sub)
    return expanded


def parse_answer_roots(answer_text: str | list[str] | None) -> set[sympy.Expr] | None:
    """从候选答案或学生作答（如 'x₁=2, x₂=4'、'2或4'、'±3'、'{0, 3}'、'无实数根'）解析精确常数根集合。"""
    if answer_text is None:
        return None
    if isinstance(answer_text, list):
        raw = ", ".join(str(x) for x in answer_text if str(x).strip())
    else:
        raw = str(answer_text)
    if len(raw) > 1000 or raw.replace("\\pm", "±").replace("+-", "±").replace("-+", "±").count("±") > 2:
        return None
    s = raw.replace("$", "").strip()
    if not s:
        return None
    # 去掉前导选项字母（如 "C. x₁=2, x₂=4"）
    s_no_opt = re.sub(r"^\s*[A-Ha-h]\s*[.、．:：)）]\s*", "", s).strip()
    norm_check = unicodedata.normalize("NFKC", s_no_opt).strip(" 。.！!")
    if _NO_REAL_ROOT_PATTERNS.match(norm_check) or norm_check == "∅(无实数根)":
        return set()

    # 若整体由花括号包裹且并非 LaTeX \frac{}{}，剥去最外层集合花括号
    if s_no_opt.startswith("{") and s_no_opt.endswith("}") and "\\frac" not in s_no_opt:
        s_no_opt = s_no_opt[1:-1].strip()

    s_pre = s_no_opt.translate(_SUBSCRIPTS)
    s_pre = re.sub(r"([A-Za-z])_\{(\d+)\}", r"\1_\2", s_pre)
    s_pre = re.sub(r"\\(?:quad|qquad|,|;|!)\s*", " ", s_pre)
    s_pre = re.sub(r"\\text\s*\{\s*(?:或|和|及|and|or)\s*\}", ",", s_pre, flags=re.IGNORECASE)
    # 将多根分隔符统一为逗号，同时支持 "x_1=2 x_2=4" 这种空格分隔写法
    s_pre = re.sub(r"(?:，|;|；|\bor\b|\band\b|或|和|以及)", ",", s_pre, flags=re.IGNORECASE)
    s_pre = re.sub(r"(?<=[0-9)\}])\s+(?=[a-zA-Z](?:_\d+)?\s*=)", ",", s_pre)

    raw_parts = [p.strip() for p in s_pre.split(",") if p.strip()]
    if not raw_parts or len(raw_parts) > 16:
        return None

    roots: set[sympy.Expr] = set()
    seen_vars: set[str] = set()
    for part in raw_parts:
        # 剥去 "x_1 =", "x1 =", "x =" 等同一未知数的前缀；若出现多个不同变量名（如 "a=2, b=3"），不能当作单变量根集去有序化
        m_var = re.match(r"^\s*([a-zA-Z])\s*(?:_?\s*\d+)?\s*=\s*(.+)$", part)
        if m_var:
            seen_vars.add(m_var.group(1).lower())
            if len(seen_vars) > 1:
                return None
            cleaned_part = m_var.group(2).strip()
        else:
            cleaned_part = part.strip()
        if not cleaned_part or "=" in cleaned_part:
            return None
        for branch in _expand_plus_minus(cleaned_part):
            val = safe_parse_math_expr(branch)
            if val is None or val.free_symbols or val.is_real is not True or val.is_finite is not True:
                return None
            roots.add(val)
    return roots


def root_sets_equal(roots_a: set[sympy.Expr], roots_b: set[sympy.Expr]) -> bool:
    """精确符号比较两个实数根集合是否完全一致（避免丢根、增根或符号错误）。"""
    if len(roots_a) != len(roots_b):
        return False
    if not roots_a and not roots_b:
        return True
    unmatched = list(roots_b)
    for a in roots_a:
        matched_idx = None
        for idx, b in enumerate(unmatched):
            try:
                if simplify(a - b) == 0:
                    matched_idx = idx
                    break
            except Exception:  # noqa: BLE001
                continue
        if matched_idx is None:
            return False
        unmatched.pop(matched_idx)
    return not unmatched


def format_root_set(roots: set[sympy.Expr]) -> str:
    if not roots:
        return "∅（无实数根）"

    def _sort_key(e: sympy.Expr) -> float:
        try:
            return float(e.evalf())
        except Exception:  # noqa: BLE001
            return 0.0

    ordered = sorted(roots, key=_sort_key)
    return "{" + ", ".join(str(r) for r in ordered) + "}"


def verify_candidate_with_sympy(candidate: dict[str, Any]) -> tuple[bool | None, str]:
    """使用 SymPy 校验数学方程类变式题答案：
    - 返回 (True, detail)  -> 方程成功解析求解且与候选答案（及唯一对应选项）严格一致；
    - 返回 (False, detail) -> 方程可由 SymPy 求解，但候选答案漏根/错根/选项冲突，必须拦截重试；
    - 返回 (None, detail)  -> 非单变量求根题，交由独立双模型盲解校验。
    """
    # The solver must verify the equation the student sees, not an unrelated
    # auxiliary equation supplied by the generator.
    stem = str(candidate.get("stem") or "")
    eq_text = extract_equation_from_text(stem)
    if not eq_text:
        return None, "未提取到单变量代数方程"
    declared = candidate.get("sympy_equation")
    if declared:
        declared_roots = solve_sympy_real_roots(str(declared))
        visible_roots = solve_sympy_real_roots(eq_text)
        if declared_roots is not None and visible_roots is not None and not root_sets_equal(declared_roots, visible_roots):
            return False, "sympy_equation 与学生题干方程不一致"

    sympy_roots = solve_sympy_real_roots(eq_text)
    if sympy_roots is None:
        return None, f"SymPy 无法将 `{eq_text}` 解析为单变量实数方程"

    qtype = str(candidate.get("qtype") or "").lower().strip()
    options = candidate.get("options") if isinstance(candidate.get("options"), list) else []

    if qtype == "choice" and options:
        letter = extract_choice_letter(candidate.get("answer"))
        if not letter:
            return False, f"选择题答案 `{candidate.get('answer')}` 不是有效选项字母"
        idx = ord(letter) - ord("A")
        if idx < 0 or idx >= len(options):
            return False, f"选择题答案 `{letter}` 超出选项范围"

        parsed_opt_roots: list[tuple[str, set[sympy.Expr] | None]] = []
        for i, opt in enumerate(options):
            opt_letter = extract_choice_letter(opt) or chr(ord("A") + i)
            parsed_opt_roots.append((opt_letter, parse_answer_roots(opt)))

        target_roots = parsed_opt_roots[idx][1]
        if target_roots is None or any(roots is None for _, roots in parsed_opt_roots):
            # Every distractor must be understood before claiming a unique match.
            return None, "选择题选项非纯数值解集，转交双模型核验"

        if not root_sets_equal(sympy_roots, target_roots):
            return (
                False,
                f"SymPy 求得 `{eq_text}` 实数解集为 {format_root_set(sympy_roots)}，"
                f"但候选选项 {letter} 解集为 {format_root_set(target_roots)}",
            )
        # 确保其他选项没有相同解集（保证单选题唯一正确）
        duplicate_letters = [
            let
            for j, (let, rset) in enumerate(parsed_opt_roots)
            if j != idx and rset is not None and root_sets_equal(sympy_roots, rset)
        ]
        if duplicate_letters:
            return False, f"多个选项 ({letter}, {', '.join(duplicate_letters)}) 与真解集相同，不满足单选唯一性"
        return True, f"SymPy 实数根集验算通过：{eq_text} -> {format_root_set(sympy_roots)}（唯一匹配选项 {letter}）"

    cand_roots = parse_answer_roots(candidate.get("answer"))
    if cand_roots is None:
        return (
            False,
            f"SymPy 求得 `{eq_text}` 解集为 {format_root_set(sympy_roots)}，"
            f"但候选答案 `{candidate.get('answer')}` 无法解析为数值根集合",
        )
    if not root_sets_equal(sympy_roots, cand_roots):
        return (
            False,
            f"SymPy 求得 `{eq_text}` 实数解集为 {format_root_set(sympy_roots)}，"
            f"与候选答案解集 {format_root_set(cand_roots)} 不一致（疑似漏根或计算错误）",
        )
    # 若同时给出了 answer_display 且可解析出根，也必须与 answer 一致
    disp = str(candidate.get("answer_display") or "").strip()
    if disp and disp != str(candidate.get("answer") or "").strip():
        disp_roots = parse_answer_roots(disp)
        if disp_roots is None:
            return False, "answer_display 无法验证为方程实数解集"
        if not root_sets_equal(sympy_roots, disp_roots):
            return (
                False,
                f"answer_display `{disp}` 解集 {format_root_set(disp_roots)} 与 SymPy 真解集 {format_root_set(sympy_roots)} 不一致",
            )
    return True, f"SymPy 实数根集验算通过：{eq_text} -> {format_root_set(sympy_roots)}"


def _norm_text_answer(value: str | None) -> str:
    s = unicodedata.normalize("NFKC", str(value or "")).replace("$", "").strip()
    s = re.sub(r"^\s*(?:答案[:：]?|答[:：]?)\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])", "", s).casefold().strip(" .。!！?？")


def answers_equivalent(
    expected_answer: str,
    observed_answer: str,
    *,
    qtype: str = "text",
    subject: str = "math",
    answer_display: str = "",
) -> bool:
    """判断两次独立求解结果或学生作答与标准答案是否等价（支持选择题字母、SymPy 根集/代数式等价、英文词形匹配）。"""
    qt = str(qtype or "").lower().strip()
    subj = normalize_subject(subject)

    if qt == "choice":
        exp_let = extract_choice_letter(expected_answer) or extract_choice_letter(answer_display)
        obs_let = extract_choice_letter(observed_answer)
        return bool(exp_let and obs_let and exp_let == obs_let)

    # 先检查标准化文本完全匹配（兼容多可接受答案用 "/" 分隔，注意排除数学分数如 3/4）
    candidates = [expected_answer]
    if answer_display and answer_display != expected_answer:
        candidates.append(answer_display)
    if subj == "en" and "/" in expected_answer:
        candidates.extend(p.strip() for p in expected_answer.split("/") if p.strip())

    obs_norm = _norm_text_answer(observed_answer)
    if not obs_norm:
        return False
    for cand in candidates:
        if _norm_text_answer(cand) == obs_norm:
            return True

    # 数学题进一步执行 SymPy 根集合等价或单代数表达式等价校验
    if subj == "math":
        exp_roots = parse_answer_roots(expected_answer)
        if exp_roots is None and answer_display:
            exp_roots = parse_answer_roots(answer_display)
        obs_roots = parse_answer_roots(observed_answer)
        if exp_roots is not None and obs_roots is not None:
            return root_sets_equal(exp_roots, obs_roots)

        exp_expr = safe_parse_math_expr(expected_answer)
        obs_expr = safe_parse_math_expr(observed_answer)
        if exp_expr is not None and obs_expr is not None:
            try:
                if simplify(exp_expr - obs_expr) == 0:
                    return True
            except Exception:  # noqa: BLE001
                pass

    return False


def check_variant_answer(variant: dict[str, Any], user_answer: str) -> dict[str, Any]:
    """对学生在屏幕或纸面提交的变式题答案做确定性等价核对。"""
    raw = str(user_answer or "").strip()
    if not raw:
        raise ValueError("请输入答案后再核对")
    qtype = str(variant.get("qtype") or "text").lower().strip()
    subject = normalize_subject(variant.get("subject"), str(variant.get("stem") or ""))
    student_display = extract_choice_letter(raw) if qtype == "choice" and extract_choice_letter(raw) else raw
    is_right = answers_equivalent(
        str(variant.get("answer") or ""),
        raw,
        qtype=qtype,
        subject=subject,
    )
    return {
        "status": "right" if is_right else "wrong",
        "correct": is_right,
        "student_display": student_display,
        "model_answer": str(variant.get("answer_display") or variant.get("answer") or ""),
        "error_note": None if is_right else (variant.get("trap_note") or f"参考答案为 {variant.get('answer_display') or variant.get('answer')}"),
    }


def _parse_relaxed_json(raw_text: str) -> dict[str, Any]:
    text = str(raw_text or "").strip().lstrip("\ufeff")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    candidate = text[start : end + 1] if 0 <= start < end else text
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", candidate)
        data = json.loads(repaired)
    if not isinstance(data, dict):
        raise ValueError("模型未返回 JSON 对象")
    return data


async def _collect_llm_json(
    clients: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1100,
    temperature: float = 0.4,
    response_format: dict[str, Any] | None = None,
    stage: str = "variant",
) -> dict[str, Any]:
    raw_out = ""
    try:
        async for chunk in clients.stream(
            messages,
            max_tokens=max_tokens,
            response_format=response_format,
            temperature=temperature,
            stage=stage,
        ):
            raw_out += chunk
    except httpx.HTTPStatusError as exc:
        if response_format is not None and exc.response is not None and exc.response.status_code in (400, 422):
            raw_out = ""
            async for chunk in clients.stream(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stage=stage,
            ):
                raw_out += chunk
        else:
            raise
    return _parse_relaxed_json(raw_out)


def _sanitize_candidate(raw: dict[str, Any], source: dict[str, Any], subject: str) -> dict[str, Any]:
    stem = str(raw.get("stem") or "").strip()
    if len(stem) < 6:
        raise VariantVerificationError("生成的变式题题干过短或为空")
    src_stem = str(source.get("stem") or "").strip()
    if src_stem and _norm_text_answer(stem) == _norm_text_answer(src_stem):
        raise VariantVerificationError("生成的变式题与原题完全雷同，需更换参数重出")

    qtype = str(raw.get("qtype") or source.get("qtype") or source.get("type") or "fill").lower().strip()
    if qtype not in ("choice", "fill", "math", "text"):
        qtype = "choice" if raw.get("options") else ("math" if subject == "math" else "fill")

    opts_raw = raw.get("options")
    options = [str(o).strip() for o in opts_raw if str(o).strip()] if isinstance(opts_raw, list) else []
    if qtype == "choice":
        if not 3 <= len(options) <= 8:
            raise VariantVerificationError("选择题变式必须提供 3 到 8 个有效选项")
        normalized_opts = []
        for idx, opt in enumerate(options):
            label = extract_choice_letter(opt)
            expected_label = chr(ord('A') + idx)
            if label and label != expected_label:
                raise VariantVerificationError("选择题选项标签必须依次为 A、B、C…")
            if not label:
                opt = f"{expected_label}. {opt}"
            normalized_opts.append(opt)
        options = normalized_opts
    else:
        options = []

    answer = str(raw.get("answer") or "").strip()
    if not answer:
        raise VariantVerificationError("生成的变式题缺少标准答案")
    if qtype == "choice":
        letter = extract_choice_letter(answer)
        if not letter:
            raise VariantVerificationError(f"选择题 answer `{answer}` 必须为 A/B/C/D 选项字母")
        answer = letter

    answer_display = str(raw.get("answer_display") or "").strip() or answer
    if qtype == "choice":
        opt_idx = ord(answer) - ord("A")
        if not 0 <= opt_idx < len(options):
            raise VariantVerificationError("选择题答案超出选项范围")
        display_letter = extract_choice_letter(answer_display)
        if display_letter and display_letter != answer:
            raise VariantVerificationError("answer_display 与答案选项不一致")
        answer_display = options[opt_idx]

    steps_raw = raw.get("solution_steps")
    if isinstance(steps_raw, list):
        solution_steps = [str(s).strip() for s in steps_raw if str(s).strip()]
    elif isinstance(steps_raw, str) and steps_raw.strip():
        solution_steps = [line.strip() for line in steps_raw.splitlines() if line.strip()]
    else:
        solution_steps = []

    sym_eq = raw.get("sympy_equation")
    sympy_equation = (
        str(sym_eq).strip()
        if isinstance(sym_eq, str) and sym_eq.strip() and sym_eq.strip().lower() not in ("null", "none")
        else None
    )

    trap_note = str(raw.get("trap_note") or source.get("error_note") or "").strip()
    tag = str(raw.get("tag") or source.get("tag") or ("综合语法" if subject == "en" else "核心考点")).strip()

    return {
        "stem": stem,
        "qtype": qtype,
        "options": options,
        "answer": answer,
        "answer_display": answer_display,
        "sympy_equation": sympy_equation,
        "solution_steps": solution_steps,
        "trap_note": trap_note,
        "tag": tag,
    }


async def verify_with_dual_llm(
    candidate: dict[str, Any],
    clients: Any,
    *,
    subject: str,
) -> tuple[bool, str]:
    """第二道独立盲解校验：仅传入题干与选项（严格隔离命题模型的答案与解析），验证两模型独立答案一致。"""
    blind_payload: dict[str, Any] = {
        "学科": "初中英语" if subject == "en" else "初中数学",
        "题型": candidate["qtype"],
        "题干": candidate["stem"],
    }
    if candidate.get("options"):
        blind_payload["选项"] = candidate["options"]

    messages = [
        {"role": "system", "content": DUAL_SOLVE_SYSTEM},
        {"role": "user", "content": json.dumps(blind_payload, ensure_ascii=False)},
    ]
    try:
        solved = await _collect_llm_json(
            clients,
            messages,
            max_tokens=500,
            temperature=0.0,
            response_format=DUAL_SOLVE_RESPONSE_FORMAT,
            stage="variant_dual_solve",
        )
    except ValueError:
        return False, "独立审题模型未返回有效 JSON 答案"
    independent_ans = str(solved.get("answer") or "").strip()
    if not independent_ans or independent_ans.upper() == "INVALID":
        return False, "独立审题模型判定该题存在歧义或无唯一解"

    if candidate["qtype"] == "choice" and not re.fullmatch(r"[A-Ha-h]", independent_ans):
        return False, "独立审题模型未给出唯一选项"
    agreed = answers_equivalent(
        candidate["answer"],
        independent_ans,
        qtype=candidate["qtype"],
        subject=subject,
    )
    if not agreed:
        return (
            False,
            f"独立双检模型求得答案为 `{independent_ans}`，与命题候选答案 `{candidate['answer']}` 不一致",
        )
    display = str(candidate.get("answer_display") or candidate["answer"])
    if not answers_equivalent(candidate["answer"], display, qtype=candidate["qtype"], subject=subject):
        return False, "标准答案与展示答案不一致"
    return True, f"独立双检模型盲解一致：{independent_ans}"


def _build_generation_messages(
    source: dict[str, Any],
    *,
    subject: str,
    rejection_feedback: str = "",
) -> list[dict[str, str]]:
    qtype = str(source.get("qtype") or source.get("type") or ("choice" if source.get("options") else "fill"))
    user_payload: dict[str, Any] = {
        "学科": "初中英语" if subject == "en" else "初中数学",
        "建议题型": qtype if qtype in ("choice", "fill", "math", "text") else "fill",
        "原题题干": str(source.get("stem") or source.get("short_stem") or "").strip(),
        "原题选项": source.get("options") or None,
        "核心考点": str(source.get("tag") or "").strip() or None,
        "学生原题错答": str(source.get("student_display") or source.get("student_answer") or "").strip() or None,
        "易错点/错因批注": str(source.get("error_note") or "").strip() or None,
        "出错步骤描述": str(source.get("error_step_desc") or "").strip() or None,
    }
    user_payload = {k: v for k, v in user_payload.items() if v is not None}
    content = json.dumps(user_payload, ensure_ascii=False)
    if rejection_feedback:
        content += (
            f"\n\n【上一轮候选未通过验算门禁，原因：{rejection_feedback}。"
            "请重新设计参数并仔细重算，确保方程与标准答案严格一致！】"
        )
    return [
        {"role": "system", "content": VARIANT_GEN_SYSTEM},
        {"role": "user", "content": content},
    ]


async def generate_verified_variant(
    source: dict[str, Any],
    clients: Any,
    *,
    max_retries: int = 2,
    require_dual_with_sympy: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """生成并严格验算同考点变式题（最多 1 + max_retries 次尝试；未过验算门禁绝不返回错误答案）。"""
    stem_hint = str(source.get("stem") or source.get("short_stem") or source.get("tag") or "")
    subject = normalize_subject(source.get("subject"), stem_hint)
    last_reason = "未知验算错误"
    total_attempts = max(1, int(max_retries) + 1)

    for attempt in range(total_attempts):
        messages = _build_generation_messages(
            source,
            subject=subject,
            rejection_feedback=last_reason if attempt > 0 else "",
        )
        try:
            raw_candidate = await _collect_llm_json(
                clients,
                messages,
                max_tokens=1100,
                temperature=0.4,
                response_format=VARIANT_GEN_RESPONSE_FORMAT,
                stage="variant_generate",
            )
            candidate = _sanitize_candidate(raw_candidate, source, subject)
        except Exception as exc:  # noqa: BLE001
            last_reason = str(exc)
            log.warning("变式题第 %d/%d 次候选解析未通过：%s", attempt + 1, total_attempts, last_reason)
            if isinstance(exc, (httpx.HTTPError, TimeoutError)) and attempt + 1 >= total_attempts:
                raise
            continue

        verified = False
        verified_by = ""
        detail = ""

        if subject == "math":
            sympy_ok, sympy_detail = verify_candidate_with_sympy(candidate)
            if sympy_ok is False:
                last_reason = sympy_detail
                log.info("变式题第 %d/%d 次被 SymPy 门禁拦截：%s", attempt + 1, total_attempts, sympy_detail)
                continue
            if sympy_ok is True:
                if require_dual_with_sympy:
                    dual_ok, dual_detail = await verify_with_dual_llm(candidate, clients, subject=subject)
                    if not dual_ok:
                        last_reason = dual_detail
                        log.info("变式题第 %d/%d 次被双检门禁拦截：%s", attempt + 1, total_attempts, dual_detail)
                        continue
                    verified = True
                    verified_by = "sympy+dual_llm"
                    detail = f"{sympy_detail}；{dual_detail}"
                else:
                    verified = True
                    verified_by = "sympy"
                    detail = sympy_detail
            else:
                # 若候选带了可求解的 sympy_equation 但选项为文字描述，SymPy 求根通过后再叠加双检确认选项字母
                eq_roots = (
                    solve_sympy_real_roots(candidate["sympy_equation"])
                    if candidate.get("sympy_equation")
                    else None
                )
                dual_ok, dual_detail = await verify_with_dual_llm(candidate, clients, subject=subject)
                if not dual_ok:
                    last_reason = dual_detail
                    log.info("变式题第 %d/%d 次被双检门禁拦截：%s", attempt + 1, total_attempts, dual_detail)
                    continue
                verified = True
                if eq_roots is not None:
                    verified_by = "sympy+dual_llm"
                    detail = f"SymPy 方程实数解 {format_root_set(eq_roots)}；{dual_detail}"
                else:
                    verified_by = "dual_llm"
                    detail = dual_detail
        else:
            dual_ok, dual_detail = await verify_with_dual_llm(candidate, clients, subject=subject)
            if not dual_ok:
                last_reason = dual_detail
                log.info("变式题第 %d/%d 次被英语双检门禁拦截：%s", attempt + 1, total_attempts, dual_detail)
                continue
            verified = True
            verified_by = "dual_llm"
            detail = dual_detail

        if verified:
            created_ts = round(float(now if now is not None else time.time()), 2)
            variant: dict[str, Any] = {
                "variant_id": "var_" + uuid4().hex[:12],
                "source_question_uid": str(source.get("question_uid") or ""),
                "source_mistake_id": str(source.get("mistake_id") or ""),
                "subject": subject,
                "qtype": candidate["qtype"],
                "stem": candidate["stem"],
                "options": candidate["options"],
                "answer": candidate["answer"],
                "answer_display": candidate["answer_display"],
                "sympy_equation": candidate["sympy_equation"],
                "solution_steps": candidate["solution_steps"],
                "trap_note": candidate["trap_note"],
                "tag": candidate["tag"],
                "verified": True,
                "verified_by": verified_by,
                "verification_detail": detail,
                "printed": False,
                "status": "pending",
                "student_answer": "",
                "created_at": created_ts,
            }
            return variant

    raise VariantVerificationError(f"变式题连续 {total_attempts} 次未通过验算门禁：{last_reason}")
