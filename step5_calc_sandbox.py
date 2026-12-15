"""
Step 5: 確定性安全計算沙盒（Safe Math Evaluator）

用途：
  1. 訓練前：100% 驗證生成器產生的每筆 <calc>...</calc> 算式與 <ans>...</ans> 完全一致。
  2. 推論時：執行 5M 模型輸出的 <calc>...</calc>，保證任意位數、小數、方程都能 100% 精準計算。
  3. 未來 Stage 2/3 RL（自我對答案）：作為零幻覺的標準裁判。
"""

import ast
import math
from typing import Optional


def fmt_num(val: float) -> str:
    """將數值格式化為乾淨字串（整數去 .0，小數最多保留 6 位去尾零）。"""
    if isinstance(val, int):
        return str(val)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _quad(a: float, b: float, c: float) -> str:
    """求解 a*x^2 + b*x + c = 0，回傳由小到大排序的實根字串。"""
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            raise ValueError("Degenerate equation")
        return fmt_num(-c / b)
    disc = b * b - 4 * a * c
    if disc < -1e-9:
        return "no_real_root"
    disc = max(0.0, disc)
    sq = math.sqrt(disc)
    r1 = (-b - sq) / (2 * a)
    r2 = (-b + sq) / (2 * a)
    if abs(r1 - r2) < 1e-9:
        return fmt_num(r1)
    lo, hi = (r1, r2) if r1 <= r2 else (r2, r1)
    return f"{fmt_num(lo)},{fmt_num(hi)}"


def _lin2(a1: float, b1: float, c1: float, a2: float, b2: float, c2: float) -> str:
    """求解 a1*x + b1*y = c1; a2*x + b2*y = c2。"""
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return "no_unique_solution"
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return f"x={fmt_num(x)},y={fmt_num(y)}"


_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "pow": pow,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
    "gcd": lambda a, b: math.gcd(int(round(a)), int(round(b))),
    "lcm": lambda a, b: math.lcm(int(round(a)), int(round(b))),
    "quad": _quad,
    "lin2": _lin2,
}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Disallowed function: {node.func.id}")
        args = [_eval_node(a) for a in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def eval_calc(expr: str) -> Optional[str]:
    """安全執行 <calc> 內算式並回傳標準化答案字串；失敗回傳 None。"""
    try:
        cleaned = expr.strip().replace("^", "**")
        if not cleaned or len(cleaned) > 160:
            return None
        tree = ast.parse(cleaned, mode="eval")
        res = _eval_node(tree.body)
        if isinstance(res, str):
            return res
        if isinstance(res, (int, float)) and math.isfinite(res):
            return fmt_num(res)
        return None
    except Exception:
        return None


if __name__ == "__main__":
    tests = [
        ("(124 + 56) * 3", "540"),
        ("(17 - 5) / 2", "6"),
        ("2^10", "1024"),
        ("sqrt(144) + 8", "20"),
        ("quad(1, -5, 6)", "2,3"),
        ("lin2(1, 1, 10, 1, -1, 2)", "x=6,y=4"),
    ]
    for expr, expected in tests:
        got = eval_calc(expr)
        assert got == expected, f"{expr}: got {got}, expected {expected}"
        print(f"  [OK] {expr} -> {got}")
