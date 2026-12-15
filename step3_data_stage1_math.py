"""
Step 3: Stage 1 純數＋未知數題庫生成器（100% 程式驗證、零幻覺）

涵蓋 6 大純數學能力：
  1. arith      : 多位數整數四則運算 + 括號混合運算
  2. decimal    : 小數加減乘除
  3. func       : 次方 (^)、開根號 (sqrt)、取餘 (%)、絕對值 (abs)
  4. linear_1var: 一元一次方程（隨機未知數 x/y/z/a/b/n/k/t，支援隱式與顯式乘法）
  5. quad_1var  : 一元二次方程（整數實根）
  6. linear_2var: 二元一次聯立方程

輸出格式（統一給 Stage 1/2/3 共用）：
  <math><q>{question}</q><calc>{executable_expr}</calc><ans>{verified_answer}</ans>
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from step5_calc_sandbox import eval_calc, fmt_num

VARS = ["x", "y", "z", "a", "b", "n", "k", "t"]


def _rand_balanced(max_digits: int = 4) -> int:
    """按位數均勻抽樣（1位、2位、3位、4位機率相等），確保 1+1 等小數與大數都充分訓練。"""
    d = random.randint(1, max_digits)
    if d == 1:
        return random.randint(0, 9)
    return random.randint(10 ** (d - 1), 10 ** d - 1)


def _maybe_compact(q: str) -> str:
    """隨機保留或移除空格，讓模型同時精通 '2x + 5 = 17' 與 '2x+5=17'。"""
    return q.replace(" ", "") if random.random() < 0.5 else q


def _fmt_term(coef: int, var: str, first: bool = False) -> str:
    """將係數與變數格式化成自然數學寫法（例如 2x, -x, + 3x）。"""
    implicit = random.random() < 0.65
    mul = "" if implicit else "*"
    if first:
        if coef == 1:
            return var
        if coef == -1:
            return f"-{var}"
        return f"{coef}{mul}{var}"
    if coef == 1:
        return f" + {var}"
    if coef == -1:
        return f" - {var}"
    if coef > 0:
        return f" + {coef}{mul}{var}"
    return f" - {-coef}{mul}{var}"


def _fmt_const(c: int) -> str:
    if c == 0:
        return ""
    return f" + {c}" if c > 0 else f" - {-c}"


def gen_arith() -> Tuple[str, str]:
    kind = random.choice(["bin", "paren", "chain", "multi_chain", "percent", "percent"])
    if kind == "bin":
        op = random.choice(["+", "-", "*", "/"])
        if op in ("+", "-"):
            a = _rand_balanced(4)
            b = _rand_balanced(4)
            expr = f"{a} {op} {b}"
        elif op == "*":
            a = _rand_balanced(3)
            b = _rand_balanced(2)
            expr = f"{a} * {b}"
        else:
            if random.random() < 0.5:
                b = random.randint(1, 99)
                ans = _rand_balanced(3)
                a = b * ans
            else:
                a = _rand_balanced(3)
                b = random.randint(1, 50)
            expr = f"{a} / {b}"
        return _maybe_compact(expr), expr

    if kind == "paren":
        a = _rand_balanced(3)
        b = _rand_balanced(3)
        c = _rand_balanced(2)
        op1 = random.choice(["+", "-"])
        op2 = random.choice(["*", "+", "/"])
        if op2 == "/":
            c = random.randint(1, 20)
        if random.random() < 0.5:
            expr = f"({a} {op1} {b}) {op2} {c}"
        else:
            expr = f"{c} * ({a} {op1} {b})"
        return _maybe_compact(expr), expr

    if kind == "chain":
        a = _rand_balanced(3)
        b = _rand_balanced(2)
        c = _rand_balanced(2)
        op = random.choice(["+", "-"])
        expr = f"{a} {op} {b} * {c}"
        return _maybe_compact(expr), expr

    if kind == "multi_chain":
        # 3~4 個連續混合運算符（例如 1 + 2 * 3 / 6 或 10 - 4 * 5 / 2 + 3）
        n_terms = random.choice([4, 4, 5])
        nums = [_rand_balanced(2) for _ in range(n_terms)]
        ops = [random.choice(["+", "-", "*", "/"]) for _ in range(n_terms - 1)]
        parts = [str(nums[0])]
        for i, op in enumerate(ops):
            val = nums[i + 1]
            if op == "/" and val == 0:
                val = random.randint(1, 12)
            parts.append(op)
            parts.append(str(val))
        expr = " ".join(parts)
        return _maybe_compact(expr), expr

    # percent: 百分比混合運算（例如 1% + 2 * 3 / 6、50% * 80、200 + 15%）
    pct_kind = random.choice(["pct_chain", "pct_chain", "pct_mul", "pct_add"])
    p = random.randint(1, 99)
    if pct_kind == "pct_chain":
        b = random.randint(1, 20)
        c = random.randint(1, 20)
        d = random.randint(1, 20)
        op1 = random.choice(["+", "-"])
        op2 = random.choice(["*", "/"])
        op3 = random.choice(["/", "*"])
        q = f"{p}% {op1} {b} {op2} {c} {op3} {d}"
        calc = f"({p} / 100) {op1} {b} {op2} {c} {op3} {d}"
        return _maybe_compact(q), calc
    if pct_kind == "pct_mul":
        x = _rand_balanced(3)
        q = f"{p}% * {x}" if random.random() < 0.5 else f"{x} * {p}%"
        calc = f"({p} / 100) * {x}" if q.startswith(f"{p}%") else f"{x} * ({p} / 100)"
        return _maybe_compact(q), calc
    x = _rand_balanced(2)
    op = random.choice(["+", "-"])
    q = f"{p}% {op} {x}" if random.random() < 0.5 else f"{x} {op} {p}%"
    calc = f"({p} / 100) {op} {x}" if q.startswith(f"{p}%") else f"{x} {op} ({p} / 100)"
    return _maybe_compact(q), calc


def gen_decimal() -> Tuple[str, str]:
    op = random.choice(["+", "-", "*"])
    a = round(random.randint(1, 500) / 10.0, 1)
    b = round(random.randint(1, 200) / 10.0, 1)
    if op == "*":
        a = round(random.randint(1, 99) / 10.0, 1)
        b = round(random.randint(1, 50) / 10.0, 1)
    expr = f"{a} {op} {b}"
    return _maybe_compact(expr), expr


def gen_func() -> Tuple[str, str]:
    kind = random.choice(["pow", "sqrt", "mod", "abs"])
    if kind == "pow":
        base = random.randint(2, 15)
        exp = random.randint(2, 5 if base <= 9 else 3)
        q = f"{base}^{exp}"
        return q, q
    if kind == "sqrt":
        r = random.randint(2, 60)
        if random.random() < 0.5:
            expr = f"sqrt({r * r})"
        else:
            k = _rand_balanced(2)
            op = random.choice(["+", "-"])
            expr = f"sqrt({r * r}) {op} {k}"
        return _maybe_compact(expr), expr
    if kind == "mod":
        a = _rand_balanced(3)
        b = random.randint(2, 29)
        expr = f"{a} % {b}"
        return _maybe_compact(expr), expr
    a = random.randint(-200, -1)
    b = _rand_balanced(2)
    expr = f"abs({a}) + {b}"
    return _maybe_compact(expr), expr


def gen_linear_1var() -> Tuple[str, str]:
    v = random.choice(VARS)
    ans = random.randint(-50, 80)
    kind = random.choice(["ax+b=c", "ax+b=c", "ax+b=dx+c", "x/a+b=c"])

    if kind == "ax+b=c":
        a = random.choice([i for i in range(-15, 16) if i != 0])
        b = random.randint(-100, 100)
        c = a * ans + b
        q = f"{_fmt_term(a, v, first=True)}{_fmt_const(b)} = {c}"
        if b == 0:
            calc = f"{c} / {a}"
        elif b > 0:
            calc = f"({c} - {b}) / {a}"
        else:
            calc = f"({c} + {-b}) / {a}"
        return _maybe_compact(q), calc

    if kind == "ax+b=dx+c":
        a = random.randint(2, 15)
        d = random.randint(1, 14)
        while a == d:
            d = random.randint(1, 14)
        b = random.randint(-50, 50)
        c = (a - d) * ans + b
        lhs = f"{_fmt_term(a, v, first=True)}{_fmt_const(b)}"
        rhs = f"{_fmt_term(d, v, first=True)}{_fmt_const(c)}"
        q = f"{lhs} = {rhs}"
        calc = f"({c} - ({b})) / ({a} - {d})" if b < 0 else f"({c} - {b}) / ({a} - {d})"
        return _maybe_compact(q), calc

    # x / a + b = c
    a = random.randint(2, 12)
    ans = random.randint(-20, 30) * a
    b = random.randint(-30, 30)
    c = ans // a + b
    q = f"{v} / {a}{_fmt_const(b)} = {c}"
    calc = f"({c} + {-b}) * {a}" if b < 0 else f"({c} - {b}) * {a}"
    return _maybe_compact(q), calc


def gen_quad_1var() -> Tuple[str, str]:
    v = random.choice(["x", "y", "z", "t", "n"])
    r1 = random.randint(-12, 12)
    r2 = random.randint(-12, 12)
    a = random.choice([1, 1, 1, 2, 3])
    b = -a * (r1 + r2)
    c = a * r1 * r2
    a_str = f"{v}^2" if a == 1 else f"{a}{v}^2"
    b_str = "" if b == 0 else _fmt_term(b, v, first=False)
    c_str = _fmt_const(c)
    q = f"{a_str}{b_str}{c_str} = 0"
    calc = f"quad({a}, {b}, {c})"
    return _maybe_compact(q), calc


def gen_linear_2var() -> Tuple[str, str]:
    x = random.randint(-15, 20)
    y = random.randint(-15, 20)
    while True:
        a1, b1 = random.randint(1, 9), random.choice([i for i in range(-9, 10) if i != 0])
        a2, b2 = random.randint(1, 9), random.choice([i for i in range(-9, 10) if i != 0])
        if a1 * b2 - a2 * b1 != 0:
            break
    c1 = a1 * x + b1 * y
    c2 = a2 * x + b2 * y
    eq1 = f"{_fmt_term(a1, 'x', first=True)}{_fmt_term(b1, 'y', first=False)} = {c1}"
    eq2 = f"{_fmt_term(a2, 'x', first=True)}{_fmt_term(b2, 'y', first=False)} = {c2}"
    q = f"{eq1}; {eq2}"
    calc = f"lin2({a1}, {b1}, {c1}, {a2}, {b2}, {c2})"
    return _maybe_compact(q), calc


GENERATORS = [
    ("arith", 0.34, gen_arith),
    ("decimal", 0.11, gen_decimal),
    ("func", 0.11, gen_func),
    ("linear_1var", 0.22, gen_linear_1var),
    ("quad_1var", 0.11, gen_quad_1var),
    ("linear_2var", 0.11, gen_linear_2var),
]


def generate_dataset(n_samples: int, seed: int) -> List[Dict[str, str]]:
    random.seed(seed)
    names = [g[0] for g in GENERATORS]
    weights = [g[1] for g in GENERATORS]
    fn_map = {g[0]: g[2] for g in GENERATORS}

    rows: List[Dict[str, str]] = []
    while len(rows) < n_samples:
        cat = random.choices(names, weights=weights, k=1)[0]
        q, calc = fn_map[cat]()
        ans = eval_calc(calc)
        if ans is None:
            continue
        text = f"<math><q>{q}</q><calc>{calc}</calc><ans>{ans}</ans>"
        rows.append({"category": cat, "q": q, "calc": calc, "ans": ans, "text": text})
    return rows


def main():
    out_dir = Path("/Volumes/Lexar/MacOffload/outputs/whyllm-math-5m/data")
    if not Path("/Volumes/Lexar").exists():
        out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = generate_dataset(120_000, seed=42)
    val_rows = generate_dataset(1_200, seed=2026)

    train_path = out_dir / "stage1_math_train.jsonl"
    val_path = out_dir / "stage1_math_val.jsonl"

    for path, rows in [(train_path, train_rows), (val_path, val_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] Generated Stage 1 dataset -> {out_dir}")
    print(f"     train={len(train_rows):,} rows ({train_path.stat().st_size/1e6:.1f} MB)")
    print(f"     val  ={len(val_rows):,} rows")
    print("\nSample per category:")
    shown = set()
    for r in val_rows:
        if r["category"] not in shown:
            shown.add(r["category"])
            print(f"  [{r['category']:11s}] {r['text']}")
        if len(shown) == len(GENERATORS):
            break


if __name__ == "__main__":
    main()
