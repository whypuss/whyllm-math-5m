"""
Step 6: 載入訓練好的 WhyLLM-Math-5M .safetensors 進行全面評測與互動解題
"""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import mlx.core as mx

from step1_tokenizer_2048 import WhyLLMMathTokenizer
from step2_model_5m import WhyLLMMath5M, WhyLLMMath5MConfig
from step4_train_mlx import default_out_dir, extract_tag, greedy_generate, load_jsonl
from step5_calc_sandbox import eval_calc


def solve_one(model: WhyLLMMath5M, tok: WhyLLMMathTokenizer, question: str, lang_tag: str = "<math>"):
    prompt = f"{lang_tag}<q>{question.strip()}</q><calc>"
    out = greedy_generate(model, tok, prompt, max_new_tokens=64)
    calc_expr = extract_tag(out, "calc")
    direct_ans = extract_tag(out, "ans")
    sandbox_ans = eval_calc(calc_expr)
    return calc_expr, sandbox_ans, direct_ans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--val-data", type=str, default="")
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    out_dir = default_out_dir()
    weights_path = Path(args.weights) if args.weights else out_dir / "whyllm_5m_stage1_math.safetensors"
    val_path = Path(args.val_data) if args.val_data else out_dir / "data" / "stage1_math_val.jsonl"

    tok = WhyLLMMathTokenizer.load(Path(__file__).parent / "tokenizer_2048.json")
    model = WhyLLMMath5M(WhyLLMMath5MConfig())
    model.load_safetensors(weights_path)
    print(f"[OK] Loaded {weights_path} ({weights_path.stat().st_size/1e6:.2f} MB, {model.num_params():,} params)")

    if args.interactive:
        print("輸入數學題或方程（例如 2x + 5 = 17 或 x^2 - 5x + 6 = 0），輸入 q 離開：")
        while True:
            q = input("\n> ").strip()
            if not q or q.lower() in ("q", "quit", "exit"):
                break
            calc_expr, sandbox_ans, direct_ans = solve_one(model, tok, q)
            print(f"  <calc>  : {calc_expr}")
            print(f"  沙盒精算 : {sandbox_ans}")
            print(f"  模型直猜 : {direct_ans}")
        return

    val_rows = load_jsonl(val_path)[: args.n_eval]
    per_cat: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    total_calc = 0
    total_ans = 0
    for r in val_rows:
        calc_expr, sandbox_ans, direct_ans = solve_one(model, tok, r["q"])
        cat = r["category"]
        per_cat[cat][2] += 1
        if sandbox_ans is not None and sandbox_ans == r["ans"]:
            total_calc += 1
            per_cat[cat][0] += 1
        if direct_ans == r["ans"]:
            total_ans += 1
            per_cat[cat][1] += 1

    print(f"\n=== Unseen Validation ({len(val_rows)} problems) ===")
    print(f"  Overall <calc> sandbox accuracy : {total_calc}/{len(val_rows)} ({total_calc/len(val_rows)*100:.2f}%)")
    print(f"  Overall direct <ans> accuracy   : {total_ans}/{len(val_rows)} ({total_ans/len(val_rows)*100:.2f}%)")
    print("\nBreakdown by category:")
    for cat, (c_ok, a_ok, tot) in sorted(per_cat.items()):
        print(f"  {cat:12s} | calc={c_ok:3d}/{tot:3d} ({c_ok/tot*100:5.1f}%) | direct_ans={a_ok:3d}/{tot:3d} ({a_ok/tot*100:5.1f}%)")


if __name__ == "__main__":
    main()
