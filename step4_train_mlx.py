"""
Step 4: WhyLLM-Math-5M 原生 Apple MLX 訓練腳本（支援 Stage 1 從零訓練 & Stage 2/3 無縫續訓疊加）

關鍵優化：
  1. Prompt Loss Masking：只對 <calc> 之後的模型輸出計算 Loss，100% 算力用在解題。
  2. 單一固定 batch 預分詞進記憶體（120K 樣本僅佔 ~45 MB RAM），M1 8 GB 零壓力。
  3. mx.compile 編譯前向+反向+AdamW 更新，榨乾 M1 Metal GPU 吞吐。
  4. 訓練期間定期用確定性計算沙盒抽測未見驗證題，只保留 <calc> 執行準確率最高的 FP16 .safetensors。
"""

import argparse
from functools import partial
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from step1_tokenizer_2048 import WhyLLMMathTokenizer
from step2_model_5m import WhyLLMMath5M, WhyLLMMath5MConfig
from step5_calc_sandbox import eval_calc


def default_out_dir() -> Path:
    lexar = Path("/Volumes/Lexar/MacOffload/outputs/whyllm-math-5m")
    return lexar if Path("/Volumes/Lexar").exists() else Path(__file__).parent / "outputs"


def load_jsonl(path: Path) -> List[Dict[str, str]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_token_arrays(
    rows: List[Dict[str, str]],
    tok: WhyLLMMathTokenizer,
    max_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (inputs[N, L], targets[N, L], mask[N, L])，只對 <calc> 之後的輸出計算 loss。"""
    n = len(rows)
    seq_len = max_len - 1
    xs = np.full((n, seq_len), tok.pad_id, dtype=np.int32)
    ys = np.full((n, seq_len), tok.pad_id, dtype=np.int32)
    ms = np.zeros((n, seq_len), dtype=np.float32)

    calc_id = tok.calc_start_id
    for i, r in enumerate(rows):
        ids = tok.encode(r["text"], add_bos=True, add_eos=True)
        if len(ids) > max_len:
            ids = ids[:max_len]
        L = len(ids) - 1
        xs[i, :L] = ids[:-1]
        ys[i, :L] = ids[1:]
        # 找到 <calc> 在 ids 中的位置；targets[pos] 就是 <calc> 後的第一個 token
        try:
            c_idx = ids.index(calc_id)
        except ValueError:
            c_idx = 0
        ms[i, c_idx:L] = 1.0

    return xs, ys, ms


def greedy_generate(
    model: WhyLLMMath5M,
    tok: WhyLLMMathTokenizer,
    prompt_text: str,
    max_new_tokens: int = 64,
) -> str:
    ids = tok.encode(prompt_text, add_bos=True, add_eos=False)
    for _ in range(max_new_tokens):
        x = mx.array([ids], dtype=mx.int32)
        logits = model(x)
        next_id = int(mx.argmax(logits[0, -1, :]).item())
        ids.append(next_id)
        if next_id == tok.eos_id:
            break
    return tok.decode(ids)


def extract_tag(text: str, tag: str) -> str:
    s_tag, e_tag = f"<{tag}>", f"</{tag}>"
    s = text.find(s_tag)
    if s == -1:
        return ""
    s += len(s_tag)
    e = text.find(e_tag, s)
    return text[s:e].strip() if e != -1 else text[s:].strip()


def evaluate_val(
    model: WhyLLMMath5M,
    tok: WhyLLMMathTokenizer,
    val_rows: List[Dict[str, str]],
    max_samples: int = 120,
) -> Tuple[float, float, Dict[str, Tuple[int, int]]]:
    """在未見驗證題上評估：(1) <calc> 沙盒執行準確率，(2) 模型直出 <ans> 準確率。"""
    subset = val_rows[:max_samples]
    calc_ok = 0
    ans_ok = 0
    per_cat: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    for r in subset:
        tag = "<math>" if r["text"].startswith("<math>") else ("<zh>" if r["text"].startswith("<zh>") else "<en>")
        prompt = f"{tag}<q>{r['q']}</q><calc>"
        out = greedy_generate(model, tok, prompt, max_new_tokens=56)
        pred_calc = extract_tag(out, "calc")
        pred_ans = extract_tag(out, "ans")

        exec_ans = eval_calc(pred_calc)
        cat = r["category"]
        per_cat[cat][1] += 1
        if exec_ans is not None and exec_ans == r["ans"]:
            calc_ok += 1
            per_cat[cat][0] += 1
        if pred_ans == r["ans"]:
            ans_ok += 1

    return calc_ok / len(subset), ans_ok / len(subset), {k: (v[0], v[1]) for k, v in per_cat.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="stage1_math")
    parser.add_argument("--train-data", type=str, default="")
    parser.add_argument("--val-data", type=str, default="")
    parser.add_argument("--resume", type=str, default="", help="載入上一階段 .safetensors 無縫疊加續訓")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()

    out_dir = default_out_dir()
    data_dir = out_dir / "data"
    train_path = Path(args.train_data) if args.train_data else data_dir / f"{args.stage}_train.jsonl"
    val_path = Path(args.val_data) if args.val_data else data_dir / f"{args.stage}_val.jsonl"
    save_path = out_dir / f"whyllm_5m_{args.stage}.safetensors"

    tok_path = Path(__file__).parent / "tokenizer_2048.json"
    tok = WhyLLMMathTokenizer.load(tok_path) if tok_path.exists() else WhyLLMMathTokenizer()

    print(f"[INFO] Loading dataset from {train_path} ...")
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    xs_np, ys_np, ms_np = build_token_arrays(train_rows, tok, max_len=args.max_len)
    n_train = len(train_rows)
    print(f"[INFO] Tokenized train={n_train:,}, val={len(val_rows):,}, seq_len={args.max_len - 1}")

    cfg = WhyLLMMath5MConfig()
    model = WhyLLMMath5M(cfg)
    mx.eval(model.parameters())
    if args.resume:
        print(f"[INFO] Resuming weights from {args.resume} (seamless stage stacking)")
        model.load_safetensors(args.resume)

    print(f"[INFO] Model params={model.num_params():,} ({model.num_params()/1e6:.2f}M) | device={mx.default_device()}")

    warmup = min(200, args.steps // 10)
    min_lr = args.lr * 0.1

    def get_lr(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, args.steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(model, x, y, m):
        logits = model(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        return mx.sum(ce * m) / mx.maximum(mx.sum(m), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y, m):
        loss, grads = loss_and_grad(model, x, y, m)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        return loss

    rng = np.random.default_rng(1234)
    best_calc_acc = -1.0
    t_start = time.time()
    loss_acc = 0.0
    log_interval = 100

    for step in range(1, args.steps + 1):
        optimizer.learning_rate = get_lr(step - 1)
        idx = rng.integers(0, n_train, size=args.batch_size)
        bx = mx.array(xs_np[idx])
        by = mx.array(ys_np[idx])
        bm = mx.array(ms_np[idx])

        loss = train_step(bx, by, bm)
        mx.eval(loss, state)
        loss_acc += float(loss.item())

        if step % log_interval == 0:
            elapsed = time.time() - t_start
            avg_loss = loss_acc / log_interval
            loss_acc = 0.0
            sps = step / elapsed
            print(f"Step {step:4d}/{args.steps} | loss={avg_loss:.4f} | lr={get_lr(step-1):.2e} | {sps:.1f} steps/s | {elapsed:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            calc_acc, ans_acc, per_cat = evaluate_val(model, tok, val_rows, max_samples=120)
            cat_str = " ".join(f"{k}:{ok}/{tot}" for k, (ok, tot) in sorted(per_cat.items()))
            print(f"  [VAL @ {step}] calc_exec_acc={calc_acc*100:.1f}% | direct_ans_acc={ans_acc*100:.1f}% | {cat_str}", flush=True)
            if calc_acc >= best_calc_acc:
                best_calc_acc = calc_acc
                model.save_safetensors(save_path, stage=args.stage, fp16=True)
                print(f"  [SAVE] Best checkpoint -> {save_path} ({save_path.stat().st_size/1e6:.2f} MB)", flush=True)

    total_s = time.time() - t_start
    print(f"\n[DONE] Stage '{args.stage}' finished in {total_s:.1f}s | best calc_exec_acc={best_calc_acc*100:.1f}% | {save_path}")


if __name__ == "__main__":
    main()
