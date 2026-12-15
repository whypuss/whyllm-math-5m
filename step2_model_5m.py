"""
Step 2: WhyLLM-Math-5M（約 5.27M 參數標準 Llama 架構，原生 Apple MLX）

架構規格：
  - vocab_size : 2,048（固定中英數三棲詞表，含 Weight Tying）
  - d_model    : 256
  - n_layers   : 6
  - n_heads    : 8（head_dim = 32）
  - d_ff       : 688（SwiGLU: gate / up / down）
  - max_seq_len: 192
  - 總參數量    : 5,270,784（~5.27M，FP16 權重約 10.5 MB）
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass
class WhyLLMMath5MConfig:
    vocab_size: int = 2048
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 688
    max_seq_len: int = 192
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


class Attention(nn.Module):
    def __init__(self, cfg: WhyLLMMath5MConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(q)
        k = self.rope(k)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: WhyLLMMath5MConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: WhyLLMMath5MConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        x = x + self.attn(self.attn_norm(x), mask=mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class WhyLLMMath5M(nn.Module):
    def __init__(self, cfg: WhyLLMMath5MConfig = WhyLLMMath5MConfig()):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def __call__(self, idx: mx.array) -> mx.array:
        B, L = idx.shape
        x = self.tok_emb(idx)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L).astype(x.dtype)
        for layer in self.layers:
            x = layer(x, mask=mask)
        x = self.norm(x)
        # Weight Tying：與 tok_emb 共享權重，省下 0.52M 參數
        return self.tok_emb.as_linear(x)

    def num_params(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.parameters()))

    def save_safetensors(self, path: str | Path, stage: str = "stage1_math", fp16: bool = True):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat: Dict[str, mx.array] = {}
        for k, v in tree_flatten(self.parameters()):
            flat[k] = v.astype(mx.float16) if fp16 else v.astype(mx.float32)
        meta = {
            "arch": "whyllm-math-5m",
            "stage": stage,
            "vocab_size": str(self.cfg.vocab_size),
            "d_model": str(self.cfg.d_model),
            "n_layers": str(self.cfg.n_layers),
            "n_heads": str(self.cfg.n_heads),
            "d_ff": str(self.cfg.d_ff),
            "max_seq_len": str(self.cfg.max_seq_len),
            "weight_tying": "true",
            "params": str(self.num_params()),
        }
        mx.save_safetensors(str(p), flat, metadata=meta)

    def load_safetensors(self, path: str | Path):
        weights = mx.load(str(path))
        casted = [(k, v.astype(mx.float32)) for k, v in weights.items()]
        self.load_weights(casted)
        mx.eval(self.parameters())


if __name__ == "__main__":
    model = WhyLLMMath5M()
    mx.eval(model.parameters())
    n_params = model.num_params()
    x = mx.zeros((2, 32), dtype=mx.int32)
    y = model(x)
    mx.eval(y)
    print(f"[OK] WhyLLMMath5M initialized | params={n_params:,} ({n_params/1e6:.2f}M) | logits={tuple(y.shape)}")
