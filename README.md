# whyllm-math-5m

從零在本機 **Apple M1 (8 GB)** 用原生 **MLX** 訓練的 **5.27M 參數數學編程模型**，完全不依賴任何外部基礎模型或教師蒸餾。

## 核心設計

1. **三階段無縫疊加架構（Curriculum Learning）**：
   - 詞表從一開始即鎖定 **`2,048` tokens**（`16` 特殊控制碼 + `256` 完整 UTF-8 Byte 保底 + 數學符號 + 高頻中文/英文數學詞彙 + 預留槽位），開啟 **Single-Digit Tokenization**（0~9 絕不合併多位數）。
   - **Stage 1（純數＋未知數基底）**：多位數四則、括號、小數、次方/開根號/取餘、一元一次方程（任意未知數 `x/y/z/a/b/n/k/t`）、一元二次方程、二元一次聯立方程。
   - **Stage 2（規劃疊加）**：載入 Stage 1 權重無縫續訓簡短中文數學應用題（混入 25% Stage 1 純數複習）。
   - **Stage 3（規劃疊加）**：載入 Stage 2 權重無縫續訓簡短英文數學應用題。
2. **學會「寫可執行算式 `<calc>`」而非死背答案**：
   - 模型輸出 `<calc>...</calc>` 交給確定性沙盒執行，突破位數限制，保證精算零幻覺。
3. **5.27M 參數精簡規格（FP16 權重約 10.5 MB）**：
   - 6 層 Llama 架構（`d_model=256`, `n_heads=8`, `d_ff=688`, `RMSNorm + RoPE + SwiGLU + Weight Tying`）。

## Stage 1 實測結果（Apple M1 8 GB，從零訓練 11 分 27 秒）

- **權重大小**：`10.55 MB`（FP16 `.safetensors`，5,270,784 參數）
- **下載權重**：[Releases `v0.1.0-stage1`](https://github.com/whypuss/whyllm-math-5m/releases/tag/v0.1.0-stage1)
- **300 題未見驗證集總準確率**：**`299/300 (99.67%)`**（對比盲猜答案僅 `17.67%`）

| 題型 | `<calc>` 沙盒執行準確率 | 模型盲猜答案準確率 |
| :--- | :---: | :---: |
| 小數運算 (`decimal`) | **40 / 40 (100.0%)** | 2.5% |
| 次方／開根號／取餘／絕對值 (`func`) | **47 / 47 (100.0%)** | 48.9% |
| 一元一次方程（隨機未知數 `x/y/z/a/b/n/k/t`） | **61 / 61 (100.0%)** | 3.3% |
| 二元一次聯立方程 (`linear_2var`) | **37 / 37 (100.0%)** | 2.7% |
| 一元二次方程 (`quad_1var`) | **37 / 37 (100.0%)** | 67.6% |
| 多位數四則與括號 (`arith`) | **77 / 78 (98.7%)** | 1.3% |

## 檔案導覽

| 檔案 | 用途 |
| :--- | :--- |
| `step1_tokenizer_2048.py` | 固定 2,048 詞表（中英數三棲 + 256 UTF-8 Byte 保底） |
| `step2_model_5m.py` | 5.27M 參數原生 Apple MLX Llama 架構與 `.safetensors` 存取 |
| `step3_data_stage1_math.py` | Stage 1 六大類純數＋未知數題庫生成器（100% 沙盒驗證） |
| `step4_train_mlx.py` | 原生 MLX 訓練器（Prompt Loss Masking、支援 `--resume` 無縫疊加） |
| `step5_calc_sandbox.py` | 確定性安全數學沙盒（訓練驗證與推論精算共用） |
| `step6_eval_and_chat.py` | 未見驗證集全面評測與互動解題 CLI |

## 快速執行

```bash
python3 step1_tokenizer_2048.py
python3 step3_data_stage1_math.py
python3 step4_train_mlx.py --stage stage1_math --steps 2500
python3 step6_eval_and_chat.py --interactive
```
