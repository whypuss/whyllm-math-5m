"""
Step 1: 固定 2,048 詞表（純數未知數 + 中文 + 英文三棲無損分詞器）

核心設計原則：
  1. 固定 VOCAB_SIZE = 2048，Stage 1 (純數) → Stage 2 (中文應用題) → Stage 3 (英文應用題)
     全程鎖死詞表維度，權重可直接無縫疊加續訓。
  2. 內建全部 256 個原始 UTF-8 Byte（ID 16..271）保底，永遠零 UNK，任何語言與符號 100% 無損還原。
  3. 嚴格遵守「單一位數切分（Single-Digit Tokenization）」：0~9 絕不合併成多位數 token，
     讓 5M 模型能看清每一位數的進位與對齊。
  4. 零外部套件依賴，可直接匯出 tokenizer_2048.json 供 Android whyllm.apk 載入。
"""

import json
from pathlib import Path
from typing import Dict, List

VOCAB_SIZE = 2048

SPECIAL_TOKENS = [
    "<pad>",    # 0
    "<bos>",    # 1
    "<eos>",    # 2
    "<q>",      # 3  題目開始
    "</q>",     # 4  題目結束
    "<calc>",   # 5  可執行算式開始
    "</calc>",  # 6  可執行算式結束
    "<ans>",    # 7  最終答案開始
    "</ans>",   # 8  最終答案結束
    "<step>",   # 9  步驟開始（預留給長推理）
    "</step>",  # 10 步驟結束
    "<zh>",     # 11 中文題標記（Stage 2）
    "<en>",     # 12 英文題標記（Stage 3）
    "<math>",   # 13 純數題標記（Stage 1）
    "<err>",    # 14 錯誤/無解標記
    "<sep>",    # 15 分隔符
]

# 數學函數、運算符與常見程式符號（多字元 token，絕不包含純數字組合）
MATH_TOKENS = [
    "solve", "quad", "lin2", "sqrt", "cbrt", "abs", "pow", "gcd", "lcm", "mod",
    "frac", "round", "floor", "ceil", "min", "max", "sum", "prod", "mean",
    "sin", "cos", "tan", "log", "ln", "exp", "pi", "inf",
    "==", "!=", "<=", ">=", "**", "//", "+=", "-=", "->", "=>",
    "x=", "y=", "z=", "a=", "b=", "n=", "k=", "t=", "m=", "p=",
    "x^2", "y^2", "a^2", "b^2", "x^3", "n^2",
    " + ", " - ", " * ", " / ", " = ", ", ", "; ",
]

# 高頻英文數學與應用題詞彙（預留給 Stage 3）
EN_MATH_WORDS = [
    "the", "and", "has", "have", "had", "with", "from", "that", "this", "what",
    "how", "many", "much", "total", "left", "more", "less", "than", "each", "every",
    "all", "altogether", "remain", "remaining", "difference", "sum", "product",
    "quotient", "remainder", "average", "mean", "median", "ratio", "percent",
    "percentage", "discount", "price", "cost", "buy", "buys", "bought", "sell",
    "sells", "sold", "spend", "spent", "save", "saved", "money", "dollar", "dollars",
    "cent", "cents", "apple", "apples", "book", "books", "box", "boxes", "bag", "bags",
    "ball", "balls", "car", "cars", "student", "students", "class", "school",
    "hour", "hours", "minute", "minutes", "second", "seconds", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "time", "speed", "distance",
    "rate", "km", "meter", "meters", "cm", "kg", "gram", "grams", "liter", "liters",
    "area", "perimeter", "volume", "length", "width", "height", "radius", "diameter",
    "circle", "square", "rectangle", "triangle", "side", "sides", "angle", "degree",
    "find", "calculate", "compute", "evaluate", "simplify", "expand", "factor",
    "equation", "system", "value", "values", "number", "numbers", "integer", "even",
    "odd", "prime", "positive", "negative", "greater", "smaller", "equal", "equals",
    "plus", "minus", "times", "divided", "multiplied", "twice", "double", "triple",
    "half", "quarter", "third", "first", "second", "next", "after", "before", "then",
    "now", "if", "when", "where", "for", "of", "in", "on", "at", "to", "by", "is",
    "are", "was", "were", "will", "be", "can", "per", "per ", "are ", "the ", "of ",
    "in ", "to ", "and ", "is ", "for ", "with ", "has ", "each ", "find ", "solve ",
    "Alice", "Bob", "Tom", "John", "Mary", "Lisa", "Alex", "Sam",
]

# 高頻中文數學與應用題字詞（預留給 Stage 2）
ZH_MATH_WORDS = [
    # 雙字/多字高頻數學詞
    "計算", "求解", "方程", "一共", "總共", "共有", "合計", "剩下", "還剩", "還有",
    "平均", "每份", "每個", "每盒", "每箱", "每小時", "每天", "每秒", "每公斤", "每斤",
    "買了", "賣了", "吃了", "送給", "拿出", "放進", "增加", "減少", "提高", "降低",
    "多少", "幾個", "幾元", "幾倍", "幾小時", "幾分鐘", "幾天", "幾米", "幾公里",
    "小明", "小紅", "小華", "小剛", "老師", "同學", "商店", "學校", "班級", "工廠",
    "蘋果", "橘子", "鉛筆", "書本", "筆記本", "糖果", "餅乾", "水果", "汽車", "火車",
    "速度", "距離", "時間", "路程", "價格", "單價", "總價", "打折", "折扣", "利潤",
    "面積", "周長", "體積", "表面積", "長方形", "正方形", "三角形", "圓形", "半徑", "直徑",
    "長度", "寬度", "高度", "重量", "容量", "比例", "百分比", "濃度", "利息", "本金",
    "兩倍", "三倍", "一半", "三分之一", "四分之一", "相乘", "相加", "相減", "相除",
    "餘數", "商數", "公因數", "公倍數", "質數", "偶數", "奇數", "整數", "小數", "分數",
    "如果", "那麼", "已知", "請問", "現在", "原來", "之後", "之前", "其中", "另外",
    "比", "多", "少", "倍", "和", "差", "積", "商", "等於", "大於", "小於",
    # 常用單字（確保中文高頻字單一 token，不拆 3 個 UTF-8 byte）
    "的", "了", "有", "是", "在", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
    "百", "千", "萬", "零", "兩", "個", "元", "塊", "角", "分", "斤", "克", "米", "升", "天",
    "年", "月", "日", "時", "秒", "人", "本", "支", "盒", "箱", "袋", "顆", "條", "張", "輛",
    "加", "減", "乘", "除", "求", "解", "算", "數", "值", "長", "寬", "高", "重", "快", "慢",
    "大", "小", "新", "舊", "男", "女", "共", "剩", "每", "各", "又", "再", "還", "共", "問",
    "？", "。", "，", "、", "：", "；", "（", "）", "「", "」", "％",
    # 簡體高頻對應字（兼顧繁簡中文輸入）
    "计算", "总共", "还剩", "每个", "每小时", "买了", "卖了", "减少", "小红", "小华",
    "苹果", "铅笔", "书本", "笔记本", "汽车", "火车", "距离", "时间", "价格", "单价",
    "总价", "利润", "面积", "周长", "体积", "长方形", "圆形", "半径", "直径", "长度",
    "宽度", "浓度", "两倍", "余数", "整数", "质数", "偶数", "请问", "现在", "原来",
    "等于", "大于", "小于", "这", "个", "块", "两", "辆", "张", "条", "颗", "问", "数",
]


class WhyLLMMathTokenizer:
    """固定 2,048 詞表：16 Special + 256 UTF-8 Byte + 數學/英文/中文詞彙 + 預留槽位。"""

    def __init__(self, vocab: List[str] = None):
        if vocab is not None:
            self.id_to_token = list(vocab)
        else:
            self.id_to_token = self._build_default_vocab()

        assert len(self.id_to_token) == VOCAB_SIZE, f"Expected {VOCAB_SIZE}, got {len(self.id_to_token)}"
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}

        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]
        self.q_start_id = self.token_to_id["<q>"]
        self.q_end_id = self.token_to_id["</q>"]
        self.calc_start_id = self.token_to_id["<calc>"]
        self.calc_end_id = self.token_to_id["</calc>"]
        self.ans_start_id = self.token_to_id["<ans>"]
        self.ans_end_id = self.token_to_id["</ans>"]

        # 建立多字元字首樹（只包含非特殊、非單 byte 的多字元詞彙，且按長度降序匹配）
        self.special_set = set(SPECIAL_TOKENS)
        self.multi_tokens: Dict[bytes, int] = {}
        self.max_token_bytes = 1
        for tid in range(272, VOCAB_SIZE):
            tok = self.id_to_token[tid]
            if tok.startswith("<res_"):
                continue
            b = tok.encode("utf-8")
            if len(b) > 1:
                self.multi_tokens[b] = tid
                if len(b) > self.max_token_bytes:
                    self.max_token_bytes = len(b)

    @staticmethod
    def _build_default_vocab() -> List[str]:
        vocab: List[str] = []
        seen = set()

        # 0..15: 特殊控制標記
        for t in SPECIAL_TOKENS:
            vocab.append(t)
            seen.add(t)

        # 16..271: 完整 256 個原始 UTF-8 Byte 保底（<0x00>..<0xFF>）
        for b in range(256):
            tok = f"<0x{b:02X}>"
            vocab.append(tok)
            seen.add(tok)

        # 272..: 數學符號、英文詞彙、中文詞彙（去重且排除單一 ASCII 字元）
        for group in (MATH_TOKENS, EN_MATH_WORDS, ZH_MATH_WORDS):
            for t in group:
                if t in seen:
                    continue
                if len(t.encode("utf-8")) <= 1:
                    continue
                if len(vocab) >= VOCAB_SIZE:
                    break
                vocab.append(t)
                seen.add(t)

        # 剩餘空間保留為 <res_XXXX>，方便未來 Stage 2/3 若需自訂新詞直接填入而不改模型形狀
        while len(vocab) < VOCAB_SIZE:
            vocab.append(f"<res_{len(vocab):04d}>")

        return vocab

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        i = 0
        n = len(text)
        while i < n:
            # 1. 優先匹配特殊控制標記（<q>, </q>, <calc>, </calc>, <ans>, </ans>...）
            if text[i] == "<":
                matched_special = None
                for sp in SPECIAL_TOKENS:
                    if text.startswith(sp, i):
                        matched_special = sp
                        break
                if matched_special is not None:
                    ids.append(self.token_to_id[matched_special])
                    i += len(matched_special)
                    continue

            # 2. 收集連續普通文字段落（直到下一個特殊標記前）做 UTF-8 最長匹配 + Byte 保底
            next_lt = text.find("<", i + 1)
            chunk = text[i:] if next_lt == -1 else text[i:next_lt]
            raw = chunk.encode("utf-8")
            j = 0
            m = len(raw)
            while j < m:
                matched_id = None
                max_len = min(self.max_token_bytes, m - j)
                for L in range(max_len, 1, -1):
                    sub = raw[j : j + L]
                    tid = self.multi_tokens.get(sub)
                    if tid is not None:
                        matched_id = tid
                        j += L
                        break
                if matched_id is not None:
                    ids.append(matched_id)
                else:
                    ids.append(16 + raw[j])
                    j += 1
            i += len(chunk)

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        out_bytes = bytearray()
        parts: List[str] = []

        def flush_bytes():
            if out_bytes:
                parts.append(out_bytes.decode("utf-8", errors="replace"))
                out_bytes.clear()

        for tid in ids:
            if tid < 0 or tid >= VOCAB_SIZE:
                continue
            if tid < 16:
                if skip_special:
                    continue
                flush_bytes()
                parts.append(self.id_to_token[tid])
            elif tid < 272:
                out_bytes.append(tid - 16)
            else:
                tok = self.id_to_token[tid]
                if tok.startswith("<res_"):
                    continue
                out_bytes.extend(tok.encode("utf-8"))

        flush_bytes()
        return "".join(parts)

    def save(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": "whyllm-math-tok-v1",
                    "vocab_size": VOCAB_SIZE,
                    "single_digit_tokenization": True,
                    "vocab": self.id_to_token,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "WhyLLMMathTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])


if __name__ == "__main__":
    tok = WhyLLMMathTokenizer()
    out_path = Path(__file__).parent / "tokenizer_2048.json"
    tok.save(out_path)

    samples = [
        "<math><q>2*x + 5 = 17</q><calc>(17 - 5) / 2</calc><ans>6</ans>",
        "<zh><q>小明有12顆蘋果，買了3盒每盒6顆，一共幾顆？</q><calc>12 + 3 * 6</calc><ans>30</ans>",
        "<en><q>Alice has 15 books and buys 4 more. Total?</q><calc>15 + 4</calc><ans>19</ans>",
    ]
    used_active = sum(1 for t in tok.id_to_token if not t.startswith("<res_"))
    print(f"[OK] Saved {out_path} | vocab_size={VOCAB_SIZE} (active={used_active}, reserved={VOCAB_SIZE - used_active})")
    for s in samples:
        ids = tok.encode(s, add_bos=True, add_eos=True)
        rec = tok.decode(ids[1:-1])
        assert rec == s, f"Roundtrip failed: {rec!r} != {s!r}"
        print(f"  len={len(ids):2d} tokens | roundtrip=OK | {s}")
