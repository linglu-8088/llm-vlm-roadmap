
from pathlib import Path
import json

import pandas as pd
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULT = ROOT / "results" / "week01"

print("===== Week 01 自动验收 =====")

# 1. Day 03 原始数据
raw = pd.read_csv(DATA / "raw/day03_texts_100.csv")
assert len(raw) == 100
assert raw["pair_id"].nunique() == 50
print("[PASS] 原始数据：100 条，50 组")

# 2. Day 03 Tokenizer 统计
stats = pd.read_csv(RESULT / "day03_token_stats.csv")

assert len(stats) == 200
assert stats["tokenizer"].nunique() == 2
assert stats["language"].nunique() == 2
print("[PASS] Tokenizer：200 条统计记录")

# 3. Day 04 数据集
dataset = load_from_disk(
    str(DATA / "processed/day04_tokenized")
)

assert len(dataset["train"]) == 80
assert len(dataset["test"]) == 20

train_ids = set(dataset["train"]["pair_id"])
test_ids = set(dataset["test"]["pair_id"])

assert train_ids.isdisjoint(test_ids)
print("[PASS] Dataset：80/20，无配对泄漏")

# 4. Day 04 Padding 检查结果
summary = json.loads(
    (RESULT / "day04_summary.json").read_text(
        encoding="utf-8"
    )
)

assert summary["train_samples"] == 80
assert summary["test_samples"] == 20
assert len(summary["padding_demo_mask"]) == 2
print("[PASS] Day 04 实验结果已保存")

# 5. Day 05 模型生成记录
generation = pd.read_csv(
    RESULT / "day05_generation.csv"
)

assert len(generation) == 6
assert generation["strategy"].nunique() == 6
assert generation["new_tokens"].gt(0).all()
print("[PASS] DistilGPT2：6 组生成实验")

# 6. README
readme = (ROOT / "README.md").read_text(
    encoding="utf-8"
)

for day in range(1, 6):
    assert f"Day {day:02d}" in readme

print("[PASS] README 包含 Day 01～05")
print("\nWeek 01 数据与文件检查全部通过！")
