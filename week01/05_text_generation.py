
from pathlib import Path
import csv
import json
import time

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    set_seed
)

# ========= 1. 基础配置 =========

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "week01"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "distilbert/distilgpt2"
# PROMPT = "The robot uses a camera to"
PROMPT = (
    "A robot is working in a factory. "
    "It uses a camera to detect objects. "
    "The camera"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("推理设备:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ========= 2. 加载 Tokenizer 和模型 =========

print("\n===== 加载模型 =====")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    use_safetensors=True
)

model = model.to(device)
model.eval()

print("模型:", MODEL_ID)
print("模型层数:", model.config.n_layer)
print("隐藏维度:", model.config.n_embd)
print("Attention Heads:", model.config.n_head)

params_count = sum(p.numel() for p in model.parameters())
print("参数总量:", params_count)


# ========= 3. Prompt Tokenization =========

inputs = tokenizer(
    PROMPT,
    return_tensors="pt"
).to(device)

print("\n===== 输入信息 =====")
print("Prompt:", PROMPT)
print("Input IDs:", inputs["input_ids"].tolist())
print("输入形状:", inputs["input_ids"].shape)


# ========= 4. 检查下一 Token 的概率 =========

with torch.inference_mode():
    outputs = model(**inputs)

    logits = outputs.logits

    # 最后一个输入位置的下一个 Token 预测
    next_logits = logits[0, -1, :]

    probs = torch.softmax(next_logits, dim=-1)

    top_probs, top_ids = torch.topk(probs, k=5)

print("\n===== 下一 Token Top-5 =====")
print("Logits shape:", logits.shape)

for token_id, prob in zip(top_ids, top_probs):
    tid = token_id.item()
    token_text = tokenizer.decode([tid])

    print(
        f"Token: {token_text!r:18s} "
        f"ID: {tid:6d} "
        f"Prob: {prob.item():.4f}"
    )


# ========= 5. 设置生成策略 =========

strategies = [
    {
        "name": "Greedy",
        "kwargs": {
            "do_sample": False
        }
    },
    {
        "name": "Temperature_0.7",
        "kwargs": {
            "do_sample": True,
            "temperature": 0.7,
            "top_k": 0,
            "top_p": 1.0
        }
    },
    {
        "name": "Temperature_1.0",
        "kwargs": {
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0
        }
    },
    {
        "name": "Temperature_1.3",
        "kwargs": {
            "do_sample": True,
            "temperature": 1.3,
            "top_k": 0,
            "top_p": 1.0
        }
    },
    {
        "name": "TopK_50",
        "kwargs": {
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0
        }
    },
    {
        "name": "TopP_0.9",
        "kwargs": {
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 0.9
        }
    }
]


# ========= 6. 逐组实验 =========

results = []

for item in strategies:
    name = item["name"]
    kwargs = item["kwargs"]

    # 每组使用同一随机种子
    set_seed(42)

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
            **kwargs
        )

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # 只取新增的 Token
    prompt_len = inputs["input_ids"].shape[1]
    new_ids = output_ids[0, prompt_len:]

    continuation = tokenizer.decode(
        new_ids,
        skip_special_tokens=True
    )

    generated_text = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    print(f"\n===== {name} =====")
    print("续写:", continuation)
    print("完整文本:", generated_text)
    print("新增 Token:", len(new_ids))
    print(f"耗时: {elapsed:.3f}s")

    results.append({
        "strategy": name,
        "prompt": PROMPT,
        "continuation": continuation,
        "generated_text": generated_text,
        "new_tokens": len(new_ids),
        "elapsed_sec": round(elapsed, 4),
        "parameters": json.dumps(kwargs)
    })


# ========= 7. 保存结果 =========

csv_path = RESULT_DIR / "day05_generation.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n===== 实验完成 =====")
print("结果保存到:", csv_path)


# ========= 8. 改进生成策略实验 =========

print("\n===== Improved Generation =====")

set_seed(42)

with torch.inference_mode():
    improved_ids = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

prompt_length = inputs["input_ids"].shape[1]

continuation = tokenizer.decode(
    improved_ids[0, prompt_length:],
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)

print("原始续写:", repr(continuation))
print("完整文本:", PROMPT + continuation)
print("新增 Token 数:", improved_ids.shape[1] - prompt_length)
