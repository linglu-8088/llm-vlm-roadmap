# LLM & VLM Learning Roadmap

记录从 LLM 基础到 Multimodal / VLM 算法工程的 12 个月系统学习路线、实验代码、数据流程与复盘总结。

## 项目简介

- **学习周期**：12 个月
- **目标方向**：Multimodal / VLM 算法工程师
- **技术栈**：
  - Python
  - PyTorch
  - Hugging Face Transformers
  - Hugging Face Datasets
  - CUDA

## 目录结构

```text
llm-vlm-roadmap/
├── data/
│   ├── raw/
│   │   └── day03_texts_100.csv              # 50 组中英双语平行文本（共 100 条）
│   └── processed/
│       ├── day04_cleaned.csv                # 清洗后的文本数据
│       └── day04_tokenized/                 # Hugging Face Datasets 磁盘缓存
├── notes/
│   ├── week01_summary.md                    # 第一周总结笔记
│   └── week01_theory.md                     # 第一周理论笔记
├── results/
│   └── week01/
│       ├── day03_average_tokens.png         # 平均 Token 数对比图
│       ├── day03_summary.csv                # Tokenizer 分词汇总统计
│       ├── day03_token_distribution.png     # Token 长度分布图
│       ├── day03_token_stats.csv            # 200 条逐样本分词统计
│       ├── day04_summary.json               # 数据 Pipeline 与 Padding 验证结果
│       └── day05_generation.csv             # 6 组文本生成策略实验记录
├── week01/
│   ├── 00_tokenizer_intro.py                # Day 01: Tokenizer 编码与解码入门
│   ├── 01_embedding_basics.py               # Day 02: Embedding 向量映射
│   ├── 01_logits_softmax.py                 # Day 02: Logits、Softmax 与 Cross Entropy
│   ├── 02_backprop_demo.py                  # Day 02: 反向传播基础演示
│   ├── 02_tiny_lm.py                        # Day 02: TinyLM 最小语言模型训练
│   ├── 03_tokenizer_compare.py              # Day 03: 中英文 Tokenizer 对比实验
│   ├── 03_analyze_token_diff.py             # Day 03: 分词差异分析
│   ├── 03_inspect_bpe.py                    # Day 03: BPE 内部切分检查
│   ├── 04_data_pipeline.py                  # Day 04: 文本数据处理与动态 Padding
│   ├── 05_text_generation.py                # Day 05: DistilGPT2 推理与解码策略
│   └── 06_weekly_check.py                   # Day 06: 第一周自动验收脚本
├── requirements-lock.txt                    # 依赖版本锁定文件
└── README.md
```

## 环境配置

创建 Python 3.11 虚拟环境并安装依赖：

```bash
python -m pip install -r requirements-lock.txt
```

GPU 环境需要根据实际 CUDA 平台选择 PyTorch 安装版本。

安装完成后，可运行第一周自动验收脚本检查数据与实验产物：

```bash
python week01/06_weekly_check.py
```

## 学习进度

| 周期 | 主题 | 状态 | 记录链接 |
| --- | --- | --- | --- |
| Week 01 | 语言模型基础（Tokenizer / TinyLM / 数据 Pipeline / 文本生成） | 已完成 | [Week 01：语言模型基础](#week-01语言模型基础) |
| Week 02 | Transformer 核心结构（Scaled Dot-Product & Multi-Head Attention） | 计划中 | - |

## 学习记录

每周更新学习代码、实验结果、遇到的问题和总结。

### Week 01：语言模型基础

**学习内容**

- Token 与 Embedding
- Cross Entropy 与 Perplexity
- Tokenizer 分词实验
- 文本数据处理
- 小型语言模型推理

#### Day 01：Token 与 Tokenizer

- **相关脚本**：[00_tokenizer_intro.py](week01/00_tokenizer_intro.py)

1. Token 是模型处理文本的离散符号单元。
2. Tokenizer 将文本转换成 Token ID，支持反向解码。
3. 不同模型可能使用不同词表和分词算法，相同文本的 Token 数可能不同。

#### Day 02：语言模型基础

- **相关脚本**：[01_embedding_basics.py](week01/01_embedding_basics.py)、[01_logits_softmax.py](week01/01_logits_softmax.py)、[02_backprop_demo.py](week01/02_backprop_demo.py)、[02_tiny_lm.py](week01/02_tiny_lm.py)

##### Embedding

Embedding 将离散 Token ID 转换为连续向量。

例如，输入 3 个 Token ID，Embedding 维度设置为 8，则输出形状为 `[3, 8]`。

##### Logits 与 Softmax

Logits 是模型输出的原始预测分数，可以为负数。

Softmax 将 Logits 转换为概率分布，所有候选 Token 的概率之和为 1。

##### Cross Entropy

交叉熵用于衡量模型预测与真实标签的差距。

正确 Token 的预测概率越高，交叉熵越低。

##### Perplexity

困惑度通常由平均交叉熵计算：

`PPL = exp(平均 Cross Entropy)`

PPL 越低，通常代表模型在相同评估设置下对测试文本的预测越好。

##### 反向传播

- `optimizer.zero_grad()`：清除旧梯度
- `loss.backward()`：计算参数梯度
- `optimizer.step()`：更新参数

##### TinyLM 实验

- **模型架构**：Embedding → Linear → Logits
- **训练数据**：`<BOS> 我喜欢 深度 学习 <EOS>`

| 指标 | 实验结果 |
| --- | --- |
| 初始 Loss | 1.9691 |
| 初始 PPL | 7.1642 |
| Step 20 Loss | 0.0002 |
| 最终 Loss | 接近 0 |
| 最终 PPL | 接近 1 |
| 生成结果 | `<BOS> 我喜欢 深度 学习 <EOS>` |

##### 实验结论

TinyLM 能够学习简单的 Token 转移关系，但没有 Attention 机制，无法根据更长的上下文调整预测。

下一步需要学习真实文本的 Tokenization、文本数据处理和 Transformer 上下文建模机制。

#### Day 03：Tokenizer 对比与 BPE 切分分析

- **相关脚本**：[03_tokenizer_compare.py](week01/03_tokenizer_compare.py)、[03_analyze_token_diff.py](week01/03_analyze_token_diff.py)、[03_inspect_bpe.py](week01/03_inspect_bpe.py)
- **实验产物**：[day03_summary.csv](results/week01/day03_summary.csv)、[day03_average_tokens.png](results/week01/day03_average_tokens.png)、[day03_token_distribution.png](results/week01/day03_token_distribution.png)

##### 双语分词对比实验（100 条样本）

使用 `DistilGPT2` 与 `Qwen2.5` Tokenizer 对 50 组中英双语样本（共 100 条文本，200 条统计记录）进行分词统计：

| Tokenizer | 语言 | 样本数 | 平均 Token 数 | Token 范围 | 平均每字符 Token 数 |
| --- | --- | --- | --- | --- | --- |
| DistilGPT2 | en | 50 | 8.1 | 6–11 | 0.18 |
| DistilGPT2 | zh | 50 | 29.0 | 23–35 | 2.23 |
| Qwen2.5 | en | 50 | 7.9 | 6–10 | 0.18 |
| Qwen2.5 | zh | 50 | 7.3 | 6–10 | 0.56 |

##### 单句 BPE 内部切分分析（补充实验）

**测试文本**：`数据处理模块正在分析测试结果。`

| 指标 | 实验结果 |
| --- | --- |
| Qwen2.5 | 8 Tokens |
| DistilGPT2 | 35 Tokens |
| Token 数量比值 | 4.375 |

**Qwen2.5 切分**：

`数据 | 处理 | 模块 | 正在 | 分析 | 测试 | 结果 | 。`

**DistilGPT2 切分**：

一个中文字符可能被拆分成多个 Token，部分 Token 仅表示 UTF-8 字符的一部分字节。

因此，单独解码部分 Token 时会得到 Unicode 替代字符 `�`。

##### 实验结论

1. 不同 Tokenizer 的分词粒度可能存在显著差异。
2. 中文词表覆盖和 BPE 合并规则影响 Token 数量。
3. 单个 Token 不一定对应完整字符。
4. Byte-level Tokenizer 可以通过完整 Token 序列恢复原始文本。
5. Token 数量会影响模型上下文窗口占用和计算开销，但不能直接用于判断模型的整体能力。

#### Day 04：文本数据处理 Pipeline

- **相关脚本**：[04_data_pipeline.py](week01/04_data_pipeline.py)
- **实验产物**：[day04_summary.json](results/week01/day04_summary.json)

##### 实验结果

| 指标 | 实验结果 |
| --- | --- |
| 原始数据 | 100 条 |
| 清洗后 | 100 条 |
| 训练集 | 80 条 |
| 测试集 | 20 条 |
| Batch Size | 4 |
| Batch Shape | `[4, 10]` |
| 有效 Token 长度 | `[6, 7, 10, 9]` |
| Padding 检查 | 通过 |
| Pair ID 数据泄漏检查 | 通过 |

##### 核心知识

1. Dataset 用于管理文本样本。
2. Tokenizer 将文本转换为 `input_ids`。
3. Truncation 用于限制序列长度。
4. 动态 Padding 将 Batch 内的序列补齐。
5. Attention Mask 使用 `1` 标识有效位置，使用 `0` 标识 Padding 位置。
6. DataLoader 用于组织批量数据。

#### Day 05：Hugging Face 预训练模型与文本生成

- **相关脚本**：[05_text_generation.py](week01/05_text_generation.py)
- **实验产物**：[day05_generation.csv](results/week01/day05_generation.csv)

##### 模型信息

使用 `AutoTokenizer` 和 `AutoModelForCausalLM` 加载 DistilGPT2，通过 CUDA 完成文本生成实验。

| 指标 | 实验结果 |
| --- | --- |
| 模型 | `distilbert/distilgpt2` |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| 参数量 | 81,912,576 |
| Transformer 层数 | 6 |
| Hidden Size | 768 |
| Attention Heads | 12 |
| 词表大小 | 50,257 |

##### Prompt 与下一 Token 预测

**短 Prompt**：`The robot uses a camera to`

- 输入长度：6 Tokens
- Logits Shape：`[1, 6, 50257]`
- Top-1：` record`，概率 20.35%

**长 Prompt**：`A robot is working in a factory. It uses a camera to detect objects. The camera`

- 输入长度：18 Tokens
- Logits Shape：`[1, 18, 50257]`
- Top-1：` is`，概率 15.51%

改变 Prompt 后，下一 Token 的概率分布发生变化，说明预训练 Transformer 会利用输入上下文进行预测。

##### 文本生成策略实验

| 策略 | 参数 | 实验现象 |
| --- | --- | --- |
| Greedy | `do_sample=False` | 重复生成 `The camera is used to detect objects` |
| Temperature 0.7 | `temperature=0.7` | 生成了工厂电话相关内容，偏离检测主题 |
| Temperature 1.0 | `temperature=1.0` | 后续出现无关的国家名称 |
| Temperature 1.3 | `temperature=1.3` | 出现不自然词语，主题跳跃明显 |
| Top-k 50 | `top_k=50` | 叙述摄像头对焦与图像，仍有语义问题 |
| Top-p 0.9 | `top_p=0.9` | 与 Temperature 1.0 的前半段相同，后续生成不同 |

##### 核心知识

1. `AutoTokenizer` 将文本转换为 Token ID，`AutoModelForCausalLM` 加载预训练自回归语言模型。
2. 模型输出 Logits，生成策略从候选 Token 的分数分布中选择下一个 Token。
3. Greedy 每一步选择最高分 Token，可能产生重复内容。
4. Temperature 控制采样分布的集中程度，温度越高通常随机性越强。
5. Top-k 固定候选数量，Top-p 按累计概率动态确定候选集合。
6. `max_new_tokens` 限制新增 Token 数量，不保证句子完整结束。

##### 改进生成实验

**参数设置**

```python
do_sample = True
temperature = 0.8
top_k = 50
top_p = 0.9
repetition_penalty = 1.1
no_repeat_ngram_size = 3
max_new_tokens = 30
```

**生成结果**

> The camera can take pictures of things as they move and then it scans them for any information that could be useful, such as where the object will go or when

与本次其他实验相比，该结果较连贯、主题相关性较高，未观察到明显重复。文本在 `when` 处因长度限制截断。由于同时修改多个参数，不能判断单一参数的改善效果。

##### 遇到的问题

1. Greedy 重复生成：可能陷入局部高概率的重复循环；可尝试采样和重复约束。
2. 高温生成偏题：低概率候选更容易被抽到，不代表生成质量更好。
3. 输出未形成完整句子：达到 `max_new_tokens` 上限时会停止，未必生成 EOS。

##### 实验结论

DistilGPT2 通过 Transformer 利用上下文生成下一 Token 的概率分布。即使模型权重不变，不同 Prompt 与解码策略也会改变生成结果。生成质量需要结合模型能力、上下文、采样策略和停止条件共同分析。

#### Day 06：第一周项目总结与验收

- **相关脚本**：[06_weekly_check.py](week01/06_weekly_check.py)

##### 学习目标

复习第一周核心知识，验证实验结果，整理常见问题，完成 GitHub 项目交付。

##### 核心知识

1. Tokenizer 将文本转换成 Token ID。
2. Embedding 将 Token ID 映射成连续向量。
3. Transformer 根据上下文计算下一个 Token 的 Logits。
4. Cross Entropy 用于训练阶段计算预测误差。
5. Padding 与 Attention Mask 用于组织不同长度的文本。
6. Greedy、Temperature、Top-k、Top-p 用于控制文本生成策略。

##### 实验成果

| 项目 | 实验结果 |
| --- | --- |
| Tokenizer 对比 | 100 条文本，200 条统计记录 |
| TinyLM | Loss 从 1.9691 降至接近 0 |
| 数据 Pipeline | Train 80 / Test 20；Padding 检查与配对数据泄漏检查通过 |
| DistilGPT2 | 81,912,576 参数文本生成，完成 6 种生成策略及改进实验 |

##### 遇到的问题

1. **Hugging Face 下载超时**：使用本地缓存、断点续传与重试机制。
2. **Byte-level BPE 单 Token 解码异常**：通过完整序列解码恢复文本。
3. **Greedy 重复生成**：尝试采样策略及重复惩罚。
4. **生成内容偏题**：调整 Prompt 与生成参数。
5. **生成中途截断**：检查 `max_new_tokens` 与停止条件。

##### 第一周结论

已完成语言模型基础、Tokenizer、Embedding、交叉熵、反向传播、文本数据 Pipeline 和预训练语言模型推理实验。
通过实践理解了自回归语言模型的基本计算与生成流程。
仍需深入学习 Transformer、Self-Attention、Q/K/V、Multi-Head Attention 和 Causal Mask。

##### 下一周计划

第二周重点学习 Transformer 核心结构，并使用 PyTorch 从零实现 Scaled Dot-Product Attention 和 Multi-Head Attention。
