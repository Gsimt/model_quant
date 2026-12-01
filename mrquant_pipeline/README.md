# MRQuant pipeline — 从数据集到自推理轨迹到 4bit 权重

把 "**用模型自己的推理轨迹当校准集，逐块决定 MXFP4 权重的 binade**" 这条链路
整理成可直接迁移的独立包。四个阶段，每个阶段一个脚本，中间产物都是可检查的文件。

```
数据集 / 评测结果
   │  01_make_prompt_sets.py        只取题干文本，切成 校准 / 留出 两半（不读标签）
   ▼
prompts.calib.json
   │  02_gen_traces.py             调 OpenAI 兼容端点（return_token_ids=true）
   ▼
traces/*.jsonl               每题：prompt_ids + out_ids（服务端真实 token id）
   │  03_capture_stats.py          BF16 参考模型前向，在线累加 Ĝ / K，不落激活行
   ▼
stats/gram.safetensors + stats/cross.safetensors       每 (linear, 32 组) 两个 32×32
   │  04_calibrate_weights.py     逐 (输出行, 32 组) 二选一 → 写 checkpoint
   ▼
MRQuant checkpoint (bf16 存储的仿真 W4)   ── 可选 ── 05_build_mixed_ckpt.py（attention 还原为 NVFP4）
```

## 一句话原理

对每个 `(输出行 n, 32 元素组 c)`，E8M0 指数只有两个合法取值

```
E_ceil  = ceil (log2(amax / 6))      # 不裁剪，网格粗一档
E_floor = floor(log2(amax / 6))      # 细一档，binade 顶端靠 clamp 6
```

选哪个，由**校准激活的加权输出误差**决定（这是 C7.25 固定常数 7.25 的推广：
`ceil(log2(amax/7.25))` 只可能落在这两个指数上，所以本方案的候选集与 C7.25
完全相同，收益全部来自"逐块用数据决定"而不是固定阈值）：

```
e(E) = tr(D_E D_Eᵀ Ĝ_c) + 2·tr(D_Eᵀ W_c K_c),     D_E = Wq_E − W_c
Ĝ_c  = (1/T) Σ_t â_t â_tᵀ                (权重误差项)
K_c  = (1/T) Σ_t (â_t − a_t) â_tᵀ        (激活误差交叉项)
```

`â` 是 C7.25 量化后的激活（与运行时 kernel 逐位一致），`a` 是原始激活。
`Ĝ` 和 `K` 都是 32×32，因此**校准只需要存统计量**，不需要留激活行。

## 快速开始

```bash
# 0) 环境（详见 docs/PORTING.md）：torch + transformers>=5 + safetensors + requests
pip install -r requirements.txt

# 1) 校准 / 留出 题目清单（从评测结果或任意 json 文本里抽题干）
python3 scripts/01_make_prompt_sets.py \
    --predictions 'gpqa_eval/final_*/**/GPQA_diamond.json' --out-dir work/prompts

# 2) 生成自推理轨迹（需要已启动的 vLLM / vLLM-Ascend 服务）
python3 scripts/02_gen_traces.py \
    --prompts work/prompts/prompts.calib.json \
    --api http://127.0.0.1:8020/v1 --model qwen3-30b-a3b-w4a4 \
    --out work/traces/calib.raw.jsonl --out-correct work/traces/calib.correct.jsonl

# 3) 累加统计量（BF16 参考模型；单卡或多卡 device_map 都行）
python3 scripts/03_capture_stats.py \
    --model /path/to/Qwen3-30B-A3B-bf16 \
    --traces work/traces/calib.correct.jsonl \
    --out-gram work/stats/gram.safetensors --out-k work/stats/cross.safetensors

# 4) 生成 MRQuant 权重（attention 保持原样）
python3 scripts/04_calibrate_weights.py \
    --src /path/to/Qwen3-30B-A3B-bf16 \
    --gram work/stats/gram.safetensors --gram-k work/stats/cross.safetensors \
    --dst /path/to/Qwen3-30B-A3B-mrquant --device npu:0

# 5) 自检（不需要模型，1 分钟）
python3 scripts/check.py \
    --reference /path/to/a4_qdq_plugin/qwen3_a4_qdq/qdq.py \
    --stats work/stats/gram.safetensors --stats-k work/stats/cross.safetensors
```

运行时：**激活侧就是 C7.25**（block 32，`c = 7.25`），权重侧换成 MRQuant 的逐块选择。
结果仍是标准 MXFP4 张量（每 32 个元素一个 E8M0 指数），**不需要额外元数据，运行时零成本**；
本包按"量化后再反量化的 bf16"落盘，用于精度评测（不省显存、不提速）。

## 实测数据（Qwen3-30B-A3B，48 层 × 128 experts）

| 项 | 值 |
| --- | --- |
| 校准轨迹 | 55 条 GPQA 自推理轨迹（含 CoT），**256,832 token** |
| 每 linear 行数 | 中位数 **9,398**（固定 128 行的旧做法是它的 1/73） |
| 采集速度 | **256 tok/s**，全量 16.7 分钟（NPU 2 卡） |
| 统计量体积 | `Ĝ` + `K` 各 **1.84 GB**（fp16，17772 个 linear） |
| 校准耗时 | **134 s**（NPU 单卡，18432 个 tensor） |
| 权重侧效果 | 相对 fixed‑C7.25：局部 MSE **−6.1%**、全局 MSE **−6.1%**；相对 OCP 好约 20% |
| 泛化 | 留出 99 题激活上仍 **−4.1%**（达"在该批重选"上界的 72%） |
| 端到端 | GPQA‑diamond 3 轮 **57.74%**（sd 1.05）；同口径 fixed‑C7.25 为 55.05%、BF16 60.30% |

## 本包已验证到什么程度

在 Qwen3‑30B‑A3B 上跑过的自检（`scripts/check.py` 与一次复现）：

| 检查 | 结果 |
| --- | --- |
| `mx.py` 的 C7.25 / OCP 量化 vs 参考实现 | 三档量级下**逐位一致** |
| `StatsAccumulator` 的 `Ĝ`/`K` vs 按定义直接算 | **完全一致**（G 差 0.0，K 差 0） |
| `choose_binade` vs 两个候选的暴力扫描 | 选中的误差 **= 暴力最优**；**逐块不劣于 fixed‑C7.25** |
| 用本包重跑校准 vs 已部署的 checkpoint | 抽样 6 个 tensor **逐位一致 6/6** |
| 端到端 | 55 条轨迹 / 25.7 万 token → 统计量 16.7 min → 校准 134 s → GPQA 57.74%（3 轮） |

## 目录

```
mrquant_pipeline/
├── mrquant/                 # 库：原语、统计量、决策
│   ├── mx.py                #   MXFP4 C7.25 / OCP 量化（与参考实现逐位一致）
│   ├── stats.py             #   Ĝ / K 累加器 + 存取
│   └── calibrate.py         #   逐块 binade 选择
├── scripts/                 # 五个阶段 + 自检
├── docs/
│   ├── ALGORITHM.md         #   数学推导、为什么存统计量就够、复杂度
│   └── PORTING.md           #   迁移到其他设备：依赖、坑、检查清单
├── examples/                # 轨迹样例、环境变量模板
├── requirements.txt
└── README.md
```

## 文件格式

| 文件 | 内容 |
| --- | --- |
| `prompts.*.json` | `["题干1", "题干2", ...]`（只有文本，无标签） |
| `traces/*.jsonl` | 每行：`prompt_ids`、`out_ids`、`n_prompt`、`n_out`、`content`、`parsed`、可选 `correct`/`gold` —— 见 `examples/trace.example.jsonl` |
| `stats/gram.safetensors` | `{tensor_name: Ĝ [K/32, 32, 32] fp16}` |
| `stats/cross.safetensors` | `{tensor_name: K [K/32, 32, 32] fp16}` |
| `stats/gram.meta.json` | 每 linear 的 `rows_per_linear`、token 数、dtype、定义 |
| `mrquant_manifest.json` | checkpoint 里每个 tensor 的方法（`per_block_binade` / `fixed_c725` / `fallback_c725`）、`floor_frac`、行数 |

注意：`gate` 与 `up` 的输入完全相同，统计量只算一份、按两个 key 各写一次。

## 迁移到别的模型

只需满足两条：

1. HuggingFace 里 MoE 是**融合 expert** 布局（`gate_up_proj [E, 2I, H]`、`down_proj [E, H, I]`，transformers 5.x 的写法）；
   `scripts/03_capture_stats.py` 会按 `model.config` 自动读层数/expert 数/hidden/inter。
2. K（归约轴）是 32 的倍数。

其他模型（不同 expert 布局、`nn.Linear` 版 MoE）需要改 `03_capture_stats.py` 里
`make_forward` 的取行逻辑；量化与决策部分（`mrquant/`）不用动。
