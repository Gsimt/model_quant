# 迁移到其他设备

## 1. 依赖

| 组件 | 要求 | 说明 |
| --- | --- | --- |
| Python | 3.10+ | 3.12 实测 |
| torch | 2.x | CPU / CUDA / Ascend(`torch_npu`) 都行；`--device` 只是把张量搬过去 |
| transformers | **≥ 5.0** | 5.x 才有融合 expert 的 `Qwen3MoeExperts`（`gate_up_proj [E,2I,H]` / `down_proj [E,H,I]`）。4.x 是 `nn.Linear` 版，需要改 `03_capture_stats.py` 的取行逻辑 |
| safetensors | 任意较新版本 | 权重与统计量都用它 |
| requests | 2.x | 只在 `02_gen_traces.py` 用 |

```bash
pip install -r requirements.txt
```

## 2. 必须改的路径

都在命令行参数里，不用改代码：

| 参数 | 指向 |
| --- | --- |
| `--model`（步骤 3） | **未量化**的参考 checkpoint（bf16）。校准激活必须来自它，不能用量化后的 |
| `--src`（步骤 4/5） | 同上（决定除 MoE 外其他张量保持什么值） |
| `--dst` | 输出 checkpoint，**每个约 57 GB**（Qwen3‑30B‑A3B 按 bf16 落盘），留足磁盘 |
| `--device` | `cpu` / `cuda:0` / `npu:0`；决策阶段用加速器能快 40×（CPU 上全量约 100 分钟，NPU 134 s） |

`examples/pipeline.env.example` 是一份可直接 `source` 的变量模板。

## 3. 五个坑（都踩过）

### 3.1 服务必须返回 token id

`02_gen_traces.py` 依赖请求体里的 `return_token_ids: true`，响应中要有
`prompt_token_ids`（服务端真正 tokenize 的结果，**含 chat template**）和
`choices[0].token_ids`。vLLM ≥ 0.9 与 vLLM‑Ascend 0.30 支持；不支持时脚本会直接报错，
**不要**退回"自己 tokenize 文本"——模板/版本一漂移，校准和评测的 token 就不一致了。

### 3.2 expert 的 forward 是**实例属性**

transformers 5.x 在加载时把 `forward` 绑成实例属性（`functools.partial`），
`nn.Module.__call__` 先查实例属性 —— **patch 类方法不会生效**（第一次跑就是 0 条记录）。
`03_capture_stats.py` 是逐个 `module.forward = ...` 替换的，注意保持。

### 3.3 采集阶段不要"算两遍"

旧写法是"自己重算一遍 block 输出、再调原 forward"，模型计算翻倍（69 tok/s）。
现在直接用自己的实现当 block 输出（与原始实现逐层相对误差 ~2e-3，只有 `index_add_`
累加顺序差异，argmax 完全一致），并把量化/累加提到层级别（256 tok/s）。

如果要严格逐位复现原始 forward，可以改回"调用 `orig` + 只记录"，代价是 ~2× 时间；
对校准统计量的影响在 1e‑3 量级，远小于 MXFP4 量化效应（~5%）。

### 3.4 长轨迹的显存

单条轨迹可达 1.7 万 token。`--max-tokens` 可以截断；批处理需要 padding + attention mask
并把 pad 位置从统计里剔除（本包为了正确性一次只跑一条，靠 `device_map` 分摊权重）。
若显存吃紧：`--max-tokens 4096`、`--max-memory "40GiB,40GiB"`。

### 3.5 共享机器的外部干扰

实测环境里容器被外部 `SIGKILL` 两次（`exit=137`，非 OOM）、checkpoint 被清理过一次。
建议：跑之前 `df -h`、`npu-smi info`（或 `nvidia-smi`）确认余量；把中间产物（stats 3.7 G）
放在自己目录下并随时备份 `*.meta.json` 与 manifest。

### 3.6 `torch_npu` 半装状态会导致 import torch 就失败

某些机器上 `import torch` 会尝试自动加载 `torch_npu` 并因为缺 `libhccl.so` 报错，
现象是"任何脚本一启动就崩"。这些机器上加一个环境变量即可：

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0    # 只用 CPU / CUDA 时；要用 NPU 时别设
```

## 4. 检查清单（新设备上逐条过）

```bash
# 1) 原语与参考实现逐位一致 + 统计量等于定义 + 决策等于暴力最优
python3 scripts/check.py --reference <path>/qwen3_a4_qdq/qdq.py \
    --stats work/stats/gram.safetensors --stats-k work/stats/cross.safetensors
#    期望：primitives 全部 bitwise_equal=True，stats True，decision True，RESULT: OK

# 2) 1 条轨迹的端到端冒烟（几十秒）
python3 scripts/03_capture_stats.py --model <bf16> \
    --traces examples/trace.example.jsonl \
    --out-gram /tmp/g.safetensors --out-k /tmp/k.safetensors \
    --max-traces 1
#    期望：打印 equivalence check（logits rel 百分之几 = bf16 累加顺序放大，正常）
#         以及 rows/linear >= 1、两个 safetensors 生成

# 3) 单 tensor 决策与 C7.25 对比（应永不更差）
python3 scripts/check.py --stats /tmp/g.safetensors --stats-k /tmp/k.safetensors
```

## 5. 与运行时的关系

* 权重：本包输出 **bf16 存储的仿真 W4**（量化后再反量化），用于精度评测；
  如需真正 4bit 打包 + E8M0 scale 存储，需要额外的打包步骤（本包不含）。
* 激活：运行时仍用 **C7.25**（block 32、`c = 7.25`）；本包所有统计量都用同一个量化器计算，
  所以"校准看到的激活"与"kernel 看到的激活"一致。
* attention：MRQuant 只改 routed experts。若源 checkpoint 是 NVFP4 反量化而来，
  attention 应保持原值（`04_calibrate_weights.py --fixed-kinds ""` 即不动它；
  或用 `05_build_mixed_ckpt.py` 把被改过的 attention 还原）。
