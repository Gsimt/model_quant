#!/usr/bin/env python3
"""Step 3 — accumulate the MRQuant statistics from self-traces (no row dump).

The model runs the *original* BF16 checkpoint in HuggingFace transformers, with
every ``Qwen3MoeExperts`` forward replaced by a faithful copy that also
accumulates, per (layer, expert, 32-group),

    G = (1/T) sum_t ahat ahat^T          (weight-error term)
    K = (1/T) sum_t (ahat - a) ahat^T    (activation-error cross term)

``gate`` and ``up`` share their input rows, so one statistic serves both; ``down``
uses ``silu(gate) * up``.  Nothing but the 32x32 blocks is stored.

Speed notes (measured: ~256 tok/s vs ~69 tok/s for the naive row-dump wrapper):

* the block output is produced here instead of calling the original forward and
  recomputing on top (one pass, not two);
* the hidden-state activation is quantised once per layer, not once per expert;
* ``G`` and ``K`` come out of a single ``bmm`` (``X^T [X | X-A]``);
* accumulators stay on the device and only the final blocks are copied back.

  python3 scripts/03_capture_stats.py \
      --model /home/models/Qwen3-30B-A3B-nvfp4_to_bf16 \
      --traces work/traces/calib.raw.jsonl \
      --out-gram work/stats/gram.safetensors --out-k work/stats/cross.safetensors
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrquant import BLOCK, StatsAccumulator, qdq_c725, save_stats  # noqa: E402


def load_traces(path: str, max_traces: int, max_tokens: int) -> list[torch.Tensor]:
    seqs = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            ids = list(rec["prompt_ids"]) + list(rec["out_ids"])
            if max_tokens:
                ids = ids[:max_tokens]
            seqs.append(torch.tensor(ids, dtype=torch.long))
            if max_traces and len(seqs) >= max_traces:
                break
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint (the unquantised reference)")
    ap.add_argument("--traces", required=True, help="jsonl from step 2")
    ap.add_argument("--out-gram", required=True)
    ap.add_argument("--out-k", required=True)
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--max-traces", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate each trajectory")
    ap.add_argument("--max-memory", default="55GiB,55GiB", help="per-device budgets for device_map=auto")
    ap.add_argument("--device-map", default="auto", help="auto (needs >=2 devices) or cpu")
    ap.add_argument("--no-equivalence-check", action="store_true")
    args = ap.parse_args()

    seqs = load_traces(args.traces, args.max_traces, args.max_tokens)
    total = sum(s.numel() for s in seqs)
    print(f"traces: {len(seqs)}, tokens: {total}", flush=True)
    if not seqs:
        print("error: no traces loaded")
        return 2

    if args.device_map == "cpu":
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    else:
        budgets = [b.strip() for b in args.max_memory.split(",") if b.strip()]
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto",
            max_memory={i: b for i, b in enumerate(budgets)})
    model.eval()
    device = next(model.parameters()).device
    cfg = model.config
    n_layers = len(model.model.layers)
    n_experts = int(cfg.num_experts)
    hidden = int(cfg.hidden_size)
    inter = int(cfg.moe_intermediate_size)
    print(f"model on {device}: {n_layers} layers, {n_experts} experts, "
          f"hidden {hidden}, inter {inter}", flush=True)

    acc = StatsAccumulator(n_layers, n_experts, hidden, inter, device)

    def make_forward(module, layer: int):
        nl = module.num_experts

        def forward(hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            expert_mask = F.one_hot(top_k_index, num_classes=nl).permute(2, 1, 0)
            hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            # gate/up rows are the hidden states: quantise once, gather per expert
            xq = qdq_c725(hidden_states.to(torch.float32))
            for expert_idx in hit:
                e = int(expert_idx[0])
                if e == nl:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hidden_states[token_idx]
                acc.add_rows("gate", layer, e, cur, xq[token_idx])
                gate, up = F.linear(cur, module.gate_up_proj[e]).chunk(2, dim=-1)
                act = module.act_fn(gate) * up
                acc.add_rows("down", layer, e, act)
                part = F.linear(act, module.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
                out.index_add_(0, token_idx, part.to(out.dtype))
            return out

        return forward

    originals = {}
    for i, layer in enumerate(model.model.layers):
        module = layer.mlp.experts
        originals[i] = module.forward
        module.forward = make_forward(module, i)
    print("expert forwards replaced (single pass)", flush=True)

    if not args.no_equivalence_check:
        probe = seqs[0][:24].unsqueeze(0).to(device)
        with torch.inference_mode():
            ours = model(probe, use_cache=False).logits.float()
        for i, layer in enumerate(model.model.layers):
            layer.mlp.experts.forward = originals[i]
        with torch.inference_mode():
            ref = model(probe, use_cache=False).logits.float()
        for i, layer in enumerate(model.model.layers):
            layer.mlp.experts.forward = make_forward(layer.mlp.experts, i)
        rel = (ours - ref).abs().max().item() / (ref.abs().max().item() or 1.0)
        print(f"equivalence check: logits rel {rel:.2e} "
              f"({'ok' if rel < 1e-1 else 'CHECK'}; a few % is bf16 accumulation order "
              f"amplified over {n_layers} layers)", flush=True)

    t0 = time.time()
    n_done = 0
    with torch.inference_mode():
        for i, ids in enumerate(seqs):
            model(ids.unsqueeze(0).to(device), use_cache=False)
            n_done += ids.numel()
            if (i + 1) % 5 == 0 or i == len(seqs) - 1:
                dt = time.time() - t0
                print(f"  {i + 1}/{len(seqs)} traces, {n_done} tokens, {dt:.1f}s "
                      f"({n_done / dt:.1f} tok/s)", flush=True)
    if device.type == "npu":
        torch.npu.synchronize()

    dtype = torch.float32 if args.dtype == "float32" else torch.float16
    grams, kmats, rows_meta = acc.finalize(dtype)
    save_stats(args.out_gram, args.out_k, grams, kmats, rows_meta, {
        "model": args.model,
        "traces": args.traces,
        "n_traces": len(seqs),
        "tokens": total,
        "block": BLOCK,
        "dtype": args.dtype,
        "quantized_activations": True,
        "definition": "G=(1/T)sum ahat ahat^T, K=(1/T)sum (ahat-a) ahat^T over every trace token",
    })
    rows = sorted(rows_meta.values())
    print(f"\nwritten {args.out_gram} + {args.out_k} ({len(grams)} linears)")
    if rows:
        print(f"rows/linear: min {rows[0]} median {rows[len(rows) // 2]} max {rows[-1]} "
              f"total {sum(rows):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
