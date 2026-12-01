#!/usr/bin/env python3
"""Step 5 (optional) — keep attention at its original NVFP4 weights.

MRQuant only touches the routed experts.  If the source checkpoint is the
dequantised NVFP4 model (the usual case), attention should stay exactly as it
came: NVFP4 weights, NVFP4 activations at runtime.  Running step 4 with
``--fixed-kinds ""`` already leaves attention untouched, so this script is only
needed when the MoE checkpoint was produced with attention re-quantised and you
want to restore the originals -- it copies the attention tensors back.

  python3 scripts/05_build_mixed_ckpt.py \
      --src /home/models/Qwen3-30B-A3B-nvfp4_to_bf16 \
      --moe /home/models/my-mrquant-ckpt \
      --dst /home/models/my-mrquant-mixed-ckpt
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

from safetensors.torch import load_file, save_file

ATTN = re.compile(r"\.self_attn\.(q|k|v|o)_proj\.weight$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="checkpoint that owns the attention weights")
    ap.add_argument("--moe", required=True, help="MRQuant checkpoint (MoE tensors)")
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    src, moe, dst = Path(args.src), Path(args.moe), Path(args.dst)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    attn = {n for n in weight_map if ATTN.search(n)}
    print(f"attention tensors taken from {src.name}: {len(attn)}")
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.glob("model-*.safetensors")):
        print(f"error: {dst} already holds shards", file=sys.stderr)
        return 2

    t0 = time.time()
    total = 0
    for shard in sorted(set(weight_map.values())):
        ts = time.time()
        tensors = load_file(str(moe / shard), device="cpu")
        here = [n for n in tensors if n in attn]
        if here:
            orig = load_file(str(src / shard), device="cpu")
            for n in here:
                tensors[n] = orig[n]
            del orig
        save_file(tensors, str(dst / shard))
        total += len(tensors)
        print(f"  {shard}: {len(tensors)} tensors ({len(here)} restored) {time.time() - ts:.1f}s",
              flush=True)
        del tensors

    for p in sorted(src.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, dst / p.name)
    for p in sorted(moe.iterdir()):
        if p.is_file() and p.name.endswith(".json") and not (dst / p.name).exists():
            shutil.copy2(p, dst / p.name)
    manifest = {
        "attention_from": str(src),
        "moe_from": str(moe),
        "destination": str(dst),
        "scheme": "MoE = MRQuant per-block binade choice, attention = unchanged (NVFP4)",
        "attention_tensors": len(attn),
        "tensors_written": total,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (dst / "mrquant_mixed_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n{total} tensors written in {time.time() - t0:.1f}s -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
