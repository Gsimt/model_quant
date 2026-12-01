#!/usr/bin/env python3
"""Step 4 — build the MRQuant checkpoint from the statistics.

For every MoE linear (``gate``/``up``/``down``) the per-(output row, 32-group)
binade is chosen by :func:`mrquant.choose_binade`; everything else (attention,
embeddings, norms, router, lm_head) is copied through untouched, or quantised at
the fixed C7.25 constant if you ask for it.

Linears without statistics (or with fewer than ``--min-rows`` rows) fall back to
the fixed C7.25 constant, which is what the activation side uses.

  python3 scripts/04_calibrate_weights.py \
      --src /home/models/Qwen3-30B-A3B-nvfp4_to_bf16 \
      --gram work/stats/gram.safetensors --gram-k work/stats/cross.safetensors \
      --dst /home/models/my-mrquant-ckpt --device npu:0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrquant import BLOCK, c725_weight, choose_binade, load_stats  # noqa: E402

import re

PATTERNS = (
    re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.weight$"),
    re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$"),
)
MOE = ("gate", "up", "down")


def kind_of(name: str):
    for pat in PATTERNS:
        m = pat.match(name)
        if m:
            return m.group(1), (m.group(2) if pat is PATTERNS[0] else m.group(3))
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="reference checkpoint to quantise")
    ap.add_argument("--gram", required=True)
    ap.add_argument("--gram-k", default="", help="cross-term statistic (recommended: exact)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--device", default="cpu", help="npu:0 / cuda:0 for speed, cpu otherwise")
    ap.add_argument("--kinds", default="gate,up,down", help="kinds to calibrate per-block")
    ap.add_argument("--fixed-kinds", default="", help="kinds quantised at fixed c=7.25 (e.g. q,k,v,o)")
    ap.add_argument("--min-rows", type=int, default=8)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", type=int, default=3)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    gfile, kfile, meta = load_stats(args.gram, args.gram_k or None)
    rows_meta = meta.get("rows_per_linear", {})
    gkeys = set(gfile.keys())
    print(f"stats: {len(gkeys)} linears, block {meta.get('block', BLOCK)}, "
          f"dtype {meta.get('dtype', '?')}, tokens {meta.get('tokens', '?')}")

    dev = torch.device(args.device)
    if dev.type == "npu":
        import torch_npu  # noqa: F401
        torch.npu.set_device(dev)
    elif dev.type == "cuda":
        torch.cuda.set_device(dev)

    calib = {k.strip() for k in args.kinds.split(",") if k.strip()}
    fixed = {k.strip() for k in args.fixed_kinds.split(",") if k.strip()}
    touched = {n for n in weight_map if kind_of(n) and kind_of(n)[1] in (calib | fixed)}
    print(f"tensors: {len(touched)} (calibrated kinds {sorted(calib)}, fixed c7.25 {sorted(fixed) or '-'})")

    if not args.dry_run:
        dst.mkdir(parents=True, exist_ok=True)
        if any(dst.glob("model-*.safetensors")):
            print(f"error: {dst} already holds shards", file=sys.stderr)
            return 2

    records: dict[str, dict] = {}
    per_kind: dict[str, list[dict]] = defaultdict(list)
    done = calibrated = fallback = 0
    t0 = time.time()
    stop = False

    for shard in sorted(set(weight_map.values())):
        ts = time.time()
        tensors = load_file(str(src / shard), device="cpu")
        for name in list(tensors):
            if name not in touched:
                continue
            w = tensors[name]
            layer, kind = kind_of(name)
            rows = int(rows_meta.get(name, 0))
            if kind in calib and name in gkeys and rows >= args.min_rows:
                kk = kfile.get_tensor(name) if kfile is not None else None
                res = choose_binade(w, gfile.get_tensor(name), kk, args.block, dev)
                tensors[name] = res["y"]
                records[name] = {"kind": kind, "layer": int(layer), "rows": rows,
                                 "floor_frac": res["floor_frac"], "err_mean": res["err_mean"],
                                 "method": "per_block_binade"}
                per_kind[kind].append(records[name])
                calibrated += 1
            elif kind in fixed:
                tensors[name] = c725_weight(w, args.block)
                records[name] = {"kind": kind, "layer": int(layer), "method": "fixed_c725"}
            else:
                tensors[name] = c725_weight(w, args.block)
                records[name] = {"kind": kind, "layer": int(layer), "rows": rows,
                                 "method": "fallback_c725"}
                if kind in calib:
                    fallback += 1
            done += 1
            if args.limit and done >= args.limit:
                stop = True
                break
        if dev.type == "npu":
            torch.npu.synchronize()
        if not args.dry_run:
            save_file(tensors, str(dst / shard))
        del tensors
        print(f"  {shard}: done={done} ({calibrated} chosen) {time.time() - ts:.1f}s", flush=True)
        if stop:
            break

    print("\nper kind:")
    stats = {}
    for kind in MOE:
        rows_ = per_kind.get(kind, [])
        if not rows_:
            continue
        n = len(rows_)
        stats[kind] = {
            "n": n,
            "floor_frac_mean": sum(r["floor_frac"] for r in rows_) / n,
            "err_mean": sum(r["err_mean"] for r in rows_) / n,
        }
        print(f"  {kind:5s} n={n:5d}  floor-chosen {100 * stats[kind]['floor_frac_mean']:5.1f}%")

    manifest = {
        "source": str(src),
        "stats": str(args.gram),
        "stats_k": str(args.gram_k) if args.gram_k else None,
        "stats_meta": {k: v for k, v in meta.items() if k != "rows_per_linear"},
        "destination": str(dst),
        "scheme": ("MXFP4 weights, per (output row, 32-group) choice between "
                   "ceil/floor of log2(amax/6) minimising the activation-weighted "
                   "product error; activations stay C7.25 at runtime"),
        "calibrated_kinds": sorted(calib),
        "fixed_kinds": sorted(fixed),
        "min_rows": args.min_rows,
        "counts": {"processed": done, "calibrated": calibrated, "fallback_c725": fallback},
        "stats_summary": stats,
        "per_tensor": records,
        "dry_run": args.dry_run,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if not args.dry_run:
        (dst / "mrquant_manifest.json").write_text(json.dumps(manifest, indent=2))
        for p in sorted(src.iterdir()):
            if p.is_file() and not p.name.endswith(".safetensors"):
                shutil.copy2(p, dst / p.name)
        print(f"\nmanifest + config files -> {dst}")
        if args.verify:
            checks = sorted(touched)[:: max(1, len(touched) // args.verify)][: args.verify]
            for name in checks:
                with safe_open(str(dst / weight_map[name]), framework="pt") as f:
                    got = f.get_tensor(name)
                with safe_open(str(src / weight_map[name]), framework="pt") as f:
                    orig = f.get_tensor(name)
                kk = kfile.get_tensor(name) if (kfile is not None and name in gkeys) else None
                if name not in gkeys:
                    want = c725_weight(orig, args.block)
                else:
                    want = choose_binade(orig, gfile.get_tensor(name), kk, args.block, dev)["y"]
                same = torch.equal(got, want)
                print(f"  verify {name}: bitwise_equal={same}")
                if not same:
                    return 3
    print(f"\ntotal {time.time() - t0:.0f}s, {done} tensors "
          f"({calibrated} calibrated, {fallback} fallback)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
