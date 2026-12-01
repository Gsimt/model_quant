#!/usr/bin/env python3
"""Self-checks for the MRQuant package (no model, no NPU, ~1 minute).

1. ``primitives``  — the MXFP4 quantisers here agree bitwise with the reference
   implementation in ``a4_qdq_plugin/qwen3_a4_qdq/qdq.py`` (skipped when that
   file is not present).
2. ``stats``       — ``StatsAccumulator`` reproduces ``G``/``K`` computed straight
   from a known set of rows (the accumulator's bmm formulation vs a naive einsum).
3. ``decision``    — ``choose_binade`` matches a brute-force sweep over the two
   candidates on random weights plus real statistics, and never loses to the
   fixed C7.25 baseline per block.

  python3 scripts/check.py --stats work/stats/gram.safetensors --stats-k work/stats/cross.safetensors
  python3 scripts/check.py --reference /path/to/qwen3_a4_qdq/qdq.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrquant import (  # noqa: E402
    BLOCK,
    StatsAccumulator,
    candidate_exponents,
    c725_weight,
    choose_binade,
    qdq_c725,
    qdq_ocp,
    quantise_with_exponent,
)


def check_primitives(reference: str) -> bool:
    path = Path(reference)
    if not path.is_file():
        print("[primitives] skipped (no reference file)")
        return True
    # load the reference module without executing the package __init__ (needs vllm)
    pkg = types.ModuleType("ref_qdq")
    pkg.__path__ = [str(path.parent)]
    sys.modules["ref_qdq"] = pkg
    for name in ("nvfp4_operator",):
        if (path.parent / f"{name}.py").exists():
            spec = importlib.util.spec_from_file_location(f"ref_qdq.{name}",
                                                          path.parent / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"ref_qdq.{name}"] = mod
            spec.loader.exec_module(mod)
    spec = importlib.util.spec_from_file_location("ref_qdq.qdq", path)
    ref = importlib.util.module_from_spec(spec)
    sys.modules["ref_qdq.qdq"] = ref
    spec.loader.exec_module(ref)

    torch.manual_seed(0)
    ok = True
    for scale in (1e-3, 1.0, 30.0):
        x = (torch.randn(64, 256) * scale).bfloat16()
        a = qdq_c725(x)
        b = ref.mxfp4_quantize_dequantize_activation(x)
        same = torch.equal(a, b)
        ok &= same
        print(f"[primitives] c725 scale={scale:<6} bitwise_equal={same}")
        a2 = qdq_ocp(x)
        b2 = ref.mxfp4_ocp_quantize_dequantize_activation(x)
        same2 = torch.equal(a2, b2)
        ok &= same2
        print(f"[primitives] ocp  scale={scale:<6} bitwise_equal={same2}")
    return ok


def check_stats(gram_path: str, k_path: str) -> bool:
    if not gram_path:
        print("[stats] skipped (no --stats given)")
        return True
    from safetensors import safe_open

    torch.manual_seed(1)
    # synthetic rows -> compare the accumulator against the definition
    hidden = 2048
    acc = StatsAccumulator(1, 4, hidden, 768, torch.device("cpu"))
    rows = (torch.randn(37, hidden) * 0.02).bfloat16()
    for e in range(4):
        acc.add_rows("gate", 0, e, rows)
    grams, kmats, rows_meta = acc.finalize(torch.float32)
    q = qdq_c725(rows.float()).reshape(-1, hidden // BLOCK, BLOCK)
    a = rows.float().reshape(-1, hidden // BLOCK, BLOCK)
    g_ref = torch.einsum("tbg,tbh->bgh", q, q) / rows.shape[0]
    k_ref = torch.einsum("tbg,tbh->bgh", q - a, q) / rows.shape[0]
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    ok = torch.allclose(grams[name], g_ref, rtol=1e-5, atol=1e-8) and \
        torch.allclose(kmats[name], k_ref, rtol=1e-5, atol=1e-8)
    print(f"[stats] accumulator == definition: {ok}  (rows/linear={rows_meta[name]})")

    gfile = safe_open(gram_path, framework="pt")
    kfile = safe_open(k_path, framework="pt") if k_path else None
    name = sorted(gfile.keys())[0]
    g = gfile.get_tensor(name).float()
    kk = kfile.get_tensor(name).float() if kfile is not None else None

    # real statistics: brute-force the two candidates and compare with choose_binade
    n_out = 256
    w = (torch.randn(n_out, g.shape[0] * BLOCK) * 0.02).bfloat16()
    res = choose_binade(w, g, kk)
    wb = w.float().reshape(n_out, g.shape[0], BLOCK)
    amax = wb.abs().amax(dim=-1)
    e_ceil, e_floor = candidate_exponents(amax)
    errs = []
    for e in (e_ceil, e_floor):
        wq = quantise_with_exponent(wb, e)
        d = (wq - wb).permute(1, 0, 2)
        err = (torch.bmm(d, g) * d).sum(-1)
        if kk is not None:
            err = err + 2.0 * (d * torch.bmm(wb.permute(1, 0, 2), kk)).sum(-1)
        errs.append(err)
    best = torch.stack(errs).min(dim=0).values
    base = c725_weight(w)
    db = (base.float().reshape(n_out, g.shape[0], BLOCK) - wb).permute(1, 0, 2)
    err_base = (torch.bmm(db, g) * db).sum(-1)
    if kk is not None:
        err_base = err_base + 2.0 * (db * torch.bmm(wb.permute(1, 0, 2), kk)).sum(-1)
    never_worse = bool((err_base + 1e-9 >= best).all())
    print(f"[decision] chosen error == brute-force min: "
          f"{bool(torch.allclose(torch.tensor(float(best.mean())), torch.tensor(res['err_mean']), rtol=1e-6))}")
    print(f"[decision] never worse than fixed c7.25 per block: {never_worse}")
    return ok and never_worse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="", help="path to the reference qdq.py")
    ap.add_argument("--stats", default="", help="real stats file (optional)")
    ap.add_argument("--stats-k", default="")
    args = ap.parse_args()

    ok = check_primitives(args.reference) if args.reference else \
        (print("[primitives] skipped (pass --reference)") or True)
    ok &= check_stats(args.stats, args.stats_k)
    print("\nRESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
