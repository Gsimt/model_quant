"""The MRQuant decision: pick a binade per (output row, 32-wide K group).

For one weight matrix ``W`` [N, K] and the calibration statistics ``G``/``K``
[K/32, 32, 32], every block has two admissible E8M0 exponents

    E_ceil  = ceil (log2(amax / 6))     # never clips
    E_floor = floor(log2(amax / 6))     # one binade finer, clamps at 6

and the choice minimises the activation-weighted product error

    e(E) = tr(D_E D_E^T G_c) + 2 tr(D_E^T W_c K_c),      D_E = Wq_E - W_c

evaluated for the block alone (cross-block terms are negligible: measured
6.11% local vs 6.07% global improvement, i.e. <0.1% difference).
"""

from __future__ import annotations

import torch

from .mx import BLOCK, STOCK_C, candidate_exponents, pow2_from_exponent, quantise_with_exponent


@torch.inference_mode()
def choose_binade(w: torch.Tensor, gram: torch.Tensor, kmat: torch.Tensor | None = None,
                  block: int = BLOCK, device: torch.device | str | None = None,
                  prefer: float = STOCK_C) -> dict:
    """Return the chosen quantised weight plus diagnostics.

    Args:
        w: [N, K] weight (any float dtype), K % block == 0.
        gram: [K/block, 32, 32] second moment of the C7.25-quantised activations.
        kmat: optional [K/block, 32, 32] cross-term statistic (makes it exact).
        prefer: tie-break target -- candidates that evaluate identically are
            replaced by the one closest to this constant (the activation side's
            C7.25 value), which keeps the record interpretable.

    Returns:
        dict with ``y`` (quantised weight, same dtype as ``w``), ``choice``
        [N, nb] int8 (0 = ceil/binade-coarse, 1 = floor/finer), ``floor_frac``
        and ``err_mean``.
    """
    n_out, k = w.shape
    if k % block:
        raise ValueError(f"K={k} is not a multiple of {block}")
    nb = k // block
    if gram.shape[0] != nb:
        raise ValueError(f"G has {gram.shape[0]} blocks, weight has {nb}")
    dev = torch.device(device) if device is not None else w.device

    wb = w.to(device=dev, dtype=torch.float32).reshape(n_out, nb, block)
    # statistics are stored as fp16 to save space; the decision runs in fp32
    g = gram.to(device=dev, dtype=torch.float32)
    kk = kmat.to(device=dev, dtype=torch.float32) if kmat is not None else None

    amax = wb.abs().amax(dim=-1)                     # [N, nb] per row-block
    e_ceil, e_floor = candidate_exponents(amax)
    errs, wqs = [], []
    for e in (e_ceil, e_floor):
        wq = quantise_with_exponent(wb, e).reshape(n_out, nb, block)
        d = (wq - wb).permute(1, 0, 2)               # [nb, N, 32]
        t = torch.bmm(d, g)                          # [nb, N, 32]
        err = (t * d).sum(dim=-1)                    # [nb, N]
        if kk is not None:
            wc = wb.permute(1, 0, 2)                 # [nb, N, 32]
            err = err + 2.0 * (d * torch.bmm(wc, kk)).sum(dim=-1)
        errs.append(err)
        wqs.append(wq)

    err = torch.stack(errs)                          # [2, nb, N]
    choice = err.argmin(dim=0).transpose(0, 1)       # [N, nb]
    # ties (identical evaluation) -> keep the candidate closer to `prefer`
    tau = 1e-12 * err[0].abs().clamp(min=1e-30)
    tie = ((err[0] - err[1]).abs() <= tau).transpose(0, 1)          # [N, nb]
    if bool(tie.any()):
        l2c = torch.log2(pow2_from_exponent(e_ceil).clamp(min=1e-30))   # [N, nb]
        l2f = torch.log2(pow2_from_exponent(e_floor).clamp(min=1e-30))
        prefer_floor = ((l2f - prefer).abs() < (l2c - prefer).abs()).to(choice.dtype)
        choice = torch.where(tie, prefer_floor, choice)

    stacked = torch.stack(wqs)                       # [2, N, nb, 32]
    idx = choice.unsqueeze(-1).unsqueeze(-1)
    chosen = torch.gather(stacked.permute(1, 2, 0, 3), 2,
                          idx.expand(-1, -1, 1, block)).squeeze(2)
    return {
        "y": chosen.reshape(w.shape).to(w.dtype).to("cpu"),
        "choice": choice.to(torch.int8).to("cpu"),
        "floor_frac": float((choice == 1).float().mean().item()),
        "err_mean": float(err.min(dim=0).values.mean().item()),
    }


@torch.inference_mode()
def c725_weight(w: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """The baseline: fixed c = 7.25 for the weight (used for fallbacks)."""
    n_out, k = w.shape
    nb = k // block
    wb = w.to(torch.float32).reshape(n_out, nb, block)
    amax = wb.abs().amax(dim=-1)
    e = torch.ceil(torch.log2(
        torch.where(amax > 0, amax, torch.full_like(amax, 2.0**-126)) / STOCK_C
    )).clamp(-127, 127)
    return quantise_with_exponent(wb, e).reshape(w.shape).to(w.dtype)
