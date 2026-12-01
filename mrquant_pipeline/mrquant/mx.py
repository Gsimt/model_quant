"""MXFP4 primitives used by MRQuant.

Two 4-bit microscaling quantisers, both with 32 element blocks along the last
(reduction) axis and one E8M0 scale per block:

``c725``  scale = 2 ** ceil(log2(amax / c)) with c = 7.25 (the stock constant),
          E2M1 rounding with ``floor(|v| / 2**e * 2 + 0.5) / 2 * 2**e`` and a
          clamp at 6.  This is the quantiser the vLLM-Ascend plugin applies to
          activations at runtime, so reproducing it here makes the calibration
          see exactly what the kernel sees.

``ocp``   scale = 2 ** (floor(log2(amax)) - 2), E2M1 rounding with vLLM's
          reference thresholds, clamp at 6.  Kept for the OCP baseline.

Everything is elementwise + a per-block scale, so the functions accept any
leading dimensions as long as ``x.shape[-1] % 32 == 0``.

The arithmetic below is a verbatim port of ``a4_qdq_plugin/qwen3_a4_qdq/qdq.py``
(``_e8m0_shared_scale_cx`` / ``_e8m0_ocp_scale`` / ``_cast_to_fp4`` /
``_pow2_from_exponent`` / ``_mxfp4_c725_core``); ``scripts/check.py`` verifies
bitwise equality against that reference when it is available.
"""

from __future__ import annotations

import torch

BLOCK = 32
FP4_MAX = 6.0
STOCK_C = 7.25


# --------------------------------------------------------------------- scales
def pow2_from_exponent(exponent: torch.Tensor) -> torch.Tensor:
    """Exact powers of two from integer exponents (an E8M0 value)."""
    bits = ((exponent.to(torch.int32) + 127) << 23).to(torch.int32)
    return bits.view(torch.float32)


def e8m0_scale_cx(vec_max: torch.Tensor, cx: float) -> torch.Tensor:
    """``2 ** ceil(log2(amax / cx))``; 1.0 for an all-zero block."""
    fp32_min_normal = 2.0**-126
    m = torch.where(vec_max > 0, vec_max, torch.full_like(vec_max, fp32_min_normal))
    exponent = torch.ceil(torch.log2(m / cx)).clamp(-127, 127)
    scale = pow2_from_exponent(exponent)
    return torch.where(vec_max > 0, scale, torch.ones_like(scale))


def e8m0_scale_ocp(vec_max: torch.Tensor) -> torch.Tensor:
    """``2 ** (floor(log2(amax)) - 2)``; 1.0 for an all-zero block."""
    fp32_min_normal = 2.0**-126
    m = torch.where(vec_max > 0, vec_max, torch.full_like(vec_max, fp32_min_normal))
    bits = m.to(torch.float32).view(torch.int32)
    exponent = (((bits >> 23) & 0xFF) - 127).clamp(-124, 125)
    scale = pow2_from_exponent(exponent - 2)
    return torch.where(vec_max > 0, scale, torch.ones_like(scale))


# ------------------------------------------------------------------- rounding
def round_e2m1_ocp(values: torch.Tensor) -> torch.Tensor:
    """E2M1 with vLLM's reference thresholds (OCP baselines)."""
    sign = torch.sign(values)
    a = values.abs()
    r = torch.zeros_like(a)
    r = torch.where((a > 0.25) & (a < 0.75), 0.5, r)
    r = torch.where((a >= 0.75) & (a <= 1.25), 1.0, r)
    r = torch.where((a > 1.25) & (a < 1.75), 1.5, r)
    r = torch.where((a >= 1.75) & (a <= 2.5), 2.0, r)
    r = torch.where((a > 2.5) & (a < 3.5), 3.0, r)
    r = torch.where((a >= 3.5) & (a <= 5.0), 4.0, r)
    r = torch.where(a > 5.0, torch.full_like(a, FP4_MAX), r)
    return r * sign


def round_e2m1_c725(values: torch.Tensor) -> torch.Tensor:
    """E2M1 by private exponent + round-half-away-from-zero, clamp 6 (C7.25)."""
    sign = torch.sign(values)
    a = values.abs()
    zero = (a == 0).to(a.dtype)
    pe = torch.floor(torch.log2(a + zero)).clamp(min=0.0)
    p2 = 2.0**pe
    t = torch.floor(a / p2 * 2.0 + 0.5) / 2.0 * p2
    return t.clamp(max=FP4_MAX) * sign


# ----------------------------------------------------------------------- QDQ
def qdq(x: torch.Tensor, rule: str = "c725", c: float = STOCK_C) -> torch.Tensor:
    """Quantise-dequantise ``x`` along its last axis (block 32).

    Returns a tensor with the same shape/dtype as the input: the simulated W4A4
    value, i.e. ``round_to_e2m1(x / scale) * scale``.
    """
    if x.numel() == 0:
        return x
    k = x.shape[-1]
    if k % BLOCK:
        raise ValueError(f"last dim {k} is not a multiple of {BLOCK}")
    original = x.dtype
    xf = x.to(torch.float32)
    xb = xf.reshape(-1, k // BLOCK, BLOCK)
    amax = xb.abs().amax(dim=-1)
    if rule == "ocp":
        s = e8m0_scale_ocp(amax)
        q = round_e2m1_ocp(xb / s.unsqueeze(-1))
    elif rule == "c725":
        s = e8m0_scale_cx(amax, c)
        q = round_e2m1_c725(xb / s.unsqueeze(-1))
    else:
        raise ValueError(f"unknown rule {rule!r}; expected 'c725' or 'ocp'")
    y = (q * s.unsqueeze(-1)).reshape(x.shape)
    return y.to(original)


def qdq_c725(x: torch.Tensor, c: float = STOCK_C) -> torch.Tensor:
    return qdq(x, "c725", c)


def qdq_ocp(x: torch.Tensor) -> torch.Tensor:
    return qdq(x, "ocp")


# --------------------------------------------------- weight quantisation by group
def candidate_exponents(amax: torch.Tensor, base: float = 6.0) -> tuple[torch.Tensor, torch.Tensor]:
    """The two admissible E8M0 exponents for a block with maximum ``amax``.

    ``ceil`` never clips (block max lands in ``(3.6, 6]`` after scaling), the
    ``floor`` one is a binade finer and relies on the clamp at 6 for the top of
    the binade.  Together they are exactly the pair C7.25's constant switches
    between, since ``log2(7.25/6) = 0.273``.
    """
    fp32_min_normal = 2.0**-126
    safe = torch.where(amax > 0, amax, torch.full_like(amax, fp32_min_normal))
    ratio = safe / base
    e_ceil = torch.ceil(torch.log2(ratio)).clamp(-127, 127)
    e_floor = torch.floor(torch.log2(ratio)).clamp(-127, 127)
    return e_ceil, e_floor


def quantise_with_exponent(wb: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """Quantise ``wb`` [... , 32] with a per-block ``exponent`` [...]; E2M1 C7.25 values."""
    scale = pow2_from_exponent(exponent)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    s = scale.unsqueeze(-1)
    return round_e2m1_c725(wb / s) * s
