"""MRQuant: activation-aware per-block binade selection for MXFP4 weights."""

from .mx import (  # noqa: F401
    BLOCK,
    FP4_MAX,
    STOCK_C,
    candidate_exponents,
    e8m0_scale_cx,
    e8m0_scale_ocp,
    qdq,
    qdq_c725,
    qdq_ocp,
    quantise_with_exponent,
    round_e2m1_c725,
    round_e2m1_ocp,
)
from .calibrate import choose_binade, c725_weight  # noqa: F401
from .stats import KINDS, StatsAccumulator, load_stats, save_stats  # noqa: F401

__all__ = [
    "BLOCK", "FP4_MAX", "STOCK_C", "KINDS",
    "candidate_exponents", "e8m0_scale_cx", "e8m0_scale_ocp",
    "qdq", "qdq_c725", "qdq_ocp", "quantise_with_exponent",
    "round_e2m1_c725", "round_e2m1_ocp",
    "choose_binade", "c725_weight",
    "StatsAccumulator", "load_stats", "save_stats",
]
