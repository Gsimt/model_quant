"""Second-moment statistics that MRQuant's per-block decision needs.

For a linear whose calibration rows are ``a`` (T x K) and ``ahat = C7.25(a)``:

    G_c = (1/T) sum_t ahat[t,c] ahat[t,c]^T          (T x 32 -> 32 x 32)
    K_c = (1/T) sum_t (ahat[t,c] - a[t,c]) ahat[t,c]^T

``G`` is the weight-error term, ``K`` the activation-error cross term; together
they make the per-block objective exact:

    e(E) = tr(D_E D_E^T G_c) + 2 tr(D_E^T W_c K_c) + const,   D_E = Wq_E - W

Storing ``G`` + ``K`` (2 x 32 x 32 floats per group) replaces the raw rows
(128 x K bf16) and is the only thing the calibration ever reads.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .mx import BLOCK, qdq_c725

# gate and up share their input rows, so one statistic serves both tensors
KINDS = ("gate", "down")


class StatsAccumulator:
    """Accumulate ``G`` (and ``K``) for every (layer, expert) on a device."""

    def __init__(self, n_layers: int, n_experts: int, hidden: int, inter: int,
                 device: torch.device, kinds: tuple[str, ...] = KINDS):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.device = torch.device(device)
        self.kinds = kinds
        self.nb = {"gate": hidden // BLOCK, "up": hidden // BLOCK, "down": inter // BLOCK}
        n = n_layers * n_experts
        # one tensor per kind, stacked along the row axis: [G ; K] (each 32 x 32)
        self.acc = {
            k: torch.zeros((n, self.nb[k], 2 * BLOCK, BLOCK), dtype=torch.float32,
                           device=self.device)
            for k in kinds
        }
        self.counts = {k: torch.zeros(n, dtype=torch.int64, device=self.device) for k in kinds}

    @torch.inference_mode()
    def add_rows(self, kind: str, layer: int, expert: int, rows: torch.Tensor,
                 rows_q: torch.Tensor | None = None) -> None:
        """Add one expert's rows (``rows`` [n, K] bf16/fp32; ``rows_q`` optional cached C7.25)."""
        n = rows.shape[0]
        if n == 0:
            return
        a = rows.to(torch.float32)
        q = qdq_c725(a) if rows_q is None else rows_q
        nb = self.nb[kind]
        ab = a.reshape(n, nb, BLOCK).permute(1, 0, 2)          # [nb, n, 32]
        qb = q.reshape(n, nb, BLOCK).permute(1, 0, 2)
        # [G ; K] = [ahat^T ahat ; (ahat-a)^T ahat]  -> stack the left factors, one bmm
        left = torch.cat([qb.transpose(1, 2), (qb - ab).transpose(1, 2)], dim=1)  # [nb, 64, n]
        flat = layer * self.n_experts + expert
        self.acc[kind][flat] += torch.bmm(left, qb)                               # [nb, 64, 32]
        self.counts[kind][flat] += n

    @torch.inference_mode()
    def finalize(self, dtype: torch.dtype = torch.float16):
        """-> (grams, kmats, rows_per_linear) as CPU tensors keyed by tensor name."""
        grams: dict[str, torch.Tensor] = {}
        kmats: dict[str, torch.Tensor] = {}
        rows_meta: dict[str, int] = {}
        for kind in self.kinds:
            both = self.acc[kind].to("cpu")
            g, k = both[..., :BLOCK, :], both[..., BLOCK:, :]
            cnt = self.counts[kind].to("cpu")
            names = ("gate", "up") if kind == "gate" else ("down",)
            for flat in range(self.n_layers * self.n_experts):
                c = int(cnt[flat])
                if c == 0:
                    continue
                layer, expert = divmod(flat, self.n_experts)
                for name_kind in names:
                    name = f"model.layers.{layer}.mlp.experts.{expert}.{name_kind}_proj.weight"
                    grams[name] = (g[flat] / c).to(dtype)
                    kmats[name] = (k[flat] / c).to(dtype)
                    rows_meta[name] = c
        return grams, kmats, rows_meta


def save_stats(gram_path: str | Path, k_path: str | Path, grams: dict, kmats: dict,
               rows_meta: dict, meta: dict) -> None:
    from safetensors.torch import save_file

    gram_path, k_path = Path(gram_path), Path(k_path)
    gram_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(grams, str(gram_path))
    save_file(kmats, str(k_path))
    payload = dict(meta)
    payload["rows_per_linear"] = rows_meta
    payload["linears"] = len(grams)
    gram_path.with_suffix(".meta.json").write_text(json.dumps(payload, indent=1))


def load_stats(gram_path: str | Path, k_path: str | Path | None = None):
    """-> (gram_handle, k_handle, meta) with random access by tensor name."""
    from safetensors import safe_open

    gram_path = Path(gram_path)
    g = safe_open(str(gram_path), framework="pt")
    k = safe_open(str(k_path), framework="pt") if k_path else None
    meta_path = gram_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return g, k, meta
