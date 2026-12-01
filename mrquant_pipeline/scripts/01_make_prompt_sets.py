#!/usr/bin/env python3
"""Step 1 — turn a dataset into calibration / hold-out prompt lists.

Inputs (either works):

* ``--predictions``: a jsonl produced by an eval harness (one record per
  question with ``details[*].prompt`` or ``prompt``/``question`` text), e.g. the
  GPQA ``GPQA_diamond.json`` files or a ``predictions/*.jsonl``;
* ``--texts``: a plain ``.json`` list of prompt strings.

Output: two disjoint lists of prompt strings (every other question goes to the
hold-out set) plus a summary json.  Only question *text* is used -- no labels --
so the calibration never sees the answer key.

  python3 scripts/01_make_prompt_sets.py \
      --predictions gpqa_eval/final_*/**/GPQA_diamond.json \
      --out-dir work/prompts
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def _text_from_record(rec: dict) -> str | None:
    for key in ("prompt", "question", "text"):
        v = rec.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, list) and v:
            for item in v:
                if isinstance(item, dict):
                    t = item.get("prompt") or item.get("content")
                    if isinstance(t, str) and t.strip():
                        return t.strip()
    return None


def harvest(paths: list[str], min_chars: int) -> list[str]:
    seen: dict[str, None] = {}
    for pattern in paths:
        for path in sorted(glob.glob(pattern, recursive=True)):
            text = Path(path).read_text()
            # accept a json object (harness results) or a jsonl file
            records: list[dict] = []
            if text.lstrip().startswith("{"):
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    payload = None
                if isinstance(payload, dict) and "details" in payload:
                    records = list(payload["details"].values())
                elif isinstance(payload, dict):
                    records = [payload]
                else:
                    records = payload or []
            else:
                for line in text.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                t = _text_from_record(rec)
                if t and len(t) >= min_chars:
                    seen.setdefault(t, None)
    return list(seen)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="*", default=[], help="glob(s) of harness results json/jsonl")
    ap.add_argument("--texts", default="", help="json file with a list of prompt strings")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--calib-frac", type=float, default=0.5, help="share of prompts kept for calibration")
    args = ap.parse_args()

    prompts: list[str] = []
    if args.texts:
        prompts += [p.strip() for p in json.loads(Path(args.texts).read_text()) if p.strip()]
    if args.predictions:
        prompts += harvest(args.predictions, args.min_chars)
    # de-duplicate, keep order
    seen: dict[str, None] = {}
    for p in prompts:
        seen.setdefault(p, None)
    prompts = list(seen)
    if len(prompts) < 4:
        print(f"error: only {len(prompts)} unique prompts found; need at least 4")
        return 2

    step = max(2, int(round(1 / args.calib_frac)))          # 0.5 -> every other
    calib = prompts[::step]
    hold = [p for p in prompts if p not in set(calib)]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.calib.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1))
    (out / "prompts.holdout.json").write_text(json.dumps(hold, ensure_ascii=False, indent=1))
    summary = {
        "unique_prompts": len(prompts),
        "calib": len(calib),
        "holdout": len(hold),
        "overlap": len(set(calib) & set(hold)),
        "mean_chars": round(sum(map(len, prompts)) / len(prompts), 1),
        "note": "labels are never read; only question text is used",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
