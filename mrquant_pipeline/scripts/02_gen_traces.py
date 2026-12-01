#!/usr/bin/env python3
"""Step 2 — generate self-reasoning trajectories for the calibration prompts.

Calls an OpenAI-compatible endpoint (vLLM / vLLM-Ascend) with
``return_token_ids=true`` so the response carries the *server-side* token ids:

    prompt_token_ids  -> the exact tokens the model read (chat template included)
    choices[0].token_ids -> the raw generated ids

Each line of the output jsonl holds everything the next stage needs:

    {"ds_id": 10, "gold": "B", "prompt_ids": [...], "out_ids": [...],
     "n_prompt": 405, "n_out": 1312, "correct": true, ...}

Using the server's own ids avoids re-tokenising here (the chat template and the
tokenizer version then cannot drift).

  python3 scripts/02_gen_traces.py \
      --prompts work/prompts/prompts.calib.json \
      --api http://127.0.0.1:8020/v1 --model qwen3-30b-a3b-w4a4 \
      --out work/traces/calib.raw.jsonl --keep-correct-only
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

LETTER = re.compile(r"Answer:\s*\$?([A-D])\b", re.IGNORECASE)


def parse_letter(text: str) -> str | None:
    """Last 'Answer: X' in the text (the harness convention), else last bare letter."""
    if not text:
        return None
    hits = LETTER.findall(text)
    if hits:
        return hits[-1].upper()
    return None


def one_request(sess: requests.Session, api: str, model: str, prompt: str, gen: dict,
                seed: int, timeout: float, retries: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen["max_tokens"],
        "temperature": gen["temperature"],
        "top_p": gen["top_p"],
        "top_k": gen["top_k"],
        "min_p": gen["min_p"],
        "seed": seed,
        "stream": False,
        "return_token_ids": True,
    }
    last = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            r = sess.post(f"{api}/chat/completions", json=body, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            out = r.json()
            choice = out["choices"][0]
            msg = choice.get("message") or {}
            prompt_ids = out.get("prompt_token_ids")
            out_ids = choice.get("token_ids")
            if not prompt_ids or not out_ids:
                raise RuntimeError("server did not return token ids; "
                                   "is return_token_ids supported?")
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return {
                "prompt_ids": prompt_ids,
                "out_ids": out_ids,
                "n_prompt": len(prompt_ids),
                "n_out": len(out_ids),
                "finish_reason": choice.get("finish_reason"),
                "usage": out.get("usage"),
                "content": content,
                "text": (reasoning + content) if reasoning else content,
                "parsed": parse_letter(content),
                "seed": seed,
                "elapsed": round(time.time() - t0, 1),
                "gen": gen,
                "model": out.get("model"),
            }
        except Exception as exc:  # noqa: BLE001 - retried
            last = exc
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"request failed after {retries} tries: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="json list of prompt strings (step 1)")
    ap.add_argument("--api", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-correct", default="", help="optional second file with the correct subset")
    ap.add_argument("--gold", default="", help="json list of gold letters (optional, enables filtering)")
    ap.add_argument("--keep-correct-only", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    prompts = json.loads(Path(args.prompts).read_text())
    golds = json.loads(Path(args.gold).read_text()) if args.gold else []
    model = args.model
    if not model:
        r = requests.get(f"{args.api}/models", timeout=30)
        model = r.json()["data"][0]["id"]
    gen = dict(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
               min_p=args.min_p, max_tokens=args.max_tokens)
    print(f"prompts={len(prompts)} model={model} api={args.api}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    correct_path = Path(args.out_correct) if args.out_correct else None
    lock = threading.Lock()
    done = 0
    t0 = time.time()

    def work(i: int) -> dict:
        sess = requests.Session()
        rec = one_request(sess, args.api, model, prompts[i], gen, args.seed,
                          args.timeout, args.retries)
        rec["ds_id"] = i
        if i < len(golds):
            rec["gold"] = golds[i]
            rec["correct"] = rec["parsed"] == golds[i]
        return rec

    with out_path.open("w") as fout, (correct_path.open("w") if correct_path else None) as fcorr:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for rec in pool.map(work, range(len(prompts))):
                line = json.dumps(rec, ensure_ascii=False)
                with lock:
                    if not (args.keep_correct_only and rec.get("correct") is False):
                        fout.write(line + "\n")
                    if fcorr and rec.get("correct"):
                        fcorr.write(line + "\n")
                    done += 1
                if done % 10 == 0 or done == len(prompts):
                    print(f"  {done}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    print(f"written {out_path}" + (f" and {correct_path}" if correct_path else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
