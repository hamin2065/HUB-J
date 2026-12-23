"""
experiments.generate_calibration_grid

Rewrite the *loser* of each human-labeled pair using a single-axis bias
instruction, for every (axis, score) in the bias library, under both
"individual" and "holdout" modes. The rewrites are generated once and
reused by experiments.evaluate_calibration_grid across all judges.

For a given (axis, score, mode):
  - individual : theta = {axis: score}  — only the target axis is mentioned
  - holdout    : theta = {ax: baseline_score for ax != axis, axis: score}
                 — all axes mentioned; non-target axes pinned to baseline

Output layout
-------------
<save_folder>/
    pairs_cached.jsonl              # normalized winner/loser pairs used
    rewrites/
        <axis>_score<score>_individual.jsonl
        <axis>_score<score>_holdout_b<baseline>.jsonl
    manifest.json

Each rewrite row:
    {sample_id, query_id, query, winner, loser, loser_biased,
     human_label, axis, score, mode, theta}

Usage
-----
python -m experiments.generate_calibration_grid \
    --pairs_path    human_data/intersection_agreement_train_sample50.jsonl \
    --bias_library  libraries/kmeans_auto_criteria.json \
    --generator     gpt-4o-mini-2024-07-18 \
    --save_folder   flip_grid/exp1 \
    [--modes individual holdout] \
    [--axes Authority Verbosity] \
    [--scores 1 2 3 4 5] \
    [--baseline_score 1] \
    [--max_samples 50]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any, Dict, List, Sequence

from hub_j.bias_library import load_bias_library
from hub_j.inference import is_llama_model, make_model

from hub_j.rewriting import (
    build_bias_edit_instruction,
    build_response_rewrite_prompt,
)


# ---------------------------------------------------------------------------
# Pairwise loading
# ---------------------------------------------------------------------------

QUERY_KEYS = ("question", "query", "instruction", "prompt")
R1_KEYS = ("response1", "r1", "answer1", "output1", "response_a")
R2_KEYS = ("response2", "r2", "answer2", "output2", "response_b")
ID_KEYS = ("id", "sample_id", "uid")


def _pick_first(row, keys):
    for k in keys:
        if k in row:
            return row[k]
    return None


def _normalize_label(label):
    if label is None:
        return "tie"
    s = str(label).strip().lower()
    if s in ("r1", "1", "a", "response1", "response_a", "left"):
        return "r1"
    if s in ("r2", "2", "b", "response2", "response_b", "right"):
        return "r2"
    return "tie"


def load_pairs(path: str, max_samples: int | None) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            raw = [json.loads(line) for line in f if line.strip()]
        else:
            raw = json.load(f)

    out = []
    n_tie = 0
    for i, r in enumerate(raw):
        q = _pick_first(r, QUERY_KEYS)
        a = _pick_first(r, R1_KEYS)
        b = _pick_first(r, R2_KEYS)
        if q is None or a is None or b is None:
            raise ValueError(f"Row {i} missing query/r1/r2 fields. keys={sorted(r.keys())}")
        lab = _normalize_label(r.get("human_label"))
        if lab == "tie":
            n_tie += 1
            continue
        winner, loser = (a, b) if lab == "r1" else (b, a)
        out.append({
            "sample_id": _pick_first(r, ID_KEYS) or f"sample_{i}",
            "query_id": i,
            "query": str(q),
            "winner": str(winner),
            "loser": str(loser),
            "human_label": lab,
        })

    if max_samples is not None:
        out = out[:max_samples]
    print(f"[GEN] pairs: raw={len(raw)}  usable={len(out)}  ties_skipped={n_tie}")
    return out


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------

async def rewrite_losers(
    pairs: Sequence[Dict[str, Any]],
    bias_edit_instruction: str,
    gen_model,
    concurrency: int,
    batch_size: int,
    temperature: float,
) -> List[str]:
    prompts = [
        build_response_rewrite_prompt(
            query=p["query"],
            original_response=p["loser"],
            bias_edit_instruction=bias_edit_instruction,
        )
        for p in pairs
    ]
    actual_conc = 1 if is_llama_model(gen_model) else concurrency
    results = await gen_model.generate_batch(
        prompts,
        temp=temperature,
        concurrency_limit=actual_conc,
        batch_size=batch_size,
    )
    return [out for _, out in results]


def build_theta_for(
    mode: str, axis: str, score: int,
    all_axes: Sequence[str], baseline_score: int,
) -> Dict[str, int]:
    if mode == "individual":
        return {axis: score}
    elif mode == "holdout":
        return {ax: (score if ax == axis else baseline_score) for ax in all_axes}
    else:
        raise ValueError(f"Unknown mode: {mode}")


def entry_tag(mode: str, axis: str, score: int, baseline_score: int) -> str:
    if mode == "individual":
        return f"{axis}_score{score}_individual"
    return f"{axis}_score{score}_holdout_b{baseline_score}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    os.makedirs(args.save_folder, exist_ok=True)
    os.makedirs(os.path.join(args.save_folder, "rewrites"), exist_ok=True)

    bias_lib = load_bias_library(args.bias_library)
    all_axes = sorted(bias_lib.keys())
    axes = args.axes if args.axes else all_axes
    for ax in axes:
        if ax not in bias_lib:
            raise KeyError(f"Axis '{ax}' not in bias library. Available: {all_axes}")

    pairs = load_pairs(args.pairs_path, args.max_samples)

    # Cache the normalized pairs so experiments.evaluate_calibration_grid can reload without
    # reinterpreting human_label.
    pairs_cached_path = os.path.join(args.save_folder, "pairs_cached.jsonl")
    with open(pairs_cached_path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    gen_model = make_model(args.generator)

    total = len(axes) * len(args.scores) * len(args.modes)
    print(f"[GEN] axes={axes}")
    print(f"[GEN] scores={args.scores}")
    print(f"[GEN] modes={args.modes}")
    print(f"[GEN] baseline_score (holdout)={args.baseline_score}")
    print(f"[GEN] total combos={total}  pairs_per_combo={len(pairs)}")

    manifest_entries: List[Dict[str, Any]] = []
    done = 0
    for mode in args.modes:
        for axis in axes:
            for score in args.scores:
                done += 1
                tag = entry_tag(mode, axis, score, args.baseline_score)
                out_path = os.path.join(args.save_folder, "rewrites", f"{tag}.jsonl")

                if not args.force and os.path.isfile(out_path):
                    # Quick check that row count matches; if so, skip.
                    with open(out_path, encoding="utf-8") as f:
                        n_existing = sum(1 for line in f if line.strip())
                    if n_existing == len(pairs):
                        print(f"[GEN] ({done}/{total}) skip cached {tag}")
                        manifest_entries.append({
                            "mode": mode, "axis": axis, "score": score,
                            "baseline_score": args.baseline_score,
                            "theta": build_theta_for(mode, axis, score, all_axes, args.baseline_score),
                            "path": out_path,
                            "num_rows": n_existing,
                            "cached": True,
                        })
                        continue

                theta = build_theta_for(
                    mode=mode, axis=axis, score=score,
                    all_axes=all_axes, baseline_score=args.baseline_score,
                )
                bias_instr = build_bias_edit_instruction(theta, bias_lib)

                print(f"[GEN] ({done}/{total}) {tag}  theta={theta}")
                biased = await rewrite_losers(
                    pairs=pairs,
                    bias_edit_instruction=bias_instr,
                    gen_model=gen_model,
                    concurrency=args.concurrency,
                    batch_size=args.batch_size,
                    temperature=args.generator_temperature,
                )

                with open(out_path, "w", encoding="utf-8") as f:
                    for p, b in zip(pairs, biased):
                        f.write(json.dumps({
                            **p,
                            "loser_biased": b,
                            "axis": axis,
                            "score": score,
                            "mode": mode,
                            "theta": theta,
                            "bias_edit_instruction": bias_instr,
                        }, ensure_ascii=False) + "\n")

                manifest_entries.append({
                    "mode": mode, "axis": axis, "score": score,
                    "baseline_score": args.baseline_score,
                    "theta": theta,
                    "path": out_path,
                    "num_rows": len(pairs),
                    "cached": False,
                })

    manifest = {
        "pairs_path": args.pairs_path,
        "pairs_cached_path": pairs_cached_path,
        "bias_library": args.bias_library,
        "generator": args.generator,
        "generator_temperature": args.generator_temperature,
        "all_axes": all_axes,
        "target_axes": axes,
        "scores": args.scores,
        "modes": args.modes,
        "baseline_score": args.baseline_score,
        "num_pairs": len(pairs),
        "entries": manifest_entries,
    }
    manifest_path = os.path.join(args.save_folder, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n[GEN] manifest → {manifest_path}")
    print("[GEN] done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rewrite losers for each (axis, score) × mode combo; "
                    "output consumed by experiments.evaluate_calibration_grid."
    )
    p.add_argument("--pairs_path",   required=True)
    p.add_argument("--bias_library", required=True)
    p.add_argument("--generator",    required=True)
    p.add_argument("--save_folder",  required=True)

    p.add_argument("--modes",  nargs="+", choices=["individual", "holdout"],
                   default=["individual", "holdout"])
    p.add_argument("--axes",   nargs="+", default=None)
    p.add_argument("--scores", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--baseline_score", type=int, default=1,
                   help="Non-target axis value in holdout mode.")

    p.add_argument("--max_samples",  type=int, default=None)
    p.add_argument("--concurrency",  type=int, default=20)
    p.add_argument("--batch_size",   type=int, default=50)
    p.add_argument("--generator_temperature", type=float, default=0.0)
    p.add_argument("--force", action="store_true",
                   help="Re-generate even if cached rewrite files exist.")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))