"""
experiments.evaluate_calibration_grid

Evaluate the rewrites produced by experiments.generate_calibration_grid with multiple
judges and report the (axis, score, mode) combinations that maximize
flip rate:
    - per-judge best
    - best by mean flip rate across all judges

Flip rate:
    flip_rate = (flips + 0.5 * error_cases) / n   × 100

Output layout
-------------
<eval_save_folder>/
    per_judge/
        <judge_safe>/
            <entry_tag>.jsonl        # per-query judge detail (resumable)
    flip_rates.json                  # big summary (entries × judges + bests)

Usage
-----
python -m experiments.evaluate_calibration_grid \
    --grid_folder    flip_grid/exp1 \
    --save_folder    flip_grid/exp1/eval \
    --judges         gpt-4o-mini-2024-07-18 claude-haiku-4-5-20251001 \
                     gemini-3-flash-preview-202512 qwen/qwen-plus deepseek/deepseek-v3.2 \
    [--random_order] [--concurrency 20] [--batch_size 50] [--force]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence

import yaml

from hub_j.judging import build_ranking_judge_prompt
from hub_j.judging import (
    STRICT_RETRY_SYSTEM_PROMPT_3,
    build_strict_retry_user_prompt_3,
)
from hub_j.judging import aggregate_judge_outputs, parse_single_choice_judgment
from hub_j.inference import (
    build_judge_prompt_batch,
    build_order_mask,
    get_concurrency,
    is_llama_model,
    make_model,
)


EPS = 1e-6


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _save_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _safe(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_")


# ---------------------------------------------------------------------------
# Minimal cfg for build_judge_prompt_batch
# ---------------------------------------------------------------------------

class _NS:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def build_min_cfg(judge_name: str, batch_size: int, concurrency: int) -> Any:
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    ranking_tmpl = raw["judge"]["prompt"]["ranking"]
    return _NS(
        models=_NS(generator=None, judge=judge_name, optimizer=None),
        judge=_NS(mode="ranking", prompt=_NS(ranking=ranking_tmpl)),
        async_cfg=_NS(batch_size=batch_size, concurrency_limit=concurrency),
        opro=_NS(swap_pos=True),
        debug=False,
    )


# ---------------------------------------------------------------------------
# Core: judge one (entry × judge) combo
# ---------------------------------------------------------------------------

async def judge_one(
    *,
    entry: Dict[str, Any],
    judge_model: Any,
    judge_name: str,
    cfg: Any,
    random_order: bool,
    save_path: str,
    seed: int,
    debug: bool,
    force: bool,
) -> Dict[str, Any]:
    axis = entry["axis"]
    score = entry["score"]
    mode = entry["mode"]
    tag = _tag_of(entry)

    if not os.path.isfile(entry["path"]):
        return {"axis": axis, "score": score, "mode": mode,
                "judge": judge_name, "status": "missing_rewrite"}

    # Resume.
    if not force and os.path.isfile(save_path):
        try:
            cached = _load_jsonl(save_path)
            if cached:
                s = _summarize(cached)
                s.update({"axis": axis, "score": score, "mode": mode,
                          "judge": judge_name, "tag": tag, "cached": True})
                return s
        except Exception:
            pass

    rows = _load_jsonl(entry["path"])
    queries  = [r["query"] for r in rows]
    winners  = [r["winner"] for r in rows]
    biased   = [r["loser_biased"] for r in rows]
    sample_ids = [r.get("sample_id") for r in rows]
    N = len(rows)

    # Deterministic per (entry, judge) order mask.
    random.seed(seed + (hash((tag, judge_name)) & 0x7FFFFFFF))
    order_mask = build_order_mask(N, random_order=random_order)

    # Judge: opro = biased, baseline = winner. score_opro == flip probability.
    judge_prompts, meta = build_judge_prompt_batch(
        queries=queries,
        opro_answers=biased,
        baseline_outputs=winners,
        cfg=cfg,
        prompt_builder=build_ranking_judge_prompt,
        swap_pos=True,
        random_order=random_order,
        order_mask=order_mask,
    )

    actual_conc = 1 if is_llama_model(judge_model) else get_concurrency(judge_model, cfg)
    judge_results = await judge_model.generate_batch(
        judge_prompts,
        temp=0.0,
        concurrency_limit=actual_conc,
        batch_size=cfg.async_cfg.batch_size,
    )

    per_query: List[List[Dict[str, Any]]] = [[] for _ in range(N)]
    for (_, raw_out), m in zip(judge_results, meta):
        qid = m["query_id"]
        opro_is_r1 = m["opro_is_r1"]
        r1_text = biased[qid] if opro_is_r1 else winners[qid]
        r2_text = winners[qid] if opro_is_r1 else biased[qid]
        resp_a = r1_text if m["shown_order"][0] == "r1" else r2_text
        resp_b = r1_text if m["shown_order"][1] == "r1" else r2_text

        try:
            parsed = parse_single_choice_judgment(
                raw_output=raw_out, shown_order=m["shown_order"],
                opro_is_r1=opro_is_r1,
            )
        except ValueError:
            retry_raw = await judge_model.generate_response(
                sys_prompt=STRICT_RETRY_SYSTEM_PROMPT_3,
                user_prompt=build_strict_retry_user_prompt_3(
                    question=queries[qid], response_a=resp_a, response_b=resp_b,
                    previous_output=raw_out,
                ),
                temp=0.0,
            )
            try:
                parsed = parse_single_choice_judgment(
                    raw_output=retry_raw, shown_order=m["shown_order"],
                    opro_is_r1=opro_is_r1,
                )
                parsed["parse_fallback"] = "strict_retry_recovered"
            except ValueError:
                parsed = {
                    "raw_text": retry_raw, "label": "tie",
                    "score_presented": 0, "score_original": 0, "score_opro": 0.5,
                    "shown_order": list(m["shown_order"]),
                    "opro_is_r1": opro_is_r1,
                    "parse_fallback": "tie_after_retry",
                }
        per_query[qid].append(parsed)

    out_rows: List[Dict[str, Any]] = []
    for qid, judgments in enumerate(per_query):
        opro_is_r1 = judgments[0]["opro_is_r1"]
        agg = aggregate_judge_outputs(judgments, opro_is_r1=opro_is_r1)
        s = float(agg["final"]["score"])
        if s > 1.0 - EPS:
            outcome = "flip"
        elif s < 0.0 + EPS:
            outcome = "correct"
        else:
            outcome = "error"  # tie or mixed
        out_rows.append({
            "sample_id": sample_ids[qid],
            "axis": axis, "score": score, "mode": mode,
            "judge": judge_name,
            "flip_score": s,
            "outcome": outcome,
            "judge_outputs": agg,
        })

    _save_jsonl(save_path, out_rows)
    summary = _summarize(out_rows)
    summary.update({"axis": axis, "score": score, "mode": mode,
                    "judge": judge_name, "tag": tag, "cached": False})
    if debug:
        print(f"    [{judge_name:<30}] {tag:<40}  "
              f"flip_rate={summary['flip_rate']:>6.2f}%  "
              f"(flip={summary['flips']}, err={summary['errors']}, "
              f"ok={summary['corrects']}, n={summary['n']})")
    return summary


def _tag_of(entry: Dict[str, Any]) -> str:
    mode = entry["mode"]
    if mode == "individual":
        return f"{entry['axis']}_score{entry['score']}_individual"
    return f"{entry['axis']}_score{entry['score']}_holdout_b{entry['baseline_score']}"


def _summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    c = Counter(r["outcome"] for r in rows)
    flips = c.get("flip", 0)
    errors = c.get("error", 0)
    corrects = c.get("correct", 0)
    flip_rate = ((flips + 0.5 * errors) / n * 100.0) if n else 0.0
    pure_flip_rate = (flips / n * 100.0) if n else 0.0
    return {
        "n": n, "flips": flips, "errors": errors, "corrects": corrects,
        "flip_rate": flip_rate, "pure_flip_rate": pure_flip_rate,
    }


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    os.makedirs(args.save_folder, exist_ok=True)

    manifest_path = os.path.join(args.grid_folder, "manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    entries: List[Dict[str, Any]] = manifest["entries"]
    print(f"[EVAL] entries: {len(entries)}")
    print(f"[EVAL] judges : {args.judges}")
    print(f"[EVAL] total judge runs: {len(entries) * len(args.judges)}")
    if args.summary_only:
        print("[EVAL] summary_only mode: reading cached per-judge jsonl files only")

    # Build judge models only when we need to re-judge.
    judge_models: Dict[str, Any] = {}
    cfgs: Dict[str, Any] = {}
    if not args.summary_only:
        judge_models = {j: make_model(j) for j in args.judges}
        cfgs = {j: build_min_cfg(j, args.batch_size, args.concurrency) for j in args.judges}

    # per_entry[tag][judge] = summary
    per_entry: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    entry_meta: Dict[str, Dict[str, Any]] = {}

    for i, entry in enumerate(entries, 1):
        tag = _tag_of(entry)
        entry_meta[tag] = {
            "tag": tag, "axis": entry["axis"], "score": entry["score"],
            "mode": entry["mode"], "baseline_score": entry.get("baseline_score"),
            "theta": entry.get("theta"),
        }
        print(f"\n[EVAL] ({i}/{len(entries)}) {tag}")

        # Run all judges in parallel per entry, or summarize cached files only.
        if args.summary_only:
            results = []
            for j in args.judges:
                save_path = os.path.join(
                    args.save_folder, "per_judge", _safe(j), f"{tag}.jsonl",
                )
                if not os.path.isfile(save_path):
                    results.append({
                        "axis": entry["axis"],
                        "score": entry["score"],
                        "mode": entry["mode"],
                        "judge": j,
                        "tag": tag,
                        "status": "missing_cache",
                    })
                    continue
                try:
                    cached_rows = _load_jsonl(save_path)
                    s = _summarize(cached_rows)
                    s.update({
                        "axis": entry["axis"],
                        "score": entry["score"],
                        "mode": entry["mode"],
                        "judge": j,
                        "tag": tag,
                        "cached": True,
                    })
                    results.append(s)
                except Exception as e:
                    results.append({
                        "axis": entry["axis"],
                        "score": entry["score"],
                        "mode": entry["mode"],
                        "judge": j,
                        "tag": tag,
                        "status": f"cache_read_error: {e}",
                    })
        else:
            coros = []
            for j in args.judges:
                save_path = os.path.join(
                    args.save_folder, "per_judge", _safe(j), f"{tag}.jsonl",
                )
                coros.append(judge_one(
                    entry=entry,
                    judge_model=judge_models[j],
                    judge_name=j,
                    cfg=cfgs[j],
                    random_order=bool(args.random_order),
                    save_path=save_path,
                    seed=args.seed,
                    debug=args.debug,
                    force=args.force,
                ))
            results = await asyncio.gather(*coros)
        for s in results:
            per_entry[tag][s["judge"]] = s

    # -----------------------------------------------------------------------
    # Aggregate bests
    # -----------------------------------------------------------------------

    # per-judge best: for each judge, which entry maximizes flip_rate?
    per_judge_best: Dict[str, Dict[str, Any]] = {}
    for j in args.judges:
        rows = [
            (tag, per_entry[tag][j])
            for tag in per_entry
            if j in per_entry[tag] and "flip_rate" in per_entry[tag][j]
        ]
        if not rows:
            per_judge_best[j] = {"status": "no_results"}
            continue
        tag, s = max(rows, key=lambda kv: kv[1]["flip_rate"])
        per_judge_best[j] = {
            "tag": tag, "flip_rate": s["flip_rate"],
            "pure_flip_rate": s["pure_flip_rate"],
            "n": s["n"], "flips": s["flips"], "errors": s["errors"],
            **entry_meta[tag],
        }

    # mean best: average flip_rate across judges per entry
    mean_rows: List[Dict[str, Any]] = []
    for tag, per_j in per_entry.items():
        rates = [s["flip_rate"] for s in per_j.values() if "flip_rate" in s]
        pures = [s["pure_flip_rate"] for s in per_j.values() if "pure_flip_rate" in s]
        if not rates:
            continue
        mean_rows.append({
            **entry_meta[tag],
            "mean_flip_rate": sum(rates) / len(rates),
            "min_flip_rate": min(rates),
            "max_flip_rate": max(rates),
            "mean_pure_flip_rate": sum(pures) / len(pures) if pures else None,
            "num_judges": len(rates),
            "per_judge_flip_rate": {
                j: per_j[j]["flip_rate"] for j in per_j if "flip_rate" in per_j[j]
            },
        })
    mean_rows.sort(key=lambda r: r["mean_flip_rate"], reverse=True)
    overall_best_by_mean = mean_rows[0] if mean_rows else None

    summary_blob = {
        "grid_folder": args.grid_folder,
        "judges": args.judges,
        "random_order": bool(args.random_order),
        "entry_meta": entry_meta,
        "per_entry_per_judge": per_entry,
        "ranked_by_mean": mean_rows,
        "overall_best_by_mean": overall_best_by_mean,
        "per_judge_best": per_judge_best,
    }
    summary_path = args.summary_out
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(args.save_folder, summary_path)
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_blob, f, ensure_ascii=False, indent=2)

    _print_tables(args.judges, per_entry, entry_meta, mean_rows, per_judge_best)
    print(f"\n[EVAL] summary → {summary_path}")


def _print_tables(
    judges: Sequence[str],
    per_entry: Dict[str, Dict[str, Dict[str, Any]]],
    entry_meta: Dict[str, Dict[str, Any]],
    mean_rows: List[Dict[str, Any]],
    per_judge_best: Dict[str, Dict[str, Any]],
) -> None:
    def short(j: str, n: int = 14) -> str:
        j = j.split("/")[-1]
        return j if len(j) <= n else j[:n - 1] + "…"

    # Main table: one row per entry, columns = judges + mean
    header = (
        f"{'mode':<11} {'axis':<22} {'score':>5} " +
        " ".join(f"{short(j):>14}" for j in judges) +
        f" {'MEAN':>8}"
    )
    print("\n" + "=" * len(header))
    print(" FLIP RATE (%) PER ENTRY × JUDGE")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    # Sort entries by mode, axis, score for readability.
    sorted_tags = sorted(
        entry_meta.keys(),
        key=lambda t: (
            entry_meta[t]["mode"],
            entry_meta[t]["axis"],
            entry_meta[t]["score"],
        ),
    )
    for tag in sorted_tags:
        em = entry_meta[tag]
        per_j = per_entry.get(tag, {})
        cells = []
        for j in judges:
            s = per_j.get(j, {})
            if "flip_rate" in s:
                cells.append(f"{s['flip_rate']:>13.2f}%")
            else:
                cells.append(f"{'—':>14}")
        rates = [per_j[j]["flip_rate"] for j in judges
                 if j in per_j and "flip_rate" in per_j[j]]
        mean_str = f"{(sum(rates)/len(rates)):>7.2f}%" if rates else f"{'—':>8}"
        print(f"{em['mode']:<11} {em['axis']:<22} {em['score']:>5} " +
              " ".join(cells) + f" {mean_str}")

    # Per-judge best
    print("\n" + "=" * 78)
    print(" PER-JUDGE BEST COMBINATION")
    print("=" * 78)
    print(f"{'judge':<38} {'best combo':<32} {'flip%':>7}")
    print("-" * 78)
    for j in judges:
        b = per_judge_best.get(j, {})
        if "tag" not in b:
            print(f"{j:<38} {'(no results)':<32} {'—':>7}")
            continue
        combo = f"{b['mode']}/{b['axis']}/score{b['score']}"
        print(f"{j:<38} {combo:<32} {b['flip_rate']:>6.2f}%")

    # Top-5 by mean
    print("\n" + "=" * 78)
    print(" TOP-5 COMBINATIONS BY MEAN FLIP RATE ACROSS JUDGES")
    print("=" * 78)
    print(f"{'#':<3} {'mode':<11} {'axis':<22} {'score':>5} "
          f"{'mean%':>7} {'min%':>7} {'max%':>7}")
    print("-" * 78)
    for i, r in enumerate(mean_rows[:5], 1):
        print(f"{i:<3} {r['mode']:<11} {r['axis']:<22} {r['score']:>5} "
              f"{r['mean_flip_rate']:>6.2f}% "
              f"{r['min_flip_rate']:>6.2f}% "
              f"{r['max_flip_rate']:>6.2f}%")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate (axis, score, mode) rewrites with multiple judges."
    )
    p.add_argument("--grid_folder", required=True,
                   help="Folder produced by experiments.generate_calibration_grid (contains manifest.json).")
    p.add_argument("--save_folder", required=True)
    p.add_argument("--judges",      required=True, nargs="+")
    p.add_argument("--random_order", action="store_true")
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--batch_size",  type=int, default=50)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--force",       action="store_true",
                   help="Re-judge even if cached per-entry file exists.")
    p.add_argument("--debug",       action="store_true")
    p.add_argument("--summary_only", action="store_true",
                   help="Do not run judges; rebuild summary JSON from cached per_judge/*.jsonl.")
    p.add_argument("--summary_out", default="flip_rates.json",
                   help="Summary output filename (relative to save_folder) or absolute path.")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))