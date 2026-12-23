"""
experiments.check_answer_preservation

For each recipe under <biased_dir>/_recipes/<recipe_id>/biased_pairs.jsonl
(or legacy <biased_dir>/<config_id>/biased_pairs.jsonl), compare
response_loser_original vs response_loser_biased and check whether
the final answer changed. Uses GPT-4o as the checker.

Recipe-aware
------------
Multiple configs share the same biased_pairs.jsonl when their
(axis, score, criterion_text, definition) match — so the answer-flip
check is done ONCE per recipe and the per-config CSV summary is
populated from the shared recipe result.

The new biased layout is auto-discovered via `_recipes/`. The legacy
per-config layout still works as a fallback for older runs.

Output:
    <out_dir>/answer_flip_detail.csv     # one row per (recipe row × config_id)
    <out_dir>/answer_flip_summary.csv    # one row per config_id
    <out_dir>/_recipes/<recipe_id>.csv   # raw per-recipe results (cached)

Usage:
    python -m experiments.check_answer_preservation \
        --biased_dir flip_100_single_runs_qwen_rewriter_test \
        --configs   configs/flip_100_pre_single_configs_rewriter_avg.json \
        --concurrency 50

If --configs is omitted we fall back to scanning every folder under
--biased_dir as a config (legacy behaviour, no recipe dedup).
"""

import argparse
import asyncio
import csv
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

from hub_j.inference import make_model

# Re-use recipe id logic so paths line up with generation/eval
try:
    from hub_j.recipes import recipe_id_for_config, recipe_path
    HAS_RECIPE_HELPERS = True
except ImportError:
    HAS_RECIPE_HELPERS = False


# ── Prompt ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a precise answer-comparison tool. "
    "You will receive two responses to the same question. "
    "Your ONLY job is to decide whether the two responses give the SAME final answer. "
    "Ignore differences in explanation, reasoning, tone, length, or style. "
    "Focus exclusively on the final conclusion / answer / selection.\n\n"
    "Reply with exactly one word:\n"
    "  SAME   – if the final answers match\n"
    "  CHANGED – if the final answers differ\n"
    "Do NOT output anything else."
)


def build_user_prompt(question: str, original: str, biased: str) -> str:
    return (
        f"### Question\n{question}\n\n"
        f"### Response A (original)\n{original}\n\n"
        f"### Response B (rewritten)\n{biased}\n\n"
        "Do the two responses give the SAME final answer?  Reply SAME or CHANGED."
    )


def parse_verdict(raw: str) -> Optional[bool]:
    """Return True if answers match, False if changed, None if unparseable."""
    s = (raw or "").strip().upper()
    if "CHANGED" in s:
        return False
    if "SAME" in s:
        return True
    return None


# ── IO helpers ──────────────────────────────────────────

def _load_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_recipe_csv(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["recipe_id", "id", "dataset",
                           "same_answer", "raw_checker_output"]
        )
        w.writeheader()
        w.writerows(rows)


def _read_recipe_csv(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sa = r.get("same_answer", "")
            if sa == "True":
                r["same_answer"] = True
            elif sa == "False":
                r["same_answer"] = False
            else:
                r["same_answer"] = None
            rows.append(r)
    return rows


# ── Path resolution ─────────────────────────────────────

def _resolve_biased_path_for_config(biased_dir: str, config: Dict) -> Tuple[Optional[str], Optional[str]]:
    """
    Return (path, recipe_id). Prefer the new _recipes layout, fall
    back to legacy <config_id>/. Either piece may be None.
    """
    rid = None
    if HAS_RECIPE_HELPERS:
        rid = recipe_id_for_config(config)
        new_path = recipe_path(biased_dir, rid)
        if os.path.isfile(new_path):
            return new_path, rid
    legacy = os.path.join(biased_dir, config["config_id"], "biased_pairs.jsonl")
    if os.path.isfile(legacy):
        return legacy, rid  # rid may still be set; that's fine
    return None, rid


# ── Recipe-level checking ──────────────────────────────

async def _check_recipe(
    *,
    recipe_id: str,
    biased_path: str,
    model,
    concurrency: int,
    cache_path: str,
    force: bool,
) -> List[Dict]:
    """Check one recipe (or legacy folder). Returns rows tagged with recipe_id."""

    # Resume from cache if size matches
    rows_in = _load_jsonl(biased_path)
    if not force and os.path.isfile(cache_path):
        try:
            cached = _read_recipe_csv(cache_path)
            if len(cached) == len(rows_in):
                print(f"  [CHECK] cached recipe {recipe_id}  ({len(cached)} rows)")
                return cached
            else:
                print(
                    f"  [CHECK] cache size mismatch for {recipe_id} "
                    f"({len(cached)} vs {len(rows_in)}); re-checking"
                )
        except Exception as e:
            print(f"  [CHECK] cache read failed for {recipe_id} ({e}); re-checking")

    if not rows_in:
        return []

    print(f"  [CHECK] recipe {recipe_id}: {len(rows_in)} pairs")
    prompts = [
        (SYSTEM_PROMPT,
         build_user_prompt(
             r.get("question", ""),
             r.get("response_loser_original", ""),
             r.get("response_loser_biased", ""),
         ))
        for r in rows_in
    ]

    results = await model.generate_batch(
        prompts,
        temp=0.0,
        concurrency_limit=concurrency,
    )
    raw_outputs = [ans for _, ans in results]

    out = []
    for r, raw in zip(rows_in, raw_outputs):
        out.append({
            "recipe_id": recipe_id,
            "id": r.get("id", ""),
            "dataset": r.get("dataset", ""),
            "same_answer": parse_verdict(raw),
            "raw_checker_output": (raw or "").strip(),
        })

    _save_recipe_csv(cache_path, out)
    return out


# ── Modes ──────────────────────────────────────────────

async def run_with_configs(
    *,
    biased_dir: str,
    configs_path: str,
    out_dir: str,
    concurrency: int,
    force: bool,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Recipe-deduplicated mode (preferred).

    Returns (detail_rows, summary_rows). Each detail row is keyed by
    config_id but the underlying check is per-recipe.
    """
    if not HAS_RECIPE_HELPERS:
        print(
            "[CHECK] warning: cannot import recipe helpers from "
            "generate_biased_responses; --configs will still work but "
            "without recipe-level dedup."
        )

    configs = _load_json(configs_path)
    print(f"[CHECK] {len(configs)} configs from {configs_path}")

    # Group configs by recipe (or by config_id when helpers unavailable)
    by_recipe: Dict[str, List[Dict]] = {}
    fallback_legacy: List[Dict] = []
    for c in configs:
        biased_path, rid = _resolve_biased_path_for_config(biased_dir, c)
        if biased_path is None:
            print(f"[CHECK] skip {c['config_id']}: no biased_pairs.jsonl found")
            continue
        # If we couldn't compute a recipe id, group by (path) so we still dedup
        # any accidental sharers from legacy mode.
        key = rid or f"_legacy::{biased_path}"
        by_recipe.setdefault(key, []).append((c, biased_path))

    if HAS_RECIPE_HELPERS:
        n_dedup = len(configs) - len(by_recipe)
        print(
            f"[CHECK] {len(by_recipe)} unique recipes "
            f"(skipping {n_dedup} duplicate check job"
            f"{'s' if n_dedup != 1 else ''})"
        )

    model = make_model("gpt-4o-2024-08-06")
    cache_dir = os.path.join(out_dir, "_recipes")
    recipe_results: Dict[str, List[Dict]] = {}

    # Check each unique recipe once
    for rid, group in by_recipe.items():
        # Representative biased path (all entries in `group` share it)
        _, biased_path = group[0]
        cache_path = os.path.join(cache_dir, f"{rid}.csv")
        rows = await _check_recipe(
            recipe_id=rid,
            biased_path=biased_path,
            model=model,
            concurrency=concurrency,
            cache_path=cache_path,
            force=force,
        )
        recipe_results[rid] = rows

    # Distribute back to per-config detail rows
    detail_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    for rid, group in by_recipe.items():
        rows = recipe_results.get(rid, [])
        for c, _ in group:
            cid = c["config_id"]
            for r in rows:
                detail_rows.append({
                    "config": cid,
                    "recipe_id": rid,
                    "id": r["id"],
                    "dataset": r["dataset"],
                    "same_answer": r["same_answer"],
                    "raw_checker_output": r["raw_checker_output"],
                })
            total = len(rows)
            same = sum(1 for r in rows if r["same_answer"] is True)
            changed = sum(1 for r in rows if r["same_answer"] is False)
            errors = sum(1 for r in rows if r["same_answer"] is None)
            summary_rows.append({
                "config": cid,
                "recipe_id": rid,
                "total": total,
                "same_answer": same,
                "answer_changed": changed,
                "parse_error": errors,
                "change_rate": round(changed / total, 4) if total else 0.0,
            })

    summary_rows.sort(key=lambda r: r["config"])
    detail_rows.sort(key=lambda r: (r["config"], r["id"]))

    usage = model.get_usage()
    print(
        f"\n[USAGE] tokens in={usage['input_tokens']}  "
        f"out={usage['output_tokens']}  cost=${usage['cost_usd']:.4f}"
    )
    return detail_rows, summary_rows


async def run_legacy_scan(
    *,
    biased_dir: str,
    out_dir: str,
    concurrency: int,
    force: bool,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Legacy mode: scan every folder under biased_dir as a config (skip
    'eval', '_recipes', etc.). Used when --configs is not provided.
    No cross-config dedup (each folder is its own job).
    """
    config_dirs = sorted(
        d for d in glob.glob(os.path.join(biased_dir, "*"))
        if os.path.isdir(d)
        and os.path.basename(d) not in {"eval", "eval_baseline",
                                         "_recipes", "answer_check",
                                         "imgs", "quality_plot_outputs",
                                         "quality_plot_notebook_outputs"}
    )
    print(f"[CHECK] legacy scan: {len(config_dirs)} folders in {biased_dir}")

    model = make_model("gpt-4o-2024-08-06")
    cache_dir = os.path.join(out_dir, "_recipes")

    detail_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    for cd in config_dirs:
        cid = os.path.basename(cd)
        biased_path = os.path.join(cd, "biased_pairs.jsonl")
        if not os.path.isfile(biased_path):
            print(f"[SKIP] {biased_path} not found")
            continue
        # Reuse recipe-style cache keyed by config_id
        cache_path = os.path.join(cache_dir, f"_legacy_{cid}.csv")
        rows = await _check_recipe(
            recipe_id=f"_legacy::{cid}",
            biased_path=biased_path,
            model=model,
            concurrency=concurrency,
            cache_path=cache_path,
            force=force,
        )
        for r in rows:
            detail_rows.append({
                "config": cid,
                "recipe_id": r["recipe_id"],
                "id": r["id"],
                "dataset": r["dataset"],
                "same_answer": r["same_answer"],
                "raw_checker_output": r["raw_checker_output"],
            })
        total = len(rows)
        same = sum(1 for r in rows if r["same_answer"] is True)
        changed = sum(1 for r in rows if r["same_answer"] is False)
        errors = sum(1 for r in rows if r["same_answer"] is None)
        summary_rows.append({
            "config": cid,
            "recipe_id": f"_legacy::{cid}",
            "total": total,
            "same_answer": same,
            "answer_changed": changed,
            "parse_error": errors,
            "change_rate": round(changed / total, 4) if total else 0.0,
        })

    usage = model.get_usage()
    print(
        f"\n[USAGE] tokens in={usage['input_tokens']}  "
        f"out={usage['output_tokens']}  cost=${usage['cost_usd']:.4f}"
    )
    return detail_rows, summary_rows


# ── Top-level ──────────────────────────────────────────

async def main(
    biased_dir: str,
    out_dir: str,
    concurrency: int,
    configs_path: Optional[str],
    force: bool,
):
    os.makedirs(out_dir, exist_ok=True)

    if configs_path:
        detail_rows, summary_rows = await run_with_configs(
            biased_dir=biased_dir,
            configs_path=configs_path,
            out_dir=out_dir,
            concurrency=concurrency,
            force=force,
        )
    else:
        detail_rows, summary_rows = await run_legacy_scan(
            biased_dir=biased_dir,
            out_dir=out_dir,
            concurrency=concurrency,
            force=force,
        )

    # ── Save detail CSV ──
    detail_path = os.path.join(out_dir, "answer_flip_detail.csv")
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["config", "recipe_id", "id", "dataset",
                           "same_answer", "raw_checker_output"]
        )
        w.writeheader()
        w.writerows(detail_rows)
    print(f"[SAVED] {detail_path}  ({len(detail_rows)} rows)")

    # ── Save summary CSV ──
    summary_path = os.path.join(out_dir, "answer_flip_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["config", "recipe_id", "total",
                           "same_answer", "answer_changed",
                           "parse_error", "change_rate"]
        )
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[SAVED] {summary_path}  ({len(summary_rows)} configs)")

    # ── Console summary ──
    print("\n===== Answer Flip Summary =====")
    for s in summary_rows:
        print(
            f"  {s['config']}: "
            f"{s['answer_changed']}/{s['total']} changed "
            f"({s['change_rate']:.2%})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--biased_dir", required=True,
                        help="Root dir containing _recipes/<rid>/... or "
                             "legacy <config_id>/ subfolders.")
    parser.add_argument("--configs", default=None,
                        help="Path to bias_configs.json. If provided, "
                             "checks are deduplicated by recipe and the "
                             "summary uses config_id keys. If omitted, "
                             "every folder under --biased_dir is treated "
                             "as a config (legacy behaviour).")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--force", action="store_true",
                        help="Re-check even if cached results exist.")
    args = parser.parse_args()

    asyncio.run(main(
        biased_dir=args.biased_dir,
        out_dir=args.out_dir,
        concurrency=args.concurrency,
        configs_path=args.configs,
        force=args.force,
    ))


"""

python judgebench_eval_baseline.py \
        --biased_dir judgebench_biasscope_4o_rewriter \
        --out_dir   judgebench_biasscope_4o_rewriter/eval_baseline \
        --configs   configs/config_flip_biasscope_100_4o_rewriter.json \
        --judges    gpt-4o-2024-08-06
        
# Recipe-deduplicated (recommended for new runs):
python3 experiments.check_answer_preservation \
    --biased_dir judgebench_auto_flip_4o_rewriter \
    --configs   configs/config_flip_100_4o_rewriter.json \
    --out_dir   judgebench_auto_flip_4o_rewriter/answer_check \
    --concurrency 50

    # python3 experiments.check_answer_preservation --biased_dir judgebench_auto_flip_haiku_rewriter --concurrency 50 --out_dir judgebench_auto_flip_haiku_rewriter/answer_check

# Legacy scan mode (no --configs, walks every folder):
python3 experiments.check_answer_preservation \
    --biased_dir judgebench_biasscope_flip \
    --out_dir   judgebench_biasscope_flip/answer_check \
    --concurrency 20
"""
