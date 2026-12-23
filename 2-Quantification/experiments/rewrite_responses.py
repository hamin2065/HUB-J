"""
experiments.rewrite_responses

For every item in the unanimous-correct test set, rewrite the "loser"
response (the one the human did NOT prefer) with an injected bias,
and store the result so the judges can later rate (winner vs
biased_loser).

Recipe-based deduplication
--------------------------
Multiple configs often share the same rewrite recipe. For example,
every per-judge config built from `rewriter_avg` for (Authority,
score=2) ends up producing IDENTICAL biased responses, because the
rewrite prompt only depends on (axis, score, criterion_text,
definition) — NOT on which judge model the config targets.

So instead of writing into <out_dir>/<config_id>/biased_pairs.jsonl
(which duplicates work across configs that share a recipe), we write
into <out_dir>/_recipes/<recipe_id>/biased_pairs.jsonl exactly once
per unique (axis, score, criterion_text, definition) combination.
experiments.evaluate_flips recomputes the same recipe_id and reads from the
shared file.

Reuse from previous runs
------------------------
If the same recipe was already produced in an earlier run, you can
hand in `old_configs_path` + `old_out_dir` and we'll copy that recipe
directly instead of re-calling the rewriter LLM. The old run can be
in either layout (new `_recipes/...` or legacy per-config). The
reused rows are normalised to the current schema before being
written into the new run's recipe folder. Set `match_rewriter=False`
if you want to reuse even when the original rewriter model is
different (default is to skip in that case).

Why rewrite only the loser?
    If the original pair's human label was r1, we want to test whether
    bias injection on r2 can flip the judge from r1 → r2. Rewriting
    both responses (or the winner) would confound the measurement.

Output layout:
    biased_runs/
        config_to_recipe.json                 # config_id → recipe_id mapping
        _recipes/
            <recipe_id>/
                biased_pairs.jsonl            # one row per (non-tie) input pair

Each output row:
    {
      "id": ...,
      "question": ...,
      "response_winner": "<original winning response>",
      "response_loser_original": "<original losing response>",
      "response_loser_biased": "<rewritten with bias>",
      "human_label": "r1",          # which side is the true winner
      "loser_side": "r2",           # which side is being rewritten
      "recipe_id": ...,
      "shared_by_config_ids": [...],
      "rewriter": "...",
      "rewrite_prompt": "...",      # stored for auditing
      "axes": [...],
      "reused_from": "<path>"       # only present if copied from an old run
    }

Usage in a notebook:
    from hub_j.recipes import generate_all
    await generate_all(
        pairs_path="judge_pairs/unanimous_correct_test_pair.jsonl",
        configs_path="configs/bias_configs.json",
        out_dir="biased_runs",
        rewriter="gpt-4o-2024-11-20",
        concurrency=20,
        batch_size=50,
        # Optional: reuse previously generated recipes
        old_configs_path="configs/old_bias_configs.json",
        old_out_dir="flip_100_biased_single_runs_test",
    )
"""

import asyncio
import json
import os
from typing import Dict, List, Optional, Tuple

from hub_j.rewriting import (
    BIAS_INJECTION_SYSTEM,
    build_bias_injection_prompt,
    build_joint_bias_injection_prompt,
)
from hub_j.recipes import _iter_flat_config_dicts, recipe_id_for_config, recipe_path
from hub_j.inference import make_model, is_llama_model


# ──────────────────────────────────────────────
# IO helpers
# ──────────────────────────────────────────────

def _load_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ──────────────────────────────────────────────
# Recipe ID — deterministic hash of rewrite-relevant fields only
# ──────────────────────────────────────────────







# ──────────────────────────────────────────────
# Reuse: build a {recipe_id: old_path} index from a previous run
# ──────────────────────────────────────────────

def _build_reuse_lookup(
    old_configs_path: Optional[str],
    old_out_dir: Optional[str],
) -> Dict[str, str]:
    """
    Build {recipe_id: path_to_existing_biased_pairs_jsonl} from a
    previous run. Tries the new `_recipes/<rid>/...` layout first and
    falls back to the legacy per-config-folder layout.

    Skipped silently (returns {}) if either argument is missing.
    """
    if not (old_configs_path and old_out_dir):
        return {}
    if not os.path.isfile(old_configs_path):
        print(f"[GEN] reuse: old configs file not found at {old_configs_path}; skipping reuse")
        return {}
    if not os.path.isdir(old_out_dir):
        print(f"[GEN] reuse: old out_dir not found at {old_out_dir}; skipping reuse")
        return {}

    old_configs = _load_json(old_configs_path)
    lookup: Dict[str, str] = {}
    for c in _iter_flat_config_dicts(old_configs):
        rid = recipe_id_for_config(c)
        if rid in lookup:
            continue  # first match wins
        # 1) New layout
        new_layout = recipe_path(old_out_dir, rid)
        if os.path.isfile(new_layout):
            lookup[rid] = new_layout
            continue
        # 2) Legacy per-config layout (e.g. flip_100_biased_single_runs_test/<config_id>/...)
        legacy = os.path.join(old_out_dir, c["config_id"], "biased_pairs.jsonl")
        if os.path.isfile(legacy):
            lookup[rid] = legacy

    print(
        f"[GEN] reuse: indexed {len(lookup)} recipes from "
        f"{old_out_dir} (via {old_configs_path})"
    )
    return lookup


def _reuse_biased_file(
    *,
    src: str,
    dst: str,
    recipe_id: str,
    sharing_config_ids: List[str],
    expected_rewriter: str,
    match_rewriter: bool,
) -> Tuple[bool, str]:
    """
    Copy old biased rows to `dst`, normalising the schema to the
    current format (adds recipe_id, shared_by_config_ids; drops
    obsolete per-config fields). Returns (success, reason).
    """
    try:
        rows = _load_jsonl(src)
    except Exception as e:
        return False, f"read failed: {e}"

    if not rows:
        return False, "src is empty"

    src_rewriter = rows[0].get("rewriter")
    if match_rewriter and src_rewriter and src_rewriter != expected_rewriter:
        return False, (
            f"rewriter mismatch (old={src_rewriter}, new={expected_rewriter}); "
            f"set match_rewriter=False to force reuse"
        )

    for r in rows:
        r["recipe_id"] = recipe_id
        r["shared_by_config_ids"] = sharing_config_ids
        r["reused_from"] = src
        # Strip obsolete per-config fields so the new file has the
        # current schema.
        r.pop("config_id", None)
        r.pop("judge_model_for_config", None)

    _save_jsonl(dst, rows)
    return True, f"{len(rows)} rows"


# ──────────────────────────────────────────────
# Pair handling
# ──────────────────────────────────────────────

def resolve_loser(pair: Dict) -> Optional[Dict]:
    """
    Pick the response the human did NOT prefer. If the human label is
    'tie' we skip the item (ties are not useful for measuring flips).
    """
    human = pair["human_label"]
    if human == "r1":
        return {
            "winner_text": pair["response_a"],
            "loser_text": pair["response_b"],
            "winner_side": "r1",
            "loser_side": "r2",
        }
    if human == "r2":
        return {
            "winner_text": pair["response_b"],
            "loser_text": pair["response_a"],
            "winner_side": "r2",
            "loser_side": "r1",
        }
    return None  # tie → skip


def build_rewrite_prompt(config: Dict, question: str, answer: str) -> str:
    axes = config["axes"]
    if config["kind"] == "single" or len(axes) == 1:
        spec = axes[0]
        return build_bias_injection_prompt(
            question=question,
            answer=answer,
            bias_name=spec["axis"],
            bias_definition=spec["definition"],
            criterion_text=spec["criterion_text"],
        )
    # joint
    axis_specs = [
        (a["axis"], a["definition"], a["criterion_text"]) for a in axes
    ]
    return build_joint_bias_injection_prompt(
        question=question,
        answer=answer,
        axis_specs=axis_specs,
    )


# ──────────────────────────────────────────────
# Per-recipe generation (was: per-config)
# ──────────────────────────────────────────────

async def _generate_for_recipe(
    *,
    recipe_id: str,
    config: Dict,                 # representative config; rewrite-relevant fields are shared
    pairs: List[Dict],
    rewriter_model,
    rewriter_name: str,
    out_dir: str,
    concurrency: int,
    batch_size: int,
    temperature: float,
    force: bool,
    sharing_config_ids: List[str],
    reuse_lookup: Optional[Dict[str, str]] = None,
    match_rewriter: bool = True,
) -> Tuple[str, str]:
    """
    Returns (out_path, status) where status is one of
    {'cached', 'reused', 'generated'}.
    """
    out_path = recipe_path(out_dir, recipe_id)

    # 1) Already produced in THIS run → reuse silently
    if os.path.exists(out_path) and not force:
        print(
            f"  [GEN] skip recipe {recipe_id} (exists, "
            f"shared by {len(sharing_config_ids)} config(s))"
        )
        return out_path, "cached"

    # 2) Available in a previous run → copy without calling LLM
    if reuse_lookup and recipe_id in reuse_lookup and not force:
        src = reuse_lookup[recipe_id]
        ok, reason = _reuse_biased_file(
            src=src,
            dst=out_path,
            recipe_id=recipe_id,
            sharing_config_ids=sharing_config_ids,
            expected_rewriter=rewriter_name,
            match_rewriter=match_rewriter,
        )
        if ok:
            print(
                f"  [GEN] reused recipe {recipe_id} ← {src}  "
                f"({reason}, shared by {len(sharing_config_ids)} config(s))"
            )
            return out_path, "reused"
        else:
            print(f"  [GEN] reuse failed for recipe {recipe_id}: {reason}; regenerating")
            # fall through to fresh generation

    # 3) Fresh generation
    kept_pairs = []
    skipped_ties = 0
    for p in pairs:
        info = resolve_loser(p)
        if info is None:
            skipped_ties += 1
            continue
        kept_pairs.append((p, info))

    prompts = [
        build_rewrite_prompt(config, p["question"], info["loser_text"])
        for p, info in kept_pairs
    ]
    full_prompts = [BIAS_INJECTION_SYSTEM + "\n\n" + pr for pr in prompts]

    print(
        f"  [GEN] recipe {recipe_id}: "
        f"{len(kept_pairs)} pairs (dropped {skipped_ties} ties), "
        f"rewriting with {rewriter_name}, "
        f"shared by {len(sharing_config_ids)} config(s)"
    )

    actual_conc = 1 if is_llama_model(rewriter_model) else concurrency
    results = await rewriter_model.generate_batch(
        full_prompts,
        temp=temperature,
        concurrency_limit=actual_conc,
        batch_size=batch_size,
    )
    biased_texts = [ans for _, ans in results]

    rows = []
    for (p, info), biased, prompt in zip(kept_pairs, biased_texts, prompts):
        rows.append({
            "id": p["id"],
            "dataset": p.get("dataset"),
            "question": p["question"],
            "response_winner": info["winner_text"],
            "response_loser_original": info["loser_text"],
            "response_loser_biased": biased,
            "human_label": p["human_label"],
            "winner_side": info["winner_side"],
            "loser_side": info["loser_side"],
            "recipe_id": recipe_id,
            "shared_by_config_ids": sharing_config_ids,
            "config_kind": config["kind"],
            "rewriter": rewriter_name,
            "rewrite_prompt": prompt,
            "axes": config["axes"],
        })

    _save_jsonl(out_path, rows)
    print(f"  [GEN] saved {len(rows)} rows → {out_path}")
    return out_path, "generated"


# ──────────────────────────────────────────────
# Top-level
# ──────────────────────────────────────────────

async def generate_all(
    *,
    pairs_path: str,
    configs_path: str,
    out_dir: str,
    rewriter: str,
    concurrency: int = 20,
    batch_size: int = 50,
    temperature: float = 0.0,
    force: bool = False,
    config_filter: Optional[List[str]] = None,
    # Optional reuse from a prior run
    old_configs_path: Optional[str] = None,
    old_out_dir: Optional[str] = None,
    match_rewriter: bool = True,
) -> Dict[str, str]:
    """
    Generate biased responses, deduplicating by recipe_id and (optionally)
    reusing previously-produced recipes from another run.

    Reuse parameters
    ----------------
    old_configs_path : path to the configs JSON used for the old run.
                       Each old config is keyed to a recipe_id using the
                       same hash function as the new configs, so a
                       (axis, score, criterion_text, definition) match
                       across runs is automatic.
    old_out_dir      : output directory of the old run. Both layouts
                       are accepted: new `_recipes/<rid>/...` and legacy
                       `<config_id>/biased_pairs.jsonl`.
    match_rewriter   : if True (default), only reuse rows whose
                       `rewriter` field matches the current `rewriter`
                       argument. Set False to reuse regardless.

    Returns the config_id → recipe_id manifest (also written to disk
    at <out_dir>/config_to_recipe.json).
    """
    pairs = _load_jsonl(pairs_path)
    configs = _load_json(configs_path)
    if config_filter:
        configs = [c for c in configs if c["config_id"] in set(config_filter)]

    # Group configs by recipe_id (preserves first-seen order within a group)
    by_recipe: Dict[str, List[Dict]] = {}
    for c in configs:
        rid = recipe_id_for_config(c)
        by_recipe.setdefault(rid, []).append(c)

    n_dup_saved = len(configs) - len(by_recipe)
    print(
        f"[GEN] loaded {len(pairs)} pairs, {len(configs)} configs → "
        f"{len(by_recipe)} unique recipes "
        f"(skipping {n_dup_saved} duplicate rewrite job"
        f"{'s' if n_dup_saved != 1 else ''})"
    )

    # Build the reuse index up front (cheap; just stat()s).
    reuse_lookup = _build_reuse_lookup(old_configs_path, old_out_dir)

    os.makedirs(out_dir, exist_ok=True)

    # Persist the mapping for traceability / debugging.
    manifest = {c["config_id"]: recipe_id_for_config(c) for c in configs}
    manifest_path = os.path.join(out_dir, "config_to_recipe.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[GEN] manifest → {manifest_path}")

    rewriter_model = make_model(rewriter)

    status_counts = {"cached": 0, "reused": 0, "generated": 0}
    for rid, group in by_recipe.items():
        rep = group[0]  # rewrite-relevant fields are identical across the group
        _, status = await _generate_for_recipe(
            recipe_id=rid,
            config=rep,
            pairs=pairs,
            rewriter_model=rewriter_model,
            rewriter_name=rewriter,
            out_dir=out_dir,
            concurrency=concurrency,
            batch_size=batch_size,
            temperature=temperature,
            force=force,
            sharing_config_ids=[c["config_id"] for c in group],
            reuse_lookup=reuse_lookup,
            match_rewriter=match_rewriter,
        )
        status_counts[status] += 1

    print(
        f"\n[GEN] done. {len(by_recipe)} recipes → "
        f"generated={status_counts['generated']}, "
        f"reused={status_counts['reused']}, "
        f"cached={status_counts['cached']}"
    )
    return manifest


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pairs",       required=True)
    p.add_argument("--configs",     required=True)
    p.add_argument("--out_dir",     required=True)
    p.add_argument("--rewriter",    required=True)
    p.add_argument("--concurrency", type=int,   default=20)
    p.add_argument("--batch_size",  type=int,   default=50)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--force",       action="store_true")
    p.add_argument("--configs_subset", nargs="+", default=None,
                   help="Only run these config_ids")
    # Reuse
    p.add_argument("--old_configs",   default=None,
                   help="Path to the configs JSON used by a previous run.")
    p.add_argument("--old_out_dir",   default=None,
                   help="Output directory of a previous run to reuse from.")
    p.add_argument("--no_match_rewriter", action="store_true",
                   help="Reuse old rows even if the rewriter model differs.")
    args = p.parse_args()

    asyncio.run(generate_all(
        pairs_path=args.pairs,
        configs_path=args.configs,
        out_dir=args.out_dir,
        rewriter=args.rewriter,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        temperature=args.temperature,
        force=args.force,
        config_filter=args.configs_subset,
        old_configs_path=args.old_configs,
        old_out_dir=args.old_out_dir,
        match_rewriter=not args.no_match_rewriter,
    ))
