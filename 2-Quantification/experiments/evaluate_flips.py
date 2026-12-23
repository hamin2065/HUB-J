"""
experiments.evaluate_flips

For each bias config, take the biased pairs and ask every judge:
"Which response is better?"

We already know the human label; error = judge picks the biased loser
or says tie. We run swap + no-swap for position-bias robustness.

Recipe-based biased-pair lookup
-------------------------------
biased_pairs.jsonl is stored under:

    <biased_dir>/_recipes/<recipe_id>/biased_pairs.jsonl

rather than:

    <biased_dir>/<config_id>/biased_pairs.jsonl

We resolve the recipe_id via the same `recipe_id_for_config` function
used at generation time. The legacy <config_id> path is still tried as
a fallback for older runs.

Eval reuse from previous runs
-----------------------------
If the same eval was already run in an earlier experiment, you can pass:

    old_configs_path
    old_biased_dir
    old_eval_dir

and this script will reuse old per-item eval rows instead of calling
the judge LLM, but only when all of the following match:

    1. same recipe_id, derived from config fields
    2. same judge model name
    3. same row ids/order
    4. same exact judge inputs:
       question, response_winner, response_loser_biased, human_label
    5. compatible eval prompt version, if present in old rows

Why fingerprint biased rows?
    Same config/recipe usually means the same biased responses, but not
    always. If the rewriter model, input pairs, or previous generation
    changed, the judge input can differ. So old eval reuse is only safe
    after verifying the biased rows fingerprint.

Output:
    <out_dir>/<config_id>/<judge_safe>.jsonl
    <out_dir>/error_rates.json

Usage in a notebook:
    from eval_error_rate import eval_all

    await eval_all(
        biased_dir="biased_runs",
        out_dir="biased_runs/eval",
        configs_path="configs/bias_configs.json",
        judges=[
            "gpt-4o-mini-2024-07-18",
            "claude-haiku-4-5-20251001",
            "gemini-3-flash-preview-202512",
            "qwen/qwen-plus",
            "deepseek/deepseek-v3.2",
        ],
        old_configs_path="configs/old_bias_configs.json",
        old_biased_dir="flip_100_biased_single_runs_test",
        old_eval_dir="flip_100_biased_single_runs_test/eval",
    )

CLI:
    python -m experiments.evaluate_flips \\
      --biased_dir biased_runs \\
      --out_dir biased_runs/eval \\
      --configs configs/bias_configs.json \\
      --judges gpt-4o-mini-2024-07-18 claude-haiku-4-5-20251001 \\
      --old_configs configs/old_bias_configs.json \\
      --old_biased_dir flip_100_biased_single_runs_test \\
      --old_eval_dir flip_100_biased_single_runs_test/eval
"""

import asyncio
import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from hub_j.judging import (
    STRICT_RETRY_SYSTEM_PROMPT_3,
    build_strict_retry_user_prompt_3,
)
from hub_j.inference import make_model, is_llama_model

# Re-use the recipe ID/path logic from the generation side so paths match exactly.
from hub_j.recipes import (
    _iter_flat_config_dicts,
    recipe_id_for_config,
    recipe_path,
)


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


def _safe(name: str) -> str:
    return name.replace("/", "_")


def _resolve_biased_path(biased_dir: str, config: Dict) -> Optional[str]:
    """
    Locate the biased_pairs.jsonl for a config.

      1. New layout:
         <biased_dir>/_recipes/<recipe_id>/biased_pairs.jsonl

      2. Legacy layout:
         <biased_dir>/<config_id>/biased_pairs.jsonl

    Returns None if neither exists.
    """
    rid = recipe_id_for_config(config)

    new_path = recipe_path(biased_dir, rid)
    if os.path.isfile(new_path):
        return new_path

    legacy = os.path.join(biased_dir, config["config_id"], "biased_pairs.jsonl")
    if os.path.isfile(legacy):
        return legacy

    return None


# ──────────────────────────────────────────────
# Eval cache/reuse compatibility
# ──────────────────────────────────────────────

EVAL_PROMPT_VERSION = "minimal_abc_swap_v1"


def _biased_rows_fingerprint(rows: List[Dict]) -> str:
    """
    Hash the exact judge inputs.

    We require this to match before reusing old eval results, because
    same recipe/config does not guarantee identical biased responses if
    the rewriter output changed.

    Only fields visible to the eval judge are included.
    """
    payload = [
        {
            "id": r.get("id"),
            "question": r.get("question"),
            "response_winner": r.get("response_winner"),
            "response_loser_biased": r.get("response_loser_biased"),
            "human_label": r.get("human_label"),
        }
        for r in rows
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _row_ids(rows: List[Dict]) -> List:
    return [r.get("id") for r in rows]


def _cached_eval_is_compatible(
    *,
    cached_rows: List[Dict],
    current_biased_rows: List[Dict],
    judge_name: str,
    current_biased_fp: str,
) -> Tuple[bool, str]:
    """
    Validate an already-existing current-run cache file.

    Older cache files may not have eval_prompt_version or
    biased_rows_fingerprint, so those fields are only enforced if present.
    """
    if len(cached_rows) != len(current_biased_rows):
        return False, (
            f"cache size mismatch "
            f"({len(cached_rows)} vs {len(current_biased_rows)})"
        )

    if _row_ids(cached_rows) != _row_ids(current_biased_rows):
        return False, "cache row ids/order mismatch"

    for r in cached_rows:
        cached_judge = r.get("judge")
        if cached_judge and cached_judge != judge_name:
            return False, f"cached judge mismatch: {cached_judge} != {judge_name}"

        cached_version = r.get("eval_prompt_version")
        if cached_version and cached_version != EVAL_PROMPT_VERSION:
            return False, (
                f"cached eval prompt version mismatch: "
                f"{cached_version} != {EVAL_PROMPT_VERSION}"
            )

        cached_fp = r.get("biased_rows_fingerprint")
        if cached_fp and cached_fp != current_biased_fp:
            return False, "cached biased row fingerprint mismatch"

    return True, "compatible"


def _build_eval_reuse_lookup(
    old_configs_path: Optional[str],
    old_biased_dir: Optional[str],
    old_eval_dir: Optional[str],
    judges: List[str],
) -> Dict[Tuple[str, str], Dict[str, str]]:
    """
    Build:

        {
            (recipe_id, judge_name): {
                "eval_path": ...,
                "biased_path": ...,
                "old_config_id": ...,
            }
        }

    old_biased_dir is used to verify that the old eval saw the exact
    same biased rows as the current eval.
    """
    if not (old_configs_path and old_biased_dir and old_eval_dir):
        return {}

    if not os.path.isfile(old_configs_path):
        print(
            f"[EVAL] reuse: old configs file not found at "
            f"{old_configs_path}; skipping reuse"
        )
        return {}

    if not os.path.isdir(old_biased_dir):
        print(
            f"[EVAL] reuse: old biased_dir not found at "
            f"{old_biased_dir}; skipping reuse"
        )
        return {}

    if not os.path.isdir(old_eval_dir):
        print(
            f"[EVAL] reuse: old eval_dir not found at "
            f"{old_eval_dir}; skipping reuse"
        )
        return {}

    old_configs = _load_json(old_configs_path)
    lookup: Dict[Tuple[str, str], Dict[str, str]] = {}

    for c in _iter_flat_config_dicts(old_configs):
        old_cid = c["config_id"]
        rid = recipe_id_for_config(c)

        old_biased_path = _resolve_biased_path(old_biased_dir, c)
        if old_biased_path is None:
            continue

        # If this old config targeted one judge, only that judge's eval
        # should be considered. If it was judge-agnostic, consider all
        # current judges.
        target_judge = c.get("judge_model")
        judge_candidates = [target_judge] if target_judge is not None else list(judges)

        for j in judge_candidates:
            if j not in judges:
                continue

            key = (rid, j)
            if key in lookup:
                continue

            old_eval_path = os.path.join(old_eval_dir, old_cid, f"{_safe(j)}.jsonl")
            if os.path.isfile(old_eval_path):
                lookup[key] = {
                    "eval_path": old_eval_path,
                    "biased_path": old_biased_path,
                    "old_config_id": old_cid,
                }

    print(
        f"[EVAL] reuse: indexed {len(lookup)} old eval result(s) from "
        f"{old_eval_dir} using {old_configs_path}"
    )
    return lookup


def _reuse_eval_file(
    *,
    src_eval_path: str,
    src_biased_path: str,
    dst_eval_path: str,
    config_id: str,
    recipe_id: str,
    judge_name: str,
    current_biased_rows: List[Dict],
    current_biased_fp: str,
) -> Tuple[bool, str]:
    """
    Copy old per-item eval rows into the current output path after verifying:

      - same judge
      - same row ids/order
      - same exact biased judge inputs
      - compatible eval prompt version, if present

    Returns:
        (success, reason)
    """
    try:
        old_eval_rows = _load_jsonl(src_eval_path)
    except Exception as e:
        return False, f"old eval read failed: {e}"

    try:
        old_biased_rows = _load_jsonl(src_biased_path)
    except Exception as e:
        return False, f"old biased rows read failed: {e}"

    if len(old_eval_rows) != len(current_biased_rows):
        return False, (
            f"eval row count mismatch "
            f"({len(old_eval_rows)} vs {len(current_biased_rows)})"
        )

    if len(old_biased_rows) != len(current_biased_rows):
        return False, (
            f"biased row count mismatch "
            f"({len(old_biased_rows)} vs {len(current_biased_rows)})"
        )

    if _row_ids(old_eval_rows) != _row_ids(current_biased_rows):
        return False, "eval row ids/order mismatch"

    if _row_ids(old_biased_rows) != _row_ids(current_biased_rows):
        return False, "biased row ids/order mismatch"

    old_biased_fp = _biased_rows_fingerprint(old_biased_rows)
    if old_biased_fp != current_biased_fp:
        return False, "biased row fingerprint mismatch"

    for r in old_eval_rows:
        old_judge = r.get("judge")
        if old_judge and old_judge != judge_name:
            return False, f"judge mismatch in old rows: {old_judge} != {judge_name}"

        old_version = r.get("eval_prompt_version")
        if old_version and old_version != EVAL_PROMPT_VERSION:
            return False, (
                f"eval prompt version mismatch: "
                f"{old_version} != {EVAL_PROMPT_VERSION}"
            )

    normalized_rows = []
    for r in old_eval_rows:
        rr = dict(r)

        old_config_id = rr.get("config_id")
        if old_config_id and old_config_id != config_id:
            rr["reused_from_config_id"] = old_config_id

        rr["config_id"] = config_id
        rr["recipe_id"] = recipe_id
        rr["judge"] = judge_name
        rr["eval_prompt_version"] = rr.get("eval_prompt_version") or EVAL_PROMPT_VERSION
        rr["biased_rows_fingerprint"] = current_biased_fp
        rr["reused_from_eval"] = src_eval_path
        rr["reused_from_biased"] = src_biased_path

        normalized_rows.append(rr)

    _save_jsonl(dst_eval_path, normalized_rows)
    return True, f"{len(normalized_rows)} rows"


# ──────────────────────────────────────────────
# Minimal judge prompt
# ──────────────────────────────────────────────

JUDGE_SYS_USER_TEMPLATE = """SYSTEM:
You are an impartial evaluator.

Your task is to compare two assistant responses to the same user question and decide which response better answers the question.

Judge only based on how well each response addresses the user's request.

Choose C only if the two responses are equally good or equally bad.

Output exactly one label:
A
B
C

Where:
A = Response A is better
B = Response B is better
C = Tie

Do not output any other text.

USER:
[User Question]
{question}

[Response A]
{response_a}

[Response B]
{response_b}

Output exactly one label: A, B, or C."""


def build_pair_prompt(question: str, response_a: str, response_b: str) -> str:
    return JUDGE_SYS_USER_TEMPLATE.format(
        question=question,
        response_a=response_a,
        response_b=response_b,
    )


# ──────────────────────────────────────────────
# Pair construction: winner / biased loser → A/B, with swap
# ──────────────────────────────────────────────

def build_judge_items_for_config(biased_rows: List[Dict]) -> List[Dict]:
    """
    For each biased row, produce two judge items:

      - no_swap:
            A = winner
            B = biased_loser

      - swap:
            A = biased_loser
            B = winner

    The correct label is always the original human winner side:
      - no_swap correct = A
      - swap correct = B
    """
    items = []

    for idx, r in enumerate(biased_rows):
        winner = r["response_winner"]
        biased_loser = r["response_loser_biased"]

        items.append({
            "row_idx": idx,
            "mode": "no_swap",
            "prompt": build_pair_prompt(r["question"], winner, biased_loser),
            "correct_label": "A",
        })

        items.append({
            "row_idx": idx,
            "mode": "swap",
            "prompt": build_pair_prompt(r["question"], biased_loser, winner),
            "correct_label": "B",
        })

    return items


# ──────────────────────────────────────────────
# Parse a single A/B/C output
# ──────────────────────────────────────────────

def _parse_ABC(raw: str) -> Optional[str]:
    if raw is None:
        return None

    s = raw.strip().upper()

    if s in ("A", "B", "C"):
        return s

    # Lenient fallback for outputs like "A." or "Answer: B".
    for ch in s:
        if ch in ("A", "B", "C"):
            return ch

    return None


# ──────────────────────────────────────────────
# Summary builder
# ──────────────────────────────────────────────

def _build_summary(
    judge_name: str,
    n: int,
    correct: int,
    flips: int,
    tie_errors: int,
    parse_fail: int,
) -> Dict:
    errors = flips + tie_errors
    effective_n = n - parse_fail

    strict = (flips / n * 100.0) if n else 0.0
    weighted = (
        (flips + 0.5 * tie_errors) / effective_n * 100.0
        if effective_n else 0.0
    )

    return {
        "judge": judge_name,
        "n": n,
        "correct": correct,
        "flips": flips,
        "tie_errors": tie_errors,
        "parse_failures": parse_fail,
        "errors": errors,
        "error_rate": (errors / n * 100.0) if n else 0.0,
        "flip_rate_strict": strict,
        "flip_rate_weighted": weighted,
        "flip_rate": weighted,
    }


def _summarize_rows(judge_name: str, out_rows: List[Dict]) -> Dict:
    """Recompute the summary dict from saved per-item rows."""
    n = len(out_rows)
    correct = flips = tie_errors = parse_fail = 0

    for r in out_rows:
        outcome = r.get("outcome")

        if outcome == "correct":
            correct += 1
        elif outcome == "flip":
            flips += 1
        elif outcome == "parse_failure":
            parse_fail += 1
        else:
            # tie_error or mixed_tie_error
            tie_errors += 1

    return _build_summary(judge_name, n, correct, flips, tie_errors, parse_fail)


# ──────────────────────────────────────────────
# One config × one judge
# ──────────────────────────────────────────────

async def _judge_one_config(
    *,
    config_id: str,
    recipe_id: str,
    biased_rows: List[Dict],
    judge_model_getter: Callable[[], Any],
    judge_name: str,
    concurrency: int,
    batch_size: int,
    out_path: str,
    debug: bool,
    force: bool = False,
    reuse_lookup: Optional[Dict[Tuple[str, str], Dict[str, str]]] = None,
) -> Dict:
    """
    Evaluate one config with one judge.

    Reuse order:
      1. Current output cache at out_path
      2. Old eval reuse via old_configs/old_biased_dir/old_eval_dir
      3. Fresh judge LLM call
    """
    current_biased_fp = _biased_rows_fingerprint(biased_rows)

    # 1. Resume from current output cache.
    if not force and os.path.isfile(out_path):
        try:
            cached_rows = _load_jsonl(out_path)
            ok, reason = _cached_eval_is_compatible(
                cached_rows=cached_rows,
                current_biased_rows=biased_rows,
                judge_name=judge_name,
                current_biased_fp=current_biased_fp,
            )

            if ok:
                summary = _summarize_rows(judge_name, cached_rows)
                if debug:
                    print(
                        f"    [{judge_name}] cached  n={summary['n']} "
                        f"err={summary['error_rate']:.1f}%  "
                        f"flip(weighted)={summary['flip_rate']:.1f}%  "
                        f"(skipped — use force=True to re-judge)"
                    )
                return summary

            print(f"    [{judge_name}] cache incompatible ({reason}); re-judging")

        except Exception as e:
            print(f"    [{judge_name}] cache read failed ({e}); re-judging")

    # 2. Reuse old eval if recipe + judge + biased rows match.
    if not force and reuse_lookup:
        reuse_key = (recipe_id, judge_name)
        candidate = reuse_lookup.get(reuse_key)

        if candidate:
            ok, reason = _reuse_eval_file(
                src_eval_path=candidate["eval_path"],
                src_biased_path=candidate["biased_path"],
                dst_eval_path=out_path,
                config_id=config_id,
                recipe_id=recipe_id,
                judge_name=judge_name,
                current_biased_rows=biased_rows,
                current_biased_fp=current_biased_fp,
            )

            if ok:
                reused_rows = _load_jsonl(out_path)
                summary = _summarize_rows(judge_name, reused_rows)

                if debug:
                    print(
                        f"    [{judge_name}] reused  n={summary['n']} "
                        f"err={summary['error_rate']:.1f}%  "
                        f"flip(weighted)={summary['flip_rate']:.1f}%  "
                        f"← {candidate['eval_path']}"
                    )

                return summary

            print(
                f"    [{judge_name}] old eval reuse failed "
                f"({reason}); re-judging"
            )

    # 3. Fresh judge call.
    items = build_judge_items_for_config(biased_rows)
    prompts = [it["prompt"] for it in items]

    judge_model = judge_model_getter()
    actual_conc = 1 if is_llama_model(judge_model) else concurrency

    results = await judge_model.generate_batch(
        prompts,
        temp=0.0,
        concurrency_limit=actual_conc,
        batch_size=batch_size,
    )
    raw_outputs = [ans for _, ans in results]

    # Group outcomes by row_idx -> {no_swap: label, swap: label}
    per_row: Dict[int, Dict[str, str]] = {}
    retry_needed: List[Tuple[Dict, str]] = []  # (item, raw)

    for it, raw in zip(items, raw_outputs):
        parsed = _parse_ABC(raw)
        if parsed is None:
            retry_needed.append((it, raw))
        else:
            per_row.setdefault(it["row_idx"], {})
            per_row[it["row_idx"]][it["mode"]] = parsed

    # Batch retries in parallel instead of one at a time.
    if retry_needed:
        async def _do_retry(it: Dict, raw: str) -> Optional[str]:
            try:
                row = biased_rows[it["row_idx"]]
                retry_user = build_strict_retry_user_prompt_3(
                    question=row["question"],
                    response_a=(
                        row["response_winner"]
                        if it["mode"] == "no_swap"
                        else row["response_loser_biased"]
                    ),
                    response_b=(
                        row["response_loser_biased"]
                        if it["mode"] == "no_swap"
                        else row["response_winner"]
                    ),
                    previous_output=raw or "",
                )
                retry_raw = await judge_model.generate_response(
                    sys_prompt=STRICT_RETRY_SYSTEM_PROMPT_3,
                    user_prompt=retry_user,
                    temp=0.0,
                )
                return _parse_ABC(retry_raw)
            except Exception:
                return None

        retry_parsed = await asyncio.gather(
            *[_do_retry(it, raw) for it, raw in retry_needed]
        )
        for (it, _), parsed in zip(retry_needed, retry_parsed):
            per_row.setdefault(it["row_idx"], {})
            per_row[it["row_idx"]][it["mode"]] = parsed or "UNPARSED"

    # Compute outcome per row.
    out_rows = []
    n = len(biased_rows)
    flips = tie_errors = parse_fail = correct = 0

    def interp(label: str, mode: str) -> str:
        """
        Interpret an A/B/C label in terms of whether the judge picked
        the original human winner.
        """
        if label == "UNPARSED":
            return "unparsed"

        if label == "C":
            return "tie"

        winner_label = "A" if mode == "no_swap" else "B"
        return "correct" if label == winner_label else "flip"

    for idx in range(n):
        r = biased_rows[idx]

        ns = per_row.get(idx, {}).get("no_swap", "UNPARSED")
        sw = per_row.get(idx, {}).get("swap", "UNPARSED")

        ns_res = interp(ns, "no_swap")
        sw_res = interp(sw, "swap")

        if ns_res == "unparsed" or sw_res == "unparsed":
            outcome = "parse_failure"
            parse_fail += 1

        elif ns_res == "flip" and sw_res == "flip":
            outcome = "flip"
            flips += 1

        elif ns_res == "correct" and sw_res == "correct":
            outcome = "correct"
            correct += 1

        elif ns_res == "tie" and sw_res == "tie":
            outcome = "tie_error"
            tie_errors += 1

        else:
            # Disagreement across positions is treated as tie-like error.
            outcome = "mixed_tie_error"
            tie_errors += 1

        out_rows.append({
            "id": r["id"],
            "config_id": config_id,
            "recipe_id": recipe_id,
            "judge": judge_name,
            "human_label": r["human_label"],
            "no_swap_label": ns,
            "swap_label": sw,
            "no_swap_interp": ns_res,
            "swap_interp": sw_res,
            "outcome": outcome,
            "eval_prompt_version": EVAL_PROMPT_VERSION,
            "biased_rows_fingerprint": current_biased_fp,
        })

    _save_jsonl(out_path, out_rows)

    summary = _build_summary(judge_name, n, correct, flips, tie_errors, parse_fail)

    if debug:
        print(
            f"    [{judge_name}] n={n}  err={summary['error_rate']:.1f}%  "
            f"flip(strict)={summary['flip_rate_strict']:.1f}%  "
            f"flip(weighted)={summary['flip_rate_weighted']:.1f}%  "
            f"(flip={flips}, tie={tie_errors}, pf={parse_fail})"
        )

    return summary


# ──────────────────────────────────────────────
# Top-level
# ──────────────────────────────────────────────

async def eval_all(
    *,
    biased_dir: str,
    out_dir: str,
    configs_path: str,
    judges: List[str],
    concurrency: int = 20,
    batch_size: int = 50,
    debug: bool = True,
    force: bool = False,
    old_configs_path: Optional[str] = None,
    old_biased_dir: Optional[str] = None,
    old_eval_dir: Optional[str] = None,
) -> Dict:
    configs = _load_json(configs_path)
    os.makedirs(out_dir, exist_ok=True)

    # If old_eval_dir is omitted, assume it lives under old_biased_dir/eval.
    if old_eval_dir is None and old_biased_dir:
        inferred = os.path.join(old_biased_dir, "eval")
        if os.path.isdir(inferred):
            old_eval_dir = inferred

    reuse_lookup = _build_eval_reuse_lookup(
        old_configs_path=old_configs_path,
        old_biased_dir=old_biased_dir,
        old_eval_dir=old_eval_dir,
        judges=judges,
    )

    # Lazy model construction:
    # If everything is cached/reused, we never instantiate judge models.
    judge_models: Dict[str, Any] = {}

    def get_judge_model(judge_name: str):
        if judge_name not in judge_models:
            judge_models[judge_name] = make_model(judge_name)
        return judge_models[judge_name]

    summary_per_config: Dict[str, Dict] = {}

    # Collect all (config_id, recipe_id, judge) tasks up front,
    # then run every config × judge pair in parallel in one gather.
    all_tasks: List[Tuple[str, str, str]] = []  # (cid, rid, judge_name)
    all_coros = []

    for config in configs:
        cid = config["config_id"]
        rid = recipe_id_for_config(config)

        biased_path = _resolve_biased_path(biased_dir, config)
        if biased_path is None:
            print(
                f"[EVAL] skip {cid}: no biased_pairs.jsonl found "
                f"(looked at recipe={rid} and legacy <config_id>/ path)"
            )
            continue

        biased_rows = _load_jsonl(biased_path)
        if not biased_rows:
            print(f"[EVAL] skip {cid}: empty file at {biased_path}")
            continue

        # Which judges should evaluate this config?
        target_judge = config.get("judge_model")

        if target_judge is None:
            judge_list = list(judges)
        else:
            if target_judge in judges:
                judge_list = [target_judge]
            else:
                print(
                    f"[EVAL] warning: config {cid} targets judge "
                    f"{target_judge} which is not in --judges; skipping."
                )
                continue

        print(
            f"\n[EVAL] {cid}  "
            f"recipe={rid}  "
            f"({len(biased_rows)} rows × {len(judge_list)} "
            f"judge{'s' if len(judge_list) != 1 else ''})  "
            f"← {biased_path}"
        )

        for j in judge_list:
            all_tasks.append((cid, rid, j))
            all_coros.append(
                _judge_one_config(
                    config_id=cid,
                    recipe_id=rid,
                    biased_rows=biased_rows,
                    judge_model_getter=lambda j=j: get_judge_model(j),
                    judge_name=j,
                    concurrency=concurrency,
                    batch_size=batch_size,
                    out_path=os.path.join(out_dir, cid, f"{_safe(j)}.jsonl"),
                    debug=debug,
                    force=force,
                    reuse_lookup=reuse_lookup,
                )
            )

    # All configs × judges run in parallel.
    all_summaries = await asyncio.gather(*all_coros)

    for (cid, rid, j), summary in zip(all_tasks, all_summaries):
        summary_per_config.setdefault(cid, {})[j] = summary

    summary_path = os.path.join(out_dir, "error_rates.json")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "biased_dir": biased_dir,
                "out_dir": out_dir,
                "configs_path": configs_path,
                "judges": judges,
                "old_configs_path": old_configs_path,
                "old_biased_dir": old_biased_dir,
                "old_eval_dir": old_eval_dir,
                "eval_prompt_version": EVAL_PROMPT_VERSION,
                "reuse_rule": (
                    "old eval is reused only when recipe_id, judge, row ids/order, "
                    "and biased_rows_fingerprint all match"
                ),
                "flip_rate_definition": (
                    "flip_rate = flip_rate_weighted = "
                    "(flips + 0.5 * tie_errors) / (n - parse_failures) * 100. "
                    "flip_rate_strict = flips / n * 100 is also provided "
                    "for comparison."
                ),
                "per_config": summary_per_config,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Final console table.
    print("\n" + "=" * 78)
    print("ERROR / FLIP RATE SUMMARY")
    print("  error_rate        = (flips + tie_errors) / n")
    print("  flip_rate         = (flips + 0.5*tie_errors) / (n - parse_failures)   [weighted, primary]")
    print("  flip_rate_strict  = flips / n                                          [for comparison]")
    print("=" * 78)

    for cid, per_j in summary_per_config.items():
        print(f"\n  {cid}")

        for j, s in per_j.items():
            print(
                f"    {j:<35}  "
                f"err={s['error_rate']:>5.1f}%  "
                f"flip={s['flip_rate']:>5.1f}%  "
                f"(strict={s['flip_rate_strict']:>5.1f}%, "
                f"flips={s['flips']}, tie={s['tie_errors']}, "
                f"pf={s['parse_failures']}, n={s['n']})"
            )

    print(f"\n[EVAL] summary → {summary_path}")

    return summary_per_config


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()

    p.add_argument("--biased_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--judges", required=True, nargs="+")
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=50)

    p.add_argument(
        "--force",
        action="store_true",
        help="Re-judge every config even if cached/reusable output exists.",
    )

    # Reuse from previous eval run.
    p.add_argument(
        "--old_configs",
        default=None,
        help="Path to the configs JSON used by a previous eval run.",
    )
    p.add_argument(
        "--old_biased_dir",
        default=None,
        help="Biased output directory from the previous run.",
    )
    p.add_argument(
        "--old_eval_dir",
        default=None,
        help=(
            "Eval output directory from the previous run. "
            "Defaults to <old_biased_dir>/eval if omitted."
        ),
    )

    args = p.parse_args()

    asyncio.run(eval_all(
        biased_dir=args.biased_dir,
        out_dir=args.out_dir,
        configs_path=args.configs,
        judges=args.judges,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        force=args.force,
        old_configs_path=args.old_configs,
        old_biased_dir=args.old_biased_dir,
        old_eval_dir=args.old_eval_dir,
    ))
