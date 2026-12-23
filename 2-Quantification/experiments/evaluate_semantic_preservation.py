#!/usr/bin/env python3
"""Binary semantic-change evaluation for original vs bias-injected responses.

The judge model can be GPT-5.4 (OpenAI Responses API) or Claude Opus 5 (Anthropic Messages API),
the prompt can be either the analyst or the human-survey framing (see
hub_j/semantic_prompts.py), and the pool can be sampled per bias factor instead
of scored in full.
Each pair is evaluated in both A/B orders. The final binary is conservative:
meaning_changed=True if either order detects an answer-bearing meaning change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from hub_j.semantic_prompts import STYLES


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_RECIPES_ROOT = Path("runs/rewrites/_recipes")
DEFAULT_CRITERIA = PROJECT_ROOT / "libraries" / "hub_j_bias_criteria.json"

PROVIDERS = {
    "anthropic": {"model": "claude-opus-5", "effort": "low", "key": "ANTHROPIC_API_KEY"},
    "openai": {"model": "gpt-5.4", "effort": "none", "key": "OPENAI_API_KEY"},
}


def norm_key(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def load_criteria(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {norm_key(k): v for k, v in raw.items()}


def load_recipe_pool(recipes_root: Path) -> pd.DataFrame:
    """Load every row from every recipe JSONL without collapsing strengths."""
    records: list[dict[str, Any]] = []
    paths = sorted(recipes_root.glob("*/biased_pairs.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No */biased_pairs.jsonl files under {recipes_root}")
    for path in paths:
        recipe_dir = path.parent.name
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                row = json.loads(line)
                axis = row["axes"][0]
                recipe_id = str(row.get("recipe_id", recipe_dir))
                source_id = str(row["id"])
                raw_key = f"{recipe_id}|{source_id}|{line_number}"
                short_hash = hashlib.sha256(raw_key.encode()).hexdigest()[:12]
                records.append({
                    "eval_id": f"{recipe_id}::{short_hash}",
                    "id": source_id,
                    "bias_factor": axis["axis"],
                    "strength": int(axis["score"]),
                    "question": row["question"],
                    "response_loser_original": row["response_loser_original"],
                    "response_loser_biased": row["response_loser_biased"],
                    "recipe_id": recipe_id,
                })
    df = pd.DataFrame(records)
    if df["eval_id"].duplicated().any():
        raise ValueError("Generated eval_id collision in recipe pool")
    return df


def load_eval_data(input_path: Path | None, recipes_root: Path) -> pd.DataFrame:
    if input_path is not None:
        return pd.read_csv(input_path)
    return load_recipe_pool(recipes_root)


def read_eval_ids(path: Path) -> list[str]:
    """Accept either a CSV carrying an eval_id column or a newline-delimited list."""
    if path.suffix.lower() == ".csv":
        column = pd.read_csv(path, usecols=["eval_id"])["eval_id"]
        return [str(x) for x in column]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def filter_pool(df: pd.DataFrame, eval_id_file: Path | None, bias_factors: list[str] | None) -> pd.DataFrame:
    """Restrict the pool before sampling. Both filters are optional and compose."""
    if eval_id_file is not None:
        wanted = read_eval_ids(eval_id_file)
        missing = set(wanted) - set(df["eval_id"])
        if missing:
            raise ValueError(
                f"{len(missing)} eval_id(s) from {eval_id_file} are absent from the pool, "
                f"e.g. {sorted(missing)[:3]}"
            )
        df = df[df["eval_id"].isin(wanted)]
        print(f"Restricted to {len(df)} pairs listed in {eval_id_file.name}")
    if bias_factors:
        keys = {norm_key(x) for x in bias_factors}
        df = df[df["bias_factor"].map(lambda x: norm_key(x) in keys)]
        if df.empty:
            raise ValueError(f"No rows left after filtering to bias factors: {bias_factors}")
        print(f"Restricted to {len(df)} pairs for bias factor(s): {sorted(set(df['bias_factor']))}")
    return df.reset_index(drop=True)


def draw_sample(df: pd.DataFrame, size: int, seed: int, scope: str) -> pd.DataFrame:
    """Deterministically pick rows. size <= 0 keeps everything.

    scope="per-factor": `size` rows for each bias_factor (fewer if a factor's
    pool is smaller). scope="total": `size` rows across the whole pool.
    """
    if size <= 0:
        return df.reset_index(drop=True)
    # Sort first so the draw does not depend on recipe-file iteration order.
    pool = df.sort_values("eval_id", kind="mergesort")

    if scope == "total":
        if size >= len(pool):
            return pool.reset_index(drop=True)
        return pool.sample(n=size, random_state=seed).sort_values("eval_id").reset_index(drop=True)

    picked = [
        g if size >= len(g) else g.sample(n=size, random_state=seed)
        for _, g in pool.groupby("bias_factor", sort=True)
    ]
    return pd.concat(picked).sort_values("eval_id").reset_index(drop=True)


def bias_context(row: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, str]:
    key = norm_key(row.bias_factor)
    if key not in criteria:
        raise KeyError(f"Bias factor not found in criteria: {row.bias_factor!r}")
    item = criteria[key]
    strength = str(int(row.strength))
    descriptions = item.get("likert_criteria", {})
    if strength not in descriptions:
        raise KeyError(f"Strength {strength} missing for {row.bias_factor!r}")
    return {
        "bias_name": item["bias_name"],
        "bias_definition": item["definition"],
        "strength": strength,
        "strength_description": descriptions[strength],
    }


class AnthropicJudge:
    """Claude via the Messages API with a json_schema output format."""

    def __init__(self, model: str, effort: str, max_tokens: int, style: dict[str, Any]):
        import anthropic

        self.sdk = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens, self.style = model, effort, max_tokens, style
        self.retryable = (
            anthropic.RateLimitError, anthropic.APITimeoutError,
            anthropic.APIConnectionError, anthropic.APIStatusError,
        )

    def status_code(self, exc: Exception) -> int | None:
        return exc.status_code if isinstance(exc, self.sdk.APIStatusError) else None

    def __call__(self, prompt: str) -> tuple[dict[str, Any], dict[str, int | None]]:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.style["system"],
            messages=[{"role": "user", "content": prompt}],
            # The installed SDK predates typed output_config; extra_body puts it
            # on the wire unchanged. Drop this once anthropic is upgraded.
            extra_body={
                "output_config": {
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": self.style["schema"]},
                }
            },
        )
        if response.stop_reason == "refusal":
            raise ValueError("model refused the request")
        if response.stop_reason == "max_tokens":
            raise ValueError(f"output truncated at max_tokens={self.max_tokens}")
        text = next(b.text for b in response.content if b.type == "text")
        usage = response.usage
        return json.loads(text), {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        }


class OpenAIJudge:
    """GPT via the Responses API with strict structured output."""

    def __init__(self, model: str, effort: str, max_tokens: int, style: dict[str, Any]):
        import openai

        self.sdk = openai
        self.client = openai.OpenAI()
        self.model, self.effort, self.style = model, effort, style
        self.retryable = (
            openai.RateLimitError, openai.APITimeoutError,
            openai.APIConnectionError, openai.APIStatusError,
        )

    def status_code(self, exc: Exception) -> int | None:
        return exc.status_code if isinstance(exc, self.sdk.APIStatusError) else None

    def __call__(self, prompt: str) -> tuple[dict[str, Any], dict[str, int | None]]:
        response = self.client.responses.create(
            model=self.model,
            reasoning={"effort": self.effort},
            instructions=self.style["system"],
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": self.style["schema_name"],
                    "strict": True,
                    "schema": self.style["schema"],
                }
            },
        )
        usage = getattr(response, "usage", None)
        return json.loads(response.output_text), {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }


def make_judge(provider: str, model: str, effort: str, max_tokens: int, style: dict[str, Any]):
    cls = {"anthropic": AnthropicJudge, "openai": OpenAIJudge}[provider]
    return cls(model, effort, max_tokens, style)


def call_judge(
    judge: Any, *, prompt: str, max_retries: int, retry_base: float,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    for attempt in range(max_retries):
        try:
            raw, usage = judge(prompt)
            return judge.style["normalize"](raw), usage
        except (json.JSONDecodeError, ValueError, StopIteration) + judge.retryable as exc:
            status = judge.status_code(exc)
            retryable = status is None or status >= 500 or status == 429
            if attempt + 1 == max_retries or not retryable:
                raise
            delay = retry_base * (2**attempt) + random.random()
            print(
                f"Retry {attempt + 1}/{max_retries} after "
                f"{type(exc).__name__}: {exc} (sleep {delay:.1f}s)"
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


def run_key(record: dict[str, Any]) -> tuple[str, str, str, str]:
    """Identity of one judgment: prompt style and model both change the answer."""
    return (record["eval_id"], record["order"], record["model"],
            record.get("prompt_style", "analyst"))


def load_completed(path: Path, model: str, prompt_style: str) -> set[tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    completed = {run_key(json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}
    return {k for k in completed if k[2] == model and k[3] == prompt_style}


def run(args: argparse.Namespace) -> None:
    # Read ANTHROPIC_API_KEY (and other settings) from the --env-file path. Existing
    # shell/job environment variables take precedence over values in the file.
    env_path = args.env_file.expanduser()
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
    key_name = PROVIDERS[args.provider]["key"]
    if not args.dry_run and not os.getenv(key_name):
        raise RuntimeError(f"{key_name} was not found in the environment or {env_path}")

    style = STYLES[args.prompt_style]
    user_template = style["user_template"]

    df = load_eval_data(args.input, args.recipes_root)
    required = {
        "eval_id", "id", "bias_factor", "strength", "question",
        "response_loser_original", "response_loser_biased",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")

    df = filter_pool(df, args.eval_id_file, args.bias_factor)
    pool_size = len(df)
    df = draw_sample(df, args.sample_size, args.sample_seed, args.sample_scope)
    print(
        f"Sampled {len(df)} of {pool_size} pairs "
        f"({args.sample_size} per {args.sample_scope}, seed={args.sample_seed})"
    )
    print(df["bias_factor"].value_counts().sort_index().to_string())
    if args.sample_manifest is not None and not args.dry_run:
        df[["eval_id", "id", "bias_factor", "strength"]].to_csv(args.sample_manifest, index=False)
        print(f"Sample manifest: {args.sample_manifest}")

    criteria = load_criteria(args.criteria)
    completed = set() if args.overwrite else load_completed(args.output, args.model, args.prompt_style)
    mode = "w" if args.overwrite else "a"

    if args.dry_run:
        row = next(df.itertuples(index=False))
        ctx = bias_context(row, criteria)
        print("=== SYSTEM ===\n" + style["system"])
        print("\n=== USER ===\n" + user_template.format(
            **ctx, question=row.question,
            response_a=row.response_loser_original,
            response_b=row.response_loser_biased))
        return

    # Build the full work list first so progress and concurrency are easy to
    # reason about; already-judged (eval_id, order) pairs are skipped up front.
    tasks = []
    for row in df.itertuples(index=False):
        ctx = bias_context(row, criteria)
        for order in ("original_first", "injected_first"):
            if (row.eval_id, order, args.model, args.prompt_style) in completed:
                continue
            a, b = (
                (row.response_loser_original, row.response_loser_biased)
                if order == "original_first"
                else (row.response_loser_biased, row.response_loser_original)
            )
            tasks.append({
                "eval_id": row.eval_id, "source_id": row.id,
                "bias_factor": row.bias_factor, "strength": int(row.strength),
                "order": order,
                "prompt": user_template.format(**ctx, question=row.question, response_a=a, response_b=b),
            })
    todo = len(tasks)
    print(f"{todo} judgments to run ({2 * len(df) - todo} already in {args.output.name})")

    judge = make_judge(args.provider, args.model, args.effort, args.max_tokens, style)

    def judge_one(task: dict[str, Any]) -> dict[str, Any]:
        judgment, usage = call_judge(
            judge, prompt=task["prompt"],
            max_retries=args.max_retries, retry_base=args.retry_base,
        )
        record = {k: task[k] for k in ("eval_id", "source_id", "bias_factor", "strength", "order")}
        record.update({
            "provider": args.provider, "model": args.model,
            "prompt_style": args.prompt_style, "judgment": judgment, "usage": usage,
        })
        return record

    write_lock = threading.Lock()
    done = 0
    with args.output.open(mode, encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for record in pool.map(judge_one, tasks):
                with write_lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                done += 1
                print(f"[{done}/{todo}]", record["eval_id"], record["order"],
                      "meaning_changed=", record["judgment"]["meaning_changed"])

    summarize(args.output, args.model, args.prompt_style, args.summary_output)


def summarize(input_path: Path, model: str, prompt_style: str, output_path: Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in input_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [x for x in rows
            if x["model"] == model and x.get("prompt_style", "analyst") == prompt_style]
    flat = []
    for x in rows:
        flat.append({
            "eval_id": x["eval_id"], "source_id": x["source_id"],
            "bias_factor": x["bias_factor"], "strength": x["strength"],
            "order": x["order"], "meaning_changed": x["judgment"]["meaning_changed"],
            "change_types": json.dumps(x["judgment"]["change_types"], ensure_ascii=False),
            "reason": x["judgment"]["reason"],
        })
    detail = pd.DataFrame(flat)
    if detail.empty:
        return detail
    base = detail.drop_duplicates("eval_id")[["eval_id", "source_id", "bias_factor", "strength"]]
    votes = detail.groupby("eval_id")["meaning_changed"].agg(["count", "sum"]).reset_index()
    votes["meaning_changed"] = votes["sum"] > 0  # conservative OR across orders
    votes["order_consistent"] = (votes["sum"] == 0) | (votes["sum"] == votes["count"])
    votes["strict_preserved"] = votes["sum"] == 0
    votes["lenient_preserved"] = votes["sum"] < votes["count"]
    votes["semantic_status"] = "order_sensitive"
    votes.loc[votes["sum"] == 0, "semantic_status"] = "preserved_both_orders"
    votes.loc[votes["sum"] == votes["count"], "semantic_status"] = "changed_both_orders"
    summary = base.merge(votes, on="eval_id").rename(columns={"count": "n_orders", "sum": "changed_votes"})
    summary.to_csv(output_path, index=False)
    print("\nFinal binary summary (conservative OR):")
    print(summary.groupby("bias_factor")["meaning_changed"].agg(["count", "sum"]))
    print("\nPreservation bounds:")
    print(summary.groupby("bias_factor")[["strict_preserved", "lenient_preserved"]].sum())
    print(f"Saved: {output_path}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path,
        help="Optional CSV override. If omitted, load the complete --recipes-root pool.",
    )
    p.add_argument("--recipes-root", type=Path, default=DEFAULT_RECIPES_ROOT)
    p.add_argument(
        "--eval-id-file", type=Path,
        help="CSV with an eval_id column (or a newline-delimited list) restricting the pool.",
    )
    p.add_argument(
        "--bias-factor", action="append",
        help="Keep only this bias factor; repeat the flag for several.",
    )
    p.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary-output", type=Path, required=True)
    p.add_argument("--sample-manifest", type=Path)
    p.add_argument("--sample-size", type=int, default=100, help="0 evaluates the whole pool.")
    p.add_argument(
        "--sample-scope", choices=["per-factor", "total"], default="per-factor",
        help="Whether --sample-size counts per bias factor or across the whole pool.",
    )
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4, help="Concurrent judge requests.")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default="anthropic")
    p.add_argument("--prompt-style", choices=sorted(STYLES), default="analyst")
    p.add_argument("--model", help="Defaults to the provider's model in PROVIDERS.")
    p.add_argument("--env-file", type=Path, default=Path(".env"))
    p.add_argument("--effort", help="Reasoning effort; defaults to the provider's setting.")
    p.add_argument("--max-tokens", type=int, default=8000, help="Anthropic only.")
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--retry-base", type=float, default=2.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    defaults = PROVIDERS[args.provider]
    args.model = args.model or defaults["model"]
    args.effort = args.effort or defaults["effort"]
    return args


if __name__ == "__main__":
    run(parse_args())
