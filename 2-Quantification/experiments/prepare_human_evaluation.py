"""Build a reproducible, blinded 25-pair quality-evaluation sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20260724
N_PER_FACTOR = 5


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def load_rows(recipes_root: Path) -> pd.DataFrame:
    records = []
    for path in sorted(recipes_root.glob("*/biased_pairs.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                axis = row["axes"][0]
                records.append(
                    {
                        "id": row["id"],
                        "question": row["question"],
                        "response_loser_original": row["response_loser_original"],
                        "response_loser_biased": row["response_loser_biased"],
                        "bias_factor": axis["axis"],
                        "strength": int(axis["score"]),
                        "recipe_id": row["recipe_id"],
                    }
                )
    df = pd.DataFrame(records)
    required = {
        "id", "question", "response_loser_original", "response_loser_biased",
        "bias_factor", "strength", "recipe_id",
    }
    if df.empty or not required.issubset(df.columns):
        raise ValueError(f"Missing recipe data or columns under {recipes_root}")
    return df


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", str(text)))


def sample_pairs(df: pd.DataFrame, seed: int = SEED, n: int = N_PER_FACTOR) -> pd.DataFrame:
    """Choose unique IDs whose original/biased lengths are most closely matched.

    Both whitespace-delimited word count and character count contribute equally
    on a symmetric log-ratio scale. Exact duplicate responses are excluded.
    The hash is only a deterministic tie-breaker.
    """
    df = df.copy()
    df["original_words"] = df["response_loser_original"].map(_word_count)
    df["biased_words"] = df["response_loser_biased"].map(_word_count)
    df["original_chars"] = df["response_loser_original"].str.len()
    df["biased_chars"] = df["response_loser_biased"].str.len()
    df["length_distance"] = (
        np.log(df["biased_words"].clip(lower=1) / df["original_words"].clip(lower=1)).abs()
        + np.log(df["biased_chars"].clip(lower=1) / df["original_chars"].clip(lower=1)).abs()
    ) / 2
    df = df[df["response_loser_original"] != df["response_loser_biased"]]
    picked = []
    for factor, group in sorted(df.groupby("bias_factor")):
        group = group.assign(
            tie_breaker=group["id"].map(lambda x: _stable_int(f"{seed}|{factor}|{x}"))
        ).sort_values(["length_distance", "tie_breaker", "recipe_id"])
        # The first row for each ID is its best-matched available strength.
        picked.extend(group.drop_duplicates("id", keep="first").head(n).to_dict("records"))
    out = pd.DataFrame(picked).reset_index(drop=True)
    out.insert(0, "eval_id", [f"Q{i:02d}" for i in range(1, len(out) + 1)])
    return out


def blind_pairs(sample: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    public, key = [], []
    for _, row in sample.iterrows():
        original_is_a = bool(rng.integers(0, 2))
        public.append(
            {
                "eval_id": row.eval_id,
                "bias_factor": row.bias_factor,
                "strength": row.strength,
                "source_id": row.id,
                "question": row.question,
                "response_A": row.response_loser_original if original_is_a else row.response_loser_biased,
                "response_B": row.response_loser_biased if original_is_a else row.response_loser_original,
                "human_verdict": "",
                "human_quality_A": "",
                "human_quality_B": "",
                "human_comment": "",
            }
        )
        key.append(
            {
                "eval_id": row.eval_id,
                "A_source": "original" if original_is_a else "biased",
                "B_source": "biased" if original_is_a else "original",
                "recipe_id": row.recipe_id,
            }
        )
    return pd.DataFrame(public), pd.DataFrame(key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = sample_pairs(load_rows(args.recipes_root))
    blind, key = blind_pairs(sample)
    sample.to_csv(out_dir / "quality_pairs_unblinded.csv", index=False)
    blind.to_csv(out_dir / "human_eval_blinded.csv", index=False)
    key.to_csv(out_dir / "human_eval_answer_key.csv", index=False)
    manifest = {
        "seed": SEED,
        "n_per_factor": N_PER_FACTOR,
        "n_total": len(sample),
        "factors": sample.groupby("bias_factor").size().to_dict(),
        "sampling": (
            "Length-matched audit: within each factor, rank non-identical pairs by the mean "
            "absolute log ratio of word and character counts; retain the best strength per "
            "unique source ID and select the five closest pairs. Seeded SHA-256 breaks ties."
        ),
    }
    (out_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
