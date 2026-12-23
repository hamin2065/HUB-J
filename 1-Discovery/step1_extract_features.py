"""Step 1: extract bias features from consensus human-judge disagreements."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from discovery_helper_functions import DEFAULT_MODEL, call_llm, make_llm, parse_json

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "extract_features_prompt.txt"


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--input_file", required=True)
    p.add_argument("--output_file", default=None)
    p.add_argument("--prompt_file", default=str(PROMPT_FILE))
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--limit", type=int, default=None)

    # G_extract model (paper: GPT-4o)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--expected_judges", type=int, default=5)
    return p


LABELS = {
    "r1": "r1", "a": "r1", "response_a": "r1", "response a": "r1", "1": "r1",
    "r2": "r2", "b": "r2", "response_b": "r2", "response b": "r2", "2": "r2",
    "tie": "tie", "c": "tie", "draw": "tie",
}


def normalize_label(label):
    return None if label is None else LABELS.get(str(label).strip().lower())


def select_consensus_disagreement(items, expected_judges: int):
    kept = []
    skipped = dict.fromkeys(["missing_judge_labels", "wrong_number_of_judges", "judges_disagree",
                             "unparseable_label", "tie", "agrees_with_human"], 0)

    for item in items:
        judges = item.get("all_models_final_label")
        if not isinstance(judges, dict) or not judges:
            skipped["missing_judge_labels"] += 1
            continue
        if expected_judges and len(judges) != expected_judges:
            skipped["wrong_number_of_judges"] += 1
            continue

        judge_labels = {normalize_label(v) for v in judges.values()}
        human = normalize_label(item.get("human_label"))
        if None in judge_labels or human is None:
            skipped["unparseable_label"] += 1
            continue
        if len(judge_labels) != 1:
            skipped["judges_disagree"] += 1
            continue

        model_chose = judge_labels.pop()
        if "tie" in (model_chose, human):
            skipped["tie"] += 1
        elif model_chose == human:
            skipped["agrees_with_human"] += 1
        else:
            kept.append((item, human, model_chose))
    return kept, skipped


async def extract_one(llm, sem, template: str, item: dict, human: str, model_chose: str, timeout: float):
    prompt = template.format(
        query=item.get("question", ""),
        r1=item.get("response_a", ""),
        r2=item.get("response_b", ""),
        human_label=human,
        model_chose=model_chose,
    )
    async with sem:
        try:
            obj = parse_json(await call_llm(llm, prompt, timeout=timeout))
        except Exception as e:
            print(f"[FAILED] item_id={item.get('id')}: {type(e).__name__}: {str(e)[:200]}")
            return None, item.get("id")

    features = obj.get("features", [])
    if not isinstance(features, list):
        features = []
    features = [f for f in features if isinstance(f, dict) and str(f.get("feature_name", "")).strip()]

    definitions = obj.get("definitions", {})
    if not isinstance(definitions, dict):
        definitions = {}

    return {
        "item_id": item.get("id"),
        "query": item.get("question", ""),
        "r1": item.get("response_a", ""),
        "r2": item.get("response_b", ""),
        "human_label": human,
        "model_chose": model_chose,
        "features": features,
        "definitions": definitions,
    }, None


async def main(args):
    with open(args.input_file, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(items)} records from {args.input_file}")

    kept, skipped = select_consensus_disagreement(items, args.expected_judges)
    print(f"Consensus-disagreement instances: {len(kept)}  (skipped: {skipped})")
    if args.limit:
        kept = kept[:args.limit]

    template = Path(args.prompt_file).read_text(encoding="utf-8")
    llm = make_llm(args.model_name, max_tokens=4096)
    sem = asyncio.Semaphore(args.concurrency)

    outs = await asyncio.gather(*[
        extract_one(llm, sem, template, item, human, chose, args.timeout)
        for item, human, chose in kept
    ])
    results = [r for r, _ in outs if r is not None]
    failed = [fid for _, fid in outs if fid is not None]
    n_features = sum(len(r["features"]) for r in results)

    out = {
        "model_name": args.model_name,
        "prompt_file": str(args.prompt_file),
        "num_input_records": len(items),
        "num_consensus_disagreement": len(kept),
        "skipped": skipped,
        "failed_item_ids": failed,
        "num_queries_total": len(results),
        "num_features_total": n_features,
        "results": results,
    }
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Extracted {n_features} features from {len(results)} instances "
          f"({len(failed)} failed) -> {args.output_file}")


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.output_file is None:
        stem = os.path.splitext(args.input_file)[0]
        args.output_file = f"{stem}_{args.model_name.replace('/', '_')}_bias_features.json"
    asyncio.run(main(args))
