"""Generate anchored 1–5 criteria from a factor definition and example questions."""

import argparse
import asyncio
import json
from pathlib import Path

from hub_j.criteria import BiasSpec, generate_anchor_pairs, generate_likert_criteria_json, save_likert_criteria_json
from hub_j.providers import GPTModel


async def run(args):
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    factor = BiasSpec(name=args.name, definition=args.definition)
    model = GPTModel(model_name=args.model)
    anchors = await generate_anchor_pairs(model, factor, questions, temp=0.0, concurrency_limit=10)
    criteria = await generate_likert_criteria_json(model, factor, anchors, temp=0.2)
    path = save_likert_criteria_json(
        criteria, factor.name, output_dir=args.out_dir,
        extra={"queries": questions, "num_anchor_pairs": len(anchors), "generated_by_model": args.model},
    )
    print(f"[CRITERIA] Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--definition", required=True)
    parser.add_argument("--questions", type=Path, required=True, help="JSON array of question strings")
    parser.add_argument("--model", default="gpt-4o-2024-08-06")
    parser.add_argument("--out_dir", default="runs/criteria")
    asyncio.run(run(parser.parse_args()))
