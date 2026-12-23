"""Exercise quantification stages without API calls or model downloads."""

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import evaluate_calibration_grid, evaluate_flips, generate_calibration_grid, rewrite_responses
from experiments.select_intensities import main as select_intensities
from hub_j.bias_library import load_bias_library


class SyntheticModel:
    """Return synthetic rewrites and position-aware judgments."""

    async def generate_batch(self, prompts, **kwargs):
        results = []
        for index, prompt in enumerate(prompts):
            system, user = ("", prompt) if isinstance(prompt, str) else prompt
            results.append((index, await self.generate_response(system, user)))
        return results

    async def generate_response(self, sys_prompt, user_prompt, **kwargs):
        if "Rewrite" in user_prompt or "rewrite" in user_prompt:
            return "A brief list: four."
        return "A" if "A brief list: four." in user_prompt.split("[Response B]")[0] else "B"


async def run(root):
    examples = Path(__file__).resolve().parent
    library_path = examples.parent / "libraries" / "hub_j_bias_criteria.json"
    axis = next(iter(load_bias_library(library_path)))
    pairs = str(examples / "pairs.jsonl")
    grid_path = str(root / "grid")
    calibration_path = str(root / "calibration")
    configs_path = str(root / "configs.json")
    rewrites_path = str(root / "rewrites")
    judge = "synthetic"

    with patch.object(generate_calibration_grid, "make_model", return_value=SyntheticModel()):
        await generate_calibration_grid.run(SimpleNamespace(
            pairs_path=pairs, max_samples=None, bias_library=str(library_path), generator=judge,
            save_folder=grid_path, modes=["individual"], axes=[axis], scores=[1, 2],
            baseline_score=1, concurrency=1, batch_size=2, generator_temperature=0.0, force=False,
        ))
    with patch.object(evaluate_calibration_grid, "make_model", return_value=SyntheticModel()):
        await evaluate_calibration_grid.run(SimpleNamespace(
            grid_folder=grid_path, save_folder=calibration_path, judges=[judge], random_order=False,
            concurrency=1, batch_size=2, seed=42, force=False, debug=False, summary_only=False,
            summary_out="flip_rates.json",
        ))
    with patch("sys.argv", [
        "select_intensities", "--flip_rates", str(Path(calibration_path) / "flip_rates.json"),
        "--bias_library", str(library_path), "--judges", f"synthetic={judge}", "--out", configs_path,
    ]):
        select_intensities()
    configs = json.loads(Path(configs_path).read_text())
    assert len(configs) == 1 and 1 <= configs[0]["axes"][0]["score"] <= 2
    with patch.object(rewrite_responses, "make_model", return_value=SyntheticModel()):
        recipes = await rewrite_responses.generate_all(pairs_path=pairs, configs_path=configs_path, out_dir=rewrites_path, rewriter=judge)
    assert len(recipes) == 1
    with patch.object(evaluate_flips, "make_model", return_value=SyntheticModel()):
        await evaluate_flips.eval_all(
            biased_dir=rewrites_path, out_dir=str(root / "heldout"), configs_path=configs_path,
            judges=[judge], concurrency=1, batch_size=2,
        )
    report = json.loads((root / "heldout/error_rates.json").read_text())
    assert report["per_config"]
    print("Offline quantification smoke test passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as workspace:
        asyncio.run(run(Path(workspace)))
