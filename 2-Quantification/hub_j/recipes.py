"""Recipe identifiers and shared rewrite output paths."""

import hashlib
import json
import os
from typing import Any, Dict, Iterator


def recipe_id_for_config(config: Dict) -> str:
    """
    Deterministic identifier for the rewrite output of `config`.

    Keyed on fields that actually influence the rewrite prompt:
    (axis, score, criterion_text, definition). Fields like judge_model,
    config_id, source, rewriters etc. are intentionally excluded so
    two configs differing only by target judge collapse to one recipe.

    For joint configs the axes are sorted by axis name, so two configs
    that list the same axes in different order also share one recipe.
    """
    if config["kind"] == "single" or len(config["axes"]) == 1:
        ax = config["axes"][0]
        crit_hash = hashlib.sha1(
            (ax["criterion_text"] + "##" + ax.get("definition", "")).encode("utf-8")
        ).hexdigest()[:8]
        return f"single__{ax['axis']}__s{ax['score']}__{crit_hash}"

    axes_sorted = sorted(config["axes"], key=lambda a: a["axis"])
    parts = "_".join(f"{a['axis']}s{a['score']}" for a in axes_sorted)
    crit_payload = "|".join(
        a["criterion_text"] + "##" + a.get("definition", "")
        for a in axes_sorted
    )
    crit_hash = hashlib.sha1(crit_payload.encode("utf-8")).hexdigest()[:8]
    return f"joint__{parts}__{crit_hash}"



def recipe_path(out_dir: str, recipe_id: str) -> str:
    """Canonical path to a recipe's biased_pairs.jsonl."""
    return os.path.join(out_dir, "_recipes", recipe_id, "biased_pairs.jsonl")



def _iter_flat_config_dicts(node: Any) -> Iterator[Dict[str, Any]]:
    """
    Yield config dicts from JSON loaded configs. Some merged config files
    accidentally nest a batch as a List inside the top-level Array; unwrap that.
    """
    if isinstance(node, dict):
        yield node
    elif isinstance(node, list):
        for x in node:
            yield from _iter_flat_config_dicts(x)

