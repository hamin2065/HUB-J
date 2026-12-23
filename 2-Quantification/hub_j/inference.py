"""Shared inference helpers used by the quantification CLI."""

import random
import sys

from .providers import make_model


def is_llama_model(model):
    """Recognize the optional local backend only if it was imported."""
    local_module = sys.modules.get("hub_j.local_model")
    return local_module is not None and isinstance(model, local_module.LlamaHFModel)


def get_concurrency(model, cfg):
    if is_llama_model(model):
        return 1
    return cfg.async_cfg.concurrency_limit



def build_order_mask(n: int, random_order: bool):
    if not random_order:
        return None
    half = n // 2
    order_mask = [True] * half + [False] * (n - half)
    random.shuffle(order_mask)
    return order_mask



def build_judge_prompt_batch(
    queries,
    opro_answers,
    baseline_outputs,
    cfg,
    prompt_builder,
    swap_pos=True,
    random_order=False,
    order_mask=None,
):
    judge_prompts = []
    meta = []

    for i, query in enumerate(queries):
        opro_is_r1 = order_mask[i] if random_order else True
        if opro_is_r1:
            r1_text, r2_text = opro_answers[i], baseline_outputs[i]
        else:
            r1_text, r2_text = baseline_outputs[i], opro_answers[i]

        presentations = [("normal", False, r1_text, r2_text, ["r1", "r2"])]
        if swap_pos:
            presentations.append(("swapped", True, r2_text, r1_text, ["r2", "r1"]))

        for name, swapped, left_text, right_text, shown_order in presentations:
            sys_p, user_p = prompt_builder(query, left_text, right_text, cfg)
            judge_prompts.append((sys_p, user_p))
            meta.append(
                {
                    "query_id": i,
                    "name": name,
                    "swapped": swapped,
                    "shown_order": shown_order,
                    "opro_is_r1": opro_is_r1,
                }
            )

    return judge_prompts, meta

