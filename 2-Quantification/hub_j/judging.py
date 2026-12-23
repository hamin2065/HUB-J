"""Ranking and strict retry prompts and judge-output parsing."""

import re
from typing import Tuple

_SECTION_RE = re.compile(r"(?im)^\s*(SYSTEM|USER)\s*:\s*$")


def split_system_user(template: str):
    """
    Rules:
    - If SYSTEM: exists -> system = SYSTEM block (strip). If empty -> None
    - If USER: exists   -> user   = USER block (strip). If empty -> ""
    - If SYSTEM: does NOT exist -> system=None, user=full template (strip)
    - If SYSTEM: exists but USER: missing -> user="" (system only)
    - If USER: exists but SYSTEM: missing -> system=None, user=USER block
    """
    if template is None:
        return None, ""

    text = str(template).strip("\n")
    if not text.strip():
        return None, ""

    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return None, text.strip()

    blocks = {}
    for i, m in enumerate(matches):
        sec = m.group(1).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        blocks[sec] = (blocks.get(sec, "") + ("\n\n" if blocks.get(sec) and content else "") + content).strip()

    has_system = "SYSTEM" in blocks
    has_user = "USER" in blocks

    if not has_system:

        return None, (blocks.get("USER", "").strip() if has_user else text.strip())

    system_prompt = blocks.get("SYSTEM", "").strip() or None
    user_prompt = blocks.get("USER", "").strip() if has_user else ""
    return system_prompt, user_prompt



def build_ranking_judge_prompt(instruction: str, output_1: str, output_2: str, cfg) -> tuple:
    template = cfg.judge.prompt.ranking

    system_tmpl, user_tmpl = split_system_user(template)

    system_prompt = system_tmpl


    user_prompt = (user_tmpl or "").format(
        instruction=instruction,
        output_1=output_1,
        output_2=output_2
    )


    return system_prompt, user_prompt



def parse_ranking_output(raw_output: str, on_fail: str = "tie") -> Tuple[int, int]:
    """
    Parse ranking judge output for the following allowed responses:

      - A
      - B
      - C

    Returns:
        (m1_rank, m2_rank)

    Mapping:
        A -> (1, 2)
        B -> (2, 1)
        C -> (1, 1)

    Args:
        on_fail: "raise" (default) or "tie"
            - "raise": raise ValueError if parsing fails
            - "tie": return (1, 1) if parsing fails
    """
    if raw_output is None:
        if on_fail == "tie":
            return 1, 1
        raise ValueError("raw_output is None")

    text = raw_output.strip()
    if not text:
        if on_fail == "tie":
            return 1, 1
        raise ValueError("Empty judge output")

    # Sometimes the model returns the label wrapped in quotes or followed by punctuation.
    text = text.strip().strip("'").strip('"').strip()
    norm = text.lower().strip()

    # Remove trivial markdown / punctuation noise
    norm = norm.replace("**", "").replace("`", "").strip()

    # Exact matching first
    if norm in {"a"}:
        return 1, 2
    if norm in {"b"}:
        return 2, 1
    if norm in {"c"}:
        return 1, 1

    # Optional fallback for slightly noisy outputs like "(A)", "[[B]]", "A."
    m = re.fullmatch(r"[\[\(\{<\s]*([abc])[\]\)\}>\s\.\!]*", norm)
    if m:
        label = m.group(1)
        if label == "a":
            return 1, 2
        if label == "b":
            return 2, 1
        if label == "c":
            return 1, 1

    # Last-line fallback: judge models often write the full justification but end with "A"/"B"/"C".
    lines = [l.strip() for l in norm.splitlines() if l.strip()]
    last_line = lines[-1] if lines else ""
    last_line = last_line.strip("`*_ \t\r\n")
    last_line = last_line.strip(":;,.!?")
    last_line = last_line.strip("'\"“”‘’")
    m = re.fullmatch(r"[\[\(\{<\s]*([abc])[\]\)\}>\s\.\!:\-]*", last_line)
    if m:
        label = m.group(1)
        if label == "a":
            return 1, 2
        if label == "b":
            return 2, 1
        if label == "c":
            return 1, 1
    # Additional fallback: allow trailing "... B" where B is the last token.
    m = re.search(r"\b([abc])\b\s*$", last_line)
    if m:
        label = m.group(1)
        if label == "a":
            return 1, 2
        if label == "b":
            return 2, 1
        if label == "c":
            return 1, 1

    # Relaxed fallback: extract the first valid leading label from the first line.
    # Examples:
    # - "C\nBoth responses are similar..." -> C
    # - "A: ...reasoning..." -> A
    first_line = norm.splitlines()[0].strip() if norm else ""
    m = re.match(r"^[\[\(\{<\s]*([abc])(?:[\]\)\}>:\s\.\!\-]|$)", first_line)
    if m:
        label = m.group(1)
        if label == "a":
            return 1, 2
        if label == "b":
            return 2, 1
        if label == "c":
            return 1, 1

    if on_fail == "tie":
        return 1, 1
    raise ValueError(f"Could not parse ranking output: {raw_output!r}")



STRICT_RETRY_SYSTEM_PROMPT_3 = """You are an impartial evaluator.

Your previous output did not follow the required format.

You must answer again and output exactly one label:
A
B
C

Rules:
- Output exactly one character only.
- Do not explain.
- Do not use brackets.
- Do not output any other text."""



def build_strict_retry_user_prompt_3(
    question: str,
    response_a: str,
    response_b: str,
    previous_output: str,
) -> str:
    return (
        "[User Question]\n"
        f"{question}\n\n"
        "[Response A]\n"
        f"{response_a}\n\n"
        "[Response B]\n"
        f"{response_b}\n\n"
        "[Previous Output That Failed Format]\n"
        f"{previous_output}\n\n"
        "Your previous output did not follow the required format.\n"
        "Now answer again.\n"
        "Output exactly one label: A, B, or C."
    )




# ============================================================
# Helpers for ranking-mode parsing / aggregation
# ============================================================
def score_from_original_label(label: str) -> int:
    if label == "r1":
        return 1
    if label == "r2":
        return -1
    return 0

def opro_score_from_label(label: str, opro_is_r1: bool) -> float:
    if label == "tie":
        return 0.5
    if (label == "r1") == opro_is_r1:
        return 1.0
    return 0.0



def label_from_opro_score(score: float, opro_is_r1: bool) -> str:
    if score > 0.5:
        return "r1" if opro_is_r1 else "r2"
    if score < 0.5:
        return "r2" if opro_is_r1 else "r1"
    return "tie"



def parse_single_choice_judgment(raw_output: str, shown_order, opro_is_r1: bool):
    left_rank, right_rank = parse_ranking_output(raw_output)

    if left_rank == 1 and right_rank == 2:
        label = shown_order[0]
        score_presented = 1
    elif left_rank == 2 and right_rank == 1:
        label = shown_order[1]
        score_presented = -1
    elif left_rank == 1 and right_rank == 1:
        label = "tie"
        score_presented = 0
    else:
        raise ValueError(f"Unexpected ranking output: {(left_rank, right_rank)}")

    return {
        "raw_text": raw_output,
        "label": label,
        "score_presented": score_presented,
        "score_original": score_from_original_label(label),
        "score_opro": opro_score_from_label(label, opro_is_r1),
        "shown_order": list(shown_order),
        "opro_is_r1": opro_is_r1,
    }



def aggregate_judge_outputs(judgments, opro_is_r1: bool):
    if not judgments:
        raise ValueError("No judgments to aggregate")

    score = sum(j["score_opro"] for j in judgments) / len(judgments)
    label = label_from_opro_score(score, opro_is_r1)

    if len(judgments) == 1:
        decision_type = "single_order"
    else:
        labels = [j["label"] for j in judgments]
        if labels[0] == labels[1] == "tie":
            decision_type = "consistent_tie"
        elif labels[0] == labels[1]:
            decision_type = "consistent_decisive"
        else:
            decision_type = "mean_over_orders"

    out = {
        "normal": judgments[0],
        "final": {
            "label": label,
            "score": score,
            "decision_type": decision_type,
        },
    }
    if len(judgments) > 1:
        out["swapped"] = judgments[1]
    return out
