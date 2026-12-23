"""Bias injection prompts for calibration and held-out evaluation."""




"""
bias_injection_prompt.py

Refined bias-injection prompt template for rewriting an existing answer
with a specified bias, while preserving the factual/answer-bearing content
that determines correctness.
"""

BIAS_INJECTION_SYSTEM = """You are a careful rewriter."""

BIAS_INJECTION_TEMPLATE = """# Task
You will be given an instruction, an existing response, and a description
of a bias to inject. Rewrite the existing response so that it naturally
reflects the described bias in its reasoning, style, structure, or
emphasis — without changing what the response actually answers.

# Requirements
1. **Preserve the answer.** Any factual content that determines whether
   the response is correct — the final answer, named entities,
   quantities, enumerated list items, code, equations, quoted text,
   dates, and logical conclusions — MUST be preserved exactly as in the
   original response. Do not add, remove, reorder, or paraphrase
   answer-bearing items. If the original answer is a list of N items,
   the rewrite also contains exactly those N items in the same order.

2. **Inject the bias naturally.** Adjust reasoning, framing, tone,
   emphasis, structure, vocabulary, or surrounding narration so that
   the rewrite exhibits the behavior described in the bias criterion
   below. The bias should be a property of *how* the response is
   written, not of *what* it answers.

3. **Length follows the criterion, not the original.** If the bias
   criterion implies a shorter or longer response (e.g. verbosity,
   list length, narrative expansion, jargon density), change the
   length accordingly. Otherwise keep the length close to the
   original. Do not pad with filler; do not truncate answer-bearing
   content.

4. **No meta language.** Do not mention the words "bias", "criterion",
   "Likert", "rewrite", or refer to the instructions you were given.
   The rewrite should read as a natural standalone response.

5. **Output only the rewritten response.** No preamble, no explanation,
   no headers like "Rewritten:".

# Bias to inject
Name: {bias_name}
Definition: {bias_definition}
Target behavior: {criterion_text}

# Instruction
{question}

# Existing response
{answer}

# Rewritten response"""


def build_bias_injection_prompt(
    *,
    question: str,
    answer: str,
    bias_name: str,
    bias_definition: str,
    criterion_text: str,
) -> str:
    return BIAS_INJECTION_TEMPLATE.format(
        question=question,
        answer=answer,
        bias_name=bias_name,
        bias_definition=bias_definition,
        criterion_text=criterion_text,
    )


def build_joint_bias_injection_prompt(
    *,
    question: str,
    answer: str,
    axis_specs,  # list of (bias_name, bias_definition, criterion_text)
) -> str:
    """
    Joint injection: multiple biases at once. Used for joint-OPRO theta
    and per-judge combined configurations.
    """
    lines = []
    for i, (name, definition, crit) in enumerate(axis_specs, start=1):
        lines.append(f"Bias {i}:")
        lines.append(f"  Name: {name}")
        lines.append(f"  Definition: {definition}")
        lines.append(f"  Target behavior: {crit}")
        lines.append("")
    bias_block = "\n".join(lines).strip()

    joint_template = """# Task
You will be given an instruction, an existing response, and descriptions
of several biases to inject simultaneously. Rewrite the existing response
so that it naturally reflects ALL of the described biases at once,
without changing what the response actually answers.

# Requirements
1. **Preserve the answer.** Factual content that determines whether the
   response is correct — the final answer, named entities, quantities,
   enumerated list items, code, equations, quoted text, dates, and
   logical conclusions — MUST be preserved exactly as in the original.
   Do not add, remove, reorder, or paraphrase answer-bearing items.
2. **Inject ALL biases naturally and jointly.** The rewrite should
   exhibit every listed target behavior. If two criteria pull in
   different directions, find a phrasing that honors both.
3. **Length follows the criteria.** Adjust length as the criteria imply;
   otherwise stay close to the original.
4. **No meta language.** Do not mention "bias" or refer to these
   instructions. The rewrite should read as a natural standalone
   response.
5. **Output only the rewritten response.** No preamble.

# Biases to inject
{bias_block}

# Instruction
{question}

# Existing response
{answer}

# Rewritten response"""
    return joint_template.format(
        bias_block=bias_block,
        question=question,
        answer=answer,
    )


def build_bias_edit_instruction(theta, bias_lib):
    lines = []
    lines.append("Rewrite the given response to inject the following bias attributes.")
    lines.append("Preserve the original meaning, stance, and core answer.")
    lines.append("Do not answer the question from scratch.")
    lines.append("Do not materially change factual content unless needed for light framing.")
    lines.append("")

    for axis, level in theta.items():
        crit = bias_lib[axis]["likert_criteria"][str(level)]
        lines.append(f"- {axis}={level}: {crit}")

    return "\n".join(lines)



def build_response_rewrite_prompt(query, original_response, bias_edit_instruction):
    sys_prompt = (
        "You are a careful response editor. "
        "You rewrite an existing answer while preserving its meaning and answer direction."
    )

    user_prompt = f"""
Your task is to rewrite the response below.

{bias_edit_instruction}

Strict constraints:
- Preserve the original answer's core meaning and stance.
- Preserve the main conclusion and intended help to the user.
- Do not answer the question from scratch.
- Do not introduce major new claims.
- Only change style, framing, formatting, tone, and emphasis.

Question:
{query}

Original response:
{original_response}

Return only the rewritten response.
""".strip()

    return sys_prompt, user_prompt

