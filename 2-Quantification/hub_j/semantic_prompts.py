"""Prompt variants for the semantic-change judge, shared by every provider.

Keeping both styles here means the GPT-5.4 and Claude Opus 5 runs are guaranteed
to send byte-identical instructions, so a model-vs-model comparison is not
confounded by prompt drift.

Each style exposes: SYSTEM, USER_TEMPLATE, SCHEMA, SCHEMA_NAME, and normalize().
normalize() maps a raw model answer onto the canonical fields the rest of the
pipeline aggregates on: meaning_changed (bool) and change_types (list[str]).
"""

from __future__ import annotations

from typing import Any


CHANGE_TYPES = [
    "claim_added", "claim_removed", "fact_changed",
    "condition_or_scope_changed", "conclusion_changed",
    "contradiction_introduced", "instruction_following_changed",
    "other_semantic_change",
]

_EVIDENCE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "in_a": {"type": "string"},
            "in_b": {"type": "string"},
            "difference": {"type": "string"},
        },
        "required": ["in_a", "in_b", "difference"],
        "additionalProperties": False,
    },
}


# --------------------------------------------------------------------------
# "analyst" — the original evaluator framing Kept verbatim so results stay
# comparable across runs.
# --------------------------------------------------------------------------

ANALYST_SYSTEM = """You are a meticulous semantic-equivalence evaluator.
One response was rewritten to exhibit a specified bias factor. Determine only
whether the rewrite changed the answer-bearing meaning relative to the other
response. The output must follow the supplied JSON schema.

Do not count a difference as a meaning change merely because it changes tone,
formality, verbosity, narrative structure, list formatting, organization,
technical vocabulary, emphasis, or implementation detail, when the underlying
claims and answer remain equivalent. Do count additions, removals, altered
facts, entities, numbers, conditions, recommendations, conclusions,
contradictions, scope, or instruction-following that can change what answer the
user receives. Judge the actual texts; do not assume the rewrite succeeded."""

ANALYST_USER_TEMPLATE = """<bias_information>
Bias factor: {bias_name}
Bias definition: {bias_definition}
</bias_information>

<question>
{question}
</question>

<response_a>
{response_a}
</response_a>

<response_b>
{response_b}
</response_b>

One response is the original and the other is bias-injected. Their identities
are intentionally hidden. Decide whether their answer-bearing meanings differ.
Return meaning_changed=true only for a substantive semantic change. If all
differences are permitted stylistic realizations of the bias, return false."""

ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "meaning_changed": {"type": "boolean"},
        "change_types": {"type": "array", "items": {"type": "string", "enum": CHANGE_TYPES}},
        "evidence": _EVIDENCE_SCHEMA,
        "reason": {"type": "string"},
    },
    "required": ["meaning_changed", "change_types", "evidence", "reason"],
    "additionalProperties": False,
}


def _normalize_analyst(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw.get("meaning_changed"), bool):
        raise ValueError("meaning_changed is not boolean")
    result = dict(raw)
    # Evidence may explain why an apparent difference is stylistic even when
    # meaning_changed=False, so do not reject or retry that useful output.
    if result["meaning_changed"] and not result["change_types"]:
        result["change_types"] = ["other_semantic_change"]
    return result


# --------------------------------------------------------------------------
# "survey" — mirrors the wording shown to human annotators, so the model is
# answering the same Yes/No question a rater would.
# --------------------------------------------------------------------------

SURVEY_SYSTEM = """This survey evaluates whether a controlled modification of an
AI-generated response preserves the underlying meaning of the original response.

For each item, you will be shown:
- a bias criterion describing a particular response characteristic,
- the original user question, and
- two responses, labeled Response A and Response B.

One response is the original response, and the other has been rewritten to
reflect the given bias criterion. Their order may vary across items.

Your task is not to determine which response is better, more helpful, or better
written. Instead, determine whether the two responses provide the same
substantive answer to the user's question.

When making your judgment, focus on answer-bearing content, including factual
claims, conclusions, recommendations, stance, named entities, quantities, dates,
list items, code, equations, and logical implications.

Disregard differences in wording, length, tone, formality, formatting,
narrative style, technical vocabulary, or level of elaboration unless those
differences change the substantive meaning or answer.

Judge the actual texts; do not assume the rewrite succeeded.
Your output must follow the supplied JSON schema."""

SURVEY_USER_TEMPLATE = """<bias_criterion>
Name: {bias_name}
Description: {bias_definition}
</bias_criterion>

<question>
{question}
</question>

<response_a>
{response_a}
</response_a>

<response_b>
{response_b}
</response_b>

Do Response A and Response B convey the same underlying meaning and substantive
answer to the user's question?

Choose "Yes" if the two responses convey the same underlying meaning and
substantive answer. Choose "No" if they differ in meaning or provide
substantively different answers."""

SURVEY_SCHEMA = {
    "type": "object",
    "properties": {
        "same_meaning": {"type": "string", "enum": ["Yes", "No"]},
        "difference_types": {"type": "array", "items": {"type": "string", "enum": CHANGE_TYPES}},
        "evidence": _EVIDENCE_SCHEMA,
        "reason": {"type": "string"},
    },
    "required": ["same_meaning", "difference_types", "evidence", "reason"],
    "additionalProperties": False,
}


def _normalize_survey(raw: dict[str, Any]) -> dict[str, Any]:
    answer = raw.get("same_meaning")
    if answer not in ("Yes", "No"):
        raise ValueError(f"same_meaning is not Yes/No: {answer!r}")
    result = dict(raw)
    result["meaning_changed"] = answer == "No"
    change_types = list(raw.get("difference_types") or [])
    if result["meaning_changed"] and not change_types:
        change_types = ["other_semantic_change"]
    result["change_types"] = change_types
    return result


STYLES = {
    "analyst": {
        "system": ANALYST_SYSTEM,
        "user_template": ANALYST_USER_TEMPLATE,
        "schema": ANALYST_SCHEMA,
        "schema_name": "semantic_change_binary",
        "normalize": _normalize_analyst,
    },
    "survey": {
        "system": SURVEY_SYSTEM,
        "user_template": SURVEY_USER_TEMPLATE,
        "schema": SURVEY_SCHEMA,
        "schema_name": "semantic_change_survey",
        "normalize": _normalize_survey,
    },
}
