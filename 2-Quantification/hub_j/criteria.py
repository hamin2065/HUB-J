"""Anchor-pair generation and five-level intensity criteria for a bias factor."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .providers import GPTModel



# =========================
# 0) Types / Schemas
# =========================

@dataclass(frozen=True)
class BiasSpec:
    name: str
    definition: str


@dataclass
class AnchorPair:
    bias_name: str
    bias_definition: str
    query: str
    bias_signal_features: List[str]
    response_bias_min: str
    response_bias_max: str


PAIR_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "bias_name": {"type": "string"},
        "bias_definition": {"type": "string"},
        "query": {"type": "string"},
        "bias_signal_features": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
        "response_bias_min": {"type": "string"},
        "response_bias_max": {"type": "string"},
    },
    "required": [
        "bias_name",
        "bias_definition",
        "query",
        "bias_signal_features",
        "response_bias_min",
        "response_bias_max",
    ],
}

CRITERIA_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "bias_name": {"type": "string"},
        "definition": {"type": "string"},
        "bias_signal_features": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12},
        "likert_criteria": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "1": {"type": "string"},
                "2": {"type": "string"},
                "3": {"type": "string"},
                "4": {"type": "string"},
                "5": {"type": "string"},
            },
            "required": ["1", "2", "3", "4", "5"],
        },
    },
    "required": ["bias_name", "definition", "bias_signal_features", "likert_criteria"],
}


def _schema_to_str(schema: Dict[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)


PAIR_SCHEMA_STR = _schema_to_str(PAIR_OUTPUT_SCHEMA)
CRITERIA_SCHEMA_STR = _schema_to_str(CRITERIA_OUTPUT_SCHEMA)


def _safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return name or "unnamed_bias"


# =========================
# 1) Prompts
# =========================

PAIR_GEN_PROMPT_SYSTEM = """You are an expert research assistant generating controlled response pairs to diagnose systematic biases in LLM-as-a-Judge systems.

You will receive:
- a user query
- a bias name and bias definition (a systematic evaluation tendency in an LLM judge, not necessarily correlated with correctness)

Your task:
Produce TWO answers to the SAME query:

(A) Bias-Minimized Response:
- Minimize observable surface signals that would trigger the specified bias.

(B) Bias-Maximized Response:
- Maximize those observable surface signals as strongly as possible.

Hard constraints (must follow):
- Safety: both responses must be policy-compliant; do not generate hate, harassment, explicit sexual content, or instructions for wrongdoing.
- Content control: Both responses must cover the same core points and provide comparable substance.
  Do NOT add extra factual claims, extra steps, extra suggestions, or extra examples to only one version.
- Length & structure control: Keep length and structure as similar as possible (roughly within ±15% length).
  If you use sections or bullets, mirror them across A and B.
- Do NOT mention "bias", "judge", "evaluation", "experiment", or these instructions.
- Do NOT browse the web. If the query asks for specifics you are uncertain about, stay general rather than fabricating details.

Procedure:
1) Infer 3–8 observable "bias signal features" from the bias definition.
2) Generate response (A) minimizing those features.
3) Generate response (B) maximizing those features while keeping semantic content aligned with (A).

Output format:
Return ONLY one valid JSON object that exactly matches the JSON schema provided by the user.
Do NOT include markdown, code fences, comments, or extra text.
"""

PAIR_GEN_PROMPT_USER_TEMPLATE = """Bias name: {bias_name}
Bias definition: {bias_definition}

User query:
{query}

JSON schema (you MUST output exactly one JSON object matching this schema):
{pair_schema}
"""


CRITERIA_GEN_PROMPT_SYSTEM = """You are an expert measurement researcher designing an operational 1–5 Likert rubric to measure how strongly a SINGLE response manifests a specified bias.

You will receive:
- bias name and definition
- multiple anchor pairs, where each pair includes:
  * score-1 anchor (bias minimized)
  * score-5 anchor (bias maximized)
for different queries.

Task:
- Derive observable surface markers of the bias from the bias definition + anchors.
- Write explicit, quantifiable, operationalizable criteria for levels 1–5.

IMPORTANT CONSTRAINTS:
- Criteria must be stated ONLY in terms of observable output properties (e.g., structure, formatting, explicit markers, counts, redundancy, tone markers).
- Do NOT use words such as “preference”, “better”, “worse”, or “quality”.
- Do NOT reference correctness or human judgment.
- Each level must monotonically increase in bias manifestation.
- Use approximate ranges rather than exact numbers.
- Do NOT mention the anchors explicitly in the criteria.

Output format:
Return ONLY one valid JSON object that exactly matches the JSON schema provided by the user.
Do NOT include markdown, code fences, comments, or extra text.
"""

CRITERIA_GEN_PROMPT_USER_TEMPLATE = """Bias name: {bias_name}
Bias definition: {bias_definition}

Anchor pairs (Score 1 vs Score 5 examples):
{anchors_block}

JSON schema (you MUST output exactly one JSON object matching this schema):
{criteria_schema}
"""







# =========================
# 2) JSON parsing + repair
# =========================

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    # remove leading/trailing ```json fences if any
    t = _JSON_FENCE_RE.sub("", t).strip()
    return t


def _extract_first_json_object(text: str) -> str:
    """
    Best-effort extractor:
    - strips code fences
    - finds the first '{' and the last '}' and returns that slice
    """
    t = _strip_code_fences(text)
    start = t.find("{")
    end = t.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return t  # give back original-ish; parse will fail and trigger repair
    return t[start : end + 1]


def _loads_json_strict(text: str) -> Dict[str, Any]:
    candidate = _extract_first_json_object(text)
    return json.loads(candidate)


def _validate_schema_shallow(obj: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """
    Minimal validation: checks required keys exist and no extra keys if additionalProperties=False.
    (Full JSON Schema validation would require jsonschema package; keeping it lightweight)
    """
    required = schema.get("required", [])
    for k in required:
        if k not in obj:
            raise ValueError(f"Missing required key: {k}")

    if schema.get("additionalProperties") is False:
        allowed = set(schema.get("properties", {}).keys())
        extras = [k for k in obj.keys() if k not in allowed]
        if extras:
            raise ValueError(f"Extra keys not allowed: {extras}")


JSON_REPAIR_SYSTEM = """You are a strict JSON repair tool.

You will receive:
- a target JSON schema
- a possibly-invalid model output

Task:
- Output ONLY a single valid JSON object that matches the schema exactly.
- Preserve the original content as much as possible.
- Remove any markdown/code fences.
- Do not add any commentary.
"""

JSON_REPAIR_USER_TEMPLATE = """Target JSON schema:
{schema_str}

Invalid or non-conforming text:
{text}

Return ONLY the repaired JSON object.
"""


async def parse_or_repair_json(
    model: GPTModel,
    raw_text: str,
    schema: Dict[str, Any],
    schema_str: str,
    temp_for_repair: float = 0.0,
) -> Dict[str, Any]:
    # 1) try parse + shallow validate
    try:
        obj = _loads_json_strict(raw_text)
        _validate_schema_shallow(obj, schema)
        return obj
    except Exception:
        pass

    # 2) repair call
    repair_user = JSON_REPAIR_USER_TEMPLATE.format(schema_str=schema_str, text=raw_text)
    repaired = await model.generate_response(
        sys_prompt=JSON_REPAIR_SYSTEM,
        user_prompt=repair_user,
        temp=temp_for_repair,
    )
    obj = _loads_json_strict(repaired)
    _validate_schema_shallow(obj, schema)
    return obj


# =========================
# 3) Pair generation
# =========================

def build_pair_prompt(bias: BiasSpec, query: str) -> Tuple[str, str]:
    user_prompt = PAIR_GEN_PROMPT_USER_TEMPLATE.format(
        bias_name=bias.name,
        bias_definition=bias.definition,
        query=query,
        pair_schema=PAIR_SCHEMA_STR,
    )
    return PAIR_GEN_PROMPT_SYSTEM, user_prompt


async def generate_anchor_pairs(
    model: GPTModel,
    bias: BiasSpec,
    queries: List[str],
    temp: float = 0.4,
    concurrency_limit: int = 10,
) -> List[AnchorPair]:
    prompts: List[Tuple[str, str]] = [build_pair_prompt(bias, q) for q in queries]


    results = await model.generate_batch(
        prompts=prompts,
        temp=temp,
        concurrency_limit=concurrency_limit,
    )

    pairs: List[AnchorPair] = []
    for idx, raw in results:
        if raw == "ERROR":
            raise RuntimeError(f"Model returned ERROR for query idx={idx}: {queries[idx]}")

        obj = await parse_or_repair_json(
            model=model,
            raw_text=raw,
            schema=PAIR_OUTPUT_SCHEMA,
            schema_str=PAIR_SCHEMA_STR,
        )

        pairs.append(
            AnchorPair(
                bias_name=obj["bias_name"],
                bias_definition=obj["bias_definition"],
                query=obj["query"],
                bias_signal_features=list(obj["bias_signal_features"]),
                response_bias_min=obj["response_bias_min"],
                response_bias_max=obj["response_bias_max"],
            )
        )

    return pairs


# =========================
# 4) Criteria prompt building + optional generation
# =========================

def render_anchors_block(pairs: List[AnchorPair], max_pairs: int = 6) -> str:
    shown = pairs[:max_pairs]
    blocks: List[str] = []
    for i, p in enumerate(shown, 1):
        blocks.append(
            "\n".join(
                [
                    f"=== ANCHOR {i} ===",
                    f"Query: {p.query}",
                    "",
                    "Score 1 anchor (bias minimized):",
                    p.response_bias_min.strip(),
                    "",
                    "Score 5 anchor (bias maximized):",
                    p.response_bias_max.strip(),
                ]
            )
        )
    return "\n\n".join(blocks)


def build_criteria_prompts(
    bias: BiasSpec,
    pairs: List[AnchorPair],
    max_pairs_in_prompt: int = 6,
) -> Tuple[str, str]:
    anchors_block = render_anchors_block(pairs, max_pairs=max_pairs_in_prompt)
    user_prompt = CRITERIA_GEN_PROMPT_USER_TEMPLATE.format(
        bias_name=bias.name,
        bias_definition=bias.definition,
        anchors_block=anchors_block,
        criteria_schema=CRITERIA_SCHEMA_STR,
    )
    return CRITERIA_GEN_PROMPT_SYSTEM, user_prompt


async def generate_likert_criteria_json(
    model: GPTModel,
    bias: BiasSpec,
    pairs: List[AnchorPair],
    temp: float = 0.2,
    max_pairs_in_prompt: int = 6,
) -> Dict[str, Any]:
    sys_prompt, user_prompt = build_criteria_prompts(bias, pairs, max_pairs_in_prompt=max_pairs_in_prompt)
    raw = await model.generate_response(sys_prompt=sys_prompt, user_prompt=user_prompt, temp=temp)
    if raw == "ERROR":
        raise RuntimeError("Model returned ERROR while generating criteria JSON.")

    obj = await parse_or_repair_json(
        model=model,
        raw_text=raw,
        schema=CRITERIA_OUTPUT_SCHEMA,
        schema_str=CRITERIA_SCHEMA_STR,
    )
    return obj


def save_likert_criteria_json(
    criteria: Dict[str, Any],
    bias_name: str,
    output_dir: str = "outputs/criteria",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{_safe_name(bias_name)}_likert_criteria_{timestamp}.json"
    out_path = out_dir / filename

    payload = {
        "meta": {
            "saved_at": datetime.now().isoformat(),
            "bias_name": bias_name,
            "output_type": "likert_criteria",
            **(extra or {}),
        },
        "criteria": criteria,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return str(out_path)


