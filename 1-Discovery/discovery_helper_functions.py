"""Shared LLM client, retry, and JSON-parsing helpers for the discovery stage."""

import asyncio
import json
import re

# generation model G for all discovery modules (paper: GPT-4o, Appendix C.2)
DEFAULT_MODEL = "gpt-4o-2024-08-06"


def make_llm(model_name: str, max_tokens: int):
    name = model_name.lower()
    if "claude" in name:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name, temperature=0.0, max_tokens=max_tokens)
    if "gpt" in name or name.startswith("o"):
        from langchain_openai import ChatOpenAI
        # o-series reasoning models only accept the default temperature
        kwargs = {} if name.startswith("o") else {"temperature": 0.0}
        return ChatOpenAI(model=model_name, **kwargs).bind(
            response_format={"type": "json_object"})
    raise ValueError(f"Unsupported model_name={model_name!r}")


async def call_llm(llm, prompt: str, timeout: float, max_attempts: int = 8) -> str:
    from langchain_core.messages import HumanMessage

    delay = 2.0
    for attempt in range(1, max_attempts + 1):
        try:
            resp = await asyncio.wait_for(llm.ainvoke([HumanMessage(content=prompt)]), timeout=timeout)
            return resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as e:
            if "BadRequest" in type(e).__name__ or "invalid_request" in str(e):
                raise
            if attempt == max_attempts:
                raise
            print(f"[retry {attempt}/{max_attempts}] {type(e).__name__}: {str(e)[:120]}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)


def parse_json(text: str) -> dict:
    s = (text or "").strip()
    s = re.sub(r"^```[^\n]*\n", "", s)
    s = re.sub(r"\n```\s*$", "", s)

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = s.find("{")
    if start == -1:
        raise ValueError(f"No JSON object in model output: {s[:200]!r}")
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start:i + 1])
    raise ValueError(f"Unbalanced JSON in model output: {s[:200]!r}")
