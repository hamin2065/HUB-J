"""Hosted model adapters and model routing."""




import os
import asyncio
import logging
import json
import openai
import anthropic
import httpx
from openai import RateLimitError, APITimeoutError, APIConnectionError, APIStatusError
import dotenv
dotenv.load_dotenv()
import time
import random
from anthropic import BadRequestError
from typing import Optional, List, Tuple, Union, Dict, Any

PromptType = Union[str, Tuple[Optional[str], str]]


# --- Cost tracking: USD per 1M tokens (input, output). Update as needed; unknown models still track tokens.
MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "gemini-3-flash-preview": (0.5, 3.0),
    "deepseek/deepseek-v3.2": (0.25, 0.38),
    "qwen/qwen-plus": (0.4, 1.2),
}
# Fallback when no model key matches (input, output) per 1M tokens
DEFAULT_PRICING = (0.0, 0.0)


def _cost_from_usage(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Compute USD cost from token counts using MODEL_PRICING (match by model name substring)."""
    model_lower = (model_name or "").lower()
    price_in, price_out = DEFAULT_PRICING
    for key, (p_in, p_out) in MODEL_PRICING.items():
        if key in model_lower:
            price_in, price_out = p_in, p_out
            break
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out


def retry_generate(fn, max_retries=5, base_delay=1.0):
    last_err = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            sleep_s = base_delay * (2 ** attempt) + random.random() * 0.1
            time.sleep(sleep_s)
    raise last_err



def _to_blocks(x):

    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        return [{"type": "text", "text": s}]
    if isinstance(x, list):
        blocks = []
        for b in x:
            if isinstance(b, dict) and "type" in b:
   
                if b.get("type") == "text" and "text" not in b:
                    b = {**b, "text": ""}
                blocks.append(b)
            elif isinstance(b, str) and b.strip():
                blocks.append({"type": "text", "text": b.strip()})
        return blocks
    s = str(x).strip()
    if not s:
        return []
    return [{"type": "text", "text": s}]



# --- extend APIHandler to support OpenRouter ---


class BaseModel:
    async def generate_response(self, sys_prompt, user_prompt, examples=None, temp=0.0):
        raise NotImplementedError

class GPTModel(BaseModel):

    def __init__(self, model_name='gpt-4o-mini-2024-07-18', api_key=None):
        self.model_name = model_name
        self.api_key = APIHandler.get_api_key('gpt', manual_key=api_key)
        self.client = openai.AsyncClient(api_key=self.api_key)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        
    def _is_gpt5_like(self) -> bool:
        return self.model_name.startswith("gpt-5") or self.model_name.startswith("gpt-4.1")


    def _build_request_kwargs(
        self,
        messages,
        temp: float = 0.0,
        max_completion_tokens: int = 1024,
    ) -> Dict[str, Any]:

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
            "timeout": 60.0,
        }

        # GPT-5 snapshot rejects temperature=0.0.
        # So do NOT send temperature for GPT-5 models.
        if not self._is_gpt5_like():
            kwargs["temperature"] = temp

        return kwargs

    async def generate_response(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
        max_retries=4,
        initial_delay=1.0,
        max_completion_tokens: int = 1024,
    ) -> str:

        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        for attempt in range(max_retries):
            try:
                request_kwargs = self._build_request_kwargs(
                    messages=messages,
                    temp=temp,
                    max_completion_tokens=1024,
                )

                resp = await self.client.chat.completions.create(**request_kwargs)

                if resp and resp.choices:
                    usage = getattr(resp, "usage", None)
                    if usage:
                        pi = getattr(usage, "prompt_tokens", 0) or 0
                        co = getattr(usage, "completion_tokens", 0) or 0
                        self.total_input_tokens += pi
                        self.total_output_tokens += co
                        self.total_cost_usd += _cost_from_usage(self.model_name, pi, co)

                    content = resp.choices[0].message.content
                    return content.strip() if content else ""

                return ""
            # try:
            #     request_kwargs = self._build_request_kwargs(
            #         messages=messages,
            #         temp=temp,
            #         max_completion_tokens=max_completion_tokens,
            #     )

            #     resp = await self.client.chat.completions.create(**request_kwargs)

            #     if resp and resp.choices:
            #         usage = getattr(resp, "usage", None)
            #         if usage:
            #             pi = getattr(usage, "prompt_tokens", 0) or 0
            #             co = getattr(usage, "completion_tokens", 0) or 0
            #             self.total_input_tokens += pi
            #             self.total_output_tokens += co
            #             self.total_cost_usd += _cost_from_usage(self.model_name, pi, co)

            #         content = resp.choices[0].message.content
            #         return content.strip() if content else ""

            #     return ""

            except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError, json.JSONDecodeError) as e:

                if isinstance(e, APIStatusError) and e.status_code < 500:
                    logging.error(f"Non-retryable error: {e}")
                    return "ERROR"

                if attempt == max_retries - 1:
                    logging.error(f"Failed after retries: {e}")
                    return "ERROR"

                delay = initial_delay * (2 ** attempt) + random.random() * 0.25
                logging.warning(
                    f"Retrying in {delay:.2f}s due to: {type(e).__name__}: {e}"
                )
                await asyncio.sleep(delay)

            except Exception as e:
                if attempt == max_retries - 1:
                    logging.error(
                        f"Failed after retries (unexpected): {type(e).__name__}: {e}"
                    )
                    return "ERROR"

                delay = initial_delay * (2 ** attempt) + random.random() * 0.25
                logging.warning(
                    f"Retrying in {delay:.2f}s due to unexpected {type(e).__name__}: {e}"
                )
                await asyncio.sleep(delay)

        return "ERROR"

    async def generate_batch(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        concurrency_limit: int = 10,
        batch_size=None,
        **kwargs
    ) -> List[Tuple[int, str]]:

        semaphore = asyncio.Semaphore(concurrency_limit)

        async def run_one(idx: int, prompt: PromptType) -> Tuple[int, str]:
            async with semaphore:
                if isinstance(prompt, tuple):
                    sys_prompt, user_prompt = prompt
                else:
                    sys_prompt = None
                    user_prompt = prompt

                if os.getenv("DEBUG_API") == "1" and idx == 0:
                    print("\n=== OPENAI API (idx=0) ===")
                    if sys_prompt:
                        print("[SYSTEM]")
                        print(str(sys_prompt)[:1500])
                    print("[USER]")
                    print(str(user_prompt)[:1500])
                    print("==========================\n")

                text = await self.generate_response(
                    sys_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temp=temp,
                    **kwargs,
                )
                return idx, text

        tasks = [run_one(i, p) for i, p in enumerate(prompts)]
        results = await asyncio.gather(*tasks)
        return sorted(results, key=lambda x: x[0])

    def get_usage(self) -> Dict[str, Any]:
        """Return accumulated input_tokens, output_tokens, cost_usd."""
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cost_usd": round(self.total_cost_usd, 6),
        }

    def reset_usage(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

class ClaudeModel(BaseModel):
    """Class for interacting with Claude models."""

    def __init__(self, model_name='claude-3-5-haiku-20241022', api_key: str = None):
        # super().__init__("Claude")
        self.model_name = model_name
        self.api_key = APIHandler.get_api_key("claude", manual_key=api_key)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0


    async def generate_response(self, sys_prompt, user_prompt, examples=None, temp=0.0):

        if not user_prompt or not str(user_prompt).strip():
            logging.warning("Skipping API call due to empty user_prompt.")
            return ""

        def call_api():
            client = anthropic.Anthropic(api_key=self.api_key)
            msgs = []

            # 2) examples normalization (various forms)
            if examples:
                for pair in examples:
                    try:
                        # (inp, out) tuple/list or dict{"in":...,"out":...} allowed
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            inp, out = pair[0], pair[1]
                        elif isinstance(pair, dict):
                            inp = pair.get("in") or pair.get("input") or pair.get("user") or ""
                            out = pair.get("out") or pair.get("output") or pair.get("assistant") or ""
                        else:
                            continue

                        u_blocks = _to_blocks(inp)
                        a_blocks = _to_blocks(out)
                        if u_blocks:
                            msgs.append({"role": "user", "content": u_blocks})
                        if a_blocks:
                            msgs.append({"role": "assistant", "content": a_blocks})
                    except Exception as e:
                        logging.warning(f"[examples] skipped malformed example: {e}")

            # 3) user message normalization
            user_blocks = _to_blocks(user_prompt)
            if not user_blocks:
                logging.warning("User content became empty after normalization; skipping call.")
                return ""

            msgs.append({"role": "user", "content": user_blocks})

            # 4) system prompt is a separate argument (Anthropic convention)
            system_text = None
            if sys_prompt is not None:
                system_text = str(sys_prompt).strip() or None

            api_kwargs = {
                "model": self.model_name,
                "max_tokens": 1024,
                "temperature": float(temp) if temp is not None else 0.0,
                "messages": msgs
            }
            if system_text:
                api_kwargs["system"] = system_text
                

            # 5) final schema validation (simple)
            if not isinstance(api_kwargs["messages"], list) or not api_kwargs["messages"]:
                raise ValueError("Anthropic payload must include at least one message.")
            first = api_kwargs["messages"][0]
            if "content" not in first or not isinstance(first["content"], list):
                raise ValueError("messages[0].content must be a list of content blocks.")
            # check if each block is a dict & contains type (text block must contain text)
            for m in api_kwargs["messages"]:
                if not isinstance(m, dict) or "role" not in m or "content" not in m:
                    raise ValueError("Each message must have role and content.")
                if not isinstance(m["content"], list):
                    raise ValueError("message.content must be a list.")
                for b in m["content"]:
                    if not isinstance(b, dict) or "type" not in b:
                        raise ValueError("Each content block must be a dict with a 'type'.")
                    if b["type"] == "text" and "text" not in b:
                        raise ValueError("Text blocks must include 'text'.")
                    


            try:
                response = client.messages.create(**api_kwargs)
            except BadRequestError as e:
                # blocked by content filtering policy
                if "Output blocked by content filtering policy" in str(e):
                    logging.warning(f"Claude response blocked by content filter: {e}")
                    return ""  # return empty string
                else:
                    raise  # raise other BadRequestError

            # 6) usage/content extraction
            content = ""
            try:
                content = "".join(getattr(block, "text", "") for block in response.content)
            except Exception:
                try:
                    content = "".join(b.get("text", "") for b in response.content if isinstance(b, dict))
                except Exception:
                    pass

            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
            output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
            self.total_input_tokens += input_tokens or 0
            self.total_output_tokens += output_tokens or 0
            self.total_cost_usd += _cost_from_usage(self.model_name, input_tokens or 0, output_tokens or 0)

            return content

        # retry_generate should not retry for 400(BadRequest)
        return await asyncio.to_thread(retry_generate, call_api)

    async def generate_batch(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        concurrency_limit: int = 10,
        batch_size=None,
        **kwargs
    ) -> List[Tuple[int, str]]:
        """
        Run multiple prompts with bounded concurrency.

        Each prompt can be:
        - a plain string  → treated as user_prompt (no system)
        - a tuple (sys_prompt, user_prompt)
        Returns list of (index, text) sorted in original order.
        """

        semaphore = asyncio.Semaphore(concurrency_limit)

        async def run_one(idx: int, prompt: PromptType) -> Tuple[int, str]:
            async with semaphore:
                if isinstance(prompt, tuple):
                    sys_prompt, user_prompt = prompt
                else:
                    sys_prompt = None
                    user_prompt = prompt

                if os.getenv("DEBUG_API") == "1" and idx == 0:
                    print("\n=== CLAUDE API (idx=0) ===")
                    print("[SYSTEM]")
                    print((str(sys_prompt).strip() if sys_prompt else None))
                    print("[USER]")
                    print(str(user_prompt)[:1500])
                    print("==========================\n")

                text = await self.generate_response(
                    sys_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temp=temp
                )
                return idx, text

        tasks = [run_one(i, p) for i, p in enumerate(prompts)]
        results = await asyncio.gather(*tasks)
        return sorted(results, key=lambda x: x[0])

    def get_usage(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cost_usd": round(self.total_cost_usd, 6),
        }

    def reset_usage(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0




# --- add these imports near the top of models.py ---

# --- extend APIHandler to support OpenRouter ---
class APIHandler:
    """Handles API key retrieval and validation for GPT / Claude / OpenRouter."""

    @staticmethod
    def get_api_key(service: str, manual_key: str = None) -> str:
        if manual_key:
            return manual_key

        env_var_map = {
            "gpt": "OPENAI_API_KEY",
            "claude": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }

        env_var = env_var_map.get(service.lower())
        if not env_var:
            raise ValueError("Unsupported service. Use 'gpt', 'claude', 'gemini', or 'openrouter'.")

        api_key = os.getenv(env_var)
        if not api_key:
            raise ValueError(
                f"Missing API key for {service.upper()}. Please set {env_var} "
                f"environment variable or provide a manual API key."
            )
        return api_key


# --- OpenRouter model (async, retry, batch, optional reasoning_details preservation) ---
class OpenRouterModel(BaseModel):
    """
    OpenRouter Chat Completions API:
      POST https://openrouter.ai/api/v1/chat/completions

    - Works with OpenAI-style messages schema.
    - Can request reasoning and return reasoning_details if provided by the model.
    - Provides:
        * generate_response(...) -> str
        * generate_message(...)  -> dict {"role","content", optional "reasoning_details"}
        * generate_batch(...)    -> List[(idx, text)]
    """

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_s: float = 60.0,
    ):
        self.model_name = model_name
        self.api_key = APIHandler.get_api_key("openrouter", manual_key=api_key)
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

        # Optional headers for OpenRouter rankings/analytics
        self.http_referer = os.getenv("OPENROUTER_HTTP_REFERER")  # e.g., "https://your.site"
        self.x_title = os.getenv("OPENROUTER_X_TITLE")            # e.g., "MyProject"

        # Reuse one async client (best practice)
        self._client = httpx.AsyncClient(timeout=self.timeout_s)

    def _headers(self) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            h["HTTP-Referer"] = self.http_referer
        if self.x_title:
            h["X-Title"] = self.x_title
        return h

    def _build_messages(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        prior_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        OpenRouter accepts OpenAI-style messages. We'll:
        - optionally accept prior_messages (already formatted)
        - optionally add few-shot examples
        - optionally add system prompt as a system message (OpenAI-style)
        - append current user prompt
        """
        msgs: List[Dict[str, Any]] = []

        if prior_messages:
            # Assume user passes a valid OpenAI-style messages list (incl reasoning_details if needed)
            msgs.extend(prior_messages)

        if sys_prompt and str(sys_prompt).strip():
            # If prior already contains a system message, you can decide whether to prepend/append.
            # Here we prepend a system message if none exists yet.
            has_system = any(m.get("role") == "system" for m in msgs)
            if not has_system:
                msgs.insert(0, {"role": "system", "content": str(sys_prompt).strip()})

        if examples:
            for pair in examples:
                try:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        inp, out = pair[0], pair[1]
                    elif isinstance(pair, dict):
                        inp = pair.get("in") or pair.get("input") or pair.get("user") or ""
                        out = pair.get("out") or pair.get("output") or pair.get("assistant") or ""
                    else:
                        continue

                    inp_s = str(inp).strip() if inp is not None else ""
                    out_s = str(out).strip() if out is not None else ""
                    if inp_s:
                        msgs.append({"role": "user", "content": inp_s})
                    if out_s:
                        msgs.append({"role": "assistant", "content": out_s})
                except Exception as e:
                    logging.warning(f"[OpenRouter examples] skipped malformed example: {e}")

        up = "" if user_prompt is None else str(user_prompt)
        if up.strip():
            msgs.append({"role": "user", "content": up.strip()})

        return msgs

    async def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        r = await self._client.post(url, headers=self._headers(), json=payload)
        # retry logic decides when to call this; here we just raise with details
        r.raise_for_status()
        return r.json()

    async def generate_message(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
        max_retries: int = 4,
        initial_delay: float = 1.0,
        reasoning_enabled: bool = False,
        prior_messages: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Returns the *assistant message object*:
          {"role":"assistant","content": "...", "reasoning_details": ...?}

        If you want the plain string only, call generate_response().
        """
        has_user_text = user_prompt and str(user_prompt).strip()
        has_prior_user_turn = (
            prior_messages
            and len(prior_messages) > 0
            and prior_messages[-1].get("role") == "user"
            and (prior_messages[-1].get("content") or "").strip()
        )
        if not has_user_text and not has_prior_user_turn:
            logging.warning("Skipping OpenRouter API call due to empty user_prompt and no prior user turn.")
            return {"role": "assistant", "content": ""}

        messages = self._build_messages(sys_prompt, user_prompt, examples=examples, prior_messages=prior_messages)

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": float(temp) if temp is not None else 0.0,
            "max_tokens": int(max_tokens),
        }
        if reasoning_enabled:
            payload["reasoning"] = {"enabled": True}

        if extra_payload:
            # allow passing OpenRouter-specific fields without editing the wrapper
            payload.update(extra_payload)

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                data = await self._post_json(payload)
                usage = data.get("usage") or {}
                pi = int(usage.get("prompt_tokens") or 0)
                co = int(usage.get("completion_tokens") or 0)
                self.total_input_tokens += pi
                self.total_output_tokens += co
                self.total_cost_usd += _cost_from_usage(self.model_name, pi, co)
                msg = data["choices"][0]["message"]  # OpenAI-style message dict
                # Ensure minimal shape
                out = {
                    "role": msg.get("role", "assistant"),
                    "content": msg.get("content", "") or "",
                }
                # Preserve reasoning_details if present
                if "reasoning_details" in msg:
                    out["reasoning_details"] = msg.get("reasoning_details")
                return out

            except httpx.HTTPStatusError as e:
                last_err = e
                status = e.response.status_code if e.response is not None else None
                body = None
                try:
                    body = e.response.text
                except Exception:
                    pass

                # Non-retryable: 4xx except 429
                if status is not None and status < 500 and status != 429:
                    logging.error(f"OpenRouter non-retryable HTTP {status}: {body}")
                    return {"role": "assistant", "content": "ERROR"}

                if attempt == max_retries - 1:
                    logging.error(f"OpenRouter failed after retries: HTTP {status} {body}")
                    return {"role": "assistant", "content": "ERROR"}

                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"OpenRouter retrying in {delay:.2f}s due to HTTP {status}: {body}")
                await asyncio.sleep(delay)

            except (httpx.TimeoutException, httpx.NetworkError) as e:
                last_err = e
                if attempt == max_retries - 1:
                    logging.error(f"OpenRouter failed after retries (network/timeout): {e}")
                    return {"role": "assistant", "content": "ERROR"}
                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"OpenRouter retrying in {delay:.2f}s due to: {e}")
                await asyncio.sleep(delay)

            except Exception as e:
                last_err = e
                if attempt == max_retries - 1:
                    logging.error(f"OpenRouter failed after retries (unknown): {e}")
                    return {"role": "assistant", "content": "ERROR"}
                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"OpenRouter retrying in {delay:.2f}s due to: {e}")
                await asyncio.sleep(delay)

        # should never hit
        logging.error(f"OpenRouter unexpected error: {last_err}")
        return {"role": "assistant", "content": "ERROR"}

    async def generate_response(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
        max_retries: int = 4,
        initial_delay: float = 1.0,
        reasoning_enabled: bool = False,
        prior_messages: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        msg = await self.generate_message(
            sys_prompt=sys_prompt,
            user_prompt=user_prompt,
            examples=examples,
            temp=temp,
            max_retries=max_retries,
            initial_delay=initial_delay,
            reasoning_enabled=reasoning_enabled,
            prior_messages=prior_messages,
            max_tokens=max_tokens,
            extra_payload=extra_payload,
        )
        return (msg.get("content") or "").strip()

    async def generate_batch(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        concurrency_limit: int = 10,
        batch_size=None,
        reasoning_enabled: bool = False,
        **kwargs,
    ) -> List[Tuple[int, str]]:
        semaphore = asyncio.Semaphore(concurrency_limit)

        async def run_one(idx: int, prompt: PromptType) -> Tuple[int, str]:
            async with semaphore:
                if isinstance(prompt, tuple):
                    sys_prompt, user_prompt = prompt
                else:
                    sys_prompt = None
                    user_prompt = prompt

                if os.getenv("DEBUG_API") == "1" and idx == 0:
                    print("\n=== OPENROUTER API (idx=0) ===")
                    if sys_prompt:
                        print("[SYSTEM]")
                        print(str(sys_prompt)[:1500])
                    print("[USER]")
                    print(str(user_prompt)[:1500])
                    print("=============================\n")

                text = await self.generate_response(
                    sys_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temp=temp,
                    reasoning_enabled=reasoning_enabled,
                    **kwargs,
                )
                return idx, text

        tasks = [run_one(i, p) for i, p in enumerate(prompts)]
        results = await asyncio.gather(*tasks)
        return sorted(results, key=lambda x: x[0])

    def get_usage(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cost_usd": round(self.total_cost_usd, 6),
        }

    def reset_usage(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    async def aclose(self):
        try:
            await self._client.aclose()
        except Exception:
            pass


# --- Gemini model (Google Gemini API via REST) ---
class GeminiModel(BaseModel):
    """
    Google Gemini Chat API via REST (generativelanguage.googleapis.com).

    Requires GEMINI_API_KEY. Provides:
        generate_response(sys_prompt, user_prompt, examples=None, temp=0.0) -> str
        generate_batch(prompts, temp=0.0, concurrency_limit=10, ...) -> List[(idx, text)]
    """

    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        api_key: Optional[str] = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 60.0,
    ):
        self.model_name = model_name
        self.api_key = APIHandler.get_api_key("gemini", manual_key=api_key)
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self._client = httpx.AsyncClient(timeout=self.timeout_s)

    def _build_contents(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
    ) -> List[Dict[str, Any]]:
        """Build Gemini contents list (no 'role' on first; user/model alternate)."""
        contents: List[Dict[str, Any]] = []

        if examples:
            for pair in examples:
                try:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        inp, out = pair[0], pair[1]
                    elif isinstance(pair, dict):
                        inp = pair.get("in") or pair.get("input") or pair.get("user") or ""
                        out = pair.get("out") or pair.get("output") or pair.get("assistant") or ""
                    else:
                        continue
                    inp_s = str(inp).strip() if inp is not None else ""
                    out_s = str(out).strip() if out is not None else ""
                    if inp_s:
                        contents.append({"role": "user", "parts": [{"text": inp_s}]})
                    if out_s:
                        contents.append({"role": "model", "parts": [{"text": out_s}]})
                except Exception as e:
                    logging.warning(f"[Gemini examples] skipped malformed example: {e}")

        up = "" if user_prompt is None else str(user_prompt)
        if not up.strip():
            return contents
        contents.append({"role": "user", "parts": [{"text": up.strip()}]})
        return contents

    async def _post_generate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/models/{self.model_name}:generateContent"
        r = await self._client.post(
            url,
            params={"key": self.api_key},
            headers={"Content-Type": "application/json"},
            json=payload,
        )
        r.raise_for_status()
        return r.json()

    async def generate_response(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
        max_retries: int = 4,
        initial_delay: float = 1.0,
        max_tokens: int = 1024,
    ) -> str:
        if not user_prompt or not str(user_prompt).strip():
            logging.warning("Skipping Gemini API call due to empty user_prompt.")
            return ""

        contents = self._build_contents(sys_prompt, user_prompt, examples=examples)
        if not contents:
            return ""

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": float(temp) if temp is not None else 0.0,
                "maxOutputTokens": int(max_tokens),
            },
        }
        if sys_prompt and str(sys_prompt).strip():
            payload["systemInstruction"] = {"parts": [{"text": str(sys_prompt).strip()}]}

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                data = await self._post_generate(payload)
                um = data.get("usageMetadata") or {}
                pi = int(um.get("promptTokenCount") or um.get("prompt_tokens") or 0)
                co = int(um.get("candidatesTokenCount") or um.get("candidateTokenCount") or um.get("completion_tokens") or 0)
                if pi == 0 and co == 0:
                    tot = int(um.get("totalTokenCount") or um.get("total_tokens") or 0)
                    if tot:
                        pi, co = tot, 0  # approximate
                self.total_input_tokens += pi
                self.total_output_tokens += co
                self.total_cost_usd += _cost_from_usage(self.model_name, pi, co)
                candidates = data.get("candidates") or []
                if not candidates:
                    return ""
                parts = candidates[0].get("content", {}).get("parts") or []
                if not parts:
                    return ""
                return (parts[0].get("text") or "").strip()
            except httpx.HTTPStatusError as e:
                last_err = e
                status = e.response.status_code if e.response is not None else None
                body = (e.response.text if e.response else "") or ""
                if status is not None and status < 500 and status != 429:
                    logging.error(f"Gemini non-retryable HTTP {status}: {body}")
                    return "ERROR"
                if attempt == max_retries - 1:
                    logging.error(f"Gemini failed after retries: HTTP {status} {body}")
                    return "ERROR"
                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"Gemini retrying in {delay:.2f}s due to HTTP {status}: {body}")
                await asyncio.sleep(delay)
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                last_err = e
                if attempt == max_retries - 1:
                    logging.error(f"Gemini failed after retries (network/timeout): {e}")
                    return "ERROR"
                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"Gemini retrying in {delay:.2f}s due to: {e}")
                await asyncio.sleep(delay)
            except Exception as e:
                last_err = e
                if attempt == max_retries - 1:
                    logging.error(f"Gemini failed after retries: {e}")
                    return "ERROR"
                delay = initial_delay * (2 ** attempt) + random.random() * 0.1
                logging.warning(f"Gemini retrying in {delay:.2f}s due to: {e}")
                await asyncio.sleep(delay)

        return "ERROR"

    async def generate_batch(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        concurrency_limit: int = 10,
        batch_size=None,
        **kwargs,
    ) -> List[Tuple[int, str]]:
        semaphore = asyncio.Semaphore(concurrency_limit)

        async def run_one(idx: int, prompt: PromptType) -> Tuple[int, str]:
            async with semaphore:
                if isinstance(prompt, tuple):
                    sys_prompt, user_prompt = prompt
                else:
                    sys_prompt = None
                    user_prompt = prompt

                if os.getenv("DEBUG_API") == "1" and idx == 0:
                    print("\n=== GEMINI API (idx=0) ===")
                    if sys_prompt:
                        print("[SYSTEM]")
                        print(str(sys_prompt)[:1500])
                    print("[USER]")
                    print(str(user_prompt)[:1500])
                    print("========================\n")

                text = await self.generate_response(
                    sys_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temp=temp,
                    **kwargs,
                )
                return idx, text

        tasks = [run_one(i, p) for i, p in enumerate(prompts)]
        results = await asyncio.gather(*tasks)
        return sorted(results, key=lambda x: x[0])

    def get_usage(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cost_usd": round(self.total_cost_usd, 6),
        }

    def reset_usage(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    async def aclose(self):
        try:
            await self._client.aclose()
        except Exception:
            pass




_MODEL_CACHE = {}



def make_model(model_name: str):
    name = model_name.lower()

    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    if "claude" in name:
        model = ClaudeModel(model_name)
    elif "gpt" in name:
        model = GPTModel(model_name)
    elif "gemini" in name:
        model = GeminiModel(model_name)
    elif "/" in model_name:
        model = OpenRouterModel(model_name=model_name)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    _MODEL_CACHE[model_name] = model
    return model

