"""Optional local inference with Hugging Face and vLLM."""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from .providers import PromptType


class LlamaHFModel:
    """
    vLLM-backed implementation that preserves the original interface:
    - generate_response(sys_prompt, user_prompt, examples=None, temp=0.0, ...)
    - generate_batch(prompts, temp=0.0, concurrency_limit=2)

    Only the backend changes: Transformers generate() -> vLLM LLM.generate().
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
        hf_token: Optional[str] = None,
        max_new_tokens: int = 1024,
        device_map: str = "auto",         
        torch_dtype: Optional[str] = "auto",
        trust_remote_code: bool = True,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: Optional[int] = None,
        max_model_len: Optional[int] = None,
    ):
        self.model_name = model_name
        self.hf_token = hf_token or os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")
        self.max_new_tokens = int(max_new_tokens)
        self.trust_remote_code = trust_remote_code
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0  # local model, no API cost

        self._tokenizer = None
        self._llm = None

        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len

    def _load(self):
        if self._llm is not None and self._tokenizer is not None:
            return

        if not self.hf_token:
            raise ValueError(
                "Missing Hugging Face token. Set HUGGINGFACE_HUB_TOKEN (or HF_TOKEN) "
                "or pass hf_token=... to LlamaHFModel."
            )

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token=self.hf_token,
            use_fast=True,
            trust_remote_code=self.trust_remote_code,
        )

        llm_kwargs = {
            "model": self.model_name,
            "trust_remote_code": self.trust_remote_code,
            "tokenizer": self.model_name,
            "gpu_memory_utilization": self.gpu_memory_utilization,
        }
        if self.tensor_parallel_size is not None:
            llm_kwargs["tensor_parallel_size"] = int(self.tensor_parallel_size)
        if self.max_model_len is not None:
            llm_kwargs["max_model_len"] = int(self.max_model_len)


        os.environ.setdefault("HF_TOKEN", self.hf_token)

        self._llm = LLM(**llm_kwargs)

    def _build_chat_messages(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
    ):
        msgs = []
        if sys_prompt and str(sys_prompt).strip():
            msgs.append({"role": "system", "content": str(sys_prompt).strip()})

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
                    logging.warning(f"[examples] skipped malformed example: {e}")

        up = "" if user_prompt is None else str(user_prompt)
        if not up.strip():
            return None
        msgs.append({"role": "user", "content": up.strip()})
        return msgs

    def _render_prompt_text(self, msgs) -> str:

        tok = self._tokenizer

        try:
            prompt = tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=False, 
            )
            if isinstance(prompt, str) and prompt.strip():
                return prompt
        except Exception:
            pass

        joined = ""
        for m in msgs:
            joined += f"{m['role'].upper()}:\n{m['content']}\n\n"
        return joined.strip()

    def _generate_sync(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
    ) -> str:
        self._load()

        msgs = self._build_chat_messages(sys_prompt, user_prompt, examples=examples)
        if msgs is None:
            logging.warning("Skipping generation due to empty user_prompt.")
            return ""

        prompt_text = self._render_prompt_text(msgs)

        temperature = float(temp) if temp is not None else 0.0
        do_sample = temperature > 0.0

        sp = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=temperature if do_sample else 0.0,
            top_p=0.95 if do_sample else 1.0,
        )

        outs = self._llm.generate([prompt_text], sp)

        if not outs:
            return ""
        o0 = outs[0]
        if not o0.outputs:
            return ""

        inp_tok = len(self._tokenizer.encode(prompt_text, add_special_tokens=False))
        out_tok = len(getattr(o0.outputs[0], "token_ids", [])) or len(self._tokenizer.encode((o0.outputs[0].text or ""), add_special_tokens=False))
        self.total_input_tokens += inp_tok
        self.total_output_tokens += out_tok

        text = o0.outputs[0].text
        return (text or "").strip()

    def _batch_generate_sync(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        batch_size: int = 50
    ) -> List[str]:
        self._load()
        
        prompt_texts = []
        valid_indices = []
        
        for idx, prompt in enumerate(prompts):
            if isinstance(prompt, tuple):
                sys_prompt, user_prompt = prompt
            else:
                sys_prompt = None
                user_prompt = prompt
            
            msgs = self._build_chat_messages(sys_prompt, user_prompt, examples=None)
            if msgs is None:
                prompt_texts.append(None)
            else:
                prompt_text = self._render_prompt_text(msgs)
                prompt_texts.append(prompt_text)
                valid_indices.append(idx)
        
        temperature = float(temp) if temp is not None else 0.0
        do_sample = temperature > 0.0
        
        sp = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=temperature if do_sample else 0.0,
            top_p=0.95 if do_sample else 1.0,
        )
        
        results = [""] * len(prompts)  
        
        valid_prompts = [prompt_texts[i] for i in valid_indices]
        
        for chunk_start in range(0, len(valid_prompts), batch_size):
            chunk_end = min(chunk_start + batch_size, len(valid_prompts))
            chunk_prompts = valid_prompts[chunk_start:chunk_end]
            chunk_indices = valid_indices[chunk_start:chunk_end]
            
            if os.getenv("DEBUG_API") == "1" and chunk_start == 0:
                print(f"\n=== VLLM BATCH: Processing {len(chunk_prompts)} prompts ===")
                print(f"First prompt preview: {chunk_prompts[0][:500]}...")
                print("=" * 50 + "\n")
            
            outputs = self._llm.generate(chunk_prompts, sp)
            
            for i, output in enumerate(outputs):
                original_idx = chunk_indices[i]
                prompt_text = chunk_prompts[i]
                inp_tok = len(self._tokenizer.encode(prompt_text, add_special_tokens=False))
                self.total_input_tokens += inp_tok
                if output.outputs:
                    text = output.outputs[0].text
                    results[original_idx] = (text or "").strip()
                    out_tok = len(getattr(output.outputs[0], "token_ids", [])) or len(self._tokenizer.encode(text or "", add_special_tokens=False))
                    self.total_output_tokens += out_tok
                else:
                    results[original_idx] = ""
        
        return results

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

    async def generate_response(
        self,
        sys_prompt: Optional[str],
        user_prompt: str,
        examples=None,
        temp: float = 0.0,
        max_retries: int = 4,
        initial_delay: float = 1.0,
    ) -> str:
        def call():
            return self._generate_sync(sys_prompt, user_prompt, examples=examples, temp=temp)

        for attempt in range(max_retries):
            try:
                return await asyncio.to_thread(call)
            except Exception as e:
                msg = str(e)
                if "out of memory" in msg.lower():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

                if attempt == max_retries - 1:
                    logging.error(f"LlamaHFModel(vLLM) failed after retries: {e}")
                    return "ERROR"

                delay = initial_delay * (2 ** attempt)
                logging.warning(f"LlamaHFModel(vLLM) retrying in {delay}s due to: {e}")
                await asyncio.sleep(delay)

        return "ERROR"

    async def generate_batch(
        self,
        prompts: List[PromptType],
        temp: float = 0.0,
        concurrency_limit: int = 2,  # keep your old default behavior
        batch_size: int = 50,  # Add batch_size parameter
        **kwargs
    ) -> List[Tuple[int, str]]:
        try:
            # Run the batch generation in a thread
            results = await asyncio.to_thread(
                self._batch_generate_sync,
                prompts,
                temp,
                batch_size
            )
            
            return [(i, text) for i, text in enumerate(results)]
            
        except Exception as e:
            logging.error(f"Batch generation failed: {e}")
            semaphore = asyncio.Semaphore(concurrency_limit)

            async def run_one(idx: int, prompt: PromptType) -> Tuple[int, str]:
                async with semaphore:
                    if isinstance(prompt, tuple):
                        sys_prompt, user_prompt = prompt
                    else:
                        sys_prompt = None
                        user_prompt = prompt

                    if os.getenv("DEBUG_API") == "1" and idx == 0:
                        print("\n=== LLAMA (vLLM) (idx=0) ===")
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
                    )
                    return idx, text

            tasks = [run_one(i, p) for i, p in enumerate(prompts)]
            results = await asyncio.gather(*tasks)
            return sorted(results, key=lambda x: x[0])

