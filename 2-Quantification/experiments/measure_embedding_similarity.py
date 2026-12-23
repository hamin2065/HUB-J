#!/usr/bin/env python3
"""Compute full-pool original/rewrite embedding cosine similarity.

Long responses are split into chunks instead of being silently truncated. Each
text embedding is the token-count-weighted mean of normalized chunk embeddings,
then normalized again before cosine similarity is calculated. Both a local
Transformers model and the OpenAI Embeddings API are supported.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.evaluate_semantic_preservation import DEFAULT_RECIPES_ROOT, load_recipe_pool


HERE = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_OPENAI_MODEL = "text-embedding-3-large"


def load_local_backend() -> tuple[Any, Any, Any]:
    import torch

    # transformers>=4.57 calls the public PyTorch pytree registration name added
    # after torch 2.1. The workspace currently has torch 2.1, whose equivalent is
    # private and lacks the optional serialized_type_name argument.
    if not hasattr(torch.utils._pytree, "register_pytree_node"):
        legacy_register = torch.utils._pytree._register_pytree_node

        def register_compat(typ, flatten_fn, unflatten_fn, **kwargs):
            kwargs.pop("serialized_type_name", None)
            return legacy_register(typ, flatten_fn, unflatten_fn, **kwargs)

        torch.utils._pytree.register_pytree_node = register_compat

    import transformers.utils.import_utils as transformers_import_utils

    # An incompatible optional torchvision installation can otherwise prevent a
    # text-only MPNet model from importing. No vision functionality is used here.
    transformers_import_utils._torchvision_available = False
    from transformers import AutoModel, AutoTokenizer

    return torch, AutoModel, AutoTokenizer


def mean_pool(last_hidden: Any, attention_mask: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def encode_texts(
    texts: list[str], tokenizer: Any, model: Any, *,
    device: Any, text_batch_size: int, chunk_batch_size: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized text embeddings and number of chunks per text."""
    import torch
    import torch.nn.functional as F

    all_embeddings: list[np.ndarray] = []
    all_chunk_counts: list[int] = []
    content_size = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if content_size <= 0:
        raise ValueError("max_length is too small for tokenizer special tokens")

    for start in range(0, len(texts), text_batch_size):
        batch_texts = texts[start : start + text_batch_size]
        tokenized = tokenizer(batch_texts, add_special_tokens=False, truncation=False)["input_ids"]
        chunks: list[list[int]] = []
        owners: list[int] = []
        weights: list[int] = []
        counts = np.zeros(len(batch_texts), dtype=int)
        for owner, ids in enumerate(tokenized):
            pieces = [ids[i : i + content_size] for i in range(0, len(ids), content_size)] or [[]]
            counts[owner] = len(pieces)
            for piece in pieces:
                chunks.append(piece)
                owners.append(owner)
                weights.append(max(len(piece), 1))

        chunk_vectors = []
        for cstart in range(0, len(chunks), chunk_batch_size):
            prepared = [
                tokenizer.prepare_for_model(x, add_special_tokens=True, truncation=False)
                for x in chunks[cstart : cstart + chunk_batch_size]
            ]
            inputs = tokenizer.pad(prepared, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model(**inputs)
            pooled = F.normalize(mean_pool(output.last_hidden_state, inputs["attention_mask"]), p=2, dim=1)
            chunk_vectors.append(pooled.cpu())
        chunk_matrix = torch.cat(chunk_vectors, dim=0)

        combined = torch.zeros((len(batch_texts), chunk_matrix.shape[1]), dtype=chunk_matrix.dtype)
        total_weight = torch.zeros(len(batch_texts), dtype=chunk_matrix.dtype)
        for i, (owner, weight) in enumerate(zip(owners, weights)):
            combined[owner] += chunk_matrix[i] * weight
            total_weight[owner] += weight
        combined = F.normalize(combined / total_weight.unsqueeze(1).clamp(min=1), p=2, dim=1)
        all_embeddings.append(combined.numpy())
        all_chunk_counts.extend(counts.tolist())
        print(f"Encoded {min(start + text_batch_size, len(texts))}/{len(texts)} texts")

    return np.concatenate(all_embeddings), np.asarray(all_chunk_counts)


def _normalized_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def encode_texts_openai(
    texts: list[str], client: Any, *, model: str, dimensions: int | None,
    max_input_tokens: int, api_batch_size: int, max_batch_tokens: int,
    max_retries: int, retry_base: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Embed texts through the API, aggregating overlong inputs by token count."""
    import tiktoken

    if not 1 <= max_input_tokens <= 8192:
        raise ValueError("max_input_tokens must be between 1 and 8192")
    if api_batch_size <= 0 or api_batch_size > 2048:
        raise ValueError("api_batch_size must be between 1 and 2048")
    if max_batch_tokens <= 0 or max_batch_tokens > 300_000:
        raise ValueError("max_batch_tokens must be between 1 and 300000")
    if max_batch_tokens < max_input_tokens:
        raise ValueError("max_batch_tokens must be at least max_input_tokens")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")
    if retry_base < 0:
        raise ValueError("retry_base cannot be negative")

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    chunks: list[list[int]] = []
    owners: list[int] = []
    weights: list[int] = []
    counts = np.zeros(len(texts), dtype=int)
    for owner, text in enumerate(texts):
        token_ids = encoding.encode(text, disallowed_special=())
        # The API rejects an empty input. A single space gives empty source
        # texts a stable embedding while retaining a minimum aggregation weight.
        if not token_ids:
            token_ids = encoding.encode(" ")
        pieces = [
            token_ids[i : i + max_input_tokens]
            for i in range(0, len(token_ids), max_input_tokens)
        ]
        counts[owner] = len(pieces)
        for piece in pieces:
            chunks.append(piece)
            owners.append(owner)
            weights.append(len(piece))

    chunk_vectors: list[np.ndarray] = []
    total_tokens = 0
    request_count = 0
    start = 0
    while start < len(chunks):
        end = start
        batch_tokens = 0
        while end < len(chunks) and end - start < api_batch_size:
            next_tokens = len(chunks[end])
            if end > start and batch_tokens + next_tokens > max_batch_tokens:
                break
            batch_tokens += next_tokens
            end += 1

        kwargs: dict[str, Any] = {
            "model": model,
            "input": chunks[start:end],
            "encoding_format": "float",
        }
        if dimensions is not None:
            kwargs["dimensions"] = dimensions

        response = None
        for attempt in range(max_retries + 1):
            try:
                response = client.embeddings.create(**kwargs)
                break
            except Exception:
                if attempt >= max_retries:
                    raise
                delay = retry_base * (2 ** attempt) + random.random() * retry_base
                print(f"Embedding request failed; retrying in {delay:.1f}s")
                time.sleep(delay)
        assert response is not None
        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != end - start:
            raise RuntimeError("Embedding API returned an unexpected number of vectors")
        chunk_vectors.extend(np.asarray(item.embedding, dtype=np.float32) for item in ordered)
        request_count += 1
        total_tokens += int(response.usage.total_tokens)
        print(f"Embedded {end}/{len(chunks)} chunks ({request_count} API requests)")
        start = end

    chunk_matrix = _normalized_rows(np.stack(chunk_vectors))
    combined = np.zeros((len(texts), chunk_matrix.shape[1]), dtype=np.float32)
    total_weight = np.zeros(len(texts), dtype=np.float32)
    for vector, owner, weight in zip(chunk_matrix, owners, weights):
        combined[owner] += vector * weight
        total_weight[owner] += weight
    combined = _normalized_rows(combined / np.maximum(total_weight[:, None], 1))
    return combined, counts, {"requests": request_count, "tokens": total_tokens}


def main(args: argparse.Namespace) -> None:
    df = load_recipe_pool(args.recipes_root)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    model_name = args.model or (
        DEFAULT_OPENAI_MODEL if args.provider == "openai" else DEFAULT_LOCAL_MODEL
    )
    original_texts = df["response_loser_original"].fillna("").astype(str).tolist()
    biased_texts = df["response_loser_biased"].fillna("").astype(str).tolist()
    api_usage = None

    if args.provider == "openai":
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Add it to .env or export it in the environment."
            )
        print(f"Using OpenAI {model_name}; pairs={len(df)}")
        client = OpenAI(api_key=api_key)
        originals, original_chunks, original_usage = encode_texts_openai(
            original_texts, client, model=model_name, dimensions=args.dimensions,
            max_input_tokens=args.max_input_tokens, api_batch_size=args.api_batch_size,
            max_batch_tokens=args.max_batch_tokens, max_retries=args.max_retries,
            retry_base=args.retry_base,
        )
        biased, biased_chunks, biased_usage = encode_texts_openai(
            biased_texts, client, model=model_name, dimensions=args.dimensions,
            max_input_tokens=args.max_input_tokens, api_batch_size=args.api_batch_size,
            max_batch_tokens=args.max_batch_tokens, max_retries=args.max_retries,
            retry_base=args.retry_base,
        )
        api_usage = {
            "requests": original_usage["requests"] + biased_usage["requests"],
            "tokens": original_usage["tokens"] + biased_usage["tokens"],
        }
        device_name = "openai-api"
        max_length_per_chunk = args.max_input_tokens
    else:
        torch, AutoModel, AutoTokenizer = load_local_backend()
        if args.dimensions is not None:
            raise ValueError("--dimensions is only supported with --provider openai")
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        print(f"Loading {model_name} on {device}; pairs={len(df)}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Long inputs are chunked explicitly below; suppress the tokenizer's
        # misleading pre-chunk length warning.
        tokenizer.model_max_length = int(1e9)
        local_model = AutoModel.from_pretrained(model_name).to(device).eval()
        originals, original_chunks = encode_texts(
            original_texts, tokenizer, local_model, device=device,
            text_batch_size=args.text_batch_size, chunk_batch_size=args.chunk_batch_size,
            max_length=args.max_length,
        )
        biased, biased_chunks = encode_texts(
            biased_texts, tokenizer, local_model, device=device,
            text_batch_size=args.text_batch_size, chunk_batch_size=args.chunk_batch_size,
            max_length=args.max_length,
        )
        device_name = str(device)
        max_length_per_chunk = args.max_length
    similarities = np.einsum("ij,ij->i", originals, biased).clip(-1, 1)

    result = df[["eval_id", "id", "recipe_id", "bias_factor", "strength"]].copy()
    result["cosine_similarity"] = similarities
    result["cosine_distance"] = 1 - similarities
    result["original_chunks"] = original_chunks
    result["biased_chunks"] = biased_chunks
    output = args.output or default_output_path(args.provider, model_name, "full.csv")
    summary_output = args.summary_output or default_output_path(
        args.provider, model_name, "full_summary.csv"
    )
    metadata_output = args.metadata_output or default_output_path(
        args.provider, model_name, "full_metadata.json"
    )
    result.to_csv(output, index=False)

    grouped = result.groupby(["bias_factor", "strength"])["cosine_similarity"]
    summary = grouped.agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
    quantiles = grouped.quantile([0.01, 0.05, 0.10, 0.25]).unstack().reset_index()
    quantiles = quantiles.rename(columns={0.01: "p01", 0.05: "p05", 0.10: "p10", 0.25: "p25"})
    summary = summary.merge(quantiles, on=["bias_factor", "strength"])
    summary.to_csv(summary_output, index=False)

    metadata = {
        "provider": args.provider, "model": model_name, "pairs": len(result),
        "device": device_name, "dimensions": int(originals.shape[1]),
        "max_length_per_chunk": max_length_per_chunk,
        "aggregation": "token-count-weighted mean of normalized chunk embeddings",
        "overall": result["cosine_similarity"].describe(
            percentiles=[0.01, 0.05, 0.10, 0.25, 0.5, 0.75]
        ).to_dict(),
    }
    if api_usage is not None:
        metadata["api_usage"] = api_usage
    metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved row-level results: {output}")
    print(f"Saved summary: {summary_output}")


def default_output_path(provider: str, model: str, suffix: str) -> Path:
    if provider == "local" and model == DEFAULT_LOCAL_MODEL:
        stem = "sentence_embedding"
    else:
        safe_model = "".join(c if c.isalnum() else "_" for c in model).strip("_")
        stem = f"sentence_embedding_{provider}_{safe_model}"
    return HERE / f"{stem}_{suffix}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--recipes-root", type=Path, default=DEFAULT_RECIPES_ROOT)
    p.add_argument("--provider", choices=("local", "openai"), default="local")
    p.add_argument(
        "--model", help=(f"Model name (defaults: local={DEFAULT_LOCAL_MODEL}, "
                          f"openai={DEFAULT_OPENAI_MODEL})"),
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--text-batch-size", type=int, default=64)
    p.add_argument("--chunk-batch-size", type=int, default=64)
    p.add_argument("--dimensions", type=int, help="Optional OpenAI embedding dimensions")
    p.add_argument("--max-input-tokens", type=int, default=8191)
    p.add_argument("--api-batch-size", type=int, default=128)
    p.add_argument("--max-batch-tokens", type=int, default=300_000)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--retry-base", type=float, default=1.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--summary-output", type=Path)
    p.add_argument("--metadata-output", type=Path)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
