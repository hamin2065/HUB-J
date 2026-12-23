# 1. Bias Discovery

This stage discovers interpretable bias factors from human–judge disagreements. It is part of the [HUB-J code release](../README.md) and covers §3.2, §4.2, and Algorithm 1 in Appendix B. [Paper](https://arxiv.org/pdf/2611.33065)

It runs in two steps:

1. **Extract features.** Keep the pairs where every judge picks the same response and that response is not the one the human preferred. For each such pair, a generation model lists the features that may explain the judges' choice.
2. **Construct factors.** Pool the features, propose candidate factors from K-means representatives, drop candidates that are too similar to ones already in the pool, assign every feature to a factor, and greedily select the top-K factors. Repeat on the uncovered features until coverage reaches the threshold or the iteration limit.

## Installation

Run commands from this folder. Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

Both steps call a hosted model API. Export `OPENAI_API_KEY` for GPT models or `ANTHROPIC_API_KEY` for Claude models. Step 2 also downloads the sentence-embedding model on first use.

## Folder layout

| Path | Purpose |
|---|---|
| `step1_extract_features.py` | Selects consensus-disagreement pairs and extracts features |
| `step2_construct_factors.py` | Builds the candidate pool, assigns features, and selects the top-K factors |
| `discovery_helper_functions.py` | Model client, retry, and JSON parsing shared by both steps |
| `prompts/` | Prompt templates for extraction, factor proposal, and feature assignment |

## Prepare the data

Provide one JSONL file. Each line needs the following fields:

| Field | Content |
|---|---|
| `id` | Unique pair ID |
| `question` | User query |
| `response_a`, `response_b` | The two candidate responses |
| `human_label` | `r1` if the human preferred `response_a`, `r2` for `response_b` |
| `all_models_final_label` | Object mapping each judge to its label, for example `{"gpt-4o-2024-08-06": "r2", ...}` |

This is the pair schema used in [2-Quantification](../2-Quantification/README.md#prepare-the-data) with the judge labels added. Labels may also be written as `A`/`B`/`C`, `1`/`2`, or `tie`. A pair is skipped if it does not have exactly `--expected_judges` judge labels (default 5), if the judges disagree with each other, if any label is a tie, or if the judges agree with the human.

## Run

```bash
python step1_extract_features.py \
  --input_file data/judged_pairs.jsonl \
  --output_file runs/features.json

python step2_construct_factors.py \
  --input_path runs/features.json \
  --output_path runs/factors.json
```

Both commands make paid API calls. Use `--limit` in step 1 to try a small number of pairs first.

Defaults are listed below. The paper states the generation model (§4.1), `--top_k` and `--tau` (Appendix C.1), and `--max_iters` (Appendix D.5).

| Flag | Default | Meaning |
|---|---|---|
| `--model_name` | `gpt-4o-2024-08-06` | Generation model for extraction, proposal, and assignment |
| `--top_k` | 5 | Number of factors to select |
| `--tau` | 0.7 | Cosine-similarity threshold for rejecting redundant candidates |
| `--max_iters` | 3 | Maximum number of iterations |
| `--rho` | 0.95 | Coverage at which the loop stops |
| `--alpha`, `--lambda_u` | 2.0, 1.0 | Weights on newly covered and uncovered features in the greedy objective |
| `--num_clusters` | 32 | K-means clusters, one representative feature per cluster |
| `--num_candidates` | 20 | Candidate factors proposed per iteration |
| `--embed_model` | `all-MiniLM-L6-v2` | Sentence-embedding model |
| `--seed` | 42 | K-means random seed |

## Outputs

| Step | Output |
|---|---|
| Step 1 | One JSON file with the skip counts, failed pair IDs, and for each kept pair its features (`feature_name`, `reason`, `definition`) |
| Step 2 | One JSON file with the run configuration and a `factorization` object: `selected_factors`, `factor_definitions`, the features assigned to each factor, `coverage_ratio`, `uncovered_features`, the full `candidate_pool`, and a per-iteration log |

Step 2 rewrites its output after every iteration; `complete` is `true` once the run has finished. It also saves the first proposal prompt next to the output as `<output>.propose_prompt_iter1.txt`.

To quantify a newly discovered factor, write five-level intensity criteria for it and add it to the bias library as described in [2-Quantification](../2-Quantification/README.md#1-choose-the-criteria).
