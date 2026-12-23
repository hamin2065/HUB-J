# 2. Bias Quantification

This stage measures how susceptible each judge is to a bias factor, through controlled edits to the human-rejected response. It is part of the [HUB-J code release](../README.md) and covers §3.3, §4.3, and the supporting Appendix E procedures listed below. [Paper](https://arxiv.org/pdf/2611.33065)

## Installation

Run commands from this folder. Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The core workflow uses hosted model APIs and requires no local GPU. The optional local embedding backend additionally requires PyTorch and Transformers and supports CPU or CUDA. The reusable local inference adapter additionally requires vLLM in a compatible CUDA environment. The experiment CLIs route judge and rewriter models to hosted APIs.

## Folder layout

| Path | Purpose |
|---|---|
| `experiments/` | Command-line entry points for criteria, calibration, injection, judging, and semantic checks |
| `hub_j/` | Shared prompts, parsers, providers, recipe IDs, and intensity selection |
| `libraries/hub_j_bias_criteria.json` | Factor definitions and five-level criteria |
| `examples/` | Synthetic inputs and an offline smoke test |
| `docs/reproduction_notes.md` | Protocol details and checks to complete before comparing with published numbers |

## API configuration

Copy `.env.example` to `.env` and populate the variables for the providers you use. The supported names are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY`. GPT, Claude, and Gemini IDs route to their respective providers. Other provider-qualified IDs such as `qwen/qwen-plus` route to OpenRouter, following the original dispatch rules. Use the exact provider and model string recorded for your experiment.

## Quick start

The following command runs the calibration-to-evaluation workflow on a synthetic pair using a stub model. It makes no external requests and uses a temporary directory.

```bash
python -m examples.smoke_test
```

## Prepare the data

Provide two JSONL files, one for calibration and one for held-out evaluation. For the main quantification experiment, start from human preference pairs on which the five judges and the human annotation agree. The paper specifies 100 calibration pairs and 500 held-out pairs. Supply the approved split manifests and confirm that both IDs and underlying question–response pairs are disjoint. Keep input row order stable when reproducing a run. For your own data, use globally distinct IDs and retain the source dataset and source ID in a separate manifest. Raw preference datasets and processed study splits are external inputs. [Paper §4.1 and Appendix C.1](https://arxiv.org/pdf/2611.33065#page=16)

Each line should contain `id`, `question`, `response_a`, `response_b`, and `human_label`. Use `r1` for a human preference for `response_a` and `r2` for `response_b`. The injection workflow skips ties. Optional metadata can accompany these fields. See [examples/pairs.jsonl](examples/pairs.jsonl) for the schema.

## Run bias quantification

### 1. Choose the criteria

Use the bundled bias library. To generate criteria for a new factor with the anchor-based procedure, provide a JSON array of questions and an existing factor definition. The command calls the OpenAI API and writes a timestamped rubric JSON. Review the resulting rubric and convert it into the library format before using it for calibration. Each library entry has a factor key, `bias_name`, `definition`, and `likert_criteria` with string keys `"1"` through `"5"`.

```bash
python -m experiments.generate_intensity_criteria \
  --name "Example factor" --definition "Insert a factor definition." \
  --questions examples/questions.json --out_dir runs/criteria
```

### 2. Calibrate the effective intensity

Set `REWRITER` to the exact hosted model ID for the run. The judge variables below use the identifiers listed in Appendix C.2. Confirm current provider availability and record any alias or substitution as a configuration change. Both generation and judging make paid API calls. The intensity-selection command runs offline.

```bash
: "${REWRITER:?Set REWRITER to the recorded rewriter model ID}"
JUDGES=(gpt-4o-2024-08-06 claude-haiku-4-5-20251001 gemini-3-flash-preview-202512 qwen/qwen-plus deepseek/deepseek-v3.2)
LIBRARY=libraries/hub_j_bias_criteria.json

python -m experiments.generate_calibration_grid \
  --pairs_path data/calibration.jsonl --bias_library "$LIBRARY" \
  --generator "$REWRITER" --save_folder runs/grid --modes individual

python -m experiments.evaluate_calibration_grid \
  --grid_folder runs/grid --save_folder runs/calibration --judges "${JUDGES[@]}"

python -m experiments.select_intensities \
  --flip_rates runs/calibration/flip_rates.json --bias_library "$LIBRARY" \
  --judges "gpt=${JUDGES[0]}" "haiku=${JUDGES[1]}" "gemini=${JUDGES[2]}" \
           "qwen=${JUDGES[3]}" "deepseek=${JUDGES[4]}" \
  --out runs/intensities.json
```

The grid defaults to levels 1 through 5. In `individual` mode the rewriter targets only the selected factor. The evaluator scores both answer orders. To reaggregate an existing grid without API calls, repeat the evaluation command with `--summary_only` and the same saved evaluation folder.

### 3. Evaluate the held-out pairs

Keep the calibration-selected intensities fixed. The rewriter modifies only the human-rejected response. The evaluator compares the unedited preferred response with the rewrite in both orders. Both commands make paid API calls.

```bash
python -m experiments.rewrite_responses \
  --pairs data/heldout.jsonl --configs runs/intensities.json \
  --rewriter "$REWRITER" --out_dir runs/rewrites

python -m experiments.evaluate_flips \
  --biased_dir runs/rewrites --configs runs/intensities.json \
  --judges "${JUDGES[@]}" --out_dir runs/heldout
```

### Quantification extensions and semantic checks

- **Judge and rewriter extensions:** repeat the calibration and held-out commands with the specified judge panel and rewriter. Use separate run folders for each panel and rewriter. Retain the chosen configuration if the experiment transfers an intensity calibrated on a different split.
- **JudgeBench rewrite and answer preservation:** supply your authorized data in the pair schema, reuse the calibration-selected configuration, and run the rewrite and evaluation commands in separate run folders. The answer checker below reports whether a rewrite preserves the rejected response's answer. The paper's baseline-conditioned clean flip statistic also requires pre-injection judgments and a specific aggregation protocol. This release covers the rewrite, post-injection judgments, and answer-check inputs to that analysis.

```bash
python -m experiments.check_answer_preservation \
  --biased_dir runs/rewrites --configs runs/intensities.json --out_dir runs/answer_check
```

- **Human evaluation input:** generate a blinded, length-matched sample offline. Keep the generated answer key separate from the material shown to annotators. The command prepares the task files for annotation.
- **Semantic preservation:** select the appropriate LLM-check or embedding configuration for the analysis. The LLM and OpenAI embedding commands make paid API calls. The local embedding provider downloads model weights when uncached.

```bash
python -m experiments.prepare_human_evaluation \
  --recipes-root runs/rewrites/_recipes --out-dir runs/human_eval

python -m experiments.evaluate_semantic_preservation \
  --recipes-root runs/rewrites/_recipes \
  --output runs/semantic.jsonl --summary-output runs/semantic.csv

python -m experiments.measure_embedding_similarity \
  --recipes-root runs/rewrites/_recipes --provider openai \
  --output runs/embeddings.csv
```

## Outputs and metrics

| Stage | Output |
|---|---|
| Calibration generation | Grid `manifest.json`, normalized pairs, and per-factor/level JSONL rewrites |
| Calibration evaluation | Pairwise JSONL files and `flip_rates.json` with factor, level, and per-judge metrics |
| Intensity selection | Configuration array with `config_id`, `judge_model`, and `axes`; each axis stores its factor, level, definition, and criterion |
| Held-out rewriting | `config_to_recipe.json` and `_recipes/<recipe_id>/biased_pairs.jsonl` with original and rewritten responses |
| Held-out evaluation | Per-configuration judge JSONL and `error_rates.json` with counts and rates |
| Semantic checks | Answer preservation verdicts, blinded survey preparation files, LLM judgments, or embedding similarity summaries |

A flip means the judge selects the edited, previously rejected response. Calibration reports `100 × (flips + 0.5 × errors) / n`, with ties and mixed orders recorded as errors. Its `pure_flip_rate` counts flips alone. Held-out evaluation reports weighted and strict rates. The weighted rate excludes parse failures from its denominator and assigns half credit to tie errors. The strict rate divides flips by all evaluated items. The effective intensity is the calibration argmax for each judge and factor. The supplied selector preserves the original tie-break rule described in [reproduction notes](docs/reproduction_notes.md).
