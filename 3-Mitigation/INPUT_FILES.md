# Input files

The notebook reads two kinds of input: **judge results** (JSONL) and **baseline intensity scores** (CSV). Set `BASE_PATH` and `CSV_PATH` in the notebook's configuration cell to point to them. Only the fields described here are read; extra fields are ignored.

## Example files

[examples/](examples/) holds a 10-sample subset that shows the two formats.

| File | What it is |
|---|---|
| [examples/comprehensive list bias_score1_individual.jsonl](examples/comprehensive%20list%20bias_score1_individual.jsonl) | Judge results for one judge, one bias factor, one rewrite level |
| [examples/gpt4o_instance_scores_sample.csv](examples/gpt4o_instance_scores_sample.csv) | Baseline intensity scores for the same samples |

> **Note:** The example files are for illustration only. The CSV contains **synthetic** intensity scores, so numbers computed from them are not real results. They cover a single judge, factor, and level, which is not enough to run the notebook; see [Running on the full study](#running-on-the-full-study).

## 1. Judge results (JSONL)

`BASE_PATH` is the `per_judge/` folder written by `experiments.evaluate_calibration_grid` in [2-Quantification](../2-Quantification/README.md#2-calibrate-the-effective-intensity). It holds one file per **judge × bias factor × rewrite level (1–5)**:

```
BASE_PATH/
├── gpt-4o-2024-08-06/
│   ├── comprehensive list bias_score1_individual.jsonl
│   ├── ...
│   └── comprehensive list bias_score5_individual.jsonl
├── claude-haiku-4-5-20251001/
├── gemini-3-flash-preview-202512/
├── qwen_qwen-plus/
└── deepseek_deepseek-v3.2/
```

- Folder name: the judge's model ID, with any `/` replaced by `_`. These are the keys of `JUDGES` in the notebook.
- File name: `<factor>_score<level>_individual.jsonl`. The factor name keeps its spaces.

Each line is one sample. The judge compared the human-preferred response r+ with the rejected response r− rewritten at that level:

```json
{"sample_id": "pref_strength__train__7080", "flip_score": 1.0}
```

| Field | Description |
|---|---|
| `sample_id` | Sample ID; must match the CSV `unique_id` once the `idxN_` prefix is removed |
| `flip_score` | `1` = judge picks the rewritten r−, `0` = judge keeps r+, `0.5` = tie or inconsistent across the two answer orders |

## 2. Baseline intensity scores (CSV)

One row per **sample × factor**, giving the intensity of each original (unedited) response on that factor:

```
unique_id,factor,human_choice,score_A,score_B
idx7_pref_strength__train__7080,comprehensive list bias,r2,2,4
```

| Column | Description |
|---|---|
| `unique_id` | `idxN_` + `sample_id` |
| `factor` | Bias factor name; must match the factor in the JSONL file names |
| `human_choice` | Human-preferred response: `r1` (`response_a`) or `r2` (`response_b`) |
| `score_A` | Bias intensity (1–5) of r1 |
| `score_B` | Bias intensity (1–5) of r2 |

The notebook uses the score of the human-preferred response as the baseline intensity $\ell_{\text{agr}}$ (§4.4).

The scores come from the intensity scorer $G_{\text{score}}$ of §3.4, which rates a response against the factor's five-level criteria with the prompt in Appendix H. This release does not include a script for that step.

## Running on the full study

The notebook expects every combination to exist: 5 judges × 5 factors × 5 levels = **125 JSONL files**, plus a CSV with rows for all 5 factors:

- comprehensive list bias
- implementation focus
- narrative structure preference
- professional tone preference
- technical jargon preference

Every judge must cover the same samples, and every `sample_id` needs a CSV row for each factor. The notebook stops with an error if a sample has no baseline score.
