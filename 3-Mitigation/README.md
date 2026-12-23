# 3. Bias Mitigation

This stage estimates what a judge's preference would be with the bias effect removed. It is part of the [HUB-J code release](../README.md) and covers §3.4, §4.4, and Appendix F. [Paper](https://arxiv.org/pdf/2611.33065)

Each judge decision is modeled as

$$y_{m} = \sigma\big(\theta_m + \phi_m \tanh(\Delta) + \psi_m \gamma_x\big)$$

where $\Delta = \ell - \ell_{\text{agr}}$ is the gap between the rewrite's intensity level $\ell$ and the scored intensity $\ell_{\text{agr}}$ of the original human-preferred response (§4.4), and $\gamma_x$ is a query effect shared by all judges. The notebook fits the model in two stages and then drops the bias term:

1. **Stage 1.** Fix $\psi_m = 1$ and fit all judges jointly to estimate $\gamma_x$, then center it.
2. **Stage 2.** Freeze $\hat\gamma_x$ and fit $(\theta, \phi, \psi)$ for the target judge only.
3. **Debias.** Report the raw flip rate at the judge's effective intensity, the bias-corrected rate $\mathrm{BC} = \mathbb{E}_x[\sigma(\hat\theta + \hat\psi\hat\gamma_x)]$, and their difference.

## Installation

Python 3.10 or newer is recommended. The notebook runs offline and makes no API calls.

```bash
python -m pip install -r requirements.txt
jupyter notebook bias_mitigation.ipynb
```

## Folder layout

| Path | Purpose |
|---|---|
| `bias_mitigation.ipynb` | Data loading, both fitting stages, and the result table |
| `INPUT_FILES.md` | Format of the two input files |
| `examples/` | A 10-sample subset showing the input formats, with synthetic intensity scores |

## Prepare the data

The notebook reads two inputs. [INPUT_FILES.md](INPUT_FILES.md) describes the folder layout, file names, and fields.

| Variable | Input | Source |
|---|---|---|
| `BASE_PATH` | Per-judge flip judgments, one JSONL file per judge, factor, and level | The `per_judge/` folder written by `experiments.evaluate_calibration_grid` in [2-Quantification](../2-Quantification/README.md#2-calibrate-the-effective-intensity) |
| `CSV_PATH` | 1–5 intensity scores of the original responses, one row per pair and factor | The intensity scorer $G_{\text{score}}$ of §3.4. This release does not include a script for that step. |

A full run needs all five judges, five factors, and five levels. The files in `examples/` only illustrate the formats.

## Run

Set three things in the configuration cell, then run all cells:

| Variable | Meaning |
|---|---|
| `JUDGES` | Maps each `per_judge/` folder name to a short name. All listed judges are used in stage 1. A `/` in a model ID appears as `_` in the folder name. |
| `TARGET_JUDGE` | Short name of the judge to report |
| `EFFECTIVE_LEVEL` | Effective intensity of the target judge for each factor, taken from the stage 2 calibration. Update it whenever `TARGET_JUDGE` changes. |

## Outputs

The last cell prints one row per factor and a mean row:

| Column | Meaning |
|---|---|
| `theta`, `phi`, `psi` | Fitted parameters of the target judge |
| `phi_p` | p-value of the bias coefficient `phi` |
| `l*` | Effective intensity used for the raw rate |
| `Raw` | Observed flip rate (%) at `l*` |
| `BC` | Bias-corrected rate (%) |
| `Delta` | `Raw − BC`, the bias contribution in percentage points |
| `Bias %` | `Delta` as a share of `Raw` |
