# Auditing the Judge

**Auditing the Judge: Human-Derived Bias Discovery, Quantification, and Mitigation in LLM Judges**  
Hamin Koo, Chanjoo Jung, Fangzhao Wu, and Jaehyung Kim · NeurIPS 2026 · [Paper](https://arxiv.org/pdf/2611.33065)

HUB-J studies how attributes of candidate responses affect the preferences of LLM judges. It discovers interpretable bias factors from human–judge disagreements, measures susceptibility through controlled edits to rejected responses, and estimates counterfactual preferences by removing fitted bias effects.

## Repository layout

The code is organized as three stages. Each folder is self-contained, with its own README and `requirements.txt`.

| Stage | Folder | What it does | Main output |
|---|---|---|---|
| 1. Discovery | [1-Discovery/](1-Discovery/) | Extracts bias features from cases where all judges disagree with the human label, then groups them into the top-K bias factors | Factor names and definitions |
| 2. Quantification | [2-Quantification/](2-Quantification/) | Rewrites the human-rejected response at five intensity levels per factor and measures how often each judge flips | Per-judge flip judgments and effective intensities |
| 3. Mitigation | [3-Mitigation/](3-Mitigation/) | Fits a two-stage model to the flip judgments and reports the judge's preference with the bias term removed | Raw and bias-corrected rates per factor |

The stages connect as follows:

- The factors from stage 1 become entries in the stage 2 bias library, [2-Quantification/libraries/hub_j_bias_criteria.json](2-Quantification/libraries/hub_j_bias_criteria.json), once five-level intensity criteria are written for them. The library in this release already contains the five HUB-J factors.
- The `per_judge/` folder written by the stage 2 calibration evaluation is the input to the stage 3 notebook.

## Setup

Python 3.10 or newer is recommended. Install the requirements of the stage you want to run, from inside that stage's folder:

```bash
python -m venv .venv
source .venv/bin/activate
cd 2-Quantification            # or 1-Discovery, 3-Mitigation
python -m pip install -r requirements.txt
```

Stages 1 and 2 call hosted model APIs and read keys from the environment: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY`. Stage 3 runs offline.

Raw preference datasets and the processed study splits are external inputs and are not included.

## Citation

```bibtex
@inproceedings{koo2026auditing,
  title = {Auditing the Judge: Human-Derived Bias Discovery, Quantification, and Mitigation in LLM Judges},
  author = {Koo, Hamin and Jung, Chanjoo and Wu, Fangzhao and Kim, Jaehyung},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  eprint = {2611.33065},
  archivePrefix = {arXiv}
}
```

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

The paper acknowledges support from the MSIT/IITP Global Research Support Program in the Digital Field (RS-2024-00436680) and partial support from Microsoft Research Asia. [Paper acknowledgements](https://arxiv.org/pdf/2611.33065#page=11)
