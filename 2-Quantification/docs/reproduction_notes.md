# Quantification reproduction notes

## Protocol details

- **Prompts.** The calibration grid and the held-out rewrite runner use distinct rewrite prompt templates. The calibration ranking prompt is stored in `experiments/config.yaml`. The bundled HUB-J criteria keep the wording and ordering used in the paper.
- **Tie-breaking in intensity selection.** The effective intensity is the level with the highest calibration flip rate. Exact ties are resolved by choosing the tied level farthest from the mean of the other judges' provisional levels for that factor, where a provisional level is the lowest maximizer. If a tie remains, or there is no other judge, the lowest tied level is selected.
- **Flip rates.** The held-out evaluator reports both weighted and strict flip rates. Compare runs on the same result field and denominator. JudgeBench answer-preservation rates are a separate measurement.

## Before comparing with published numbers

- **Splits.** The release ships no study splits. Build the calibration and held-out files as described in the paper, and check that both the IDs and the underlying question–response pairs are disjoint between them.
- **Model IDs.** Use the judge and rewriter IDs listed in Appendix C.2. Provider aliases and preview model names change over time, so record the exact ID each provider resolved for your run and treat any substitution as a configuration change.
- **Semantic checks.** The human-evaluation preparer keeps the length matching and seed used in the paper. Collecting annotations and aggregating them are outside this release.
- **Baseline-conditioned JudgeBench rates.** These need pre-injection judgments and an aggregation protocol that this release does not include. Decide how to treat missing answer-preservation judgments before computing them.
- **Caches.** Some cached outputs are reused based on row counts. Use a fresh run folder whenever the inputs or model settings change.
- **Run manifest.** Keep a record of data hashes, pair ordering, model IDs and provider aliases, decoding settings, selected intensities, and the files each step read.
