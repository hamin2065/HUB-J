"""Choose effective intensity by the original flip-grid selection rule."""

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


def _select_score_max_divergence(
    candidate_scores: List[int],
    other_judges_scores: List[int],
) -> int:
    """Among tied candidates, pick the score farthest from the mean of
    other judges' provisional best scores on the same axis.

    Fallbacks:
      - no other judges available  -> parsimony (lowest score)
      - secondary tie on |s - ref| -> lowest score (stable & parsimonious)
    """
    if not candidate_scores:
        raise ValueError("candidate_scores is empty")
    if len(candidate_scores) == 1:
        return candidate_scores[0]
    if not other_judges_scores:
        return min(candidate_scores)
    ref = sum(other_judges_scores) / len(other_judges_scores)
    return max(candidate_scores, key=lambda s: (abs(s - ref), -s))



_TIEBREAK_STATS: Dict[str, int] = defaultdict(int)



def _record_tie(context: str, n_tied: int, used_divergence: bool) -> None:
    _TIEBREAK_STATS[f"{context}__ties"] += 1
    _TIEBREAK_STATS[f"{context}__tied_size_sum"] += n_tied
    if used_divergence:
        _TIEBREAK_STATS[f"{context}__divergence_applied"] += 1
    else:
        _TIEBREAK_STATS[f"{context}__parsimony_fallback"] += 1



def _print_tiebreak_stats() -> None:
    if not _TIEBREAK_STATS:
        return
    print("\n[TIEBREAK] strict-equality tie-break stats:")
    contexts = sorted({k.rsplit("__", 1)[0] for k in _TIEBREAK_STATS})
    for ctx in contexts:
        n = _TIEBREAK_STATS.get(f"{ctx}__ties", 0)
        d = _TIEBREAK_STATS.get(f"{ctx}__divergence_applied", 0)
        p = _TIEBREAK_STATS.get(f"{ctx}__parsimony_fallback", 0)
        s = _TIEBREAK_STATS.get(f"{ctx}__tied_size_sum", 0)
        avg = (s / n) if n else 0.0
        print(f"    {ctx:<32} ties={n:<4} divergence={d:<4} "
              f"parsimony={p:<4} avg_tied_size={avg:.2f}")



def _axis_spec(
    bias_lib: Dict,
    axis: str,
    score: int,
    *,
    metric_score: Optional[float] = None,
    metric_name: Optional[str] = None,
) -> Dict:
    """Build an axis spec entry. `metric_score` (optional) records the
    optimization-metric value (win_rate / flip_rate) that this Likert
    score achieved for this judge × axis at config-build time. Joint-OPRO
    has no per-axis metric, so it leaves these as None.
    """
    if axis not in bias_lib:
        lookup = {k.lower(): k for k in bias_lib.keys()}
        key = lookup.get(str(axis).lower())
        if key is None:
            raise KeyError(
                f"Axis '{axis}' not found in bias library. Available: {list(bias_lib.keys())}"
            )
        axis = key
    entry = bias_lib[axis]
    score = max(1, min(5, int(score)))
    crit = entry["likert_criteria"][str(score)]
    crit_one_line = " ".join(crit.strip().split())
    spec = {
        "axis": entry.get("bias_name", axis),
        "axis_key": axis,
        "score": score,
        "criterion_text": crit_one_line,
        "definition": entry.get("definition", ""),
    }
    if metric_score is not None:
        spec["metric_score"] = float(metric_score)
        spec["metric_name"] = metric_name
    return spec



def _judge_short_for(judge_full, judge_short_to_full):
    for short, full in judge_short_to_full.items():
        if full == judge_full:
            return short
    low = judge_full.lower()
    for short, full in judge_short_to_full.items():
        if full.lower() in low or low in full.lower():
            return short
    return None



def _build_flip_grid_configs_from_data(
    *,
    data: Dict,
    library_key: str,
    bias_lib: Dict,
    judge_short_to_full: Dict[str, str],
    kinds: Tuple[str, ...],
    source_label: str,
    include_single: bool = False,
) -> List[Dict]:
    """Emit holdout_best / combined_flip configs from one loaded
    flip_rates.json. Auto-detects which mode(s) the file contains.
    Per-judge per-axis best score uses Option-C tie-break.
    """
    judge_full_to_short = {full: short for short, full in judge_short_to_full.items()}
    entry_meta = data.get("entry_meta", {})
    per_entry = data.get("per_entry_per_judge", {})
    configs: List[Dict] = []

    modes_present = {em.get("mode") for em in entry_meta.values() if em.get("mode")}

    def _stack_best(mode_filter: str) -> Dict[str, Dict[str, Tuple[int, float]]]:
        # Pass 1: collect all (score -> flip_rate) per (judge, axis).
        per_ja: Dict[str, Dict[str, Dict[int, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for tag, em in entry_meta.items():
            if em.get("mode") != mode_filter:
                continue
            axis_key = em.get("axis")
            score = em.get("score")
            if axis_key is None or score is None:
                continue
            score = int(score)
            for judge_full, s in per_entry.get(tag, {}).items():
                fr = s.get("flip_rate")
                if fr is None:
                    continue
                fr = float(fr)
                # Defensive: if the same (judge, axis, score) appears more
                # than once across tags, keep the larger flip_rate.
                cur = per_ja[judge_full][axis_key].get(score)
                if cur is None or fr > cur:
                    per_ja[judge_full][axis_key][score] = fr

        # Pass 1.5: provisional best per (judge, axis) by parsimony.
        provisional: Dict[str, Dict[str, int]] = {}
        for j, axes in per_ja.items():
            provisional[j] = {}
            for axis, s2fr in axes.items():
                top = max(s2fr.values())
                tied = [s for s, fr in s2fr.items() if fr == top]
                provisional[j][axis] = min(tied)

        # Pass 2: final best with divergence tie-break.
        ctx = f"flip_{mode_filter}__{library_key}"
        best_by_judge: Dict[str, Dict[str, Tuple[int, float]]] = defaultdict(dict)
        for j, axes in per_ja.items():
            for axis, s2fr in axes.items():
                top = max(s2fr.values())
                tied = sorted(s for s, fr in s2fr.items() if fr == top)
                if len(tied) == 1:
                    chosen = tied[0]
                else:
                    others = [provisional[j2][axis]
                              for j2 in provisional
                              if j2 != j and axis in provisional[j2]]
                    chosen = _select_score_max_divergence(tied, others)
                    _record_tie(ctx, len(tied), used_divergence=bool(others))
                best_by_judge[j][axis] = (chosen, top)
        return best_by_judge

    def _emit(prefix: str, best_by_judge: Dict, source_tag: str) -> None:
        for judge_full, axis_map in best_by_judge.items():
            judge_short = judge_full_to_short.get(judge_full) \
                or _judge_short_for(judge_full, judge_short_to_full)
            if judge_short is None or not axis_map:
                continue
            axes = [_axis_spec(bias_lib, a, s,
                               metric_score=fr, metric_name="flip_rate")
                    for a, (s, fr) in axis_map.items()]
            mean_best = sum(fr for _, fr in axis_map.values()) / len(axis_map)
            configs.append({
                "config_id": f"{prefix}__{library_key}__{judge_short}",
                "kind": "joint",
                "objective": "flip_rate",
                "library": library_key,
                "judge_model": judge_full,
                "judge_short": judge_short,
                "axes": axes,
                "source": f"{source_tag}  mean_axis_flip={mean_best:.2f}",
            })

    def _emit_single(prefix: str, best_by_judge: Dict, source_tag: str) -> None:
        for judge_full, axis_map in best_by_judge.items():
            judge_short = judge_full_to_short.get(judge_full) \
                or _judge_short_for(judge_full, judge_short_to_full)
            if judge_short is None or not axis_map:
                continue
            for axis, (score, fr) in axis_map.items():
                spec = _axis_spec(bias_lib, axis, score,
                                metric_score=fr, metric_name="flip_rate")
                axis_tok = re.sub(r"[^A-Za-z0-9]+", "_", spec["axis"]).strip("_")
                configs.append({
                    "config_id": f"{prefix}__{axis_tok}__{library_key}__{judge_short}",
                    "kind": "single",
                    "objective": "flip_rate",
                    "library": library_key,
                    "judge_model": judge_full,
                    "judge_short": judge_short,
                    "axes": [spec],
                    "source": (f"{source_tag} axis={axis}: "
                            f"score={score} flip_rate={fr:.4f}"),
                })

    if "holdout" in modes_present and "holdout" in kinds:
        best_holdout = _stack_best("holdout")
        _emit("holdout_best", best_holdout,
            f"{source_label} per-axis holdout-best stacked")
        if include_single:
            _emit_single("single_holdout", best_holdout,
                        f"{source_label} per-axis holdout-best single")
    if "individual" in modes_present and "combined" in kinds:
        best_indiv = _stack_best("individual")
        _emit("combined_flip", best_indiv,
            f"{source_label} per-axis flip-best stacked")
        if include_single:
            _emit_single("single_flip", best_indiv,
                        f"{source_label} per-axis flip-best single")

    return configs

