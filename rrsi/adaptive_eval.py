"""Adaptive Task Selection, Quarantine, and Anchored-Difference Estimation (RRSI-v2).

Inspired by Task-CoEvolve (arXiv:2608.20169):
- Maintains causal per-task empirical pass rates across prior evaluations.
- Quarantines tasks with persistent external/infra failures.
- Selects a stratified Stage-1 evaluation subset per candidate:
    D_target (predicted_affected + mode cluster)
    + D_frontier (highest-variance / non-saturated tasks)
    + D_sentinel (rotating sample from saturated tasks for regression detection)
- Computes an unbiased Anchored-Difference (Hajek-weighted) estimate of full-suite
  Delta S so Stage-1 scores are directly comparable to incumbent S.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .evaluate import EvalResult, relative_cost_change


class TaskStats:
    """Causal per-task performance tracker across rounds."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def load(self) -> dict:
        if not self.path.exists():
            return {"tasks": {}, "quarantine": []}
        return json.loads(self.path.read_text())

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1))

    def update(self, ev: EvalResult, quarantine_ids: list[str] | None = None) -> dict:
        data = self.load()
        tmap = data.setdefault("tasks", {})
        for tid, tr in ev.per_task.items():
            rec = tmap.setdefault(tid, {"n_evals": 0, "sum_mean": 0.0, "last_mean": 0.0, "consec_zero": 0})
            m = float(tr.mean)
            rec["n_evals"] += 1
            rec["sum_mean"] = round(rec["sum_mean"] + m, 6)
            rec["last_mean"] = round(m, 4)
            rec["consec_zero"] = (rec["consec_zero"] + 1) if m <= 0.001 else 0
        if quarantine_ids:
            q = sorted(set(data.get("quarantine") or []) | set(quarantine_ids))
            data["quarantine"] = q
        self.save(data)
        return data

    def empirical_means(self, all_ids: list[str], inc_ev: EvalResult | None = None) -> dict[str, float]:
        data = self.load()
        tmap = data.get("tasks", {})
        out = {}
        for tid in all_ids:
            if tid in tmap and tmap[tid].get("n_evals", 0) > 0:
                out[tid] = tmap[tid]["sum_mean"] / tmap[tid]["n_evals"]
            elif inc_ev and tid in inc_ev.per_task:
                out[tid] = float(inc_ev.per_task[tid].mean)
            else:
                out[tid] = 0.5
        return out


def select_stage1_subset(
    all_ids: list[str],
    inc_ev: EvalResult,
    stats: TaskStats,
    predicted_affected: list[str] | None = None,
    mode_tasks: list[str] | None = None,
    max_frontier: int = 20,
    n_sentinel: int = 4,
    seed: int = 0,
    min_frontier: int = 3,
    max_weight: float = 2.0,
) -> dict:
    """Build causal stratified Stage-1 task list and Hajek stratum weights.

    Returns:
      {
        "ids": [...],
        "strata": {"target": [...], "frontier": [...], "sentinel": [...]},
        "weights": {tid: float},
        "clean_total": int,
        "quarantined": [...],
      }
    """
    data = stats.load()
    quarantined = sorted(set(data.get("quarantine") or []) & set(all_ids))
    clean_ids = [t for t in all_ids if t not in quarantined]
    means = stats.empirical_means(clean_ids, inc_ev)

    # 1. D_target: predicted_affected + failure-mode cluster tasks (always weight 1.0)
    target_set = []
    for t in list(predicted_affected or []) + list(mode_tasks or []):
        if t in clean_ids and t not in target_set:
            target_set.append(t)

    # 2. Remaining tasks split into non-saturated (frontier, p < 1.0) vs saturated (p >= 1.0)
    rem = [t for t in clean_ids if t not in target_set]
    frontier_all = [t for t in rem if means.get(t, 0.5) < 0.999]
    saturated_all = [t for t in rem if means.get(t, 0.5) >= 0.999]

    # Rank frontier by Bernoulli variance p*(1-p) + headroom bonus (1-p)
    frontier_all.sort(key=lambda t: -(means[t] * (1.0 - means[t]) + 0.15 * (1.0 - means[t])))
    # Decouple frontier floor from target_set so a single frontier task can never get 7x weight!
    n_front_quota = max(min(min_frontier, len(frontier_all)), max_frontier - len(target_set))
    frontier_sel = frontier_all[:n_front_quota]

    # Rotate sentinel sample deterministically by seed
    rng = random.Random(seed)
    n_s = min(n_sentinel, len(saturated_all))
    sentinel_sel = rng.sample(saturated_all, n_s) if n_s > 0 else []

    # Winsorized Hajek inverse-probability weights (capped at max_weight to prevent noise blow-up)
    w_front = min(max_weight, len(frontier_all) / len(frontier_sel)) if frontier_sel else 1.0
    w_sent = min(max_weight, len(saturated_all) / len(sentinel_sel)) if sentinel_sel else 1.0

    weights = {}
    for t in target_set:
        weights[t] = 1.0
    for t in frontier_sel:
        weights[t] = w_front
    for t in sentinel_sel:
        weights[t] = w_sent

    selected = target_set + frontier_sel + sentinel_sel
    if not selected:
        selected = list(clean_ids)
        weights = {t: 1.0 for t in selected}

    return {
        "ids": selected,
        "strata": {"target": target_set, "frontier": frontier_sel, "sentinel": sentinel_sel},
        "weights": weights,
        "clean_total": len(clean_ids),
        "quarantined": quarantined,
    }


def anchored_diff_estimate(
    cand_ev: EvalResult,
    inc_ev: EvalResult,
    subset_spec: dict,
    total_tasks: int,
) -> dict:
    """Anchored-Difference (Hajek) estimator of full-suite S and Delta S from Stage-1 subset."""
    weights = subset_spec["weights"]
    diff_num = 0.0
    target_hits = 0
    target_total = 0
    sentinel_regressions = 0

    target_ids = set(subset_spec["strata"]["target"])
    sentinel_ids = set(subset_spec["strata"]["sentinel"])

    for tid, w in weights.items():
        if tid not in cand_ev.per_task or tid not in inc_ev.per_task:
            continue
        c_m = cand_ev.per_task[tid].mean
        i_m = inc_ev.per_task[tid].mean
        diff_num += w * (c_m - i_m)
        if tid in target_ids:
            target_total += 1
            if c_m > i_m + 1e-6:
                target_hits += 1
        if tid in sentinel_ids and c_m < i_m - 0.25:
            sentinel_regressions += 1

    dS_hat = diff_num / max(1, total_tasks)
    S_hat = max(0.0, min(1.0, inc_ev.S + dS_hat))

    # Paired token cost change (both mean and outlier-resistant per-task median)
    import statistics as _stats
    inc_toks, cand_toks, rel_changes = [], [], []
    for tid in weights:
        if tid in inc_ev.per_task and tid in cand_ev.per_task:
            it = [x for x in inc_ev.per_task[tid].tokens if isinstance(x, (int, float)) and x > 0]
            ct = [x for x in cand_ev.per_task[tid].tokens if isinstance(x, (int, float)) and x > 0]
            if it and ct:
                im, cm = sum(it) / len(it), sum(ct) / len(ct)
                inc_toks.append(im)
                cand_toks.append(cm)
                rel_changes.append((cm - im) / im)
    dC_paired = (
        relative_cost_change(sum(cand_toks) / len(cand_toks), sum(inc_toks) / len(inc_toks))
        if inc_toks and cand_toks else 0.0
    )
    dC_median = _stats.median(rel_changes) if rel_changes else dC_paired

    return {
        "S_anchored": round(S_hat, 6),
        "dS_anchored": round(dS_hat, 6),
        "dC_paired": round(dC_paired, 4),
        "dC_median": round(dC_median, 4),
        "target_hits": target_hits,
        "target_total": target_total,
        "sentinel_regressions": sentinel_regressions,
        "n_eval_tasks": len(weights),
    }


_DIFF_STOP = {"def", "return", "self", "none", "true", "false", "for", "and", "not", "with", "from", "import", "pass", "else", "elif", "the", "that", "this"}

def diff_similarity(diff_a: str, diff_b: str) -> float:
    """Fast token-Jaccard novelty similarity between two unified diffs (0=disjoint, 1=identical)."""
    def added_tokens(d: str) -> set[str]:
        toks = set()
        for line in d.splitlines():
            if (line.startswith("+") and not line.startswith("+++")) or (
                line.startswith("-") and not line.startswith("---")
            ):
                toks.update(w.lower() for w in line[1:].split() if len(w) > 2 and w.lower() not in _DIFF_STOP)
        return toks

    a, b = added_tokens(diff_a), added_tokens(diff_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
