"""Self-Improvement Memory (SIM) & Contrastive Evidence Store for RRSI-v2.

Inspired by SIM (arXiv:2611.18856) and Meta-Harness / Harness^2:
- Aggregates per-failure-mode attempted interventions, confirmed patterns,
  and refuted antipatterns (edits that regressed or inflated tokens).
- Computes per-component empirical yield (acceptance rate, avg dS, avg dC).
- Mines contrastive task pairs between incumbent and rejected/lost candidates
  so rejected rollouts still yield diagnostic signal.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .components import K
from .evaluate import EvalResult


class SIMStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def load(self) -> dict:
        if not self.path.exists():
            return {
                "modes": {},
                "component_yield": {},
                "untried_components": list(K),
                "contrastive_evidence": [],
                "antipatterns": [],
            }
        return json.loads(self.path.read_text())

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1))

    def rebuild(
        self,
        history_records: list[dict],
        attribution_rows: list[dict],
        contrastive_pairs: list[dict] | None = None,
    ) -> dict:
        modes: dict[str, dict] = defaultdict(
            lambda: {"attempts": [], "confirmed": [], "refuted_antipatterns": []}
        )
        comp_stats: dict[str, dict] = defaultdict(
            lambda: {"n": 0, "accepted": 0, "dS": [], "dC": []}
        )
        antipatterns: list[str] = []

        attr_idx = {(a.get("t"), a.get("variant"), a.get("edit_id")): a for a in attribution_rows}
        attr_by_tv = {(a.get("t"), a.get("variant")): a for a in attribution_rows}

        for r in history_records:
            if not r.get("edit_id"):
                continue
            t, v, eid = r.get("t"), r.get("variant"), r.get("edit_id")
            comp = r.get("component") or "unknown"
            mode = r.get("targets_mode") or "general"
            a = attr_idx.get((t, v, eid)) or attr_by_tv.get((t, v)) or {}
            dS = r.get("delta_S")
            dC = r.get("delta_C")
            entry = {
                "round": f"r{t}{v}",
                "component": comp,
                "hypothesis": str(r.get("hypothesis") or "")[:200],
                "outcome": r.get("outcome"),
                "dS": dS,
                "dC": dC,
                "hit_rate": a.get("hit_rate"),
                "predicted": r.get("predicted_affected") or [],
                "unpredicted_regressions": (a.get("unpredicted_regressions") or [])[:5],
            }
            modes[mode]["attempts"].append(entry)
            if r.get("accepted"):
                modes[mode]["confirmed"].append(entry)
            elif dS is not None and (dS < -0.015 or (dC is not None and dC > 0.20) or a.get("hit_rate") == 0.0):
                ap = (
                    f"{entry['round']} [{comp}] on {mode}: dS={dS:+.4f}, "
                    f"dC={(dC or 0.0):+.1%}, hit={entry['hit_rate']} -> {entry['hypothesis']}"
                )
                modes[mode]["refuted_antipatterns"].append(ap)
                antipatterns.append(ap)

            if comp in K and dS is not None:
                cs = comp_stats[comp]
                cs["n"] += 1
                cs["accepted"] += int(bool(r.get("accepted")))
                cs["dS"].append(float(dS))
                if dC is not None:
                    cs["dC"].append(float(dC))

        comp_yield = {}
        for c, cs in comp_stats.items():
            comp_yield[c] = {
                "n": cs["n"],
                "accepted": cs["accepted"],
                "avg_dS": round(sum(cs["dS"]) / len(cs["dS"]), 5) if cs["dS"] else None,
                "avg_dC": round(sum(cs["dC"]) / len(cs["dC"]), 4) if cs["dC"] else None,
            }

        prev = self.load()
        existing_contrast = list(prev.get("contrastive_evidence") or [])
        if contrastive_pairs:
            seen_keys = {(x.get("candidate"), x.get("vs")) for x in existing_contrast}
            for cp in contrastive_pairs:
                key = (cp.get("candidate"), cp.get("vs"))
                if key not in seen_keys:
                    existing_contrast.append(cp)
                    seen_keys.add(key)

        data = {
            "modes": dict(modes),
            "component_yield": comp_yield,
            "untried_components": [c for c in K if c not in comp_yield],
            "contrastive_evidence": existing_contrast[-16:],
            "antipatterns": antipatterns[-16:],
        }
        self.save(data)
        return data

    def render_for_proposer(self, max_chars: int = 6000) -> str:
        data = self.load()
        compact = {
            "component_yield": data.get("component_yield", {}),
            "untried_components": data.get("untried_components", []),
            "refuted_antipatterns_DO_NOT_REPEAT": data.get("antipatterns", [])[-10:],
            "contrastive_evidence": data.get("contrastive_evidence", [])[-6:],
            "mode_summaries": {
                m: {
                    "n_attempts": len(v.get("attempts", [])),
                    "n_confirmed": len(v.get("confirmed", [])),
                    "last_refuted": (v.get("refuted_antipatterns") or [])[-2:],
                }
                for m, v in list((data.get("modes") or {}).items())[:10]
            },
        }
        return json.dumps(compact, ensure_ascii=False, indent=1)[:max_chars]


def mine_contrastive(
    cand_label: str,
    inc_label: str,
    inc_ev: EvalResult,
    cand_ev: EvalResult,
    threshold: float = 0.45,
) -> dict:
    """Identify tasks where candidate diverged meaningfully from incumbent."""
    gains, losses = [], []
    for tid, inc_tr in inc_ev.per_task.items():
        if tid not in cand_ev.per_task:
            continue
        diff = cand_ev.per_task[tid].mean - inc_tr.mean
        if diff >= threshold:
            gains.append({"task": tid, "inc": round(inc_tr.mean, 2), "cand": round(cand_ev.per_task[tid].mean, 2)})
        elif diff <= -threshold:
            losses.append({"task": tid, "inc": round(inc_tr.mean, 2), "cand": round(cand_ev.per_task[tid].mean, 2)})
    return {
        "candidate": cand_label,
        "vs": inc_label,
        "gains": gains[:8],
        "losses": losses[:8],
    }
