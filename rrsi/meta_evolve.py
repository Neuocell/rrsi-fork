"""Outer-Loop Meta-Proposer Reflection & Portfolio Slot Controller (RRSI-v2)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .components import K
from .llm import generate

META_SYS = """You are the Outer-Loop Meta-Evolver of an agent harness evolution system.
Review the Meta-Metrics and Self-Improvement Memory (SIM) from recent evolution rounds.
Produce concise, entity-free meta-guidance that improves the Proposer's future hit rate,
component diversity, and token efficiency without hardcoding any task names.

Return STRICT JSON:
{
  "diagnosis": ["1-3 crisp empirical findings"],
  "new_patterns": [{"title": "...", "rule": "..."}],
  "new_guardrails": ["..."],
  "prefer_components": ["ordered list of 2-4 components to prioritize next"]
}"""


def build_portfolio_slots(
    m_gen: int,
    budget: int,
    untried: list[str],
    meta_state: dict | None = None,
) -> list[dict]:
    """Generate m_gen complementary Portfolio slot specifications."""
    preferred = (meta_state or {}).get("prefer_components") or []
    structural_untried = [c for c in ("context_mgmt", "output_plumbing", "client_tool", "skill", "memory", "config") if c in untried]
    if not structural_untried:
        structural_untried = [c for c in preferred if c in K] or ["output_plumbing", "context_mgmt"]

    templates = [
        {
            "role": "high_leverage_multimode",
            "required_components": None,
            "brief": (
                f"PORTFOLIO SLOT — HIGH-LEVERAGE FIX (budget b_t={budget}): "
                "Target the highest-impact recurring failure mode(s) affecting MULTIPLE tasks "
                "(aim for >=2 predicted_affected tasks; bundle up to 2 orthogonal edits if supported). "
                "Avoid repeating any refuted antipattern in SIM."
            ),
        },
        {
            "role": "structural_explore_1",
            "required_components": [structural_untried[0]],
            "brief": (
                f"PORTFOLIO SLOT — STRUCTURAL EXPLORATION (`{structural_untried[0]}`): "
                f"Design a clean, bounded mechanism on component `{structural_untried[0]}` "
                "(e.g., preserving explicit contract constraints across summarization, or "
                "improving terminal delta/output plumbing without breaking existing parsing). "
                "Do NOT submit a plain prose-only prompt edit."
            ),
        },
        {
            "role": "token_efficiency_plumbing",
            "required_components": ["output_plumbing", "context_mgmt", "config", "prompt"],
            "brief": (
                "PORTFOLIO SLOT — TOKEN EFFICIENCY & PRECISION: "
                "Improve pass rate OR cut policy token waste (-10%+) by reducing redundant output/retries "
                "or tightening verification focus WITHOUT adding mandatory extra turns or heavy reviews."
            ),
        },
        {
            "role": "structural_explore_2",
            "required_components": [structural_untried[1 % len(structural_untried)]],
            "brief": (
                f"PORTFOLIO SLOT — ALTERNATIVE LEVER (`{structural_untried[1 % len(structural_untried)]}`): "
                "Propose an orthogonal mechanism distinct from the other slots, explicitly leveraging "
                "SIM contrastive evidence and never-exercised harness capabilities."
            ),
        },
    ]

    slots = []
    for i in range(m_gen):
        tpl = dict(templates[i % len(templates)])
        tpl["slot_idx"] = i
        slots.append(tpl)
    return slots


def record_meta_metrics(path: Path, t: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"t": t, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), **metrics}
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_meta_metrics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def meta_reflect(
    metrics_rows: list[dict],
    sim_text: str,
    guidance_path: Path,
    state_path: Path,
    model: str | None = None,
) -> dict:
    """Run outer-loop Meta-Reflection and update versioned meta_guidance.md + meta_state.json."""
    payload = (
        f"=== RECENT META-METRICS ===\n{json.dumps(metrics_rows[-6:], indent=1)}\n\n"
        f"=== STRUCTURED SIM ===\n{sim_text[:5500]}"
    )
    raw = generate(payload, system=META_SYS, json_only=True, model=model, max_tokens=1200)
    try:
        out = json.loads(raw)
    except Exception:
        out = {"diagnosis": ["meta_reflect parse fallback"], "new_patterns": [], "new_guardrails": [], "prefer_components": []}

    lines = ["# Evolved Meta-Guidance (Auto-Updated by RRSI-v2 Meta-Evolver)\n"]
    if out.get("diagnosis"):
        lines.append("## Empirical Diagnosis")
        for d in out["diagnosis"][:4]:
            lines.append(f"- {d}")
    if out.get("new_patterns"):
        lines.append("\n## High-Yield Patterns")
        for p in out["new_patterns"][:5]:
            lines.append(f"- **{p.get('title', 'Pattern')}**: {p.get('rule', '')}")
    if out.get("new_guardrails"):
        lines.append("\n## Evolved Guardrails (Avoid Past Pitfalls)")
        for g in out["new_guardrails"][:5]:
            lines.append(f"- {g}")

    guidance_path.parent.mkdir(parents=True, exist_ok=True)
    guidance_path.write_text("\n".join(lines) + "\n")
    state_path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out
