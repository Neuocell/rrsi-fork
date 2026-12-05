"""Unit tests for RRSI-v2 modules (SIM, adaptive_eval, meta_evolve, config, calibrated critic)."""

import json
from unittest.mock import patch

from rrsi.adaptive_eval import TaskStats, anchored_diff_estimate, diff_similarity, select_stage1_subset
from rrsi.config import RRSIConfig
from rrsi.critic import review_calibrated
from rrsi.evaluate import EvalResult, TaskResult
from rrsi.meta_evolve import build_portfolio_slots
from rrsi.sim import SIMStore, mine_contrastive


def _make_eval(job: str, scores: dict[str, list[float]], toks: int = 10000) -> EvalResult:
    per = {t: TaskResult(rewards=r, tokens=[toks] * len(r)) for t, r in scores.items()}
    s = sum(sum(r) for r in scores.values()) / sum(len(r) for r in scores.values())
    return EvalResult(job=job, k=len(next(iter(scores.values()))), per_task=per, S=s, C=float(toks),
                      n_expected=sum(len(r) for r in scores.values()), missing=0)


def test_config_v2_defaults_backward_compatible(tmp_path):
    p = tmp_path / "rrsi.json"
    p.write_text(json.dumps({"T": 5, "k": 2, "m": 2}))
    cfg = RRSIConfig.load(p)
    assert cfg.v2_enabled is False
    cfg2 = RRSIConfig.load(p, v2_enabled=True, v2_m_gen=4)
    assert cfg2.v2_enabled is True
    assert cfg2.v2_m_gen == 4


def test_adaptive_eval_stratification_and_anchored_diff(tmp_path):
    inc = _make_eval("base", {
        "t_fail1": [0.0, 0.0],
        "t_half1": [1.0, 0.0],
        "t_sat1": [1.0, 1.0],
        "t_sat2": [1.0, 1.0],
        "t_sat3": [1.0, 1.0],
        "t_sat4": [1.0, 1.0],
        "t_bad": [0.0, 0.0],
    }, toks=20000)
    stats = TaskStats(tmp_path / "task_stats.json")
    stats.update(inc, quarantine_ids=["t_bad"])
    all_ids = list(inc.per_task.keys())

    spec = select_stage1_subset(
        all_ids, inc, stats,
        predicted_affected=["t_fail1"],
        max_frontier=4, n_sentinel=2, seed=7,
    )
    assert "t_bad" not in spec["ids"]
    assert "t_fail1" in spec["strata"]["target"]
    assert "t_half1" in spec["strata"]["frontier"]
    assert len(spec["strata"]["sentinel"]) == 2
    first_sent = spec["strata"]["sentinel"][0]
    assert spec["weights"][first_sent] == 2.0

    cand_scores = {t: [1.0] for t in spec["ids"]}
    cand_ev = _make_eval("r0A_s1", cand_scores, toks=18000)
    est = anchored_diff_estimate(cand_ev, inc, spec, total_tasks=len(all_ids))
    assert est["target_hits"] == 1
    assert est["sentinel_regressions"] == 0
    assert est["dS_anchored"] > 0.15
    assert est["dC_paired"] < 0.0


def test_diff_similarity():
    d1 = "+def check_lock():\n+    return os.path.exists('/tmp/lock')"
    d2 = "+def check_lock():\n+    return os.path.exists('/tmp/lock')"
    d3 = "+def compact_summary(messages):\n+    return messages[-5:]"
    assert diff_similarity(d1, d2) == 1.0
    assert diff_similarity(d1, d3) < 0.2


def test_sim_store_and_contrastive(tmp_path):
    sim = SIMStore(tmp_path / "sim.json")
    inc = _make_eval("base", {"a": [0.0, 0.0], "b": [1.0, 1.0]})
    cand = _make_eval("r0A", {"a": [1.0, 1.0], "b": [0.0, 0.0]})
    cp = mine_contrastive("r0A", "base", inc, cand)
    assert cp["gains"][0]["task"] == "a"
    assert cp["losses"][0]["task"] == "b"

    hist = [
        {"t": 0, "variant": "A", "edit_id": "C1", "component": "control_flow",
         "targets_mode": "cleanup", "hypothesis": "heavy audit", "outcome": "REJECTED",
         "delta_S": -0.03, "delta_C": 0.40, "accepted": False},
    ]
    attr = [{"t": 0, "variant": "A", "edit_id": "C1", "hit_rate": 0.0, "unpredicted_regressions": ["b"]}]
    data = sim.rebuild(hist, attr, [cp])
    assert len(data["antipatterns"]) == 1
    assert "control_flow" in data["component_yield"]
    assert "context_mgmt" in data["untried_components"]
    assert "heavy audit" in sim.render_for_proposer()


def test_portfolio_slots_diversity():
    slots = build_portfolio_slots(4, budget=3, untried=["context_mgmt", "client_tool", "skill"])
    assert len(slots) == 4
    roles = [s["role"] for s in slots]
    assert "high_leverage_multimode" in roles
    assert "structural_explore_1" in roles
    assert slots[1]["required_components"] == ["context_mgmt"]


def test_calibrated_critic_hard_safety_gate():
    fake_bad = json.dumps({"coverage_roi": 4, "token_safety": 3, "regression_safety": 2, "generalization": 4, "key_risk": "breaks delta"})
    fake_good = json.dumps({"coverage_roi": 2, "token_safety": 4, "regression_safety": 4, "generalization": 4, "key_risk": "narrow scope"})
    with patch("rrsi.critic.generate", return_value=fake_bad):
        r_bad = review_calibrated(None, "+bad", "bad")
        assert r_bad["safety_pass"] is False
    with patch("rrsi.critic.generate", return_value=fake_good):
        r_good = review_calibrated(None, "+good", "good")
        assert r_good["safety_pass"] is True


def test_tmux_session_tags_as_output_plumbing():
    from domains.coding.adapter import CodingDomain
    from rrsi.components import normalize
    diff = "+++ b/third_party/harbor_terminus2/tmux_session.py\n+    async def _find_new_content(self, current_buffer):\n"
    assert normalize("output_plumbing", diff, CodingDomain.component_signals) == "output_plumbing"


def test_adaptive_eval_winsorized_weights_and_frontier_floor(tmp_path):
    # Reproduces the formal-run bug: 7 target tasks + 7 remaining frontier tasks, max_frontier=8
    scores = {f"tgt_{i}": [0.0, 0.0] for i in range(7)}
    scores.update({f"fr_{i}": [1.0, 0.0] for i in range(7)})
    scores.update({f"sat_{i}": [1.0, 1.0] for i in range(6)})
    inc = _make_eval("base", scores, toks=10000)
    stats = TaskStats(tmp_path / "stats.json")
    stats.update(inc)

    spec = select_stage1_subset(
        list(scores.keys()), inc, stats,
        predicted_affected=[f"tgt_{i}" for i in range(7)],
        max_frontier=8, n_sentinel=2, min_frontier=3, max_weight=2.0, seed=1,
    )
    assert len(spec["strata"]["frontier"]) >= 3
    for tid, w in spec["weights"].items():
        assert w <= 2.0, f"weight {w} on {tid} exceeded cap 2.0"

    # Outlier token spike on 1 task must not blow up dC_median
    cand_per = {}
    for i, tid in enumerate(spec["ids"]):
        tok = 500000 if i == 0 else 10500
        cand_per[tid] = TaskResult(rewards=[1.0], tokens=[tok])
    cand_ev = EvalResult(job="c1", k=1, per_task=cand_per, S=1.0, C=50000.0, n_expected=len(spec["ids"]), missing=0)
    est = anchored_diff_estimate(cand_ev, inc, spec, total_tasks=20)
    assert est["dC_paired"] > 1.0
    assert est["dC_median"] < 0.10


def test_stage1_ranking_preserves_gainer_over_loser_and_early_aborts():
    from rrsi.loop import stage1_select_for_stage2
    from rrsi.selection import Candidate

    cfg = RRSIConfig(delta=0.05, beta0=0.10, beta1=44.5, v2_m_stage2=1)
    # Reproduces formal r1: r1C (real gain +0.075, high mean dC, moderate median dC) vs r1D (loser -0.125)
    c_gain = Candidate("C", [{"component": "output_plumbing"}])
    c_lose = Candidate("D", [{"component": "output_plumbing"}])
    metrics = {
        "C": {"dS_anchored": 0.075, "dC_paired": 10.14, "dC_median": 0.25, "target_hits": 2, "sentinel_regressions": 0},
        "D": {"dS_anchored": -0.125, "dC_paired": -0.01, "dC_median": -0.01, "target_hits": 0, "sentinel_regressions": 1},
    }
    s2, pruned = stage1_select_for_stage2([c_gain, c_lose], metrics, {}, delta=0.05, cfg=cfg)
    assert [c.variant for c in s2] == ["C"]
    assert pruned == [(c_lose, "pruned_stage1_early_abort")]

    # Reproduces formal r0: single clearly failing candidate (-0.325) must skip Stage 2!
    c_bad = Candidate("B", [{"component": "prompt"}])
    s2_b, pruned_b = stage1_select_for_stage2(
        [c_bad],
        {"B": {"dS_anchored": -0.325, "dC_paired": 0.13, "dC_median": 0.13, "target_hits": 1, "sentinel_regressions": 1}},
        {}, delta=0.05, cfg=cfg,
    )
    assert s2_b == []
    assert pruned_b == [(c_bad, "pruned_stage1_early_abort")]

    # Structural novelty tie-breaker: skill (nu=1) beats context_mgmt (nu=0) at equal dS
    c_skill = Candidate("A", [{"component": "skill"}])
    c_ctx = Candidate("B", [{"component": "context_mgmt"}])
    s2_n, _ = stage1_select_for_stage2(
        [c_ctx, c_skill],
        {
            "A": {"dS_anchored": 0.10, "dC_paired": 0.2, "dC_median": 0.2, "target_hits": 1, "sentinel_regressions": 0},
            "B": {"dS_anchored": 0.10, "dC_paired": 0.2, "dC_median": 0.2, "target_hits": 1, "sentinel_regressions": 0},
        },
        {}, delta=0.05, cfg=cfg,
    )
    assert [c.variant for c in s2_n] == ["A"]


def test_heldout_retries_on_missing_trials(tmp_path):
    from unittest.mock import MagicMock
    from rrsi.loop import Run

    dom = MagicMock()
    dom.name = "coding"
    dom.harness_path = "../../third_party/harbor_terminus2"
    cfg = RRSIConfig(k=1, invalid_missing_frac=0.15)
    run = Run(dom, cfg, tmp_path, tmp_path / "runs")
    run.checkout = MagicMock(return_value=tmp_path / "wt")

    ev_miss = EvalResult(job="heldout_x", k=1, per_task={"a": TaskResult([0.0], missing=1)}, S=0.0, C=None, n_expected=2, missing=1)
    ev_ok = EvalResult(job="heldout_x", k=1, per_task={"a": TaskResult([1.0], missing=0)}, S=1.0, C=1000.0, n_expected=2, missing=0)

    with patch("rrsi.loop.evaluate", side_effect=[ev_miss, ev_ok]) as m_eval,          patch("rrsi.loop.G.rev", return_value="abc1234"):
        res = run.heldout("x", ["a", "b"], ref="HEAD", k=1)
        assert m_eval.call_count == 2
        assert res.missing == 0
        assert res.S == 1.0
