#!/usr/bin/env python3
"""Scaled-up head-to-head comparison on main: RRSI-v2.2 vs Vanilla RRSI.

Coverage: ALL 81 clean, policy-safe Terminal-Bench 2.1 tasks (excluding only the 8
documented Quarantine tasks: 5 infra/filter/fixture broken + 3 offensive cyber-security/
cryptanalysis tasks that trigger GPT API cyber-security policy blocks):
  - 49 Stratified Evolve tasks (7 Hard + 9 Frontier + 7 Near-Ceiling + 26 Easy), k=2, T=5 rounds
  - 32 Completely Disjoint Held-out OOD tasks (2 Hard + 5 Frontier + 5 Near-Ceiling + 20 Easy), k=1

Both arms start from the exact same shared 49x2=98-trial baseline.
Fully resume-safe with automatic Docker empty-network pruning, transient infra retry
guards, incremental per-round summary updates, and zero-missing OOD repair.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Credentials are supplied by the caller; never read personal auth files.
if not os.environ.get("OPENAI_API_KEY") or not os.environ.get("OPENAI_BASE_URL"):
    raise RuntimeError("Set OPENAI_API_KEY and OPENAI_BASE_URL before execution")
os.environ["OPENAI_API_BASE"] = os.environ["OPENAI_BASE_URL"]
os.environ["RRSI_POLICY_MODEL"] = "openai/gpt-6-sol"
os.environ["RRSI_POLICY_LABEL"] = "gpt-6-sol"
os.environ["RRSI_SEARCH_MODEL"] = "openai/gpt-6-sol"
os.environ.setdefault("RRSI_CODING_VENV", str(REPO / "domains/coding/.venv"))
os.environ.setdefault("RRSI_CODING_PYTHON", str(Path(os.environ["RRSI_CODING_VENV"]) / "bin/python"))
os.environ["RRSI_GUARD_MIN_FREE_GB"] = "5"
os.environ["RRSI_GUARD_ALLOW_RECLAIM"] = "0"

# 8 Documented Quarantine Tasks (excluded from both Evolve & OOD for GPT policy / infra):
#   Infra / external filter / missing fixture (5):
#     break-filter-js-from-html (100% BadGatewayError)
#     model-extraction-relu-logits (100% BadGatewayError)
#     crack-7z-hash (55% BadGatewayError)
#     torch-pipeline-parallelism (100% 1800s VerifierTimeoutError)
#     reshard-c4-data (missing offline verifier fixture)
#   GPT cyber-security policy / offensive key-extraction & cryptanalysis (3):
#     vulnerable-secret (100% blocked by cyber-security policy on gpt-6-sol)
#     feal-differential-cryptanalysis (offensive chosen-plaintext key recovery attack)
#     feal-linear-cryptanalysis (offensive linear cryptanalysis key recovery attack)
QUARANTINE_TASKS = [
    "break-filter-js-from-html",
    "model-extraction-relu-logits",
    "crack-7z-hash",
    "torch-pipeline-parallelism",
    "reshard-c4-data",
    "vulnerable-secret",
    "feal-differential-cryptanalysis",
    "feal-linear-cryptanalysis",
]

# 49 Stratified Clean TB2.1 Evolve Tasks (mirrors true TB2.1 difficulty distribution)
EVOLVE_TASKS = [
    # 7 Hard (0.00 - 0.15 historical)
    "configure-git-webserver",
    "raman-fitting",
    "filter-js-from-html",
    "mailman",
    "extract-elf",
    "sanitize-git-repo",
    "sam-cell-seg",
    # 9 Frontier (0.30 - 0.85 historical)
    "video-processing",
    "dna-assembly",
    "install-windows-3.11",
    "fix-ocaml-gc",
    "dna-insert",
    "pytorch-model-cli",
    "query-optimize",
    "gcode-to-text",
    "build-pov-ray",
    # 7 Near-Ceiling (0.95 historical)
    "constraints-scheduling",
    "multi-source-data-merger",
    "password-recovery",
    "custom-memory-heap-crash",
    "adaptive-rejection-sampler",
    "sqlite-with-gcov",
    "qemu-alpine-ssh",
    # 26 Ceiling / Easy (1.00 historical, stratified across full token spectrum)
    "regex-log",
    "cancel-async-tasks",
    "openssl-selfsigned-cert",
    "distribution-search",
    "log-summary-date-ranges",
    "db-wal-recovery",
    "write-compressor",
    "git-leak-recovery",
    "kv-store-grpc",
    "nginx-request-logging",
    "sqlite-db-truncate",
    "fix-git",
    "headless-terminal",
    "large-scale-text-editing",
    "code-from-image",
    "git-multibranch",
    "circuit-fibsqrt",
    "tune-mjcf",
    "llm-inference-batching-scheduler",
    "portfolio-optimization",
    "build-pmars",
    "financial-document-processor",
    "path-tracing",
    "make-mips-interpreter",
    "cobol-modernization",
    "caffe-cifar-10",
]

# 32 Completely Disjoint Held-out OOD Tasks (ALL remaining clean policy-safe TB2.1 tasks!)
HELDOUT_OOD_TASKS = [
    # 2 Hard (0.00 - 0.15 historical)
    "make-doom-for-mips",
    "mteb-retrieve",
    # 5 Frontier (0.30 - 0.85 historical)
    "build-cython-ext",
    "schemelike-metacircular-eval",
    "hf-model-inference",
    "train-fasttext",
    "mteb-leaderboard",
    # 5 Near-Ceiling (0.95 historical)
    "pytorch-model-recovery",
    "protein-assembly",
    "rstan-to-pystan",
    "mcmc-sampling-stan",
    "extract-moves-from-video",
    # 20 Ceiling / Easy (1.00 historical)
    "prove-plus-comm",
    "polyglot-rust-c",
    "polyglot-c-py",
    "pypi-server",
    "modernize-scientific-stack",
    "bn-fit-modify",
    "sparql-university",
    "fix-code-vulnerability",
    "torch-tensor-parallelism",
    "largest-eigenval",
    "chess-best-move",
    "gpt2-codegolf",
    "merge-diff-arc-agi-task",
    "qemu-startup",
    "overfull-hbox",
    "regex-chess",
    "winning-avg-corewars",
    "path-tracing-reverse",
    "count-dataset-tokens",
    "compile-compcert",
]

assert len(EVOLVE_TASKS) == 49 and len(set(EVOLVE_TASKS)) == 49
assert len(HELDOUT_OOD_TASKS) == 32 and len(set(HELDOUT_OOD_TASKS)) == 32
assert set(EVOLVE_TASKS).isdisjoint(set(HELDOUT_OOD_TASKS))
assert set(EVOLVE_TASKS).isdisjoint(set(QUARANTINE_TASKS))
assert set(HELDOUT_OOD_TASKS).isdisjoint(set(QUARANTINE_TASKS))

os.environ["RRSI_CODING_TASK_IDS"] = ",".join(EVOLVE_TASKS)

import domains.coding.adapter as coding_adapter
from rrsi import gitops as G
from rrsi.config import RRSIConfig
from rrsi.domain import load_domain
from rrsi.evaluate import aggregate
from rrsi.loop import Run

SCALED_ROOT = REPO / "runs_scaled"
SCALED_ROOT.mkdir(parents=True, exist_ok=True)
TIMING_PATH = SCALED_ROOT / "timings.json"
SUMMARY_PATH = SCALED_ROOT / "scaled_comparison_summary.json"
_existing_fr = SCALED_ROOT / "vanilla" / "coding" / "frontier.json"
if _existing_fr.exists():
    BASE_COMMIT = json.loads(_existing_fr.read_text())["trajectory"][0]["commit"]
else:
    BASE_COMMIT = G.rev(REPO, "HEAD")
N_ROUNDS = 5
EVOLVE_CONCURRENCY = 4
OOD_CONCURRENCY = 2

domain = load_domain(REPO / "domains" / "coding")
coding_adapter.CFG["concurrency"] = EVOLVE_CONCURRENCY


def prune_empty_networks(tag: str = "scaled") -> None:
    try:
        subprocess.run(["docker", "network", "prune", "-f"],
                       capture_output=True, text=True, timeout=15)
        nets = subprocess.check_output(
            ["docker", "network", "ls", "-q"], text=True, timeout=10
        ).splitlines()
        print(f"[{tag}] docker networks after prune: {len(nets)}/31", flush=True)
    except Exception as e:
        print(f"[{tag}] network prune warning: {e}", flush=True)


def load_timings() -> dict:
    return json.loads(TIMING_PATH.read_text()) if TIMING_PATH.exists() else {}


def save_timing(key: str, sec: float) -> None:
    d = load_timings()
    d[key] = round(sec, 1)
    TIMING_PATH.write_text(json.dumps(d, indent=2))


def make_cfg(v2: bool) -> RRSIConfig:
    return RRSIConfig.load(
        REPO / "domains" / "coding" / "rrsi.json",
        T=N_ROUNDS,
        k=2,
        m=2,
        b_min=1,
        b_max=3,
        w=2,
        m_draft=1,
        delta=0.03,  # 3 passes out of 100 trials on 50x2 suite
        beta0=0.10,
        beta1=44.5,
        w_s=0.0,
        w_c=15.0,
        w_n=0.5,
        repair_rounds=3,
        invalid_missing_frac=0.15,
        n_fail_traces=18,
        n_success_traces=6,
        eval_parallel=1,
        proposer_model="openai/gpt-6-sol",
        analyst_model="openai/gpt-6-sol",
        critic_model="openai/gpt-6-sol",
        v2_enabled=v2,
        v2_m_gen=4,
        v2_m_stage1=3,
        v2_m_stage2=1,
        v2_stage1_k=1,
        v2_stage1_max_frontier=16,  # target + frontier cap = 16
        v2_stage1_sentinel=4,       # + 4 rotating sentinels = 20/50 tasks in Stage 1
        v2_calibrated_critic=True,
        v2_sim_enabled=True,
        v2_challenger_enabled=True,
        v2_meta_interval=1,
        v2_cache_analysis=True,
        v2_parallel_draft=4,
    )


def ensure_branch(branch: str, start: str) -> None:
    if not G.branch_exists(REPO, branch):
        G.git(REPO, "branch", branch, start, check=True)


def run_round_resilient(run: Run, r: int, label: str, max_attempts: int = 3) -> float:
    """Execute one round with safe auto-retry on transient Docker/infra SystemExit."""
    t0 = time.time()
    for attempt in range(1, max_attempts + 1):
        prune_empty_networks(f"{label}-r{r}")
        try:
            run.round(r)
            return time.time() - t0
        except SystemExit as exc:
            msg = str(exc)
            print(f"[scaled] {label} r{r} attempt {attempt}/{max_attempts} hit SystemExit: {msg}", flush=True)
            if attempt >= max_attempts:
                raise
            # Clean only incomplete eval.json or infra-failed smoke prep.json so Harbor resumes cleanly
            rdir = run.runs / f"r{r}"
            if rdir.exists():
                for vdir in sorted(p for p in rdir.iterdir() if p.is_dir() and len(p.name) == 1):
                    ep = vdir / "eval.json"
                    if ep.exists():
                        try:
                            ed = json.loads(ep.read_text())
                            if ed.get("missing", 0) > 0:
                                ep.unlink()
                                print(f"[scaled]   cleared incomplete {ep} (missing={ed['missing']})", flush=True)
                        except Exception:
                            ep.unlink(missing_ok=True)
                    pp = vdir / "prep.json"
                    if "smoke infrastructure failure" in msg and pp.exists():
                        try:
                            pd = json.loads(pp.read_text())
                            if pd.get("gate_failure") == "smoke_fail":
                                pp.unlink()
                                print(f"[scaled]   cleared infra-failed smoke {pp}", flush=True)
                        except Exception:
                            pass
            prune_empty_networks(f"{label}-r{r}-retry")
            time.sleep(10)
    return time.time() - t0


def count_real_trials(jobs_dir: Path, exclude: set[str]) -> tuple[int, int]:
    eval_n, smoke_n = 0, 0
    if not jobs_dir.exists():
        return 0, 0
    for j in sorted(jobs_dir.iterdir()):
        if not j.is_dir() or j.name in exclude:
            continue
        real = [d for d in j.iterdir() if d.is_dir() and not d.is_symlink() and (d / "result.json").exists()]
        if "smoke" in j.name:
            smoke_n += len(real)
        else:
            eval_n += len(real)
    return eval_n, smoke_n


def median_rel_token_change(base_ev: dict, final_ev: dict) -> float | None:
    ratios = []
    for t, btr in base_ev["per_task"].items():
        if t not in final_ev["per_task"]:
            continue
        bt = [x for x in btr.get("tokens", []) if isinstance(x, (int, float)) and x > 0]
        ft = [x for x in final_ev["per_task"][t].get("tokens", []) if isinstance(x, (int, float)) and x > 0]
        if bt and ft:
            ratios.append((sum(ft) / len(ft) - sum(bt) / len(bt)) / (sum(bt) / len(bt)))
    return round(100.0 * statistics.median(ratios), 2) if ratios else None


def summarize_arm(label: str, run: Run, prefix: str, timings: dict) -> dict | None:
    if not run.frontier_path.exists():
        return None
    fr = run.frontier()
    hist = run.history.records()
    cand_recs = [x for x in hist if x.get("edit_id")]
    unique_cands = {(x["t"], x["variant"]) for x in cand_recs}
    accepted_cands = {(x["t"], x["variant"]) for x in cand_recs if x.get("accepted")}
    comps = sorted({x["component"] for x in cand_recs if x.get("component")})
    eval_n, smoke_n = count_real_trials(run.jobs, exclude={"base"})
    base_S = fr["trajectory"][0]["S"]
    base_C = fr["trajectory"][0]["C"]
    final_S = fr["incumbent"]["S"]
    final_C = fr["incumbent"]["C"]
    wall_s = round(sum(v for k, v in timings.items() if k.startswith(f"{prefix}_r")), 1)
    base_ev = json.loads(run.eval_path("base").read_text())
    final_ev = json.loads(run.eval_path(fr["incumbent"]["job"]).read_text())
    return {
        "arm": label,
        "rounds_completed": len(fr["trajectory"]) - 1,
        "base_S": round(base_S, 4),
        "final_S": round(final_S, 4),
        "delta_S": round(final_S - base_S, 4),
        "base_C": round(base_C, 1) if base_C else None,
        "final_C": round(final_C, 1) if final_C else None,
        "delta_C_pct": round(100.0 * (final_C - base_C) / base_C, 2) if (base_C and final_C) else None,
        "median_per_task_dC_pct": median_rel_token_change(base_ev, final_ev),
        "proposals_drafted": len(unique_cands),
        "proposals_accepted": len(accepted_cands),
        "distinct_components": comps,
        "eval_rollouts": eval_n,
        "smoke_rollouts": smoke_n,
        "total_rollouts": eval_n + smoke_n,
        "wall_s": wall_s,
        "incumbent_commit": fr["incumbent"]["commit"],
        "trajectory": fr["trajectory"],
    }


def write_summary(v2_run: Run, vanilla_run: Run, ood_results: dict) -> dict:
    timings = load_timings()
    summary = {
        "experiment": "scaled_49evolve_32ood_5rounds",
        "base_commit": BASE_COMMIT,
        "evolve_tasks": EVOLVE_TASKS,
        "heldout_ood_tasks": HELDOUT_OOD_TASKS,
        "quarantine_excluded": QUARANTINE_TASKS,
        "n_rounds": N_ROUNDS,
        "evolve_k": 2,
        "ood_k": 1,
        "delta": 0.03,
        "concurrency": {"evolve": EVOLVE_CONCURRENCY, "ood": OOD_CONCURRENCY},
        "model": os.environ["RRSI_POLICY_MODEL"],
        "timings": timings,
        "rrsi_v2_2": summarize_arm("RRSI-v2.2", v2_run, "v2_2", timings),
        "vanilla": summarize_arm("Vanilla RRSI", vanilla_run, "vanilla", timings),
        "heldout_ood": ood_results,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def eval_and_repair_ood(ood_run: Run, label: str, commit: str, base_commit: str, base_ev_d: dict | None) -> tuple[dict, dict]:
    """Run 34-task Held-out OOD at k=1, then cleanly repair any missing infra trials to 0/34."""
    base_job = f"heldout_{label}"
    ep = ood_run.eval_path(base_job)

    if label != "base" and commit == base_commit and base_ev_d is not None:
        print(f"[scaled] OOD {label} == base commit ({commit}); reusing base OOD S={base_ev_d['S']:.4f}", flush=True)
        ev_d = base_ev_d
    else:
        coding_adapter.CFG["concurrency"] = EVOLVE_CONCURRENCY
        if not ep.exists():
            prune_empty_networks(f"ood-{label}")
            t0 = time.time()
            ev = ood_run.heldout(label, HELDOUT_OOD_TASKS, ref=commit, k=1)
            save_timing(f"ood_{label}", time.time() - t0)
            ev_d = ev.to_json()
        else:
            ev_d = json.loads(ep.read_text())

        # Check for any remaining missing trials and run targeted concurrency=2 repair passes
        per_task, _ = domain.score(ood_run.runs, base_job, HELDOUT_OOD_TASKS, 1)
        missing_ids = [t for t in HELDOUT_OOD_TASKS if per_task[t].missing > 0]
        if missing_ids:
            coding_adapter.CFG["concurrency"] = OOD_CONCURRENCY
            wt = ood_run.checkout(f"ood_repair_{label}", commit)
            try:
                for attempt in range(2):
                    if not missing_ids:
                        break
                    prune_empty_networks(f"ood-rep-{label}-{attempt}")
                    rep_job = f"{base_job}_rep{attempt}"
                    rep_dir = ood_run.jobs / rep_job
                    if rep_dir.exists():
                        shutil.rmtree(rep_dir)
                    t0 = time.time()
                    print(f"[scaled] Repairing {len(missing_ids)} missing OOD tasks for {label} ({rep_job}, c={OOD_CONCURRENCY})...", flush=True)
                    domain.run(wt, ood_run.runs, rep_job, missing_ids, 1, log_prefix=rep_job)
                    save_timing(f"ood_{label}_rep{attempt}", time.time() - t0)
                    rep_trials = domain._trials(ood_run.runs, rep_job)
                    bdir = ood_run.jobs / base_job
                    still_missing = []
                    for t in missing_ids:
                        valid_dirs = []
                        for td in rep_trials.get(t, []):
                            res = coding_adapter._load_result(td)
                            if res is not None and not coding_adapter.infra_failure(res):
                                valid_dirs.append(td)
                        if valid_dirs:
                            for old_td in list(bdir.glob(f"{t}__*")) + list(bdir.glob(f"*__{t}__*")):
                                if old_td.is_dir():
                                    shutil.rmtree(old_td)
                            shutil.copytree(valid_dirs[0], bdir / valid_dirs[0].name)
                        else:
                            still_missing.append(t)
                    missing_ids = still_missing
            finally:
                G.worktree_remove(REPO, wt)
                coding_adapter.CFG["concurrency"] = EVOLVE_CONCURRENCY
            per_task, extra = domain.score(ood_run.runs, base_job, HELDOUT_OOD_TASKS, 1)
            ev = aggregate(base_job, 1, per_task, extra)
            ev.save(ep)
            ev_d = ev.to_json()

    rec = {
        "commit": commit,
        "S": round(ev_d["S"], 4),
        "C": round(ev_d["C"], 1) if ev_d.get("C") else None,
        "passes": (ev_d.get("extra") or {}).get("total_passes"),
        "n_trials": (ev_d.get("extra") or {}).get("n_trials"),
        "missing": ev_d.get("missing"),
        "median_per_task_dC_pct": (
            0.0 if label == "base" else (median_rel_token_change(base_ev_d, ev_d) if base_ev_d else None)
        ),
    }
    print(f"[scaled] FINAL OOD {label}: S={rec['S']:.4f} ({rec['passes']}/{len(HELDOUT_OOD_TASKS)}), "
          f"C={rec['C']}, dC_med={rec['median_per_task_dC_pct']}%, missing={rec['missing']}/{len(HELDOUT_OOD_TASKS)}",
          flush=True)
    return rec, ev_d


def main() -> None:
    if "--validate-only" in sys.argv:
        # Validate every task ID exists in the Terminal-Bench 2.1 dataset
        all_ds = set(coding_adapter.ALL_TASK_IDS) if hasattr(coding_adapter, "ALL_TASK_IDS") else set()
        print(f"[validate] evolve={len(EVOLVE_TASKS)}, heldout={len(HELDOUT_OOD_TASKS)}, "
              f"quarantine={len(QUARANTINE_TASKS)}, total={len(EVOLVE_TASKS)+len(HELDOUT_OOD_TASKS)+len(QUARANTINE_TASKS)}")
        print(f"[validate] base_commit={BASE_COMMIT}, concurrency={coding_adapter.CFG.get('concurrency')}")
        print(f"[validate] domain.evolve_ids() count={len(domain.evolve_ids())}")
        assert set(domain.evolve_ids()) == set(EVOLVE_TASKS)
        print("[validate] ALL CHECKS PASSED")
        return

    print(f"[scaled] === Scaled-Up Comparison on main ({BASE_COMMIT}) ===", flush=True)
    print(f"[scaled] {len(EVOLVE_TASKS)} Evolve (k=2, T={N_ROUNDS}) + {len(HELDOUT_OOD_TASKS)} Disjoint Held-out OOD (k=1) = {len(EVOLVE_TASKS)+len(HELDOUT_OOD_TASKS)} clean policy-safe TB2.1 tasks", flush=True)
    print(f"[scaled] Concurrency: evolve={EVOLVE_CONCURRENCY}, ood={OOD_CONCURRENCY} | delta=0.03 | model={os.environ['RRSI_POLICY_MODEL']}", flush=True)

    ensure_branch("scaled/coding_v2_2", BASE_COMMIT)
    ensure_branch("scaled/coding_vanilla", BASE_COMMIT)

    v2_run = Run(domain, make_cfg(True), REPO, SCALED_ROOT / "v2_2", branch="scaled/coding_v2_2")
    vanilla_run = Run(domain, make_cfg(False), REPO, SCALED_ROOT / "vanilla", branch="scaled/coding_vanilla")
    ood_results: dict = {}

    # -----------------------------------------------------------------------
    # Step 1: Shared Clean Baseline (50 tasks x k=2 = 100 trials)
    # -----------------------------------------------------------------------
    if not vanilla_run.frontier_path.exists():
        print("\n[scaled] === Step 1: Shared Baseline (50 tasks x k=2 = 100 trials) ===", flush=True)
        for attempt in range(1, 4):
            prune_empty_networks(f"base-try{attempt}")
            t0 = time.time()
            try:
                vanilla_run.baseline(job="base")
                ev_b = json.loads(vanilla_run.eval_path("base").read_text())
                if ev_b.get("missing", 0) > 0 and attempt < 3:
                    print(f"[scaled] Baseline had missing={ev_b['missing']}; retrying resume...", flush=True)
                    vanilla_run.frontier_path.unlink(missing_ok=True)
                    vanilla_run.eval_path("base").unlink(missing_ok=True)
                    (vanilla_run.runs / "history.jsonl").unlink(missing_ok=True)
                    continue
                save_timing("baseline", time.time() - t0)
                print(f"[scaled] Shared baseline done: S={ev_b['S']:.4f} C={ev_b['C']} missing={ev_b['missing']} in {time.time()-t0:.1f}s", flush=True)
                break
            except Exception as e:
                print(f"[scaled] Baseline attempt {attempt} error: {e}", flush=True)
                if attempt >= 3:
                    raise
                time.sleep(10)
    else:
        print("[scaled] Reusing existing shared baseline", flush=True)

    if not v2_run.frontier_path.exists():
        src_job = vanilla_run.jobs / "base"
        dst_job = v2_run.jobs / "base"
        if not dst_job.exists():
            shutil.copytree(src_job, dst_job)
        src_ev = vanilla_run.eval_path("base")
        dst_ev = v2_run.eval_path("base")
        if src_ev.exists() and not dst_ev.exists():
            dst_ev.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_ev, dst_ev)
        shutil.copy2(vanilla_run.frontier_path, v2_run.frontier_path)
        shutil.copy2(vanilla_run.runs / "history.jsonl", v2_run.runs / "history.jsonl")
        fr = v2_run.frontier()
        fr["config"] = v2_run.cfg.dump()
        v2_run.save_frontier(fr)
        print("[scaled] Cloned shared 50x2 baseline into RRSI-v2.2 arm cleanly", flush=True)

    write_summary(v2_run, vanilla_run, ood_results)

    # -----------------------------------------------------------------------
    # Step 2: Arm B — RRSI-v2.2 (5 rounds) FIRST
    # -----------------------------------------------------------------------
    print(f"\n[scaled] === Step 2: Arm B — RRSI-v2.2 ({N_ROUNDS} rounds, 50 tasks x k=2) ===", flush=True)
    for r in range(N_ROUNDS):
        fr = v2_run.frontier()
        if len(fr["trajectory"]) <= r + 1:
            sec = run_round_resilient(v2_run, r, "v2_2")
            save_timing(f"v2_2_r{r}", sec)
            write_summary(v2_run, vanilla_run, ood_results)
        else:
            print(f"[scaled] RRSI-v2.2 round {r} already done", flush=True)

    # -----------------------------------------------------------------------
    # Step 3: Arm A — Vanilla RRSI (5 rounds)
    # -----------------------------------------------------------------------
    print(f"\n[scaled] === Step 3: Arm A — Vanilla RRSI ({N_ROUNDS} rounds, 50 tasks x k=2) ===", flush=True)
    for r in range(N_ROUNDS):
        fr = vanilla_run.frontier()
        if len(fr["trajectory"]) <= r + 1:
            sec = run_round_resilient(vanilla_run, r, "vanilla")
            save_timing(f"vanilla_r{r}", sec)
            write_summary(v2_run, vanilla_run, ood_results)
        else:
            print(f"[scaled] Vanilla RRSI round {r} already done", flush=True)

    # -----------------------------------------------------------------------
    # Step 4: 34-Task Disjoint Held-out OOD Evaluation (k=1, zero-missing repair)
    # -----------------------------------------------------------------------
    print(f"\n[scaled] === Step 4: Disjoint Held-out OOD ({len(HELDOUT_OOD_TASKS)} unseen tasks x k=1) ===", flush=True)
    ood_run = Run(domain, make_cfg(False), REPO, SCALED_ROOT / "ood", branch="scaled/coding_v2_2")

    base_rec, base_ev_d = eval_and_repair_ood(ood_run, "base", BASE_COMMIT, BASE_COMMIT, None)
    ood_results["base"] = base_rec
    write_summary(v2_run, vanilla_run, ood_results)

    v2_commit = v2_run.frontier()["incumbent"]["commit"]
    v2_rec, _ = eval_and_repair_ood(ood_run, "v2_2_final", v2_commit, BASE_COMMIT, base_ev_d)
    ood_results["v2_2_final"] = v2_rec
    write_summary(v2_run, vanilla_run, ood_results)

    van_commit = vanilla_run.frontier()["incumbent"]["commit"]
    van_rec, _ = eval_and_repair_ood(ood_run, "vanilla_final", van_commit, BASE_COMMIT, base_ev_d)
    ood_results["vanilla_final"] = van_rec
    summary = write_summary(v2_run, vanilla_run, ood_results)

    prune_empty_networks("scaled-final")
    print("\n=== SCALED COMPARISON COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
