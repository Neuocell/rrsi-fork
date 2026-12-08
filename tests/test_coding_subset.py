"""A pilot must pass its explicit task subset through to Harbor."""

import json
import os
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from domains.coding import adapter


def test_coding_subset_filters_harbor(monkeypatch, tmp_path):
    monkeypatch.setenv("RRSI_CODING_TASK_IDS", "fix-git,extract-elf")
    domain = adapter.CodingDomain()
    calls = []
    monkeypatch.setattr(adapter.subprocess, "run", lambda cmd, **kwargs:
                        (calls.append((cmd, kwargs)) or SimpleNamespace(returncode=0)))

    domain.run(tmp_path, tmp_path / "runs", "pilot", domain.evolve_ids(), 1)

    cmd, kwargs = calls[0]
    assert domain.evolve_ids() == ["fix-git", "extract-elf"]
    assert cmd[-4:] == ["-i", "terminal-bench/fix-git", "-i",
                        "terminal-bench/extract-elf"]
    assert cmd[0] == str(adapter.HERE / "scripts" / "run_eval.sh")
    assert kwargs["env"]["MODEL"] == adapter.POLICY_MODEL
    assert kwargs["env"]["RRSI_CODING_ROOT"] == str(tmp_path / "domains" / "coding")
    assert kwargs["env"]["RRSI_CODING_GUARD"] == str(adapter.HERE / "scripts" / "guard_disk.sh")


def test_cancelled_job_resumes_without_losing_completed_trials(monkeypatch, tmp_path):
    monkeypatch.setenv("RRSI_CODING_TASK_IDS", "fix-git,extract-elf")
    domain = adapter.CodingDomain()
    job_dir = tmp_path / "runs" / "jobs" / "base"
    job_dir.mkdir(parents=True)
    (job_dir / "config.json").write_text(json.dumps({
        "n_attempts": 1,
        "datasets": [{"name": adapter.CFG["dataset"],
                      "task_names": ["terminal-bench/fix-git",
                                     "terminal-bench/extract-elf"]}],
        "agents": [{"model_name": adapter.POLICY_MODEL}],
    }))
    (job_dir / "result.json").write_text("{}")
    completed = job_dir / "fix-git__done"
    completed.mkdir()
    (completed / "result.json").write_text(json.dumps({"task_name": "terminal-bench/fix-git"}))
    cancelled = job_dir / "extract-elf__cancelled"
    cancelled.mkdir()
    (cancelled / "result.json").write_text(json.dumps({
        "task_name": "terminal-bench/extract-elf",
        "exception_info": {"exception_type": "CancelledError", "exception_message": ""},
    }))
    calls = []
    monkeypatch.setattr(adapter.subprocess, "run", lambda cmd, **kwargs:
                        (calls.append(cmd) or SimpleNamespace(returncode=0)))

    domain.run(tmp_path, tmp_path / "runs", "base", domain.evolve_ids(), 1)

    assert "--resume" in calls[0]
    filter_arg = calls[0].index("--filter-error-type")
    assert calls[0][filter_arg + 1] == "CancelledError"
    assert completed.exists() and cancelled.exists()
    assert adapter.infra_failure(json.loads((cancelled / "result.json").read_text()))
    assert adapter.infra_failure({"exception_info": {
        "exception_type": "EnvironmentStartTimeoutError",
        "exception_message": "Environment start timed out after 600.0 seconds"}})
    assert not adapter.infra_failure({"exception_info": {
        "exception_type": "AgentTimeoutError", "exception_message": "agent timed out"}})

    with pytest.raises(RuntimeError, match="different saved model"):
        domain.run(tmp_path, tmp_path / "runs", "base", domain.evolve_ids(), 2)


def test_agent_dpkg_lock_is_terminal_zero_not_infrastructure():
    assert not adapter.infra_failure({"exception_info": {
        "exception_type": "RuntimeError",
        "exception_message": "dpkg lock remained occupied before verification",
    }})
    assert adapter.infra_failure({"exception_info": {
        "exception_type": "RuntimeError",
        "exception_message": "Docker compose image pull failed",
    }})


def test_docker_cleanup_skips_trials_still_starting(tmp_path):
    job_dir = tmp_path / "base"
    job_dir.mkdir()
    (job_dir / "config.json").write_text("{}")
    finished = job_dir / "finished__AbC123"
    finished.mkdir()
    (finished / "result.json").write_text("{}")
    (job_dir / "starting__DeF456").mkdir()
    calls = tmp_path / "docker-calls"
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/bash\n"
                      "printf '%s\\n' \"$*\" >> \"$DOCKER_CALLS\"\n"
                      "case \"$1 $2\" in\n"
                      "  'ps -aq') echo container-id ;;\n"
                      "  'inspect --format') echo created ;;\n"
                      "  'network ls') echo network-id ;;\n"
                      "  'network inspect') echo 0 ;;\n"
                      "esac\n")
    docker.chmod(0o755)
    script = Path(adapter.HERE / "scripts" / "cleanup_docker.sh")

    subprocess.run(["bash", str(script), str(job_dir)], check=True,
                   env={**os.environ, "RRSI_DOCKER_BIN": str(docker),
                        "DOCKER_CALLS": str(calls)}, capture_output=True)

    observed = calls.read_text()
    assert "finished__abc123__env" in observed
    assert "starting__def456__env" not in observed
    assert "rm container-id" in observed
    assert "network rm network-id" in observed


def test_reward_file_not_found_is_infra_unless_agent_held_dpkg_lock(tmp_path):
    exc_res = {"exception_info": {
        "exception_type": "RewardFileNotFoundError",
        "exception_message": "No reward file found at .../verifier/reward.txt",
    }}
    # Verifier died mid-setup (e.g. apt/uv download) -> infrastructure failure
    t_setup = tmp_path / "bn-fit-modify__setupcrash"
    (t_setup / "verifier").mkdir(parents=True)
    (t_setup / "verifier" / "test-stdout.txt").write_text("Downloaded numpy\nInstalled 12 packages\n")
    assert adapter.infra_failure(exc_res, t_setup)
    assert adapter.infra_failure(exc_res)  # backward-compatible without trial_dir

    # Agent left apt holding dpkg lock -> terminal zero, NOT infrastructure
    t_lock = tmp_path / "pytorch-model-cli__dpkglock"
    (t_lock / "verifier").mkdir(parents=True)
    (t_lock / "verifier" / "test-stdout.txt").write_text(
        "E: Could not get lock /var/lib/dpkg/lock-frontend. It is held by process 42\n"
    )
    assert not adapter.infra_failure(exc_res, t_lock)


def test_score_skips_infra_dirs_before_truncating_to_k(tmp_path):
    domain = adapter.CodingDomain()
    jdir = tmp_path / "runs" / "jobs" / "job1"
    jdir.mkdir(parents=True)
    # Alphabetically first dir is an infra failure; second dir is a valid pass.
    bad = jdir / "fix-git__AAA_bad"
    bad.mkdir()
    (bad / "result.json").write_text(json.dumps({
        "task_name": "terminal-bench/fix-git",
        "exception_info": {"exception_type": "RewardFileNotFoundError", "exception_message": "missing"},
    }))
    good = jdir / "fix-git__ZZZ_good"
    good.mkdir()
    (good / "result.json").write_text(json.dumps({
        "task_name": "terminal-bench/fix-git",
        "verifier_result": {"rewards": {"reward": 1.0}},
        "agent_result": {"n_input_tokens": 1000, "n_output_tokens": 500},
    }))
    per, extra = domain.score(tmp_path / "runs", "job1", ["fix-git"], 1)
    assert per["fix-git"].missing == 0
    assert per["fix-git"].rewards == [1.0]
    assert extra["total_passes"] == 1
