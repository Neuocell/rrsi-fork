"""A pilot must pass its explicit task subset through to Harbor."""

from types import SimpleNamespace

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
    assert kwargs["env"]["MODEL"] == adapter.POLICY_MODEL
