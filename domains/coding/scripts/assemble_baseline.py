#!/usr/bin/env python3
"""Assemble a coding baseline from existing graded trials without rerunning them."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


SETUP_FAILURE = re.compile(r"failed to download|uvx: command not found", re.I)
TASKS_FILE = Path(__file__).resolve().parents[1] / "data/tb21_tasks.txt"


def terminal_zero_reason(result_path: Path, result: dict) -> str | None:
    if result_path.parents[1].name not in {"base_repair1", "base_repair2"}:
        return None
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if reward not in (None, 0):
        return None
    task = result["task_name"].split("/")[-1]
    exception = result.get("exception_info") or {}
    exception_type = exception.get("exception_type")
    exception_message = exception.get("exception_message", "")
    if task == "torch-pipeline-parallelism" and exception_type == "VerifierTimeoutError":
        return "agent-dependent verifier timeout; nop control completed with CTRF"
    if task == "train-fasttext" and exception_type == "RuntimeError" and \
            "dpkg lock remained occupied" in exception_message:
        return "agent left a stopped apt process holding the dpkg lock"
    if task == "pytorch-model-cli":
        log = result_path.parent / "verifier/test-stdout.txt"
        if log.exists() and "Could not get lock /var/lib/dpkg/lock-frontend" in \
                log.read_text(errors="replace"):
            return "agent left a stopped apt process holding the dpkg lock"
    return None


def usable(result_path: Path, result: dict) -> bool:
    if terminal_zero_reason(result_path, result):
        return True
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if reward is None:
        return False
    verifier_dir = result_path.parent / "verifier"
    if reward != 0 or (verifier_dir / "ctrf.json").exists():
        return True
    log = verifier_dir / "test-stdout.txt"
    tail = log.read_text(errors="replace")[-20_000:] if log.exists() else ""
    return not SETUP_FAILURE.search(tail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()

    tasks = [line.strip() for line in TASKS_FILE.read_text().splitlines() if line.strip()]
    candidates = defaultdict(list)
    checksums = {}
    for source in args.source:
        for result_path in sorted(source.glob("*/result.json")):
            result = json.loads(result_path.read_text())
            task = result["task_name"].split("/")[-1]
            if task not in tasks or not usable(result_path, result):
                continue
            checksum = result.get("task_checksum")
            if task in checksums and checksums[task] != checksum:
                raise SystemExit(f"task checksum mismatch for {task}")
            checksums[task] = checksum
            candidates[task].append((source.name, result_path.parent,
                                     terminal_zero_reason(result_path, result)))

    selected = {task: candidates[task][:2] for task in tasks}
    missing = {task: 2 - len(selected[task]) for task in tasks if len(selected[task]) < 2}
    counts = Counter(source for trials in selected.values() for source, _, _ in trials)
    terminal_count = sum(reason is not None for trials in selected.values()
                         for _, _, reason in trials)
    print(json.dumps({"selected": dict(counts), "terminal_zero": terminal_count,
                      "missing": missing}, indent=2))
    if not args.assemble:
        return
    if missing:
        raise SystemExit("baseline still has missing trials; no output created")
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    args.output.mkdir(parents=True)
    manifest = {}
    terminal_zero_trials = []
    for task, trials in selected.items():
        manifest[task] = []
        for source, trial_dir, reason in trials:
            link = args.output / f"{source}__{trial_dir.name}"
            link.symlink_to(os.path.relpath(trial_dir.resolve(), args.output.resolve()))
            manifest[task].append({"source": source, "trial": str(trial_dir.resolve()),
                                   "terminal_zero_reason": reason})
            if reason:
                terminal_zero_trials.append(link.name)
    (args.output / "assembly_manifest.json").write_text(
        json.dumps({"sources": [str(p.resolve()) for p in args.source],
                    "terminal_zero_trials": terminal_zero_trials,
                    "trials": manifest}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
