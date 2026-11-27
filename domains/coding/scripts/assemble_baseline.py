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


def usable(result_path: Path, result: dict) -> bool:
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
            candidates[task].append((source.name, result_path.parent))

    selected = {task: candidates[task][:2] for task in tasks}
    missing = {task: 2 - len(selected[task]) for task in tasks if len(selected[task]) < 2}
    counts = Counter(source for trials in selected.values() for source, _ in trials)
    print(json.dumps({"selected": dict(counts), "missing": missing}, indent=2))
    if not args.assemble:
        return
    if missing:
        raise SystemExit("baseline still has missing trials; no output created")
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    args.output.mkdir(parents=True)
    manifest = {}
    for task, trials in selected.items():
        manifest[task] = []
        for source, trial_dir in trials:
            link = args.output / f"{source}__{trial_dir.name}"
            link.symlink_to(os.path.relpath(trial_dir.resolve(), args.output.resolve()))
            manifest[task].append({"source": source, "trial": str(trial_dir.resolve())})
    (args.output / "assembly_manifest.json").write_text(
        json.dumps({"sources": [str(p.resolve()) for p in args.source],
                    "trials": manifest}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
