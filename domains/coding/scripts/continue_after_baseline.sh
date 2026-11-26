#!/usr/bin/env bash
# Resume the first coding search round only after its baseline is gradeable.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
JOB="${1:?usage: continue_after_baseline.sh <baseline-job>}"
RUNS="$ROOT/runs/coding"
PYTHON="${RRSI_CODING_PYTHON:-$ROOT/domains/coding/.venv/bin/python}"

while ! jq -e --arg job "$JOB" '.incumbent.job == $job' \
    "$RUNS/frontier.json" >/dev/null 2>&1; do
  if ! pgrep -f "rrsi.py --domain coding baseline --job $JOB" >/dev/null; then
    echo "baseline $JOB stopped before updating the frontier" >&2
    exit 1
  fi
  sleep 60
done

"$PYTHON" - "$RUNS/jobs/$JOB" <<'PY'
import json
import re
import sys
from pathlib import Path

job = Path(sys.argv[1])
expected = json.loads((job / "eval.json").read_text())["n_expected"]
trials = list(job.glob("*/result.json"))
bad = []
for path in trials:
    result = json.loads(path.read_text())
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if reward is None:
        bad.append(path.parent.name)
        continue
    verifier = path.parent / "verifier"
    if reward == 0 and not (verifier / "ctrf.json").exists():
        log = verifier / "test-stdout.txt"
        tail = log.read_text(errors="replace")[-20_000:] if log.exists() else ""
        if re.search(r"failed to download|uvx: command not found", tail, re.I):
            bad.append(path.parent.name)

limit = max(2, len(trials) // 20)
print(f"verifier health: {len(trials)} trials, {len(bad)} ungraded/setup failures "
      f"(limit {limit})", flush=True)
if len(trials) != expected or len(bad) > limit:
    raise SystemExit("baseline verifier health check failed; round 0 not started")
PY

exec "$PYTHON" "$ROOT/rrsi.py" --domain coding round --t 0
