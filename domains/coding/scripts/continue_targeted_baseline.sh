#!/usr/bin/env bash
# Finish a baseline using graded trials already present in earlier jobs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
JOBS="$ROOT/runs/coding/jobs"
PYTHON="${RRSI_CODING_PYTHON:-$ROOT/domains/coding/.venv/bin/python}"
ASSEMBLE="$ROOT/domains/coding/scripts/assemble_baseline.py"
SOURCES=(
  --source "$JOBS/base_stable"
  --source "$JOBS/base_uv13"
  --source "$JOBS/base_repair1"
)

while tmux has-session -t rrsi_repair1 2>/dev/null; do
  sleep 30
done

completed=$(find "$JOBS/base_repair1" -mindepth 2 -maxdepth 2 -name result.json | wc -l)
if (( completed != 16 )); then
  echo "first repair job has $completed/16 results; stopping" >&2
  exit 1
fi

mapfile -t tasks < <("$PYTHON" "$ASSEMBLE" "${SOURCES[@]}" \
  --output "$JOBS/base_targeted" | jq -r '.missing | keys[]')
if (( ${#tasks[@]} > 0 )); then
  flags=()
  for task in "${tasks[@]}"; do
    flags+=(-i "terminal-bench/$task")
  done
  export MODEL="${RRSI_POLICY_MODEL:?set RRSI_POLICY_MODEL}"
  "$ROOT/domains/coding/scripts/run_eval.sh" base_repair2 \
    terminal-bench/terminal-bench-2-1 1 3 --jobs-dir "$JOBS" "${flags[@]}"
  SOURCES+=(--source "$JOBS/base_repair2")
fi

"$PYTHON" "$ASSEMBLE" "${SOURCES[@]}" \
  --output "$JOBS/base_targeted" --assemble
"$PYTHON" "$ROOT/rrsi.py" --domain coding baseline --job base_targeted
exec "$ROOT/domains/coding/scripts/continue_after_baseline.sh" base_targeted
