#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Run the forked AgentHarness on a harbor dataset.
# Usage: run_eval.sh <job-name> [dataset] [n_attempts] [n_concurrent] [extra harbor flags...]
#   dataset default: terminal-bench/terminal-bench-2-1
#   extra flags: --jobs-dir <dir> (default <this checkout>/runs/jobs), -i <task> ...
# Model/infra invariants are pinned here (frozen; not evolvable).
set -euo pipefail
REPO="${RRSI_CODING_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"

JOB_NAME="${1:?job name required}"
DATASET="${2:-terminal-bench/terminal-bench-2-1}"
N_ATTEMPTS="${3:-1}"
N_CONCURRENT="${4:-4}"
shift $(( $# > 4 ? 4 : $# ))

JOBS_DIR="$REPO/runs/jobs"
EXTRA=()
RESUME=false
FILTER_ERROR_TYPES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs-dir) JOBS_DIR="$2"; shift 2;;
    --resume) RESUME=true; shift;;
    --filter-error-type) FILTER_ERROR_TYPES+=(--filter-error-type "$2"); shift 2;;
    *) EXTRA+=("$1"); shift;;
  esac
done

export PATH="$REPO/bin:$PATH"            # docker permission shim
export PYTHONPATH="$(cd "$REPO/../.." && pwd)/third_party"   # so --agent harbor_terminus2:AgentHarness resolves
MODEL="${MODEL:-vertex_ai/gemini-3.5-flash}"
if [[ "$MODEL" == vertex_ai/* ]]; then
  export VERTEXAI_PROJECT="${VERTEXAI_PROJECT:?set VERTEXAI_PROJECT (GCP project for Vertex AI)}"
  export VERTEXAI_LOCATION="${VERTEXAI_LOCATION:-global}"
fi
VENV="${RRSI_CODING_VENV:-$REPO/.venv}"

# Verifiers install uv and managed Python at runtime. uv 0.13 selects CPU
# PyTorch wheels without routing unrelated packages through PyTorch's index.
VERIFIER_ENV=(
  --verifier-env 'UV_DOWNLOAD_URL=https://releases.astral.sh/github/uv/releases/download/0.13.0'
  --verifier-env 'UV_PYTHON_INSTALL_MIRROR=https://releases.astral.sh/github/python-build-standalone/releases/download'
  --verifier-env 'UV_TORCH_BACKEND=cpu'
  --verifier-env 'UV_HTTP_TIMEOUT=120'
  --verifier-env 'UV_HTTP_RETRIES=5'
  --verifier-env 'UV_CONCURRENT_DOWNLOADS=4'
)

# Reclaim empty (0-container) Docker bridge networks to stay under the 31-network pool limit.
if [ "${RRSI_SKIP_NET_PRUNE:-0}" != "1" ]; then
  docker network prune -f >/dev/null 2>&1 || true
fi

# Keep the guard attached to this Harbor PID across exec, including fresh jobs.
GUARD_SCRIPT="${RRSI_CODING_GUARD:-$REPO/scripts/guard_disk.sh}"
echo "[coding] disk guard: $GUARD_SCRIPT (min-free ${RRSI_GUARD_MIN_FREE_GB:-8} GiB)"
"$GUARD_SCRIPT" "$JOBS_DIR/$JOB_NAME" \
  "${RRSI_GUARD_MIN_FREE_GB:-8}" 20 "$$" &

if "$RESUME"; then
  exec "$VENV/bin/harbor" job resume --job-path "$JOBS_DIR/$JOB_NAME" \
    "${FILTER_ERROR_TYPES[@]}"
fi

exec "$VENV/bin/harbor" run \
  -d "$DATASET" \
  --agent harbor_terminus2:AgentHarness \
  -m "$MODEL" \
  --agent-kwarg 'llm_kwargs={"num_retries": 10}' \
  --verifier coding_verifier:CodingVerifier \
  "${VERIFIER_ENV[@]}" \
  --verifier-timeout-multiplier 2 \
  -k "$N_ATTEMPTS" \
  -n "$N_CONCURRENT" \
  --jobs-dir "$JOBS_DIR" \
  --job-name "$JOB_NAME" \
  "${EXTRA[@]}"
