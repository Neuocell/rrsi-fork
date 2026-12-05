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

# Guard a long-running Harbor job on a shared Docker host.
set -euo pipefail

JOB_DIR="$(realpath -m "${1:?usage: guard_disk.sh <harbor-job-dir> [min-free-gb] [reclaim-gb] [harbor-pid]}")"
MIN_FREE_GB="${2:-12}"
RECLAIM_GB="${3:-20}"
HARBOR_PID="${4:-}"
if [[ -n "$HARBOR_PID" ]]; then
  [[ "$HARBOR_PID" =~ ^[0-9]+$ ]] || exit 2
  until [[ -f "$JOB_DIR/config.json" ]]; do
    kill -0 "$HARBOR_PID" 2>/dev/null || exit 0
    sleep 2
  done
fi
if [[ ! -f "$JOB_DIR/config.json" || ! "$MIN_FREE_GB" =~ ^[0-9]+$ ||
      ! "$RECLAIM_GB" =~ ^[0-9]+$ || "$MIN_FREE_GB" -ge "$RECLAIM_GB" ]]; then
  echo "expected a Harbor job and numeric thresholds with min-free-gb < reclaim-gb" >&2
  exit 2
fi

DOCKER="${RRSI_DOCKER_BIN:-$(dirname "$0")/../bin/docker}"
min_bytes=$((MIN_FREE_GB * 1024 * 1024 * 1024))
reclaim_bytes=$((RECLAIM_GB * 1024 * 1024 * 1024))

job_pid() {
  if [[ -n "$HARBOR_PID" ]]; then
    local args
    args="$(ps -p "$HARBOR_PID" -o args= 2>/dev/null)"
    if [[ "$args" == *"harbor job resume --job-path $JOB_DIR"* ]] ||
       { [[ "$args" == *"harbor run "* ]] &&
         [[ "$args" == *"--jobs-dir ${JOB_DIR%/*}"* ]] &&
         [[ "$args" == *"--job-name ${JOB_DIR##*/}"* ]]; }; then
      printf '%s\n' "$HARBOR_PID"
    fi
    return
  fi
  ps -eo pid=,args= | awk -v job="$JOB_DIR" \
    'index($0, "harbor job resume --job-path " job) { print $1; exit }'
}

if [[ -n "$HARBOR_PID" ]]; then
  for _ in {1..30}; do
    [[ -n "$(job_pid)" ]] && break
    kill -0 "$HARBOR_PID" 2>/dev/null || exit 0
    sleep 1
  done
fi

available_bytes() {
  df -B1 --output=avail /var/lib/docker | tail -n 1
}

reclaim_finished_images() {
  local task trial image active
  while IFS= read -r task; do
    active=false
    for trial in "$JOB_DIR/$task"__*; do
      if [[ -d "$trial" && ! -f "$trial/result.json" ]]; then
        active=true
        break
      fi
    done
    "$active" && continue

    while IFS= read -r image; do
      [[ -n "$image" ]] || continue
      if [[ -z "$($DOCKER ps -aq --filter "ancestor=$image")" ]] &&
         "$DOCKER" image rm "$image" >/dev/null 2>&1; then
        printf '%s reclaimed %s\n' "$(date -u +%FT%TZ)" "$image" >> "$JOB_DIR/disk-guard.log"
      fi
    done < <("$DOCKER" image ls --format '{{.Repository}}:{{.Tag}}' \
                       --filter "reference=alexgshaw/$task:*")
  done < <(jq -r 'select(.task_name) | .task_name | split("/")[-1]' \
               "$JOB_DIR"/*/result.json | sort -u)
}

if [[ "${RRSI_GUARD_RECLAIM_ONCE:-0}" == 1 ]]; then
  reclaim_finished_images
  exit 0
fi

while pid="$(job_pid)" && [[ -n "$pid" ]]; do
  free_bytes="$(available_bytes)"
  # Later candidates reuse the same task images. Automatic removal turns a
  # transient registry outage into missing trials, so reclaim only by opt-in.
  if ((free_bytes < reclaim_bytes)) && [[ "${RRSI_GUARD_ALLOW_RECLAIM:-0}" == 1 ]]; then
    reclaim_finished_images
    free_bytes="$(available_bytes)"
  fi
  if ((free_bytes < min_bytes)); then
    printf '%s stopped Harbor pid %s: /var free bytes %s below %s\n' \
      "$(date -u +%FT%TZ)" "$pid" "$free_bytes" "$min_bytes" \
      >> "$JOB_DIR/disk-guard.log"
    kill -INT "$pid"
    exit 0
  fi
  sleep 30
done
