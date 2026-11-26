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
# Clean up stopped Docker resources belonging to one Harbor job.
set -euo pipefail

JOB_DIR="${1:?usage: cleanup_docker.sh <harbor-job-dir>}"
if [[ ! -d "$JOB_DIR" || ! -f "$JOB_DIR/config.json" ]]; then
  echo "expected a Harbor job directory with config.json: $JOB_DIR" >&2
  exit 2
fi

DOCKER="${RRSI_DOCKER_BIN:-$(dirname "$0")/../bin/docker}"
removed_containers=0
removed_networks=0
for trial_dir in "$JOB_DIR"/*__*; do
  # An empty network can still belong to a trial whose container is starting.
  [[ -f "$trial_dir/result.json" ]] || continue
  trial="${trial_dir##*/}"
  project="${trial,,}__env"

  while IFS= read -r container; do
    [[ -n "$container" ]] || continue
    status="$($DOCKER inspect --format '{{.State.Status}}' "$container")"
    if [[ "$status" == exited || "$status" == dead || "$status" == created ]]; then
      "$DOCKER" rm "$container" >/dev/null
      removed_containers=$((removed_containers + 1))
    fi
  done < <("$DOCKER" ps -aq --filter "label=com.docker.compose.project=$project")

  while IFS= read -r network; do
    [[ -n "$network" ]] || continue
    attached="$($DOCKER network inspect --format '{{len .Containers}}' "$network")"
    if [[ "$attached" == 0 ]]; then
      "$DOCKER" network rm "$network" >/dev/null
      removed_networks=$((removed_networks + 1))
    fi
  done < <("$DOCKER" network ls -q --filter "label=com.docker.compose.project=$project")
done

echo "removed $removed_containers stopped containers and $removed_networks empty networks from $JOB_DIR"
