# Coding instance: Terminal-Bench 2.1

* Evolve set: all 89 Terminal-Bench 2.1 tasks (`data/tb21_tasks.txt`), `k = 2` trials per task.
* Starting harness H_0: the Terminus-2 agent from harbor, `third_party/harbor_terminus2/` (`harbor_terminus2:AgentHarness`).
* Score: fraction of trials whose hidden unit tests pass; a missing or crashed trial counts as a failure.
* Out-of-distribution test: SWE-bench Verified (500 instances, resolve rate).

## Setup

* Docker. The harness drives each task's container through a tmux session; `bin/docker` uses socket access when available and falls back to passwordless sudo.
* harbor: `python3 -m venv domains/coding/.venv && domains/coding/.venv/bin/pip install "harbor>=0.27"` (or point `RRSI_CODING_PYTHON` / `RRSI_CODING_VENV` at an existing environment). harbor pulls `terminal-bench/terminal-bench-2-1` and `swe-bench/swe-bench-verified` from its registry on first use.
* `VERTEXAI_PROJECT` / `VERTEXAI_LOCATION` for the policy model (`policy_model` in `rrsi.json`, a LiteLLM model string).

For an OpenAI-compatible endpoint, set `OPENAI_API_KEY` and `OPENAI_BASE_URL`
(including `/v1`), then set `RRSI_POLICY_MODEL=openai/<model>` and
`RRSI_SEARCH_MODEL=openai/<model>`. `RRSI_POLICY_LABEL` can name the model in
search prompts. This changes the frozen policy and search models, so the scores
are not directly comparable to the paper's Claude Opus 4.8 results.

For a small pilot, `RRSI_CODING_TASK_IDS` accepts comma-separated task IDs from
`data/tb21_tasks.txt`. Use a separate checkout and `--runs` directory for a
pilot so its smaller evolve set cannot be mixed with the 89-task experiment.

## Run

```bash
python3 rrsi.py --domain coding smoke        # two tasks, one trial each
python3 rrsi.py --domain coding baseline     # 89 tasks x k=2 = 178 trials
python3 rrsi.py --domain coding run          # T=20 rounds, 2 candidates per round
bash domains/coding/scripts/swe_eval.sh      # OOD: H_0 and the incumbent on SWE-bench Verified, then scripts/swe_summary.py
```

One harbor job per evaluation: `runs/coding/jobs/<job>/<task>__<hash>/` holds the trajectory, the terminal recording and the verifier result. A task whose container never came up is an infrastructure failure, not a harness failure: the round is marked invalid and re-measured once. Stale Compose networks can exhaust Docker's address pool. Clean up stopped resources for a specific job with `bash domains/coding/scripts/cleanup_docker.sh runs/coding/jobs/<job>`.

An interrupted job resumes with Harbor 0.27, preserving completed trials and
retrying cancelled or infrastructure-failed trials. Keep the same model and
dataset settings when resuming. The cleanup script uses the job's trial directories
to identify finished Compose projects, and removes only non-running containers and
empty networks from trials with a `result.json`. Running and starting trials remain
in place.

For long runs on a shared Docker host, `scripts/guard_disk.sh <job-dir>` checks
`/var/lib/docker` every 30 seconds. Below 20 GiB free it removes only unreferenced
`alexgshaw/<task>` images with a finished trial and no active trial directory;
later attempts may pull the image again. Below 12 GiB it interrupts
that Harbor job and records the action in `<job-dir>/disk-guard.log`; resume after
making space. The guard does not run Docker's global prune commands.
