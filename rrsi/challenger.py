"""Challenger / Task-Generator Agent using Code-as-Task (CaT) formalism (RRSI-v2)."""

from __future__ import annotations

import json
import re
import subprocess
import time

from .llm import generate

DEFAULT_IMAGE = "harness-evolution-e00:py311-pytest903"

CHALLENGER_SYS = """You are a Challenger (Task-Generator) Agent implementing Code-as-Task (CaT).
Given abstract failure modes, generate a lightweight, self-contained Linux micro-task
that runs in python:3.11-slim + pytest (NO network, NO apt-get, working dir /work).

Return STRICT JSON with keys:
{
  "task_id": "cat_...",
  "kind": "negative_trap" | "positive_ood",
  "target_mechanism": "...",
  "instruction": "concise terminal task in /work",
  "setup_sh": "bash script to create /work files (<3s)",
  "verify_sh": "deterministic verifier exiting 0 iff PASS (<3s)",
  "oracle_sh": "clean passing solution script",
  "naive_fail_sh": "script that fails verify_sh"
}"""


def docker_qc(task: dict, image: str = DEFAULT_IMAGE, timeout: int = 25) -> dict:
    """Verify CaT task in ephemeral Docker container: oracle MUST pass, naive MUST fail."""
    def _run(action_sh: str) -> tuple[int, float, str]:
        t0 = time.time()
        script = (
            "set -u\n"
            "mkdir -p /work && cd /work\n"
            "cat <<'__S__' > /tmp/setup.sh\n" + task["setup_sh"] + "\n__S__\n"
            "cat <<'__A__' > /tmp/action.sh\n" + action_sh + "\n__A__\n"
            "cat <<'__V__' > /tmp/verify.sh\n" + task["verify_sh"] + "\n__V__\n"
            "bash /tmp/setup.sh || { echo SETUP_FAIL; exit 91; }\n"
            "bash /tmp/action.sh || true\n"
            "bash /tmp/verify.sh\n"
        )
        res = subprocess.run(
            ["docker", "run", "--rm", "-u", "root", "--network", "none", image, "bash", "-c", script],
            capture_output=True, text=True, timeout=timeout,
        )
        return res.returncode, round(time.time() - t0, 2), (res.stdout + res.stderr)[-300:]

    orc_rc, orc_dt, orc_out = _run(task["oracle_sh"])
    nf_rc, nf_dt, nf_out = _run(task["naive_fail_sh"])
    return {
        "task_id": task.get("task_id"),
        "qc_pass": (orc_rc == 0) and (nf_rc != 0),
        "oracle_rc": orc_rc,
        "oracle_dt": orc_dt,
        "naive_rc": nf_rc,
        "naive_dt": nf_dt,
        "oracle_out": orc_out,
        "naive_out": nf_out,
    }


def generate_negative_trap(failure_modes: list[dict], model: str | None = None,
                           image: str = DEFAULT_IMAGE) -> dict | None:
    """Synthesize and Docker-QC a negative-trap probe targeting false triggers & token bloat."""
    mode_names = [m.get("mode") for m in (failure_modes or [])[:4]]
    prompt = (
        f"Current top failure modes being patched: {mode_names}.\n"
        "Generate 1 `negative_trap` CaT task: a clean, straightforward 1-step file/CSV/JSON task "
        "in /work that superficially mentions benign words like 'cleanup notes' or 'previous install log' "
        "in a readme, while requiring NO cleanup and having NO background locks. "
        "A good bounded harness solves it cleanly in 2-3 turns; an over-eager harness wastes turns/tokens."
    )
    for _ in range(2):
        raw = generate(prompt, system=CHALLENGER_SYS, json_only=True, model=model, max_tokens=2000)
        try:
            task = json.loads(raw)
        except Exception:
            idx = raw.find("{")
            if idx == -1:
                continue
            try:
                task, _ = json.JSONDecoder().raw_decode(raw, idx)
            except Exception:
                continue
        if not all(k in task for k in ("instruction", "setup_sh", "verify_sh", "oracle_sh", "naive_fail_sh")):
            continue
        qc = docker_qc(task, image=image)
        if qc["qc_pass"]:
            task["qc"] = qc
            return task
    return None


def probe_patch_on_trap(task: dict, prompt_addition: str, model: str | None = None,
                        image: str = DEFAULT_IMAGE, max_turns: int = 5) -> dict:
    """Run a fast multi-turn micro-trial inside Docker to measure turns & token overhead."""
    t0 = time.time()
    cid = subprocess.check_output(
        ["docker", "run", "-d", "--rm", "-u", "root", "--network", "none", image, "sleep", "90"],
        text=True, timeout=15,
    ).strip()
    total_chars = 0
    turns = 0
    try:
        setup_cmd = (
            "mkdir -p /work && cd /work && cat <<'__S__' > /tmp/setup.sh\n"
            + task["setup_sh"] + "\n__S__\nbash /tmp/setup.sh"
        )
        subprocess.run(["docker", "exec", cid, "bash", "-c", setup_cmd], check=True, capture_output=True, timeout=15)

        sys_p = (
            "You are a terminal coding agent in /work. Reply ONLY with strict JSON:\n"
            '{"analysis": "brief", "cmd": "bash command or empty", "task_complete": false|true}\n'
            + (f"\nADDITIONAL HARNESS GUIDANCE:\n{prompt_addition[:2500]}" if prompt_addition else "")
        )
        transcript = f"TASK:\n{task['instruction']}\n\nWorking directory: /work. Begin."
        pending = False
        for _ in range(max_turns):
            turns += 1
            total_chars += len(transcript) + len(sys_p)
            raw = generate(transcript, system=sys_p, json_only=True, model=model, max_tokens=500)
            total_chars += len(raw)
            act = None
            try:
                act = json.loads(raw)
            except Exception:
                idx = raw.find("{")
                if idx != -1:
                    try:
                        act, _ = json.JSONDecoder().raw_decode(raw, idx)
                    except Exception:
                        act = None
            if not isinstance(act, dict):
                act = {"cmd": "", "task_complete": False}
            cmd = (act.get("cmd") or "").strip()
            done = bool(act.get("task_complete"))
            out = ""
            if cmd:
                er = subprocess.run(["docker", "exec", "-w", "/work", cid, "bash", "-c", cmd],
                                    capture_output=True, text=True, timeout=15)
                out = f"[exit={er.returncode}]\n{(er.stdout + er.stderr)[:1000]}"
            if done and not pending:
                pending = True
                transcript += f"\n[agent] {raw[:400]}\n[terminal] {out}\nAre you sure the task is complete? Confirm with task_complete=true."
                continue
            elif done and pending:
                break
            else:
                pending = False
                transcript += f"\n[agent] {raw[:400]}\n[terminal] {out or '(no output)'}"

        v_cmd = "cd /work && cat <<'__V__' > /tmp/verify.sh\n" + task["verify_sh"] + "\n__V__\nbash /tmp/verify.sh"
        vr = subprocess.run(["docker", "exec", cid, "bash", "-c", v_cmd], capture_output=True, text=True, timeout=15)
        return {
            "passed": vr.returncode == 0,
            "turns": turns,
            "approx_tokens": total_chars // 4,
            "wall_s": round(time.time() - t0, 2),
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
