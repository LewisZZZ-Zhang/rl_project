"""Run independent frozen replication stages concurrently without changing PPO."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from rl_project.paths import ROOT, implementation_fingerprint
from run_rebaseline_5090 import commands


def proc_stat(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except FileNotFoundError:
        return None
    return dict(state=fields[0], ppid=int(fields[1]), start_ticks=int(fields[19]), wait_status=int(fields[49]))


def cost(stage, index):
    # Training stages contain at most three parallel independent seeds.
    return min(3, stage["training_runs"]) if index == 0 else 1


def visual_cost(stage, index):
    return cost(stage, index) if index == 0 and "visual" in stage["name"] else 0


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError("MemAvailable missing")


def launch_headroom(active, now, free_gib):
    # Reserve startup memory until workers settle, preventing simultaneous
    # launches from all relying on the same still-unallocated free RAM.
    return free_gib - sum(6 * item["weight"] for item in active.values()
                          if now - item.get("launched_at", 0) < 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/native-5090/rebaseline.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slots", type=int, choices=range(3, 13), default=6)
    parser.add_argument("--visual-slots", type=int, choices=range(3, 7), default=6)
    handoffs = parser.add_mutually_exclusive_group()
    handoffs.add_argument("--handoff", type=Path)
    handoffs.add_argument("--handoff-pool", type=Path)
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    digest = hashlib.sha256(plan_bytes).hexdigest()
    if plan["runtime"] != implementation_fingerprint():
        parser.error("Runtime differs from frozen replication")
    if plan["scheduler_sha256"] != hashlib.sha256((ROOT / "scripts/run_rebaseline_5090.py").read_bytes()).hexdigest():
        parser.error("Frozen stage commands changed")
    for stage in plan["stages"]:
        if "config" in stage and stage["config_sha256"] != hashlib.sha256((ROOT / stage["config"]).read_bytes()).hexdigest():
            parser.error("Frozen stage configuration changed")
    args.output.mkdir(parents=True, exist_ok=True)
    transition_name = (f"pool_transition_{json.loads(args.handoff_pool.read_text())['parent_pid']}.lock"
                       if args.handoff_pool else "pool_transition.lock")
    transition_lock = (args.output / transition_name).open("a")
    fcntl.flock(transition_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pool_lock = (args.output / "pool.lock").open("a")
    runner_lock = (args.output / "runner.lock").open("a")
    handoff = None
    adopted_specs = {}
    pool_handoff = bool(args.handoff_pool and not (args.output / "pool_handoff_complete.json").exists())
    if pool_handoff:
        handoff = json.loads(args.handoff_pool.read_text())
        parent = proc_stat(handoff["parent_pid"])
        if (handoff["status"]["plan_sha256"] != digest or not parent or parent["state"] not in ("T", "t")
                or parent["start_ticks"] != handoff["parent_start_ticks"]):
            parser.error("Expected the identified stopped pool coordinator")
        for name, item in handoff["status"]["active"].items():
            child = proc_stat(item["pid"])
            if (not child or child["ppid"] != handoff["parent_pid"]
                    or child["start_ticks"] != item["start_ticks"]):
                parser.error("Preserved stage process identity changed")
            adopted_specs[name] = dict(pid=item["pid"], start_ticks=item["start_ticks"], index=item["command_index"])
    else:
        fcntl.flock(pool_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.handoff and not (args.output / "handoff_complete.json").exists():
        handoff = json.loads(args.handoff.read_text())
        parent = proc_stat(handoff["parent_pid"])
        child = proc_stat(handoff["child_pid"])
        if (handoff["status"]["plan_sha256"] != digest or not parent or parent["state"] not in ("T", "t")
                or not child or child["ppid"] != handoff["parent_pid"]):
            parser.error("Expected stopped original coordinator and its preserved child")
        handoff["parent_start_ticks"] = parent["start_ticks"]
        handoff["child_start_ticks"] = child["start_ticks"]
        adopted_specs[handoff["status"]["stage"]] = dict(pid=handoff["child_pid"],
            start_ticks=child["start_ticks"], index=handoff["status"]["command_index"])
    elif not pool_handoff:
        fcntl.flock(runner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    jobs = {}
    for stage in plan["stages"]:
        directory = args.output / stage["name"]
        directory.mkdir(parents=True, exist_ok=True)
        jobs[stage["name"]] = dict(stage=stage, directory=directory, commands=commands(stage, directory), index=0)
    active, completed, errors = {}, [], []
    state = dict(coordinator_pid=os.getpid(), plan_sha256=digest, parallel_seed_limit=args.slots,
                 parallel_visual_seed_limit=args.visual_slots,
                 scheduling="Independent frozen stages share a bounded process pool",
                 pool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), started_at=time.time())

    def expected(job):
        return dict(command=job["commands"][job["index"]], plan_sha256=digest)

    def marker(job):
        return job["directory"] / f"phase_{job['index']}_complete.json"

    def advance(name):
        job = jobs[name]
        while job["index"] < len(job["commands"]) and marker(job).exists():
            if json.loads(marker(job).read_text()) != expected(job):
                raise ValueError(f"Completed phase differs from frozen commands: {name}")
            job["index"] += 1
        if job["index"] == len(job["commands"]) and name not in completed:
            completed.append(name)

    for name in jobs:
        advance(name)
    for name, spec in adopted_specs.items():
        job = jobs[name]
        if (job["index"] != spec["index"] or (not pool_handoff
                and expected(job)["command"] != handoff["status"]["command"])):
            parser.error("Preserved child command differs from current phase")
        active[name] = dict(pid=spec["pid"], adopted=True, process=None, log=None,
                            start_ticks=spec["start_ticks"],
                            weight=cost(job["stage"], job["index"]))
    adopted_exits = {}
    stopping = False

    def stop_after_active(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_after_active)
    signal.signal(signal.SIGINT, stop_after_active)

    def record(phase):
        state.update(phase=phase, updated_at=time.time(), available_ram_gib=available_gib(),
                     completed=completed, errors=errors,
                     active={name: dict(pid=x["pid"], command_index=jobs[name]["index"],
                                        seed_slots=x["weight"], adopted=x["adopted"])
                             for name, x in active.items()},
                     pending=[name for name in jobs if name not in completed and name not in active])
        temp = args.output / "pool_status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(args.output / "status.json")

    record("running")
    try:
        while len(completed) < len(jobs):
            for name, item in list(active.items()):
                job = jobs[name]
                if item["adopted"]:
                    child = proc_stat(item["pid"])
                    if not child or child["start_ticks"] != item["start_ticks"]:
                        raise RuntimeError("Preserved child disappeared before its exit status was captured")
                    if child["state"] != "Z":
                        continue
                    code = os.waitstatus_to_exitcode(child["wait_status"])
                    adopted_exits[name] = code
                    provenance = dict(handoff=handoff, child_exit_codes=adopted_exits, captured_at=time.time())
                    (args.output / "handoff_exit_capture.json").write_text(json.dumps(provenance, indent=2) + "\n")
                    if len(adopted_exits) == len(adopted_specs):
                        parent = proc_stat(handoff["parent_pid"])
                        if not parent or parent["start_ticks"] != handoff["parent_start_ticks"] or parent["state"] not in ("T", "t"):
                            raise RuntimeError("Original coordinator changed during handoff")
                        os.kill(handoff["parent_pid"], signal.SIGTERM)
                        os.kill(handoff["parent_pid"], signal.SIGCONT)
                        # Keep the old parent alive until every adopted exit status was captured.
                        for _ in range(200):
                            try:
                                fcntl.flock(pool_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                fcntl.flock(runner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                break
                            except BlockingIOError:
                                time.sleep(.05)
                        else:
                            raise RuntimeError("Original coordinator did not release its locks")
                        filename = "pool_handoff_complete.json" if pool_handoff else "handoff_complete.json"
                        (args.output / filename).write_text(json.dumps(provenance, indent=2) + "\n")
                else:
                    code = item["process"].poll()
                    if code is None:
                        continue
                    item["log"].close()
                del active[name]
                if code:
                    errors.append(dict(stage=name, command_index=job["index"], exit_code=code))
                else:
                    marker(job).write_text(json.dumps(expected(job), indent=2) + "\n")
                    advance(name)
            if not errors and not stopping:
                def priority(name):
                    job = jobs[name]
                    # Finish audit phases promptly and overlap GPU work with CPU work.
                    visual = "visual" in name
                    return (0 if job["index"] > 0 else 1 if visual else 2, list(jobs).index(name))
                for name in sorted(jobs, key=priority):
                    if name in completed or name in active:
                        continue
                    job = jobs[name]
                    weight = cost(job["stage"], job["index"])
                    used = sum(x["weight"] for x in active.values())
                    if used + weight > args.slots:
                        continue
                    visual_used = sum(visual_cost(jobs[n]["stage"], jobs[n]["index"]) for n in active)
                    if visual_used + visual_cost(job["stage"], job["index"]) > args.visual_slots:
                        continue
                    # Do not launch additional work under memory pressure; retain existing jobs.
                    if launch_headroom(active, time.time(), available_gib()) < 8 + 6 * weight:
                        continue
                    log = (job["directory"] / f"phase_{job['index']}.log").open("a")
                    process = subprocess.Popen(expected(job)["command"], cwd=ROOT, env=env,
                                               stdout=log, stderr=subprocess.STDOUT)
                    active[name] = dict(pid=process.pid, process=process, log=log, adopted=False,
                                        weight=weight, launched_at=time.time())
                    record("running")
            phase = "draining_after_error" if errors else "draining" if stopping else "running"
            record(phase)
            if (errors or stopping) and not active:
                break
            if len(completed) < len(jobs):
                time.sleep(2)
        record("error" if errors else "stopped" if stopping else "complete")
    except BaseException as error:
        errors.append(dict(coordinator_error=str(error)))
        record("coordinator_error_children_preserved")
        raise
    finally:
        runner_lock.close()
        pool_lock.close()
        transition_lock.close()
    if errors:
        raise RuntimeError(f"Failed phases retained for inspection: {errors}")


if __name__ == "__main__":
    main()
