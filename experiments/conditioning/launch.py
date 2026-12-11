"""Submit and inspect independent four-host CT2 continuation branches on Jean Zay."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4

# Both experiment snapshots carry a local copy of the shared cohort reader.
if not (Path(__file__).resolve().parent / "cohort.py").is_file():
    sys.path.append(str(Path(__file__).resolve().parent.parent / "host_pilot"))
from cohort import snapshot_assets
from checkpoint_pin import pin, pin_previous, read, sha, write


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("CT2_PROJECT_ROOT", Path.cwd())).resolve()
PHASES = ("panel", "train", "score", "report")
ARMS = ("ordinary", "host", "contrastive")
CPU = ["--partition=cpu_p1", "--qos=qos_cpu-t3"]
GPU = ["--partition=gpu_p6", "--constraint=h100",
       "--qos=qos_gpu_h100-t3", "--gres=gpu:1"]


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


@contextmanager
def locked(path):
    import fcntl
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_config(seeds, parallel):
    if not seeds or len(seeds) != len(set(seeds)) or any(n < 0 or n >= 2**31 for n in seeds):
        raise ValueError("--seeds must contain unique nonnegative 31-bit integers")
    if parallel < 1:
        raise ValueError("--parallel must be positive")
    tasks = [dict(arm=arm, seed=seed) for seed in seeds for arm in ARMS]
    return dict(format="ct2-four-host-training-jobs-v1", arms=list(ARMS), seeds=list(seeds),
                parallel=parallel, train=tasks, score=[dict(arm="frozen", seed=seeds[0]), *tasks])


def snapshot(destination):
    code = destination / "code"
    code.mkdir()
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".sh", ".gz", ".tsv", ".txt", ".csv"))
    required = {"checkpoint_pin.py", "pilot_reference.py", "launch.py", "job.sh", "run.sh",
                "panel.py", "train_branch.py", "score.py"}
    if required - {p.name for p in files}:
        raise ValueError("Incomplete package: " + str(sorted(required - {p.name for p in files})))
    for path in files:
        shutil.copyfile(path, code / path.name)
    hashes = {p.name: sha(code / p.name) for p in files}
    hashes.update(snapshot_assets(code))
    return hashes


def check_identity(run):
    identity = read(run / "run_identity.json")
    for filename in ("pin.json", "config.json", "source_hashes.json"):
        if sha(run / filename) != identity[filename]:
            raise ValueError("Run metadata changed: " + filename)
    if any(sha(run / "code" / name) != digest for name, digest in read(run / "source_hashes.json").items()):
        raise ValueError("Snapshotted training code changed.")


def sbatch_command(phase, run, production, config, dependency=None):
    gpu = phase in ("train", "score")
    hours = dict(panel=20, train=20, score=4, report=2)[phase]
    cores = dict(panel=32, train=8, score=8, report=4)[phase]
    cmd = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--hint=nomultithread",
           "--time=%02d:00:00" % hours, "--cpus-per-task=%d" % cores,
           "--job-name=ct2ct_" + phase, "--chdir=" + str(run / "code"), *(GPU if gpu else CPU)]
    account = os.environ.get("CT2_GPU_ACCOUNT" if gpu else "CT2_CPU_ACCOUNT")
    if account:
        cmd.append("--account=" + account)
    if gpu:
        n = len(config[phase])
        cmd.append("--array=0-%d%%%d" % (n - 1, min(n, config["parallel"])))
    logstem = str(run / "logs" / (phase + "-" + ("%A_%a" if gpu else "%j")))
    cmd += ["--output=" + logstem + ".out", "--error=" + logstem + ".err"]
    if dependency:
        cmd += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
    return cmd + [str(run / "code/job.sh"), phase, str(run), str(production)]


def required_before_retry(run, phase, config):
    if phase in ("train", "score", "report"):
        yield run / "panel/manifest.json"
    if phase in ("score", "report"):
        for task in config["train"]:
            branch = run / "branches" / "{arm}_s{seed}".format(**task)
            yield branch / "complete.json"
            yield branch / "best.pt"
    if phase == "report":
        names = ["frozen", "tables", *["{arm}_s{seed}".format(**t) for t in config["train"]]]
        for name in names:
            yield run / "scores" / name / "complete.json"


def submit_from(run, start_phase):
    check_identity(run)
    production, config = read(run / "pin.json")["production"], read(run / "config.json")
    with locked(run / ".submit.lock"):
        log = run / "jobs.json"
        jobs = read(log) if log.is_file() else []
        if any(j["state"] in ("SUBMITTING", "UNCERTAIN") for j in jobs):
            raise RuntimeError("Ambiguous job receipt in jobs.json. Check sacct before resubmission.")
        ids = {j["id"] for j in jobs if j["state"] == "SUBMITTED"}
        if ids:
            proc = subprocess.run(["squeue", "--noheader", "--user", str(os.getuid()), "--format=%i"],
                                  text=True, capture_output=True, check=True)
            if ids & {v.split("_", 1)[0] for v in proc.stdout.split()}:
                raise RuntimeError("This run still has active jobs; check status before retrying.")
        missing = [str(p) for p in required_before_retry(run, start_phase, config) if not p.is_file()]
        if missing:
            raise RuntimeError("Earlier phase incomplete; retry it first. Missing input: " + missing[0])
        dep = None
        for phase in PHASES[PHASES.index(start_phase):]:
            job = dict(phase=phase, attempt=1 + sum(j["phase"] == phase for j in jobs),
                       time=stamp(), state="SUBMITTING")
            jobs.append(job)
            write(log, jobs)
            proc = subprocess.run(sbatch_command(phase, run, production, config, dep),
                                  text=True, capture_output=True)
            out = proc.stdout.strip()
            if proc.returncode or not re.fullmatch(r"\d+(;[^\s;]+)?", out):
                known_rejection = "Batch job submission failed" in proc.stderr and not out
                job.update(state="REJECTED" if known_rejection else "UNCERTAIN",
                           stdout=out, error=proc.stderr.strip())
                write(log, jobs)
                raise RuntimeError("Submission failed for " + phase + ": " + (proc.stderr.strip() or out))
            dep = out.split(";")[0]
            job.update(state="SUBMITTED", id=dep)
            write(log, jobs)
            print(f"{phase}: {dep}", flush=True)


def worker_argv(phase, run, config, task=None):
    base = ["--run-dir", str(run)]
    if phase == "panel":
        return ["panel.py", *base]
    if phase == "report":
        return ["score.py", "report", *base]
    if task is None or not 0 <= task < len(config[phase]):
        raise ValueError("Missing or invalid array task index")
    arm, seed = config[phase][task]["arm"], config[phase][task]["seed"]
    return ((["train_branch.py"] if phase == "train" else ["score.py", "evaluate"]) +
            base + ["--arm", arm, "--seed", str(seed)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    sub = subs.add_parser("submit", help="Pin a verified checkpoint and submit parallel branches")
    sub.add_argument("--prior-pilot", type=Path, help="Reuse the exact checkpoint pinned in this host pilot")
    sub.add_argument("--seeds", default="11,22,33", help="Comma-separated integer seeds")
    sub.add_argument("--parallel", type=int, default=3, help="Maximum simultaneous array tasks per phase")
    status = subs.add_parser("status")
    status.add_argument("run", nargs="?", type=Path)
    retry = subs.add_parser("retry")
    retry.add_argument("phase", choices=PHASES)
    retry.add_argument("run", nargs="?", type=Path)
    worker = subs.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("phase", choices=PHASES)
    worker.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    root = Path(os.environ.get("CT2_CONDITION_ROOT", BASE / "ct2_retrain/ct2_condition_training_runs")).resolve()
    if args.command == "worker":
        run = args.run.resolve()
        check_identity(run)
        cfg = read(run / "config.json")
        index = int(os.environ["SLURM_ARRAY_TASK_ID"]) if args.phase in ("train", "score") else None
        call = worker_argv(args.phase, run, cfg, index)
        print("Worker:", call, flush=True)
        os.chdir(run / "code")
        os.execv(sys.executable, [sys.executable, "-u", *call])
    elif args.command == "submit":
        source = Path(os.environ.get("CT2_PRODUCTION", HERE.parents[1] / "training")).resolve()
        source_run = Path(os.environ.get("CT2_SOURCE_RUN", BASE /
                          "ct2_retrain/ct2_production_release/20261027T172237473097Z_35bee105")).resolve()
        config = run_config([int(x) for x in args.seeds.split(",")], args.parallel)
        protected = [HERE, source_run, source]
        if args.prior_pilot:
            protected.append(args.prior_pilot.resolve())
        if any(p == root or p in root.parents for p in protected):
            raise ValueError("Output root must be outside source, earlier run and unpacked package")
        for cmd in ("sbatch", "squeue"):
            if not shutil.which(cmd):
                raise RuntimeError("Slurm command unavailable: " + cmd)
        root.mkdir(parents=True, exist_ok=True)
        run = root / (stamp() + "_" + uuid4().hex[:8])
        run.mkdir()
        print("RUN=" + str(run), flush=True)
        with locked(root / ".pin.lock"):
            write(run / "source_hashes.json", snapshot(run))
            provenance = (pin_previous(args.prior_pilot.resolve(), source_run, source, run)
                          if args.prior_pilot else pin(source_run, source, run))
            print("PINNED_UPDATE=%s SHA256=%s" % (provenance["completed_updates"], provenance["sha256"]), flush=True)
            write(run / "config.json", config)
            write(run / "run_identity.json", {k: sha(run / k) for k in ("source_hashes.json", "pin.json", "config.json")})
            (run / "logs").mkdir()
            write(root / "latest.json", {"run": str(run)})
        submit_from(run, "panel")
    else:
        run = (args.run or Path(read(root / "latest.json")["run"])).resolve()
        print("RUN=" + str(run), flush=True)
        p, cfg = read(run / "pin.json"), read(run / "config.json")
        print("PINNED_UPDATE=%s SHA256=%s" % (p["completed_updates"], p["sha256"]), flush=True)
        if args.command == "retry":
            submit_from(run, args.phase)
        else:
            jobs = read(run / "jobs.json") if (run / "jobs.json").exists() else []
            print("Training array: " + ", ".join(f"{i}={t['arm']}/s{t['seed']}" for i, t in enumerate(cfg["train"])))
            print("Scoring array: 0=frozen, followed by training array in same order")
            for j in jobs:
                print(j["phase"], j["attempt"], j["state"], j.get("id", ""), j.get("error", ""))
            ids = ",".join(j["id"] for j in jobs if j.get("id"))
            if ids:
                subprocess.run(["sacct", "-X", "-j", ids, "--format=JobID%22,JobName,State,ExitCode,Elapsed"], check=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
