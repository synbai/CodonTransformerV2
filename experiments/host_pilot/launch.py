"""Submit one isolated prediction pilot from one committed CT2 release checkpoint."""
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

from cohort import snapshot_assets
from checkpoint_pin import pin, read, sha, write


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("CT2_PROJECT_ROOT", Path.cwd())).resolve()
PHASES = ("prepare", "fit", "report")
CPU = ["--partition=cpu_p1", "--qos=qos_cpu-t3"]
GPU = ["--partition=gpu_p6", "--constraint=h100", "--qos=qos_gpu_h100-t3", "--gres=gpu:1"]


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


@contextmanager
def locked(path):
    import fcntl
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def snapshot(pilot):
    target = pilot / "code"
    target.mkdir()
    # All executable source and any input assets distributed with this package.
    files = [p for p in HERE.iterdir() if p.is_file() and
             (p.suffix in (".py", ".sh", ".json", ".gz", ".csv", ".tsv") or p.name == "SHA256SUMS")]
    for name in ("prepare.py", "fit.py", "report.py", "job.sh"):
        if HERE / name not in files:
            raise ValueError("Incomplete pilot package: missing " + name)
    for path in files:
        shutil.copyfile(path, target / path.name)
    hashes = {p.name: sha(target / p.name) for p in files}
    hashes.update(snapshot_assets(target))
    return hashes


def build_cmd(phase, pilot, source, run, dependency=None):
    cmd = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--hint=nomultithread",
           "--cpus-per-task=" + ("8" if phase == "prepare" else "4"),
           "--job-name=ct2hp_" + phase, "--chdir=" + str(pilot / "code"),
           "--time=" + ("04:00:00" if phase == "prepare" else "02:00:00")]
    cmd += GPU if phase == "prepare" else CPU
    account = os.environ.get("CT2_GPU_ACCOUNT" if phase == "prepare" else "CT2_CPU_ACCOUNT")
    if account:
        cmd.append("--account=" + account)
    if phase == "fit":
        cmd.append("--array=0-3%4")
    job = "%A_%a" if phase == "fit" else "%j"
    cmd += ["--output=" + str(pilot / "logs" / (phase + "-" + job + ".out")),
            "--error=" + str(pilot / "logs" / (phase + "-" + job + ".err"))]
    if dependency:
        cmd += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
    return cmd + [str(pilot / "code" / "job.sh"), phase, str(pilot), str(source), str(run)]


def submit_phases(pilot, start):
    with locked(pilot / ".submit.lock"):
        provenance = read(pilot / "pin.json")
        code = read(pilot / "source_hashes.json")
        if any(sha(pilot / "code" / k) != v for k, v in code.items()):
            raise ValueError("Pinned pilot code has changed.")
        log = pilot / "jobs.json"
        jobs = read(log) if log.exists() else []
        if jobs:
            if any(j["status"] in ("SUBMITTING", "UNCERTAIN") for j in jobs):
                raise RuntimeError("A previous sbatch result is uncertain. Reconcile jobs.json with sacct before retrying.")
            ids = [j["id"] for j in jobs if j["status"] == "SUBMITTED"]
            if ids:
                queue = subprocess.run(["squeue", "--noheader", "--user", str(os.getuid()), "--format=%i"],
                                        text=True, capture_output=True, check=True)
                live = {v.split("_", 1)[0] for v in queue.stdout.split()}
                if set(ids) & live:
                    raise RuntimeError("Pilot still has live Slurm jobs. Check status before retrying.")
        dep = None
        for phase in PHASES[PHASES.index(start):]:
            cmd = build_cmd(phase, pilot, provenance["production"], provenance["source_run"], dep)
            job = {"phase": phase, "attempt": 1 + sum(j["phase"] == phase for j in jobs),
                   "time": now(), "status": "SUBMITTING"}
            jobs.append(job)
            write(log, jobs)
            result = subprocess.run(cmd, text=True, capture_output=True)
            response = result.stdout.strip()
            if result.returncode or not re.fullmatch(r"\d+(;[^\s;]+)?", response):
                # Known rejection has no submitted ID; transport failures may have queued the job.
                rejected = "Batch job submission failed" in result.stderr and not response
                job.update(status="REJECTED" if rejected else "UNCERTAIN", response=response, error=result.stderr)
                write(log, jobs)
                raise RuntimeError("Submission of %s failed: %s" % (phase, result.stderr.strip() or response))
            dep = response.split(";")[0]
            job.update(status="SUBMITTED", id=dep)
            write(log, jobs)
            print(f"{phase}: {dep}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("submit", help="Pin live checkpoint and queue all three stages")
    status = commands.add_parser("status")
    status.add_argument("pilot", nargs="?")
    retry = commands.add_parser("retry")
    retry.add_argument("phase", choices=PHASES, help="First stage to rerun; downstream stages are queued too")
    retry.add_argument("pilot", nargs="?")
    opts = parser.parse_args()
    root = Path(os.environ.get("CT2_PILOT_ROOT", BASE / "ct2_retrain/ct2_host_pilots")).resolve()
    if opts.command == "submit":
        source = Path(os.environ.get("CT2_PRODUCTION", HERE.parents[1] / "training")).resolve()
        run = Path(os.environ.get("CT2_SOURCE_RUN", BASE / "ct2_retrain/ct2_production_release/20261027T172237473097Z_35bee105")).resolve()
        if any(x == root or x in root.parents for x in (source, run, HERE)):
            raise ValueError("CT2_PILOT_ROOT must be outside the source run, production code and unpacked pilot.")
        for cmd in ("sbatch", "squeue"):
            if not shutil.which(cmd):
                raise RuntimeError("Slurm command missing: " + cmd)
        root.mkdir(parents=True, exist_ok=True)
        pilot = root / (now() + "_" + uuid4().hex[:8])
        pilot.mkdir()
        print("PILOT=" + str(pilot), flush=True)
        with locked(root / ".pin.lock"):
            files = snapshot(pilot)
            write(pilot / "source_hashes.json", files)
            info = pin(run, source, pilot)
            print("PINNED_UPDATE=%s SHA256=%s" % (info["completed_updates"], info["sha256"]), flush=True)
            (pilot / "logs").mkdir()
            write(root / "latest.json", {"pilot": str(pilot)})
        submit_phases(pilot, "prepare")
    else:
        pilot = Path(opts.pilot or read(root / "latest.json")["pilot"]).resolve()
        p = read(pilot / "pin.json")
        print("PILOT=" + str(pilot), flush=True)
        print("PINNED_UPDATE=%s SHA256=%s" % (p["completed_updates"], p["sha256"]), flush=True)
        if opts.command == "retry":
            submit_phases(pilot, opts.phase)
        else:
            jobs = read(pilot / "jobs.json") if (pilot / "jobs.json").exists() else []
            for j in jobs:
                print(j["phase"], j["attempt"], j["status"], j.get("id", ""), j.get("error", "").strip())
            ids = ",".join(j["id"] for j in jobs if j.get("id"))
            if ids:
                subprocess.run(["sacct", "-X", "-j", ids, "--format=JobID,JobName,State,ExitCode,Elapsed"], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
