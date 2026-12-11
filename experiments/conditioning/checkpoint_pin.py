"""Resolve the production trainer's atomic last.json pointer and preserve its bytes."""
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_id(obj, omitted):
    fields = {k: v for k, v in obj.items() if k != omitted}
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def verify_release(run, source):
    release = read(run / "release.json")
    plan = read(run / "finite_plan.json")
    if (release.get("schema") != "ct2-production-release-v1"
            or release.get("release_id") != object_id(release, "release_id")
            or release.get("plan_identity") != plan.get("identity")
            or plan["identity"] != object_id(plan, "identity")):
        raise ValueError("Production release or finite plan identity does not match its content.")
    hashes = release["code_hashes"]
    if not {"candidate_model.py", "runtime_python.sh"} <= hashes.keys():
        raise ValueError("Missing source bindings in release.")
    for path, digest in hashes.items():
        actual = (source / path).resolve()
        if source not in actual.parents or sha(actual) != digest:
            raise ValueError("Released source differs: " + path)
    return release


def check_progress(receipt, run, release):
    updates = release["updates"]
    stage, step = receipt["stage"], receipt["stage_step"]
    if (receipt.get("format") != "ct2-production-v1" or receipt.get("mode") != "production"
            or receipt.get("plan_identity") != release["plan_identity"]
            or receipt.get("release_id") != release["release_id"]
            or receipt.get("clip_value") != release["clip_value"]
            or type(stage) is not int or not 0 <= stage < len(updates)
            or type(step) is not int or not 0 < step <= updates[stage]
            or receipt.get("completed_updates") != sum(updates[:stage]) + step
            or receipt.get("stage_complete") is not (step == updates[stage])
            or (receipt["stage_complete"] and receipt.get("full_dataset_verified") is not True)
            or not re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"])
            or type(receipt["bytes"]) is not int or receipt["bytes"] <= 0):
        raise ValueError("Invalid checkpoint counters, checksum or release binding.")
    expected = run / "train" / "checkpoints" / ("update_%09d.ckpt" % receipt["completed_updates"])
    if expected.is_symlink() or Path(receipt["path"]) != expected.resolve() or run not in expected.resolve().parents:
        raise ValueError("Checkpoint path does not match the trainer's numbered output.")
    return expected


def pin(run, source, target):
    release = verify_release(run, source)
    folder = target / "checkpoint"
    folder.mkdir()
    out = folder / "current.ckpt"
    # last.json is the writer's commit point. A newer file with no committed pointer is unqualified.
    for attempt in range(3):
        receipt = read(run / "train" / "last.json")
        original = check_progress(receipt, run, release)
        try:
            if read(str(original) + ".sha256.json") != receipt:
                raise ValueError("last.json and immutable checkpoint sidecar disagree.")
            try:
                os.link(original, out)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP):
                    raise
                with original.open("rb") as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            break
        except FileNotFoundError:
            if out.exists() or attempt == 2 or read(run / "train" / "last.json") == receipt:
                raise
    if out.stat().st_size != receipt["bytes"] or sha(out) != receipt["sha256"]:
        raise ValueError("Pinned checkpoint size or SHA-256 differs from its production receipt.")
    write(str(out) + ".sha256.json", dict(receipt, path=str(out)))
    provenance = dict(receipt, source_run=str(run), production=str(source), source_checkpoint=str(original),
                      path=str(out), checkpoint=str(out), source_release_sha256=sha(run / "release.json"),
                      finite_plan_sha256=sha(run / "finite_plan.json"))
    write(target / "pin.json", provenance)
    return provenance


def pin_previous(pilot, run, source, target):
    """Re-pin an already preserved pilot snapshot, even if production pruned the original."""
    release = verify_release(run, source)
    provenance = read(pilot / "pin.json")
    original = pilot / "checkpoint" / "current.ckpt"
    if (original.is_symlink() or not original.is_file()
            or provenance["source_run"] != str(run) or provenance["production"] != str(source)
            or provenance["path"] != str(original) or provenance["checkpoint"] != str(original)
            or provenance["source_release_sha256"] != sha(run / "release.json")
            or provenance["finite_plan_sha256"] != sha(run / "finite_plan.json")):
        raise ValueError("Earlier pilot does not belong to this production release.")
    receipt = read(str(original) + ".sha256.json")
    if any(provenance.get(k) != v for k, v in receipt.items()):
        raise ValueError("Earlier pin and its checkpoint receipt disagree.")
    check_progress(dict(receipt, path=provenance["source_checkpoint"]), run, release)
    out = target / "checkpoint" / "current.ckpt"
    out.parent.mkdir()
    try:
        os.link(original, out)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP):
            raise
        with original.open("rb") as src, out.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    if out.stat().st_size != receipt["bytes"] or sha(out) != receipt["sha256"]:
        raise ValueError("Previously pinned checkpoint bytes no longer match its receipt.")
    write(str(out) + ".sha256.json", dict(receipt, path=str(out)))
    result = dict(provenance, path=str(out), checkpoint=str(out), prior_pilot=str(pilot))
    write(target / "pin.json", result)
    return result
