"""Verify the original evaluation cohort or its published four-host projection."""
import json
import os
from pathlib import Path
import shutil

from checkpoint_pin import sha


COHORT_SHA = "f7fae2663da7fdf5dd4d6922f8c7dbb639dd258928fff5c7786bc9e7b82926ab"
SUBSET = "four_hosts.jsonl.gz"
HASHES = "protein_hashes.txt.gz"
DIGESTS = {
    SUBSET: "d646426b507f29c5e713bbe9a107b8749db34866b453c3dd0aec1907fe5766c7",
    HASHES: "8f12bdf27dee56fd630dd5f784f77a46e475e5996d8b500b21bde36b5608fee7",
}


def published_assets():
    here = Path(__file__).resolve().parent
    snapshot = here / "inputs"
    return snapshot if snapshot.is_dir() else here.parent / "cohort"


def verify_subset(directory):
    metadata = json.loads((directory / "cohort.json").read_text(encoding="utf-8"))
    if metadata["source_sha256"] != COHORT_SHA or metadata["sha256"] != DIGESTS:
        raise ValueError("Four-host cohort metadata does not match the pinned release")
    for name, digest in DIGESTS.items():
        if sha(directory / name) != digest:
            raise ValueError("Four-host cohort file differs from its release: " + name)
    return directory / SUBSET, directory / HASHES


def cohort_files(assets):
    assets = Path(assets)
    override = os.environ.get("CT2_LEGACY_COHORT")
    full = Path(override) if override else assets / "legacy_common_valid.jsonl.gz"
    if override or full.is_file():
        provenance = full.parent / "legacy_cohort_provenance.json"
        if not provenance.is_file():
            provenance = assets / provenance.name
        meta = json.loads(provenance.read_text(encoding="utf-8"))
        if meta["legacy_cohort_gzip_sha256"] != COHORT_SHA or sha(full) != COHORT_SHA:
            raise ValueError("The legacy cohort does not match its pinned production release")
        return full, None
    return verify_subset(assets if (assets / "cohort.json").is_file() else published_assets())


def snapshot_assets(code):
    source = published_assets()
    verify_subset(source)
    destination = code / "inputs"
    destination.mkdir()
    copied = {}
    for name in ("cohort.json", SUBSET, HASHES):
        target = destination / name
        shutil.copyfile(source / name, target)
        copied["inputs/" + name] = sha(target)
    helper = code / "cohort.py"
    if not helper.is_file():
        shutil.copyfile(__file__, helper)
    copied[helper.name] = sha(helper)
    verify_subset(destination)
    return copied
