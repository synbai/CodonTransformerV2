#!/usr/bin/env python3
"""Export or install the exact frozen CT2 model files used by this demo.

This utility never downloads or executes a model. Obtain an asset ZIP from the
project maintainer, then install it after checking the published ZIP checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

from checkpoint_registry import CHECKPOINTS, DEFAULT_UPDATE, select_checkpoint

CHECKPOINT = "checkpoints/" + CHECKPOINTS[DEFAULT_UPDATE]["filename"]
ASSETS = "ct2_assets_222395"
REQUIRED = {"candidate_model.py", "candidate_collator.py", "source/tokenizer.json", "source/species_to_id.json"}
MAX_BYTES = 4 * 1024 ** 3
MAX_FILES = 10000


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_verified(source, target, expected):
    digest, count = hashlib.sha256(), 0
    while True:
        chunk = source.read(8 * 1024 ** 2)
        if not chunk:
            break
        count += len(chunk)
        if count > MAX_BYTES:
            raise ValueError("The model file exceeds the supported size")
        digest.update(chunk)
        target.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("A source file changed while copying; no model was published")


def safe_name(name):
    if not isinstance(name, str) or not name or not re.fullmatch(r"[A-Za-z0-9_./-]+", name):
        raise ValueError("Invalid asset path")
    parts = PurePosixPath(name).parts
    if name.startswith("/") or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("Invalid asset path")
    forbidden = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
    if any(p.rstrip(". ").split(".")[0].lower() in forbidden or p.endswith(".") for p in parts):
        raise ValueError("Invalid asset path")
    if any(p.lower() in {".env", ".git", ".aws", "credentials", "secrets"} for p in parts):
        raise ValueError("Private configuration cannot be bundled as model assets")
    return name


def asset_manifest(directory):
    preferred = directory / "sha256sums"
    legacy = directory / "SHA256SUMS"
    return legacy if not preferred.exists() and legacy.is_file() else preferred


def contains_model_assets(names):
    required = REQUIRED - {"source/tokenizer.json"}
    tokenizers = {"source/tokenizer.json", "source/CodonTransformerTokenizer.json"}
    return required.issubset(names) and len(tokenizers.intersection(names)) == 1


def parse_manifest(data):
    if len(data) > 2 * 1024 ** 2:
        raise ValueError("The asset manifest is unexpectedly large")
    values = {}
    folded = set()
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split(None, 1)
        if len(fields) != 2 or not re.fullmatch(r"[a-fA-F0-9]{64}", fields[0]):
            raise ValueError("Invalid sha256sums entry")
        name = safe_name(fields[1].strip().lstrip("*"))
        if name.casefold() == "sha256sums" or name.casefold() in folded:
            raise ValueError("Duplicate or self-referencing manifest entry")
        folded.add(name.casefold())
        values[name] = fields[0].lower()
    if not contains_model_assets(values):
        raise ValueError("The manifest omits required CT2 files")
    if len(values) > MAX_FILES:
        raise ValueError("Too many model asset files")
    return values


def regular_path(root, name):
    safe_name(name)
    path = root / name
    current = root
    for part in PurePosixPath(name).parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Model assets cannot use symbolic links or junctions")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Asset escapes the selected folder")
    return path


def _verified_layout(root):
    root = Path(root).expanduser().resolve()
    _, checkpoint = select_checkpoint(root)
    checkpoint_name = "checkpoints/" + checkpoint["filename"]
    local_assets = root / ASSETS
    support_root = root if local_assets.exists() or local_assets.is_symlink() else Path(__file__).parent / "bundled_assets"
    manifest_name = ASSETS + "/" + asset_manifest(support_root / ASSETS).name
    manifest_path = regular_path(support_root, manifest_name)
    entries = parse_manifest(manifest_path.read_bytes())
    expected = {checkpoint_name: checkpoint["sha256"], **{ASSETS + "/" + name: digest for name, digest in entries.items()}}
    sources = {checkpoint_name: regular_path(root, checkpoint_name),
               **{ASSETS + "/" + name: regular_path(support_root, ASSETS + "/" + name) for name in entries}}
    total = 0
    for name, digest in expected.items():
        path = sources[name]
        if not path.is_file():
            raise ValueError("Missing model file: " + name)
        total += path.stat().st_size
        if total > MAX_BYTES:
            raise ValueError("The model bundle exceeds the supported size")
        if sha256(path) != digest:
            raise ValueError("SHA-256 mismatch: " + name)
    expected[manifest_name] = sha256(manifest_path)
    sources[manifest_name] = manifest_path
    return expected, sources, checkpoint


def verify_layout(root):
    """Verify the preferred available supported checkpoint and matching helpers."""
    return _verified_layout(root)[0]


def export_assets(root, output):
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    entries, sources, checkpoint = _verified_layout(root)
    if output.exists():
        raise ValueError("The output file already exists; choose a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ct2-export-", dir=output.parent) as temp:
        staged = Path(temp) / "model.zip"
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            for name in sorted(entries):
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                with sources[name].open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                    copy_verified(source, target, entries[name])
        # A hard link publishes the complete file without replacing an existing
        # destination; the staging link is removed by TemporaryDirectory.
        os.link(staged, output)
    return {"path": str(output), "sha256": sha256(output), "files": len(entries), "bytes": output.stat().st_size,
            "checkpoint_update": checkpoint["update"], "checkpoint_sha256": checkpoint["sha256"]}


def install_checkpoint(checkpoint, root):
    """Install the pinned weights; model helper files are shipped with the app."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    root = Path(root).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.stat().st_size > MAX_BYTES:
        raise ValueError("The checkpoint does not match a supported frozen CT2 checkpoint")
    digest = sha256(checkpoint)
    spec = next((dict(value) for value in CHECKPOINTS.values() if value["sha256"] == digest), None)
    if spec is None:
        raise ValueError("The checkpoint does not match any approved frozen CT2 SHA-256")
    root.mkdir(parents=True, exist_ok=True)
    destination = regular_path(root, "checkpoints/" + spec["filename"])
    if destination.exists():
        if not destination.is_file() or sha256(destination) != digest:
            raise ValueError("The existing checkpoint differs; nothing was replaced")
        return {"path": str(destination), "installed": False, "checkpoint_update": spec["update"], "checkpoint_sha256": digest}
    with tempfile.TemporaryDirectory(prefix=".ct2-checkpoint-", dir=root) as temp:
        staged = Path(temp) / "checkpoint.ckpt"
        with checkpoint.open("rb") as source, staged.open("xb") as target:
            copy_verified(source, target, digest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive publication also prevents two simultaneous installers from
        # replacing one another's files.
        os.link(staged, destination)
    return {"path": str(destination), "installed": True, "checkpoint_update": spec["update"], "checkpoint_sha256": digest}


def install_assets(archive_path, root, expected_zip_sha=None):
    archive_path = Path(archive_path).expanduser().resolve()
    root = Path(root).expanduser().resolve()
    if expected_zip_sha is not None:
        if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_zip_sha) or sha256(archive_path) != expected_zip_sha.lower():
            raise ValueError("The downloaded ZIP does not match the published SHA-256")
    root.mkdir(parents=True, exist_ok=True)
    created = []
    lock = root / ".ct2-assets-install.lock"
    try:
        lock_descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError("Another model installation may be running; the installation lock already exists") from None
    os.close(lock_descriptor)
    try:
        with tempfile.TemporaryDirectory(prefix=".ct2-assets-", dir=root) as temp:
            staging = Path(temp)
            with zipfile.ZipFile(archive_path) as archive:
                approved_names = {"checkpoints/" + spec["filename"] for spec in CHECKPOINTS.values()}
                infos = archive.infolist()
                if len(infos) > MAX_FILES + 2 or sum(i.file_size for i in infos) > MAX_BYTES:
                    raise ValueError("The model archive exceeds the supported size")
                names = set()
                folded = set()
                for info in infos:
                    name = safe_name(info.filename)
                    if name.casefold() in folded or info.is_dir():
                        raise ValueError("Duplicate paths or directory entries in model archive")
                    if info.flag_bits & 1 or stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError("Encrypted or linked model files are not supported")
                    if name not in approved_names and not name.startswith(ASSETS + "/"):
                        raise ValueError("Unexpected file in model archive: " + name)
                    names.add(name)
                    folded.add(name.casefold())
                manifest_name = ASSETS + "/sha256sums"
                if manifest_name not in names:
                    manifest_name = ASSETS + "/SHA256SUMS"
                checkpoint_names = names & approved_names
                if manifest_name not in names or len(checkpoint_names) != 1:
                    raise ValueError("The archive must contain exactly one approved checkpoint and its asset manifest")
                checkpoint_name = next(iter(checkpoint_names))
                manifest_info = archive.getinfo(manifest_name)
                if manifest_info.file_size > 2 * 1024 ** 2:
                    raise ValueError("The asset manifest is unexpectedly large")
                manifest = parse_manifest(archive.read(manifest_name))
                expected_names = {checkpoint_name, manifest_name, *(ASSETS + "/" + name for name in manifest)}
                if names != expected_names:
                    raise ValueError("Archive files do not match the asset manifest")
                for info in infos:
                    destination = regular_path(staging, info.filename)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target, 8 * 1024 ** 2)
            entries, _, checkpoint = _verified_layout(staging)
            # Validate every destination before making any model files visible.
            for name, digest in entries.items():
                destination = regular_path(root, name)
                if destination.exists() and (not destination.is_file() or sha256(destination) != digest):
                    raise ValueError("An existing file differs; nothing was replaced: " + name)
            try:
                for name in sorted(entries):
                    destination = regular_path(root, name)
                    if destination.exists():
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.link(staging / name, destination)
                    created.append(destination)
            except BaseException:
                for path in reversed(created):
                    if path.is_relative_to(root):
                        path.unlink(missing_ok=True)
                raise
        return {"root": str(root), "installed_files": len(created), "verified_files": len(entries),
                "checkpoint_update": checkpoint["update"], "checkpoint_sha256": checkpoint["sha256"]}
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Create a verified model ZIP on a machine that already has CT2")
    export.add_argument("--root", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    install = commands.add_parser("install", help="Install a downloaded model ZIP without replacing different files")
    install.add_argument("--archive", type=Path, required=True)
    install.add_argument("--root", type=Path, required=True)
    install.add_argument("--sha256", help="Published SHA-256 of the entire downloaded ZIP")
    checkpoint = commands.add_parser("install-checkpoint", help="Install just the pinned weights; the app already includes its helpers")
    checkpoint.add_argument("--checkpoint", type=Path, required=True)
    checkpoint.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            result = export_assets(args.root, args.output)
        elif args.command == "install-checkpoint":
            result = install_checkpoint(args.checkpoint, args.root)
        else:
            result = install_assets(args.archive, args.root, args.sha256)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.exit(1, "Model setup failed: " + str(exc) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
