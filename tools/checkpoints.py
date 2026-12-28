#!/usr/bin/env python3
"""Verify local CT2 checkpoints, copy to the lab Drive, and write a download inventory."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

REMOTE = "ct2lab:"
PARENT_ID = ""
FOLDER_ID = "10xU9O_x3Qgn9Hbg0GygXDzNiiM5BM_wp"
FINAL_UPDATE = 620972
ENDPOINTS = {171696, 325124, 470670, FINAL_UPDATE}
FINAL_SHA = "b1ce1e9c537ec657c847bb576b5a052ae6b04da96b6e02286c247978f590521e"
PUBLIC_UPDATE = 273192
PUBLIC_FILE = "update_000273192.ckpt"
PUBLIC_RECORD = {
    "update": PUBLIC_UPDATE,
    "filename": PUBLIC_FILE,
    "bytes": 1596499650,
    "sha256": "2181e8b94eb9f969d38377855244375684415b516ce936bc1f34adf859b7673a",
    "download_url": "https://github.com/synbai/CodonTransformerV2/releases/download/ct2-model-273192/" + PUBLIC_FILE,
}
ARCHIVED = {
    104319: "b5b62bee4bb444a2ad0803f93a8ec2b7f8665aa6543e4f1bc22c00afb63dbf7b",
    222395: "6d3b8034533d7c8d2429a23ab10bec954d3b9b896dd86f809e1ce53e0fb2662b",
    415069: "62f170a0f696e1923a6578d8fd3bcf426354c9387a08fe38c54072e3dc65ad33",
}
NAME = re.compile(r"update_([0-9]{9})\.ckpt")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_files(roots):
    entries = {}
    seen = set()
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Expected a local directory: {root}")
        for folder, _, names in os.walk(root, onerror=walk_error):
            for name in sorted(names):
                match = NAME.fullmatch(name)
                path = Path(folder, name)
                if not match or path in seen or not stat.S_ISREG(path.lstat().st_mode):
                    continue
                seen.add(path)
                update = int(match.group(1))
                size = path.stat().st_size
                digest = fingerprint(path)
                if size == 0:
                    raise ValueError(f"Empty checkpoint: {path}")
                receipt_path = Path(str(path) + ".sha256.json")
                if receipt_path.is_symlink():
                    raise ValueError(f"Unexpected symlink for receipt: {receipt_path}")
                if receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    if (receipt.get("completed_updates"), receipt.get("bytes"), receipt.get("sha256")) != (update, size, digest):
                        raise ValueError(f"Checkpoint disagrees with its Jean Zay receipt: {path}")
                if update == FINAL_UPDATE and (size, digest) != (1596499778, FINAL_SHA):
                    raise ValueError(f"Checkpoint disagrees with the verified final training receipt: {path}")
                if update in ARCHIVED and digest != ARCHIVED[update]:
                    raise ValueError(f"Checkpoint disagrees with the verified earlier backup: {path}")
                if update == PUBLIC_UPDATE and (size, digest) != (PUBLIC_RECORD["bytes"], PUBLIC_RECORD["sha256"]):
                    raise ValueError(f"Checkpoint disagrees with the existing public release: {path}")
                if name in entries and entries[name][1:] != (size, digest):
                    raise ValueError(f"Two different local files claim the same update: {name}")
                entries[name] = (path, size, digest)
                print(f"Verified locally: {name} ({size:,} bytes)", flush=True)
    missing = [f"update_{n:09d}.ckpt" for n in sorted(ENDPOINTS) if f"update_{n:09d}.ckpt" not in entries]
    if f"update_{FINAL_UPDATE:09d}.ckpt" not in entries:
        raise ValueError("Could not locate the verified final checkpoint.")
    if missing:
        print("Stage endpoints unavailable in these sources: " + ", ".join(missing), file=sys.stderr)
    return entries


def walk_error(error):
    raise error


def rclone(*args, folder=FOLDER_ID, capture=True):
    return subprocess.run(
        ["rclone", *args, "--drive-root-folder-id", folder],
        stdout=subprocess.PIPE if capture else None,
        check=True, text=True,
    ).stdout


def permissions(row):
    # This project is in My Drive with named individual collaborators.
    items = json.loads((row.get("Metadata") or {}).get("permissions") or "null")
    if not isinstance(items, list) or not items or any(
        p.get("type") not in {"user", "group"} for p in items
    ):
        raise ValueError("Cannot verify named-user/group-only permissions for " + row.get("Name", "the Drive item"))


def check_folder():
    names = rclone("listremotes", "--exact", "--name", REMOTE[:-1], "--type", "drive").splitlines()
    if names != [REMOTE]:
        raise ValueError("Configure the ct2lab Google Drive remote first.")
    # A --stat on a configured root can return an artificial entry without permissions.
    # Inspect the real child from its known parent before performing any write.
    children = json.loads(rclone("lsjson", REMOTE, "--dirs-only", "--metadata",
                                 "--drive-metadata-permissions", "read", folder=PARENT_ID))
    target = next((row for row in children if row.get("ID") == FOLDER_ID), None)
    if target is None:
        raise ValueError("This Google account could not see the lab checkpoint folder.")
    permissions(target)


def drive_files():
    rows = json.loads(rclone("lsjson", REMOTE, "--hash-type", "sha256", "--metadata",
                             "--drive-metadata-permissions", "read"))
    files = {}
    for row in rows:
        name = row["Name"]
        if not NAME.fullmatch(name):
            continue
        if name in files or row.get("IsDir"):
            raise ValueError("Ambiguous Drive checkpoint name: " + name)
        files[name] = row
    return files


def verified_record(name, size, digest, remote):
    permissions(remote)
    hashes = {k.lower().replace("-", ""): v.lower() for k, v in (remote.get("Hashes") or {}).items() if v}
    if remote.get("Size") != size or hashes.get("sha256") != digest:
        raise ValueError("Drive size or SHA-256 disagrees with the local checkpoint: " + name)
    fid = remote.get("ID") or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", fid) or remote.get("OrigID") not in (None, "", fid):
        raise ValueError("Missing or unexpected Drive file ID: " + name)
    return {"update": int(NAME.fullmatch(name).group(1)), "filename": name,
            "bytes": size, "sha256": digest, "download_url": "https://drive.google.com/open?id=" + fid}


def transfer(local):
    check_folder()
    existing = drive_files()
    for name in sorted(local):
        path, size, digest = local[name]
        if name == PUBLIC_FILE:
            continue
        if name in existing:
            verified_record(name, size, digest, existing[name])
            print("Already verified on Drive: " + name, flush=True)
        else:
            rclone("copyto", "--progress", "--checksum", "--immutable", str(path.resolve()), REMOTE + name, capture=False)
    # List again: Drive permits duplicate names. Refuse an ambiguous final inventory.
    check_folder()
    completed = drive_files()
    result = [dict(PUBLIC_RECORD)]
    for name in sorted(local):
        if name == PUBLIC_FILE:
            continue
        _, size, digest = local[name]
        if name not in completed:
            raise ValueError("Missing from Drive after transfer: " + name)
        result.append(verified_record(name, size, digest, completed[name]))
    return sorted(result, key=lambda row: row["update"])


REPOSITORY = "synbai/CodonTransformerV2"
TEAM_FOLDER = "https://drive.google.com/drive/folders/10xU9O_x3Qgn9Hbg0GygXDzNiiM5BM_wp"
LEGACY_URL = ("https://github.com/synbai/CodonTransformerV2/releases/download/"
              "ct2-model-273192/update_000273192.ckpt")

def api(endpoint, method="GET", body=None):
    command = ["gh", "api", "--hostname", "github.com", "--method", method,
               f"repos/{REPOSITORY}/{endpoint}"]
    if body is not None:
        command.extend(["--input", "-"])
    out = subprocess.run(command, input=json.dumps(body).encode() if body is not None else None,
                         stdout=subprocess.PIPE, check=True).stdout
    return json.loads(out)

def file_at(path, commit):
    response = api(f"contents/{path}?ref={commit}")
    return base64.b64decode(response["content"])

def normalized(row):
    fields = ("update", "filename", "bytes", "sha256", "download_url")
    data = {field: row[field] for field in fields}
    n, size = data["update"], data["bytes"]
    if (type(n) is not int or n <= 0 or type(size) is not int or size <= 0
            or data["filename"] != f"update_{n:09d}.ckpt"
            or not re.fullmatch(r"[a-f0-9]{64}", data["sha256"])):
        raise ValueError(f"Invalid record for update {n}")
    url = data["download_url"]
    if not ((n == 273192 and url == LEGACY_URL)
            or re.fullmatch(r"https://drive\.google\.com/(?:open\?id=[A-Za-z0-9_-]+|file/d/[A-Za-z0-9_-]+/view)", url)):
        raise ValueError(f"Unexpected download address for update {n}")
    if n == 620972 and (data["sha256"] != FINAL_SHA or size != 1596499778):
        raise ValueError("Final checkpoint does not match the published evaluation")
    return data

def render(rows):
    lines = ["# CT2 checkpoints", "",
             f"[Open the team checkpoint folder]({TEAM_FOLDER}) · [Final evaluation](../validation/620972.json)",
             "", "Sign in with the Google account that has access to the CT2 project for team downloads.",
             "", "| Update | Checkpoint | Bytes | SHA-256 |", "| ---: | --- | ---: | --- |"]
    for n in sorted(rows, reverse=True):
        row = rows[n]
        label = "Download from GitHub" if row["download_url"] == LEGACY_URL else "Download from team storage"
        lines.append(f"| {n:,} | [{label}]({row['download_url']}) | {row['bytes']:,} | `{row['sha256']}` |")
    return "\n".join(lines) + "\n"

def publish(incoming):
    head = api("git/ref/heads/main")["object"]["sha"]
    tree = api(f"git/commits/{head}")["tree"]["sha"]
    entries = api(f"contents/checkpoints?ref={head}")
    objects = {row["path"]: row["sha"] for row in entries if row["type"] == "file"}
    records = {}
    for entry in entries:
        name = entry["name"]
        if entry["type"] == "file" and re.fullmatch(r"[0-9]+\.json", name):
            row = normalized(json.loads(file_at(entry["path"], head)))
            if name != f"{row['update']}.json":
                raise ValueError(f"Record number mismatch in {name}")
            records[row["update"]] = row
    desired = {}
    for original in incoming:
        row = normalized(original)
        n = row["update"]
        if n in records:
            old = records[n]
            if any(row[key] != old[key] for key in ("filename", "bytes", "sha256")):
                raise ValueError(f"Existing checkpoint has different bytes at update {n}")
            if row["download_url"] != old["download_url"] and old["download_url"] != LEGACY_URL:
                raise ValueError(f"Existing link differs at update {n}")
            continue
        records[n] = row
        desired[f"checkpoints/{n}.json"] = json.dumps(row, indent=2) + "\n"
    if 620972 not in records:
        raise ValueError("The final checkpoint is missing")
    desired["checkpoints/index.md"] = render(records)
    changes = []
    for path, content in desired.items():
        raw = content.encode()
        object_id = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if objects.get(path) != object_id:
            changes.append(dict(path=path, mode="100644", type="blob", content=content))
    if changes:
        new_tree = api("git/trees", "POST", {"base_tree": tree, "tree": changes})["sha"]
        new_head = api("git/commits", "POST", {
            "message": "Index verified CT2 checkpoint downloads", "tree": new_tree, "parents": [head]})["sha"]
        api("git/refs/heads/main", "PATCH", {"sha": new_head, "force": False})
    latest = api("git/ref/heads/main")["object"]["sha"]
    for path, content in desired.items():
        if file_at(path, latest) != content.encode():
            raise ValueError(f"Published metadata verification failed for {path}")
    print("VERIFIED https://github.com/synbai/CodonTransformerV2/blob/main/checkpoints/index.md")


def command_line():
    import shlex
    import shutil
    import platform
    parser = argparse.ArgumentParser(description="Publish the CT2 lab's verified checkpoint download links.")
    parser.add_argument("--source", required=True, help="Jean Zay rsync source ending in /train/checkpoints/")
    parser.add_argument("--jump", required=True, help="SSH ProxyJump address")
    parser.add_argument("--project-folder", required=True, help="Parent Google Drive folder ID")
    parser.add_argument("--extra", action="append", type=Path, default=[], help="Additional CT2 backup directory")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        raise ValueError("Run this copy on the MacBook Air.")
    for tool in ("gh", "rsync", "rclone"):
        if not shutil.which(tool):
            raise ValueError(f"{tool} is required")
    if not re.fullmatch(r"[a-zA-Z0-9._@-]+:/[a-zA-Z0-9/_.-]+/train/checkpoints/?", args.source):
        raise ValueError("Expected the production run's SSH checkpoint directory.")
    if not re.fullmatch(r"[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+", args.jump):
        raise ValueError("Expected a jump address of the form user@host.")
    global PARENT_ID
    PARENT_ID = args.project_folder
    if not re.fullmatch(r"[A-Za-z0-9_-]+", PARENT_ID):
        raise ValueError("Invalid project folder ID")

    # Verify both logins before copying the retained files.
    api("git/ref/heads/main")
    remotes = subprocess.check_output(["rclone", "listremotes"], text=True).splitlines()
    if REMOTE not in remotes:
        subprocess.run(["rclone", "config", "create", REMOTE[:-1], "drive",
                        "scope", "drive", "root_folder_id", FOLDER_ID, "--no-output"], check=True)
    check_folder()

    backups = Path.home() / "CT2_backups"
    run_id = Path(args.source.rstrip("/")).parents[1].name
    destination = backups / "620972" / "ct2_production_release" / run_id / "train" / "checkpoints"
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-avP", "-e", "ssh -J " + shlex.quote(args.jump),
                    "--include=update_*.ckpt", "--include=update_*.ckpt.sha256.json", "--exclude=*",
                    args.source.rstrip("/") + "/", str(destination) + "/"], check=True)
    roots = [backups]
    for candidate in (Path.home() / "ct2-transfer", Path.home() / "ct2-robot" / "checkpoints"):
        if candidate.is_dir():
            roots.append(candidate)
    desktop = Path.home() / "Desktop"
    if desktop.is_dir():
        roots.extend(p for p in desktop.glob("*") if p.name.lower().startswith("ct2")
                     and p.is_dir() and not p.is_symlink())
    roots += [p.expanduser().absolute() for p in args.extra]
    rows = transfer(local_files(roots))
    output = backups / "team_checkpoints.json"
    with tempfile.NamedTemporaryFile("w", dir=backups, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(rows, out, indent=2)
            out.write("\n")
            out.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified {len(rows)} checkpoint records. Mac inventory: {output}", flush=True)
    publish(rows)


if __name__ == "__main__":
    try:
        command_line()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Transfer stopped: {error}")
