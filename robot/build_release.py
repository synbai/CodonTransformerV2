#!/usr/bin/env python3
"""Build the small, reproducible CodonTransformer Robot application ZIP (no model weights)."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import stat
import zipfile

VERSION = "0.2.7"
FILES = (
    "app.py", "conversation.py", "engine.py", "ct2_core.py", "providers.py", "checkpoint_registry.py",
    "model_assets.py", "windows_runtime.py", "check_setup.py", "images.py", "build_release.py", "license",
    "launch.sh", "launch_mac.sh", "launch_windows.bat", "requirements.txt",
    ".gitignore", "web/index.html", "web/app.js", "web/style.css", "web/codontransformer-logo.png",
    "notices.md", "third_party/codontransformer-license.txt",
    "bundled_assets/ct2_assets_222395/candidate_model.py",
    "bundled_assets/ct2_assets_222395/candidate_collator.py",
    "bundled_assets/ct2_assets_222395/sha256sums",
    "bundled_assets/ct2_assets_222395/source/tokenizer.json",
    "bundled_assets/ct2_assets_222395/source/species_to_id.json",
)


def build(output: Path, source: Path | None = None):
    source = (source or Path(__file__).parent).resolve()
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = list(FILES)
    for path in sorted((source / "tests").glob("*.py")):
        if path.name == "__init__.py" or path.name == "fixtures.py" or path.name.startswith("test_"):
            names.append(path.relative_to(source).as_posix())
    missing = [name for name in names if not (source / name).is_file()]
    if missing:
        raise ValueError("Release files are missing: " + ", ".join(missing))
    archive_path = output / f"ct2-studio-v{VERSION}.zip"
    # ZIP timestamps have two-second resolution. Give every published version
    # a distinct tick so an overlay install invalidates timestamp-based .pyc files.
    major, minor, patch = map(int, VERSION.split("."))
    if not (0 <= minor < 1000 and 0 <= patch < 1000 and major >= 0):
        raise ValueError("Release version cannot be represented as a ZIP timestamp")
    release_number = (major * 1000 + minor) * 1000 + patch
    timestamp = (datetime(2000, 1, 1) + timedelta(seconds=2 * release_number)).timetuple()[:6]
    manifest_lines = []
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(set(names)):
            path = source / name
            if path.is_symlink() or not path.resolve().is_relative_to(source):
                raise ValueError("Release source must be a regular file: " + name)
            data = path.read_bytes()
            manifest_lines.append(hashlib.sha256(data).hexdigest() + "  " + name)
            info = zipfile.ZipInfo("ct2-studio/" + name, timestamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            permissions = 0o755 if name.endswith(".sh") else 0o644
            info.external_attr = (stat.S_IFREG | permissions) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        info = zipfile.ZipInfo("ct2-studio/sha256sums", timestamp)
        info.create_system = 3
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        archive.writestr(info, "\n".join(manifest_lines) + "\n", compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    checksum = output / (archive_path.name + ".sha256")
    checksum.write_text(digest + "  " + archive_path.name + "\n", encoding="utf-8")
    return archive_path, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dist")
    args = parser.parse_args()
    path, digest = build(args.output)
    print(path)
    print("SHA-256: " + digest)


if __name__ == "__main__":
    main()
