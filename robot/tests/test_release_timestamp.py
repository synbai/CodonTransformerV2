"""An overlay upgrade must invalidate equal-size modules cached by CPython."""
import calendar
import importlib.util
import os
from pathlib import Path
import py_compile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import build_release


class ReleaseArchiveTests(unittest.TestCase):
    def test_reproducible_rebuild_and_equal_size_module_upgrade(self):
        with TemporaryDirectory() as tmp, patch.object(build_release, "FILES", ("sample.py",)):
            root = Path(tmp)
            for version, value in [("0.2.5", 1), ("0.2.6", 2)]:
                (root / "sample.py").write_text(f"value = {value}\n", encoding="ascii")
                with patch.object(build_release, "VERSION", version):
                    archive, digest = build_release.build(root / "dist", source=root)
                    self.assertEqual(build_release.build(root / "dist", source=root)[1], digest)

                # Model an extractor that preserves the archive's file timestamps.
                with zipfile.ZipFile(archive) as z:
                    member = z.getinfo("ct2-studio/sample.py")
                    module_path = z.extract(member, root / "installed")
                    stamp = calendar.timegm(member.date_time)
                    os.utime(module_path, (stamp, stamp))

                if value == 1:
                    py_compile.compile(module_path, doraise=True,
                                       invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
                spec = importlib.util.spec_from_file_location("sample", module_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.assertEqual(module.value, value)
