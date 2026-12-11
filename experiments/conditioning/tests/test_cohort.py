import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE.parents[1] / "training"))

import launch
import panel
from pilot_reference import select_panel


class CohortTest(unittest.TestCase):
    def test_published_panels_and_full_exclusion_index(self):
        assets = PACKAGE.parent / "cohort"
        with patch.dict(os.environ, CT2_LEGACY_COHORT=""):
            pilot, _, _ = select_panel(assets)
            test, excluded, prior = panel.evaluation_panel(assets)
        self.assertEqual((len(pilot), len(test), len(excluded), prior), (400, 210, 23053, 400))
        self.assertEqual(panel.hash_text(panel.compact(pilot)),
                         "8e840bd1687841326e157364f7ce0438aae70377c026da715d29b44c3be27b1b")
        self.assertEqual(panel.hash_text(panel.compact(test)),
                         "31ab05bb10337f3e10b499bd915e6e7a893a04a7f87497b6b59251d15e4c8484")
        self.assertEqual(panel.hash_text("\n".join(sorted(excluded))),
                         "37f945c525cf59e802e2036f10fcc15be0291e7f2d31186fe59823e4ea17da6b")

    @unittest.skipUnless(os.environ.get("CT2_LEGACY_COHORT"),
                         "External original cohort required for a direct byte-for-byte comparison")
    def test_full_and_published_results_match(self):
        full = Path(os.environ["CT2_LEGACY_COHORT"]).resolve().parent
        assets = PACKAGE.parent / "cohort"
        full_pilot = select_panel(full)
        full_panel = panel.evaluation_panel(full)
        with patch.dict(os.environ, CT2_LEGACY_COHORT=""):
            self.assertEqual(full_pilot, select_panel(assets))
            self.assertEqual(full_panel, panel.evaluation_panel(assets))

    def test_snapshot_contains_verified_cohort(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            hashes = launch.snapshot(run)
            for name in ("cohort.py", "inputs/cohort.json", "inputs/four_hosts.jsonl.gz",
                         "inputs/protein_hashes.txt.gz"):
                self.assertEqual(hashes[name], launch.sha(run / "code" / name))
