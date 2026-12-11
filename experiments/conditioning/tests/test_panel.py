import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel


class NativePanelTest(unittest.TestCase):
    def test_native_validation(self):
        host = next(iter(panel.PANEL))
        code = types.SimpleNamespace(CODE={"GCT": "A", "TAA": "*", "TGG": "W"})
        with patch.dict(sys.modules, candidate_collator=code):
            row = panel.native_row(host, "A" * 40, "GCT" * 40 + "TAA", "example")
            self.assertEqual(row["native_dna"], "GCT" * 40)
            self.assertEqual(row["gene"], panel.hash_text("A" * 40))
            self.assertIsNone(panel.native_row(host, "A" * 40, "TGG" * 40, "example"))
            self.assertIsNone(panel.native_row(host, "W" * 45, "TGG" * 45, "example"))
            self.assertIsNone(panel.native_row(host, "A" * 511, "GCT" * 511, "example"))

    def test_selection_blocks_duplicates_and_resumes(self):
        rows = []
        hosts = list(panel.PANEL)
        for i, h in enumerate(hosts):
            for j in range(3):
                rows.append(dict(gene=f"unique{i}-{j}", species=h, eval_id=f"{i}-{j}"))
        rows.extend([dict(rows[0]), dict(gene="old-test", species=hosts[1], eval_id="old"),
                     dict(gene="ambiguous", species=hosts[0], eval_id="same0"),
                     dict(gene="ambiguous", species=hosts[1], eval_id="same1")])
        shard = dict(name="one", compressed_sha256="fixture")
        with tempfile.TemporaryDirectory() as tempdir:
            scan = Path(tempdir) / "scan"
            with patch.object(panel, "scan_one", return_value=rows):
                train, val, scanned = panel.split_training(
                    {"shards": [shard], "data_root": tempdir}, {"old-test"}, scan, 1, n_train=2, n_val=1)
            genes = {r["gene"] for r in train + val}
            self.assertEqual(len(genes), 12)
            self.assertEqual(len(train), 8)
            self.assertEqual(len(val), 4)
            self.assertTrue(genes.isdisjoint({"ambiguous", "old-test"}))
            self.assertEqual(scanned, [dict(name="one", sha256="fixture")])
            code = types.SimpleNamespace(CODE={"GCT": "A"})
            doc = dict(species=panel.PANEL[hosts[0]][1], protein_sequence="A"*40, dna="GCT"*40)
            pipeline = types.SimpleNamespace(_raw_records=lambda path, audit: iter([("key", doc)]))
            with patch.dict(sys.modules, finite_pipeline=pipeline, candidate_collator=code):
                selected = panel.scan_one(shard, tempdir, scan, "policy")
                with patch.object(pipeline, "_raw_records", side_effect=AssertionError("rescan")):
                    self.assertEqual(selected, panel.scan_one(shard, tempdir, scan, "policy"))
                receipt = scan / "one.json"
                damaged = json.loads(receipt.read_text())
                damaged["rows"][0]["eval_id"] = "edited"
                receipt.write_text(json.dumps(damaged))
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    panel.scan_one(shard, tempdir, scan, "policy")


if __name__ == "__main__":
    unittest.main()
