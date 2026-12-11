"""CPU integration test. The fixture contains numeric prediction scores only."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
HOSTS = [
    "Arabidopsis thaliana",
    "Caenorhabditis elegans",
    "Chlamydomonas reinhardtii",
    "Saccharomyces cerevisiae S288C",
]
UNKNOWN = "__unknown__"
CONDITIONS = HOSTS + [UNKNOWN]
ARMS = ["frozen", "shared", "host", "contrastive"]


def make_cache(run):
    """Make a balanced panel with a known gain available from the host label."""
    cache = run / "cache"
    cache.mkdir(parents=True)
    files = []
    for host in range(len(HOSTS)):
        for ordinal in range(5):
            split = "train" if ordinal < 3 else "test"
            gene = hashlib.sha256(f"fixture:{host}:{ordinal}".encode()).hexdigest()
            for mode in ("full", "partial"):
                tokens = 12 if mode == "full" else 4
                ids = np.full((tokens, 6), -1, dtype=np.int16)
                ids[:, :2] = [0, 2]
                logits = np.full((len(CONDITIONS), tokens, 6), -np.inf, dtype=np.float32)
                logits[:, :, :2] = 0.0
                target = np.full(tokens, host % 2, dtype=np.int64)
                target[::4] = 1 - host % 2
                filename = f"{gene}_{mode}.npz"
                np.savez(cache / filename, logits=logits, codon_ids=ids, target=target,
                         native_host=np.int64(host), gene=gene, mode=mode, split=split)
                files.append(filename)
    checkpoint = {"completed_updates": 123, "sha256": "a" * 64}
    manifest = {"hosts": HOSTS, "files": files, "checkpoint": checkpoint}
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return files


def cli(script, run, *args, success=True):
    py = os.environ.get("CT2_PILOT_REPORT_PYTHON", sys.executable) if script == "report.py" else sys.executable
    proc = subprocess.run(
        [py, str(PACKAGE / script), "--run-dir", str(run), *args],
        capture_output=True, text=True, timeout=180,
        env={**os.environ, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    if (proc.returncode == 0) != success:
        raise AssertionError(f"{script} {args}: exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc


def read_scores(run, arm):
    with (run / "arms" / arm / "scores.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TestParallelPilot(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CT2_PILOT_TEST_PRODUCTION"),
                         "Set CT2_PILOT_TEST_PRODUCTION to the unpacked production source for the native panel check")
    def test_native_release_preparation(self):
        import torch
        from unittest.mock import patch
        production = Path(os.environ["CT2_PILOT_TEST_PRODUCTION"]).resolve()
        with patch.object(sys, "path", [str(PACKAGE), str(production), *sys.path]):
            from candidate_collator import CODE, CandidateCollator, codon_token
            from candidate_model import UNKNOWN_SPECIES, tokenizer_at
            from prepare import CODON_INDEX, PANEL, score_modes, select_panel

            tokenizer = tokenizer_at(production / "policy_fixture")
            vocab = tokenizer.get_vocab()
            records, _, _ = select_panel(production / "evaluation_assets")
            self.assertEqual(len(records), 400)
            self.assertEqual(len({r["gene"] for r in records}), 400)
            record = next(r for r in records if r["split"] == "test")
            condition_ids = [sid for _, sid in PANEL.values()] + [UNKNOWN_SPECIES]

            def model(inputs, attention, species):
                self.assertEqual(species.tolist(), condition_ids)
                slopes = torch.arange(1, len(species) + 1, dtype=torch.float32)
                logits = slopes[:, None, None] * torch.arange(len(vocab))[None, None, :] / 100
                return logits.expand(len(species), inputs.shape[1], len(vocab))

            collator = CandidateCollator(tokenizer, seed=20261027, rank=0, stage=0, unknown_probability=0.)
            def scores():
                return dict(score_modes(record, model, tokenizer, condition_ids, torch.device("cpu"), collator))
            modes = scores()
            self.assertEqual(set(modes), {"full", "partial"})
            self.assertTrue(0 < len(modes["partial"]["target"]) < len(modes["full"]["target"]))
            for key, arr in scores()["partial"].items():
                np.testing.assert_array_equal(modes["partial"][key], arr)
            codons = [record["native_dna"][i:i+3] for i in range(0, len(record["native_dna"]), 3)]
            selected = [c for c in codons if CODE[c] not in "MW"]
            full = modes["full"]
            rows = np.arange(len(selected))
            np.testing.assert_array_equal(full["codon_ids"][rows, full["target"]],
                                          [CODON_INDEX[c] for c in selected])
            token_ids = np.array([vocab[codon_token(c)] for c in selected])
            for i in range(len(condition_ids)):
                logits = (i + 1) * np.arange(len(vocab)) / 100
                expected = (np.logaddexp.reduce(logits) - logits[token_ids]).sum()
                self.assertAlmostEqual(full["raw_vocab_nll_sum"][i], expected, delta=4e-4)

    def test_branches_report_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            make_cache(run)
            for arm in ARMS:
                cli("fit.py", run, "--arm", arm)
            ref = read_scores(run, "frozen")
            key = lambda r: (r["gene"], r["mode"], r["host"], r["condition"], int(r["n_tokens"]))
            expected = {key(r) for r in ref}
            self.assertEqual(len(ref), len(expected))
            self.assertEqual(len(ref), 4 * 2 * 2 * 5)
            for r in ref:
                n = int(r["n_tokens"])
                self.assertEqual(n, 12 if r["mode"] == "full" else 4)
                self.assertAlmostEqual(float(r["nll_sum"]) / n, math.log(2), places=5)
            for arm in ["shared", "host", "contrastive", "tables"]:
                rows = read_scores(run, arm)
                self.assertEqual(len(rows), len(expected))
                self.assertEqual({key(r) for r in rows}, expected)
                if arm in ("host", "tables"):
                    own = [float(r["nll_sum"]) / int(r["n_tokens"]) for r in rows
                           if r["condition"] == r["host"] and r["mode"] == "full"]
                    self.assertLess(np.mean(own), math.log(2))
            cli("report.py", run, "--bootstrap", "100")
            report = run / "report"
            for name in ("heatmap_full.pdf", "heatmap_partial.png", "species_gain_full.png",
                         "species_gain_partial.pdf", "report_manifest.json"):
                self.assertGreater((report / name).stat().st_size, 0)
            with (report / "overall.csv").open(newline="", encoding="utf-8") as stream:
                summary = list(csv.DictReader(stream))
            frozen_full = next(r for r in summary if r["arm"] == "frozen"
                               and r["mode"] == "full" and r["aggregation"] == "equal_hosts")
            self.assertAlmostEqual(float(frozen_full["own_ce"]), math.log(2), places=5)
            self.assertEqual(int(frozen_full["sites"]), 4 * 2 * 12)
            self.assertAlmostEqual(float(frozen_full["unknown_minus_own"]), 0, places=6)
            # A missing candidate in a single branch must never yield a paired report.
            path = run / "arms" / "host" / "scores.csv"
            lines = path.read_bytes().splitlines(keepends=True)
            path.write_bytes(b"".join(lines[:-1]))
            cli("report.py", run, "--bootstrap", "100", success=False)

    def test_gene_split_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            files = make_cache(run)
            file = run / "cache" / files[0]
            with np.load(file, allow_pickle=False) as arrays:
                sample = dict(arrays.items())
            sample["split"] = np.array("test")
            np.savez(file, **sample)
            cli("fit.py", run, "--arm", "frozen", success=False)


if __name__ == "__main__":
    unittest.main()
