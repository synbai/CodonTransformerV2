"""CPU integration check with a miniature backbone and the released native-CDS fixture."""
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def release_assets(temp):
    directory = "CT2_Production_20261027"
    requested = os.environ.get("CT2_PRODUCTION")
    options = [Path(requested)] if requested else [
        PACKAGE.parents[1] / "training"]
    for location in options:
        if location.is_dir():
            return location
        if location.is_file():
            with ZipFile(location) as archive:
                for name in ("candidate_model.py", "candidate_collator.py",
                             "policy_fixture/source/CodonTransformerTokenizer.json",
                             "evaluation_assets/legacy_common_valid.jsonl.gz",
                             "evaluation_assets/legacy_cohort_provenance.json"):
                    path = temp / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(f"{directory}/{name}"))
            return temp
    if requested:
        raise FileNotFoundError(requested)
    raise unittest.SkipTest("Set CT2_PRODUCTION to the production release directory or zip")


class TrainingIntegration(unittest.TestCase):
    def test_train_restore_and_evaluate_matched_arms(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            production = release_assets(root / "source")
            sys.path.insert(0, str(production))
            self.addCleanup(sys.path.remove, str(production))
            import torch
            from torch import nn
            import panel
            import score
            import train_branch as train
            from candidate_collator import CODE, codon_token
            from candidate_model import UNKNOWN_SPECIES, tokenizer_at
            from pilot_reference import select_panel

            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads)
            torch.set_num_threads(1)
            torch.manual_seed(2026)
            tokenizer = tokenizer_at(production / "policy_fixture")
            vocab = tokenizer.get_vocab()
            conditions = [x[1] for x in panel.PANEL.values()] + [UNKNOWN_SPECIES]
            device = torch.device("cpu")
            trace = []

            class MiniBackbone(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.tokens = nn.Embedding(len(vocab), 8)
                    self.species = nn.Embedding(len(conditions), 8)
                    self.layers = nn.Sequential(nn.Linear(8, 8), nn.Tanh())
                    self.head = nn.Linear(8, len(vocab))
                    self.register_buffer("species_ids", torch.tensor(conditions))

                def forward(self, inputs, attention, species):
                    if self.training:
                        trace.append(tuple(hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
                                           for x in (inputs, attention, species)))
                    encoded = self.tokens(inputs)
                    pooled = (encoded * attention[..., None]).sum(1) / attention.sum(1)[:, None]
                    indexes = (self.species_ids[None] == species[:, None]).long().argmax(1)
                    activations = encoded + (pooled + self.species(indexes))[:, None]
                    return self.head(self.layers(activations))

            start = MiniBackbone().eval()
            original = root / "source-weights.pt"
            torch.save(start.state_dict(), original)
            source_id = score.sha(original)
            run = root / "run"
            score.save(run / "config.json", {"arms": list(train.ARMS), "seeds": [11]})
            score.save(run / "pin.json", {"sha256": source_id})
            native, _, _ = select_panel(production / "evaluation_assets")
            splits = {"train": [], "val": [], "test": []}
            for host in panel.PANEL:
                genes = sorted((r for r in native if r["species"] == host),
                               key=lambda r: (len(r["protein_sequence"]), r["gene"]))
                for split, rows in (("train", genes[:3]), ("val", genes[3:5]), ("test", genes[5:8])):
                    splits[split].extend(dict(r, split=split) for r in rows)
            self.assertEqual(len({r["gene"] for part in splits.values() for r in part}), 32)
            manifest = {"format": panel.FORMAT, "hosts": list(panel.PANEL),
                        "checkpoint_sha256": source_id, "counts": {}, "sha256": {}}
            (run / "panel").mkdir()
            for split, records in splits.items():
                path = run / "panel" / (split + ".jsonl")
                path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
                manifest["sha256"][split] = score.sha(path)
                manifest["counts"][split] = dict(Counter(r["species"] for r in records))
            score.save(run / "panel/manifest.json", manifest)

            def fresh_model(*_):
                model = copy.deepcopy(start).requires_grad_(False)
                model.load_state_dict(torch.load(original, weights_only=True))
                return model, tokenizer, conditions, {"sha256": source_id, "completed_updates": 1}

            test_record = splits["test"][0]
            protein = test_record["protein_sequence"]
            full_ids = torch.tensor([[tokenizer.cls_token_id, *[vocab[a.lower()+"_unk"] for a in protein],
                                      tokenizer.sep_token_id]])
            attn = torch.ones_like(full_ids)
            sid = torch.tensor([test_record["species_id"]])
            with torch.no_grad():
                original_logits = start(full_ids, attn, sid)
                new_head = train.NativePredictor(copy.deepcopy(start), conditions, len(vocab), "host")
                self.assertTrue(torch.equal(new_head(full_ids, attn, sid), original_logits))
                self.assertEqual(new_head.host_bias.abs().sum().item(), 0.)

            traces = {}
            with patch.object(train, "load_base", side_effect=fresh_model):
                for arm in train.ARMS:
                    trace.clear()
                    with patch.object(train, "load_split", wraps=panel.load_split) as loaded:
                        done = train.fit_branch(run, arm, 11, device, epochs=2)
                    self.assertEqual([call.args[1] for call in loaded.call_args_list], ["train", "val"])
                    traces[arm] = tuple(trace)
                    self.assertEqual(len(trace), 6)
                    self.assertEqual(done["completed_updates"], 6)
                    model, _, _, _ = train.load_for_eval(run, arm, 11, device)
                    self.assertGreater((model.base.layers[0].weight-start.layers[0].weight).abs().max().item(), 0)
                    if arm != "ordinary":
                        self.assertTrue((model.host_bias.abs().sum(1) > 0).all())
                    self.assertEqual(train.fit_branch(run, arm, 11, device, epochs=2), done)
                self.assertEqual(traces["ordinary"], traces["host"])
                self.assertEqual(traces["ordinary"], traces["contrastive"])
                for arm in ["frozen", *train.ARMS]:
                    score.evaluate(run, arm, 11, device)
            self.assertEqual(score.sha(original), source_id)
            summary = score.summarize(run, reps=100)
            self.assertEqual({(r["arm"], r["mode"]) for r in summary["heatmap_cells"]},
                             {(a,m) for a in ["frozen", *train.ARMS, "tables"] for m in ("full","partial")})
            cells = score.read_rows(run, "frozen", 11)
            host = test_record["species"]
            key = ("full", host, test_record["gene"], host)
            native_nll = 0.
            raw_nll = 0.
            n = 0
            for i, aa in enumerate(protein):
                family = [vocab[codon_token(c)] for c, a in CODE.items() if a == aa]
                if len(family) == 1:
                    continue
                codon = test_record["native_dna"][3*i:3*i+3]
                scores = original_logits[0, i+1].double()
                target = scores[vocab[codon_token(codon)]]
                native_nll += (torch.logsumexp(scores[family], 0) - target).item()
                raw_nll += (torch.logsumexp(scores, 0) - target).item()
                n += 1
            self.assertEqual(cells[key][0], n)
            self.assertAlmostEqual(cells[key][1], native_nll, places=5)
            self.assertAlmostEqual(cells[key][2], raw_nll, places=4)


if __name__ == "__main__":
    unittest.main()

