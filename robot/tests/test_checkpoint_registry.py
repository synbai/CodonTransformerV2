"""Checkpoint selection and metadata tests; no actual model weights are loaded."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import ct2_core as core
from checkpoint_registry import CHECKPOINTS, DEFAULT_UPDATE, select_checkpoint
from engine import Engine


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        (self.root / "checkpoints").mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def make(self, update):
        path = self.root / "checkpoints" / CHECKPOINTS[update]["filename"]
        path.write_bytes(b"not real model weights")
        return path

    def test_default_and_legacy_selection_are_explicit(self):
        path, spec = select_checkpoint(self.root)
        self.assertEqual(DEFAULT_UPDATE, 273192)
        self.assertEqual(spec["update"], 273192)
        self.assertEqual(path.name, "update_000273192.ckpt")
        self.assertFalse(path.exists())
        legacy = self.make(222395)
        self.assertEqual(select_checkpoint(self.root)[0], legacy)
        latest = self.make(273192)
        self.assertEqual(select_checkpoint(self.root)[0], latest)
        self.assertEqual(select_checkpoint(self.root)[1]["update"], 273192)

    def test_returned_spec_cannot_mutate_the_registry(self):
        _, spec = select_checkpoint(self.root)
        spec["sha256"] = "altered"
        self.assertEqual(CHECKPOINTS[273192]["sha256"],
                         "2181e8b94eb9f969d38377855244375684415b516ce936bc1f34adf859b7673a")

    def test_corrupt_preferred_checkpoint_fails_before_deserialization(self):
        self.make(222395)
        self.make(273192)
        torch = SimpleNamespace(load=Mock(side_effect=AssertionError("Never deserialize unverified weights")))
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for update 273192"):
                core.CT2Adapter(self.root)
        torch.load.assert_not_called()

    def test_invalid_preferred_path_does_not_hide_behind_legacy_weights(self):
        self.make(222395)
        preferred = self.root / "checkpoints" / CHECKPOINTS[273192]["filename"]
        preferred.mkdir()
        self.assertEqual(select_checkpoint(self.root)[0], preferred)
        with self.assertRaises(FileNotFoundError):
            core.CT2Adapter(self.root)

    def test_health_reports_the_selected_checkpoint_without_claiming_hash_verification(self):
        self.make(222395)
        health = Engine(self.root, self.root / "out").health()["ct2"]
        self.assertEqual(health["selected_update"], 222395)
        self.assertIsNone(health["loaded_update"])
        self.assertIn("hashes are checked before first inference", health["detail"])


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape


class CheckpointCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(is_tensor=lambda value: isinstance(value, FakeTensor))
        self.spec = CHECKPOINTS[273192]
        self.checkpoint = {
            "format": "ct2-production-v1", "completed_updates": 273192,
            "species_embed_scale": .0347,
            "model_config": {"vocab_size": 90, "hidden_size": 768, "num_hidden_layers": 22,
                             "num_attention_heads": 12, "max_position_embeddings": 2048,
                             "model_type": "modernbert"},
            "state_dict": {"species_embed.weight": FakeTensor((28678, 768)),
                           "model.model.embeddings.tok_embeddings.weight": FakeTensor((90, 768)),
                           **{f"model.model.layers.{index}.attn.Wqkv.weight": FakeTensor((2304, 768))
                              for index in range(22)}},
        }

    def validate(self, checkpoint=None, spec=None):
        return core._ct2_validate_checkpoint(checkpoint or self.checkpoint, spec or self.spec, self.torch)

    def test_both_pinned_updates_require_their_own_metadata(self):
        self.validate()
        legacy = copy.deepcopy(self.checkpoint)
        legacy["completed_updates"] = 222395
        self.validate(legacy, CHECKPOINTS[222395])
        with self.assertRaisesRegex(ValueError, "update metadata must be 273192"):
            self.validate(legacy)

    def test_incompatible_architecture_and_species_scale_fail_explicitly(self):
        for field in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "max_position_embeddings"):
            altered = copy.deepcopy(self.checkpoint)
            altered["model_config"][field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "model_config." + field):
                self.validate(altered)
        altered = copy.deepcopy(self.checkpoint)
        altered["species_embed_scale"] = .1
        with self.assertRaisesRegex(ValueError, "species_embed_scale"):
            self.validate(altered)

    def test_wrong_species_or_codon_tensor_shape_is_rejected(self):
        for name, shape in (("species_embed.weight", (26678, 768)),
                            ("model.model.embeddings.tok_embeddings.weight", (91, 768))):
            altered = copy.deepcopy(self.checkpoint)
            altered["state_dict"][name] = FakeTensor(shape)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "must have shape"):
                self.validate(altered)

    def test_missing_layer_and_non_tensor_state_are_rejected(self):
        altered = copy.deepcopy(self.checkpoint)
        del altered["state_dict"]["model.model.layers.21.attn.Wqkv.weight"]
        with self.assertRaisesRegex(ValueError, "layers 0 through 21"):
            self.validate(altered)
        altered = copy.deepcopy(self.checkpoint)
        altered["state_dict"]["species_embed.weight"] = [[1]]
        with self.assertRaisesRegex(ValueError, "names to tensors"):
            self.validate(altered)

    def test_token_identity_changes_are_rejected_even_with_same_vocab_size(self):
        path = core.assets_directory(Path(tempfile.gettempdir()) / "ct2-test-no-local-assets") / "source/tokenizer.json"
        vocab = json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"]
        tokenizer = SimpleNamespace(get_vocab=lambda: vocab, unk_token_id=0, cls_token_id=1,
                                    sep_token_id=2, pad_token_id=3, mask_token_id=4)
        core._ct2_validate_tokenizer(tokenizer)
        vocab["k_aaa"], vocab["k_aag"] = vocab["k_aag"], vocab["k_aaa"]
        with self.assertRaisesRegex(ValueError, "token identities or indices"):
            core._ct2_validate_tokenizer(tokenizer)


if __name__ == "__main__":
    unittest.main()
