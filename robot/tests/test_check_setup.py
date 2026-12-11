"""Setup diagnostics must fail clearly and avoid an unrequested model load."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_setup

FAKE_TORCH = types.SimpleNamespace(__version__="test-torch")
FAKE_TRANSFORMERS = types.SimpleNamespace(
    __version__="4.51.3", ModernBertConfig=object, ModernBertForMaskedLM=object)
SPEC = {"update": 273192, "sha256": "a" * 64}


class SetupDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.dict(sys.modules, {"transformers": FAKE_TRANSFORMERS}),
            patch("check_setup.ct2_core.load_inference_dependencies",
                  return_value=(FAKE_TORCH, FAKE_TRANSFORMERS)),
            patch.dict("os.environ", {}, clear=False),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def test_hash_check_does_not_allocate_model_by_default(self):
        with patch("check_setup.verify_layout", return_value={"checkpoint": "a"}) as verify, \
             patch("check_setup.select_checkpoint", return_value=(Path("checkpoint.ckpt"), SPEC)), \
             patch("check_setup.ct2_core.CT2Adapter") as adapter:
            result = check_setup.check_setup(Path("model"))
        verify.assert_called_once_with(Path("model").resolve())
        adapter.assert_not_called()
        self.assertFalse(result["model_loaded"])
        self.assertEqual(result["checkpoint_update"], 273192)

    def test_explicit_model_load_is_reported_only_after_success(self):
        with patch("check_setup.verify_layout", return_value={"checkpoint": "a"}), \
             patch("check_setup.select_checkpoint", return_value=(Path("checkpoint.ckpt"), SPEC)), \
             patch("check_setup.ct2_core.CT2Adapter") as adapter:
            adapter.return_value.provenance = {"device": "cpu", "load_seconds": 1.5}
            result = check_setup.check_setup(Path("model"), load_model=True)
        self.assertTrue(result["model_loaded"])
        self.assertEqual(result["device"], "cpu")
        adapter.assert_called_once_with(Path("model").resolve(), device="cpu")

    def test_corrupt_weights_cannot_be_reported_as_ready(self):
        out, err = io.StringIO(), io.StringIO()
        with patch("check_setup.verify_layout", side_effect=ValueError("SHA-256 mismatch: checkpoint")), \
             patch("check_setup.ct2_core.CT2Adapter") as adapter, \
             redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            check_setup.main(["--root", "model", "--load-model"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("SHA-256 mismatch", err.getvalue())
        self.assertNotIn("checks passed", out.getvalue())
        adapter.assert_not_called()

    def test_import_failure_is_visible_before_checkpoint_work(self):
        err = io.StringIO()
        with patch("check_setup.ct2_core.load_inference_dependencies",
                   side_effect=RuntimeError("PyTorch native DLL failed (WinError 1114)")), \
             patch("check_setup.verify_layout") as verify, redirect_stdout(io.StringIO()), \
             redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            check_setup.main(["--root", "model"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("WinError 1114", err.getvalue())
        verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
