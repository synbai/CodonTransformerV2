"""Portable-engine checks with simulated model dependencies, never live CT2."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import ct2_core as core
from engine import DEFAULT_HOST, Engine
from tests.test_engine import FakeAdapter, FakePlanner, OfflineEngine


class DeviceTests(unittest.TestCase):
    def torch(self, cuda=False, mps=False):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                               backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))

    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        self.assertEqual(core._ct2_device(self.torch(True, True)), "cuda")
        self.assertEqual(core._ct2_device(self.torch(False, True)), "mps")
        self.assertEqual(core._ct2_device(self.torch()), "cpu")

    def test_explicit_cpu_does_not_probe_accelerators(self):
        self.assertEqual(core._ct2_device(object(), "cpu"), "cpu")

    def test_unavailable_explicit_accelerator_is_not_silently_substituted(self):
        for requested in ("cuda", "mps", "gpu"):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                core._ct2_device(self.torch(), requested)

    def test_missing_mps_backend_on_non_apple_pytorch(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace())
        self.assertEqual(core._ct2_device(torch), "cpu")


class PortableEngineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        assets = self.root / "ct2_assets_222395"
        (assets / "source").mkdir(parents=True)
        mapping = assets / "source/species_to_id.json"
        mapping.write_text(json.dumps({DEFAULT_HOST["name"]: DEFAULT_HOST["id"]}), encoding="utf-8")
        (assets / "sha256sums").write_text(hashlib.sha256(mapping.read_bytes()).hexdigest()
                                           + "  source/species_to_id.json\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def test_health_is_local_and_names_missing_assets(self):
        engine = Engine(self.root, self.root / "out")
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("No network in CT2 health")):
            health = engine.health()
        self.assertFalse(health["ct2"]["ready"])
        self.assertFalse(health["ct2"]["loaded"])
        self.assertIn("update_000273192.ckpt", health["ct2"]["detail"])
        self.assertNotIn("qwen", health)
        self.assertNotIn("llm", health)

    def test_device_is_forwarded_to_real_adapter(self):
        engine = Engine(self.root, self.root / "out", device="cuda")
        fake = FakeAdapter(self.root)
        with patch.object(core, "CT2Adapter", return_value=fake) as adapter:
            self.assertIs(engine._get_adapter(DEFAULT_HOST, None), fake)
            adapter.assert_called_once_with(self.root.resolve(), device="cuda")

    def test_missing_assets_never_generate_fake_dna(self):
        with self.assertRaisesRegex(FileNotFoundError, "CT2 model weights or assets"):
            core.CT2Adapter(self.root)

    def test_bundled_assets_supply_host_map_but_never_fake_a_checkpoint(self):
        fresh = self.root / "fresh_install"
        engine = Engine(fresh, fresh / "outputs")
        bundled = core.assets_directory(fresh)
        self.assertEqual(bundled.parent.name, "bundled_assets")
        for line in (bundled / "sha256sums").read_text(encoding="utf-8").splitlines():
            digest, name = line.split(None, 1)
            self.assertEqual(core._ct2_sha256(bundled / name.strip()), digest)
        self.assertEqual(engine.resolve_host("E. coli"), DEFAULT_HOST)
        self.assertEqual(len(engine._mapping()), 26678)
        health = engine.health()["ct2"]
        self.assertTrue(health["assets_available"])
        self.assertFalse(health["checkpoint_available"])
        self.assertFalse(health["ready"])
        self.assertIn("update_000273192.ckpt", health["detail"])
        self.assertNotIn("species_to_id.json", health["detail"])

    def test_incomplete_explicit_assets_are_not_hidden_by_bundled_fallback(self):
        fresh = self.root / "custom_install"
        explicit = fresh / "ct2_assets_222395"
        explicit.mkdir(parents=True)
        self.assertEqual(core.assets_directory(fresh), explicit.resolve())
        engine = Engine(fresh, fresh / "outputs")
        with self.assertRaises(FileNotFoundError):
            engine.resolve_host("E. coli")
        self.assertFalse(engine.health()["ct2"]["assets_available"])

    def test_per_run_provider_does_not_mutate_shared_planner_or_leak_keys(self):
        engine = OfflineEngine(self.root, self.root / "out", model="legacy-local-model",
                               adapter_factory=FakeAdapter, planner_factory=FakePlanner)
        design = engine.generate("M" + "A" * 35, DEFAULT_HOST)
        requested = []

        def planner_for(provider):
            def make(directory, model, progress):
                requested.append((provider, model))
                return FakePlanner(directory, model, progress)
            return make

        with contextlib.redirect_stdout(io.StringIO()):
            first = engine.refine(design, planner_factory=planner_for("openai"),
                                  llm_metadata={"provider": "openai", "model": "model-one",
                                                "api_key": "DO-NOT-WRITE-THIS-SECRET"})
            second = engine.refine(design, planner_factory=planner_for("gemini"),
                                   llm_metadata={"provider": "gemini", "model": "model-two"})
        self.assertEqual(requested, [("openai", "model-one"), ("gemini", "model-two")])
        self.assertEqual(engine.model, "legacy-local-model")
        self.assertIs(engine._planner_factory, FakePlanner)
        self.assertEqual(first["provenance"]["llm"], {"provider": "openai", "model": "model-one"})
        self.assertEqual(second["provenance"]["llm"]["provider"], "gemini")
        for result in (first, second):
            directory = engine.output_root / result["report_id"]
            text = (directory / "report.json").read_text(encoding="utf-8")
            report = json.loads(text)
            self.assertEqual(report["llm"], result["provenance"]["llm"])
            self.assertNotIn("DO-NOT-WRITE-THIS-SECRET", text)
            html = (directory / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("Qwen", html)
            self.assertIn(result["provenance"]["llm"]["model"], html)


if __name__ == "__main__":
    unittest.main()
