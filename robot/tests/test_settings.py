"""Session isolation and provider routing without network or real model inference."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from app import Handler, Service
from providers import ProviderError
from tests.fixtures import SimulatedEngine, simulated_transport
from tests.test_engine import FakeAdapter, OfflineEngine


class RecordingEngine(SimulatedEngine):
    def refine(self, design, progress=None, feedback_text="", **kwargs):
        self.llm_metadata = kwargs.get("llm_metadata")
        self.planner = kwargs["planner_factory"](self.output_root / "test-planner", "ignored", progress)
        return super().refine(design, progress, feedback_text)


class MissingEngine(SimulatedEngine):
    def health(self):
        result = super().health()
        result["ct2"] = {"ready": False, "detail": "No test model assets."}
        return result


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = RecordingEngine(self.root, self.root / "outputs/chat_demo_runs")
        self.service = Service(self.root, engine=self.engine)
        self.a, self.b = self.service.session(), self.service.session()
        self.calls = []

        def transport_factory(config):
            def transport(payload, timeout):
                self.calls.append((config.provider, config.model, config.api_key))
                return simulated_transport(payload, timeout)
            return transport
        self.transport_patch = patch("app.ProviderTransport", side_effect=transport_factory)
        self.transport_patch.start()

    def tearDown(self):
        self.service.tasks.join()
        self.transport_patch.stop()
        self.temp.cleanup()

    def connect(self, sid, key="not-a-real-api-key-A", model="test-model-a", **extra):
        return self.service.configure(sid, {"provider": "openai", "model": model, "api_key": key, **extra})

    def wait_done(self, sid):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            state = self.service.snapshot(sid)
            if not state["busy"]:
                return state
            time.sleep(.01)
        self.fail("Test worker failed to finish")

    def test_api_keys_are_session_scoped_and_never_saved(self):
        self.connect(self.a)
        self.connect(self.b, key="not-a-real-api-key-B", model="test-model-b")
        for sid in (self.a, self.b):
            self.service.submit(sid, {"text": "Hello"})
            state = self.wait_done(sid)
            self.assertIsNone(state["error"])
            public = json.dumps([self.service.settings(sid), self.service.health(sid), state])
            self.assertNotIn("not-a-real-api-key", public)
        self.assertEqual(self.calls, [("openai", "test-model-a", "not-a-real-api-key-A"),
                                     ("openai", "test-model-b", "not-a-real-api-key-B")])
        for file in self.root.rglob("*.json"):
            self.assertNotIn("not-a-real-api-key", file.read_text())

    def test_blank_key_retained_only_for_same_destination(self):
        self.connect(self.a)
        self.connect(self.a, key="", model="test-model-new")
        self.assertEqual(self.service.connections[self.a]["config"].api_key, "not-a-real-api-key-A")
        with self.assertRaises(ValueError):
            self.service.configure(self.a, {"provider": "gemini", "model": "test-gemini"})
        self.service.configure(self.a, {"provider": "compatible", "model": "x", "api_key": "endpoint-one-key",
                                       "base_url": "https://one.example/v1"})
        self.service.configure(self.a, {"provider": "compatible", "model": "x", "api_key": "",
                                       "base_url": "https://two.example/v1"})
        self.assertEqual(self.service.connections[self.a]["config"].api_key, "")

    def test_test_call_is_explicit_and_failure_preserves_previous(self):
        with patch("app.test_connection") as check:
            self.connect(self.a)
            check.assert_not_called()
            self.service.configure(self.a, {"provider": "openai", "model": "tested", "api_key": "test-key"}, test=True)
            check.assert_called_once()
        with patch("app.test_connection", side_effect=ProviderError("Access denied")):
            with self.assertRaises(ProviderError):
                self.service.configure(self.a, {"provider": "gemini", "model": "bad", "api_key": "other-key"}, test=True)
        self.assertEqual(self.service.settings(self.a)["connection"]["model"], "tested")
        self.assertFalse(self.service.configuring)

    def test_lmstudio_token_follows_only_the_same_server(self):
        payload = {"provider": "lmstudio", "model": "local-test"}
        custom = "http://127.0.0.1:7111/v1"
        self.service.configure(self.a, {**payload, "base_url": custom, "api_key": "local-test-token"})
        self.service.configure(self.a, {**payload, "base_url": custom + "/"})
        self.assertEqual(self.service.connections[self.a]["config"].api_key, "local-test-token")
        self.service.configure(self.a, payload)
        self.assertEqual(self.service.connections[self.a]["config"].api_key, "")

    def test_clear_connection_blocks_new_chat_and_keeps_other_session(self):
        self.connect(self.a)
        self.connect(self.b)
        self.service.clear_connection(self.a)
        with self.assertRaises(ValueError):
            self.service.submit(self.a, {"text": "Hello"})
        self.assertTrue(self.service.settings(self.b)["connection"]["configured"])
        self.assertNotIn(self.a, self.service.connections)

    def test_missing_ct2_allows_chat_but_never_fake_generation(self):
        self.service.engine = MissingEngine(self.root, self.engine.output_root)
        self.connect(self.a)
        self.service.submit(self.a, {"text": "Hello", "host_query": "anything"})
        self.assertIsNone(self.wait_done(self.a)["error"])
        self.service.submit(self.a, {"text": "Please generate DNA:\n>protein\nMAAAA"})
        state = self.wait_done(self.a)
        self.assertIn("CT2 model files", state["error"])
        self.assertIsNone(state["design"])
        self.assertEqual(self.service.engine.generation_count, 0)

    def test_refinement_uses_same_session_model_and_safe_provenance(self):
        self.connect(self.a, model="repair-model")
        self.service.submit(self.a, {"text": ">protein\nM" + "A" * 32 + "K" * 8 + "A" * 10})
        state = self.wait_done(self.a)
        self.assertIsNone(state["error"])
        self.service.submit(self.a, {"design_id": state["design"]["id"]}, action="refine")
        state = self.wait_done(self.a)
        self.assertIsNone(state["error"])
        self.assertEqual(self.engine.planner.model, "repair-model")
        self.assertEqual(self.engine.llm_metadata["provider"], "openai")
        self.assertNotIn("api_key", self.engine.llm_metadata)

    def test_failed_gemini_refinement_remains_grounded_on_the_next_chat(self):
        # A fake checkpoint only satisfies availability; all model computation
        # uses the explicitly injected adapter, never deserializes this file.
        (self.root / "checkpoints").mkdir()
        (self.root / "checkpoints/update_000273192.ckpt").write_bytes(b"TEST ONLY: injected adapter")
        engine = OfflineEngine(self.root, self.engine.output_root, adapter_factory=FakeAdapter)
        self.service.engine = engine
        self.service.configure(self.a, {"provider": "gemini", "model": "test-gemini", "api_key": "not-a-real-api-key"})
        self.service.submit(self.a, {"text": ">protein\nM" + "A" * 35})
        generated = self.wait_done(self.a)["design"]
        self.assertTrue(engine.health()["ct2"]["loaded"])

        def fail_provider(payload, timeout):
            raise ProviderError("Google Gemini HTTP 503: temporarily unavailable.")
        with patch("app.ProviderTransport", return_value=fail_provider), contextlib.redirect_stdout(io.StringIO()):
            self.service.submit(self.a, {"design_id": generated["id"]}, action="refine")
            failed = self.wait_done(self.a)
        self.assertEqual(failed["design"]["status"], "failed")
        self.assertEqual(failed["design"]["dna"], generated["dna"])
        self.assertEqual(failed["last_operation"]["error_component"], "model_provider")
        self.assertIn("Google Gemini", failed["messages"][-1]["text"])
        self.assertIn("Retry refinement", failed["messages"][-1]["text"])
        self.assertIn("CT2 is still loaded", failed["messages"][-1]["text"])

        requests = []
        self.service.connections[self.a]["conversation"].transport = lambda payload, timeout: requests.append(payload) or simulated_transport(payload, timeout)
        self.service.submit(self.a, {"text": "What happened?"})
        followup = self.wait_done(self.a)
        self.assertIsNone(followup["error"])
        system = requests[0]["messages"][0]["content"]
        state = json.loads(system.split("\nCURRENT_STATE=", 1)[1].split("\nOUTPUT_SCHEMA=", 1)[0])
        self.assertEqual(state["model_connection"]["provider"], "gemini")
        self.assertEqual(state["model_connection"]["connection_kind"], "remote_api")
        self.assertEqual(state["last_operation"]["operation"], "refine")
        self.assertEqual(state["last_operation"]["status"], "failed")
        self.assertEqual(state["design"]["error_component"], "model_provider")
        self.assertTrue(state["ct2_status"]["loaded"])
        self.assertEqual(state["ct2_status"]["last_successful_generation"]["design_id"], generated["id"])
        self.assertFalse(state["repair_scope"]["vendor_coordinates_mapped"])
        self.assertNotIn("not-a-real-api-key", system)
        self.assertNotIn("last_request_status", system)

    def test_connection_state_classifies_endpoint_without_exposing_credentials(self):
        self.service.configure(self.a, {"provider": "compatible", "model": "local-test",
                                       "base_url": "http://127.0.0.1:8000/v1", "api_key": "test-key"})
        state = self.service._state_for_model(self.service.sessions[self.a])
        self.assertEqual(state["model_connection"]["connection_kind"], "loopback_api")
        self.assertFalse(state["ct2_status"]["loaded"])
        self.assertIsNone(state["ct2_status"]["last_successful_generation"])
        self.assertNotIn("test-key", json.dumps(state))

    def test_busy_connection_cannot_be_replaced_or_cleared(self):
        self.connect(self.a)
        self.service.sessions[self.a]["busy"] = True
        for action in (lambda: self.connect(self.a), lambda: self.service.clear_connection(self.a)):
            with self.assertRaises(RuntimeError):
                action()
        self.service.sessions[self.a]["busy"] = False

    def test_same_origin_boundary_without_network(self):
        handler = object.__new__(Handler)
        handler.server = SimpleNamespace(server_address=("127.0.0.1", 11436), preview=False)
        for headers, valid in (({"Host": "127.0.0.1:11436"}, True),
                               ({"Host": "attacker.example:11436"}, False),
                               ({"Host": "127.0.0.1:11436", "Origin": "null"}, False),
                               ({"Host": "127.0.0.1:11436", "Origin": "https://127.0.0.1:11436"}, False),
                               ({"Host": "127.0.0.1:11436", "Sec-Fetch-Site": "cross-site"}, False),
                               ({"Host": "127.0.0.1:11436", "Origin": "http://127.0.0.1:11436"}, True)):
            handler.headers = headers
            self.assertEqual(handler._trusted_request(), valid)


if __name__ == "__main__":
    unittest.main()
