"""Application-flow tests with clearly simulated model dependencies."""
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request, HTTPCookieProcessor
from http.cookiejar import CookieJar

from app import Service, LocalServer
from conversation import ConversationModel
from tests.fixtures import SimulatedEngine, simulated_transport


class AppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.engine = SimulatedEngine(root, root / "outputs" / "chat_demo_runs")
        self.service = Service(root, engine=self.engine,
                               conversation=ConversationModel(transport=simulated_transport), warmup=False)
        self.sid = self.service.session()

    def tearDown(self):
        self.directory.cleanup()

    def wait_done(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = self.service.snapshot(self.sid)
            if not result["busy"]:
                self.assertIsNone(result["error"], result["error"])
                return result
            time.sleep(0.01)
        self.fail("Simulated turn failed to finish")

    def test_chat_generation_and_opt_in_refinement(self):
        self.service.submit(self.sid, {"text": "Hello"})
        result = self.wait_done()
        self.assertEqual(self.engine.generation_count, 0)
        self.assertEqual(result["messages"][-1]["role"], "assistant")
        protein = "M" + "A" * 32 + "K" * 8 + "A" * 10
        self.service.submit(self.sid, {"text": "Please optimize this protein:\n>test\n" + protein})
        result = self.wait_done()
        self.assertEqual(result["design"]["protein"], protein)
        self.assertEqual(self.engine.generation_count, 1)
        self.assertEqual(self.engine.refinement_count, 0)
        self.assertTrue(result["pending_refinement"])
        self.service.submit(self.sid, {"text": "yes please"})
        result = self.wait_done()
        self.assertEqual(self.engine.refinement_count, 1)
        self.assertEqual(len(result["designs"]), 2)
        self.assertTrue((self.service.output_root / result["design"]["report_id"] / "conversation.json").is_file())

    def test_image_only_chat_keeps_metadata_but_no_image_bytes_in_session_or_logs(self):
        image = {"name": "warning.png", "mime_type": "image/png",
                 "data_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nPRIVATE-IMAGE-BYTES").decode("ascii")}
        seen = []
        def image_transport(payload, timeout):
            seen.append(payload)
            return {"done": True, "message": {"content": json.dumps({"action": "chat",
                "reply": "The visible warning needs a clearer coordinate label.", "protein": "", "host_query": ""})}}
        self.service.conversation = ConversationModel(transport=image_transport)
        queued = self.service.submit(self.sid, {"attachments": [image]})
        self.assertEqual(queued["messages"][-1]["attachments"][0]["name"], "warning.png")
        self.assertNotIn("data_base64", json.dumps(queued))
        result = self.wait_done()
        self.assertEqual(seen[0]["messages"][-1]["attachments"], [image])
        self.assertEqual(self.engine.generation_count, 0)
        self.assertEqual(self.engine.refinement_count, 0)
        self.assertNotIn(image["data_base64"], json.dumps(self.service.sessions))
        self.assertNotIn("data_base64", json.dumps(self.service.conversation.events))
        files = list(self.service.output_root.rglob("*.json"))
        self.assertTrue(files)
        for path in files:
            self.assertNotIn(image["data_base64"], path.read_text(encoding="utf-8"))
        self.assertEqual(result["messages"][0]["attachments"][0]["size_bytes"], 27)

    def test_image_validation_precedes_queueing_and_connection_is_required(self):
        with self.assertRaises(ValueError):
            self.service.submit(self.sid, {"text": "Read this", "attachments": [{"name": "bad.png"}]})
        self.assertFalse(self.service.snapshot(self.sid)["busy"])
        self.assertEqual(self.service.snapshot(self.sid)["messages"], [])
        self.service.conversation = None
        image = {"name": "warning.png", "mime_type": "image/png", "data_base64": "iVBORw0KGgo="}
        with self.assertRaisesRegex(ValueError, "Connect a model"):
            self.service.submit(self.sid, {"attachments": [image]})
        self.assertEqual(self.service.snapshot(self.sid)["messages"], [])

    def test_images_cannot_be_submitted_with_a_forced_design_action(self):
        image = {"name": "warning.png", "mime_type": "image/png", "data_base64": "iVBORw0KGgo="}
        with self.assertRaisesRegex(ValueError, "chat message"):
            self.service.submit(self.sid, {"attachments": [image]}, action="example")
        self.assertEqual(self.engine.generation_count, 0)

    def test_failed_refinement_reply_keeps_partial_improvements_and_labels_unmapped_scope(self):
        design = self.engine.generate("M" + "A" * 35, {"name": "Escherichia coli str. K-12 substr. MG1655", "id": 7917})
        design.update(operation="refine", status="failed", error="ProviderError: Google Gemini HTTP 503.",
                      error_component="model_provider", changes_count=38)
        reply = self.service._design_reply(design, connection={"provider": "gemini", "model": "test-gemini"},
                                           unmapped_vendor_context=True)
        self.assertIn("38 accepted synonymous codon changes", reply)
        self.assertIn("retained candidate", reply)
        self.assertIn("not a targeted repair", reply)
        self.assertIn("local checks on the coding insert", reply)
        self.assertNotIn("original DNA", reply)

    def test_example_respects_selected_host(self):
        self.service.submit(self.sid, {"host_query": "Saccharomyces cerevisiae"}, action="example")
        result = self.wait_done()
        self.assertEqual(result["design"]["host"]["name"], "Saccharomyces cerevisiae")

    def test_report_followup_does_not_silently_run_local_refinement(self):
        self.service.submit(self.sid, {"text": ">test\nM" + "A" * 35})
        current = self.wait_done()["design"]
        image = {"name": "report.png", "mime_type": "image/png",
                 "data_base64": base64.b64encode(b"\x89PNG\r\n\x1a\ntest image").decode("ascii")}
        self.service.submit(self.sid, {"attachments": [image], "text": "Describe this screenshot."})
        self.wait_done()
        self.service.submit(self.sid, {"text": "yes please"})
        result = self.wait_done()
        self.assertIn("local review", result["messages"][-1]["text"])
        self.assertEqual(self.engine.refinement_count, 0)
        self.assertEqual(result["design"]["id"], current["id"])
        self.service.submit(self.sid, {"design_id": current["id"]}, action="refine")
        refined = self.wait_done()
        self.assertEqual(self.engine.refinement_count, 1)
        self.assertFalse(self.service._state_for_model(self.service.sessions[self.sid])["repair_scope"]["screenshot_context_present"])
        self.assertNotEqual(refined["design"]["id"], current["id"])

    def test_stale_design_button_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.submit(self.sid, {"design_id": "0" * 32}, action="refine")
        self.assertEqual(self.engine.refinement_count, 0)

    def test_pending_protein_does_not_change_refinement_target(self):
        first = "M" + "A" * 32 + "K" * 8 + "A" * 10
        second = "M" + "G" * 20
        self.service.submit(self.sid, {"text": ">first\n" + first})
        original = self.wait_done()["design"]
        def discussion_transport(payload, timeout):
            value = {"action": "chat", "reply": "We can discuss this second protein without changing the current design.",
                     "protein": "", "host_query": ""}
            return {"done": True, "message": {"content": json.dumps(value)}}
        self.service.conversation = ConversationModel(transport=discussion_transport)
        self.service.submit(self.sid, {"text": "For discussion only:\n>second\n" + second})
        current = self.wait_done()
        self.assertEqual(current["design"]["id"], original["id"])
        self.service.submit(self.sid, {"design_id": original["id"]}, action="refine")
        refined = self.wait_done()
        self.assertEqual(refined["design"]["protein"], first)
        self.assertFalse(refined["pending_refinement"])

    def test_http_cookie_and_same_origin_boundary(self):
        server = LocalServer(("127.0.0.1", 0), self.service)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        client = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
        try:
            try:
                with client.open(base + "/api/state", timeout=3) as response:
                    state = json.load(response)
            except URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest("This execution environment denies loopback client sockets; run HTTP integration in CI or locally.")
                raise
            self.assertIn("session_id", state)
            self.sid = state["session_id"]
            with client.open(base + "/api/health") as response:
                version = json.load(response)["version"]
            with client.open(base + "/app.js") as response:
                self.assertIn(f'const CLIENT_VERSION = "{version}";', response.read().decode())
            for supplied in (None, "0.2.3", version):
                headers = {"Content-Type": "application/json", "Sec-Fetch-Mode": "cors"}
                if supplied:
                    headers["X-Robot-Client-Version"] = supplied
                request = Request(base + "/api/action", data=b'{"action":"new_chat"}', headers=headers)
                if supplied == version:
                    with client.open(request) as response:
                        self.assertEqual(response.status, 200)
                else:
                    with self.assertRaises(HTTPError) as conflict:
                        client.open(request)
                    self.assertEqual(conflict.exception.code, 409)
                    self.assertIn("Refresh this tab", json.load(conflict.exception)["error"])
            with client.open(base + "/codontransformer-logo.png") as response:
                self.assertEqual(response.headers["Content-Type"], "image/png")
                expected_logo = (Path(__file__).resolve().parents[1] / "web" / "codontransformer-logo.png").read_bytes()
                self.assertEqual(response.read(), expected_logo)
            self.service.submit(self.sid, {"text": ">test\nM" + "A" * 20})
            result = self.wait_done()
            report_id = result["design"]["report_id"]
            with client.open(base + "/download/" + report_id + "/report.html") as response:
                self.assertIn(b"design report", response.read())
            with client.open(base + "/download/" + report_id + "/bundle.zip") as response:
                self.assertEqual(response.headers["Content-Type"], "application/zip")
                self.assertTrue(response.read().startswith(b"PK"))
            request = Request(base + "/api/message", data=b'{"text":"Hello"}',
                              headers={"Content-Type": "application/json", "Origin": "https://example.invalid"})
            with self.assertRaises(HTTPError) as raised:
                client.open(request)
            self.assertEqual(raised.exception.code, 403)
            with self.assertRaises(HTTPError) as raised:
                client.open(base + "/download/" + "0" * 32 + "/report.html")
            self.assertEqual(raised.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
