"""Image chat across HTTP, conversation, and provider serialization; no live API."""
import io
import json
from http.cookiejar import CookieJar
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

from app import LocalServer, Service
from conversation import ConversationModel
from providers import ProviderConfig, ProviderTransport
from tests.fixtures import SimulatedEngine


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aL1sAAAAASUVORK5CYII="


class ImageHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = SimulatedEngine(self.root, self.root / "outputs/chat_demo_runs")
        self.requests = []

        class RecordingOpener:
            def open(inner, request, timeout):
                self.requests.append(json.loads(request.data))
                value = {"action": "chat", "reply": "The report shows a local GC warning. Please confirm the highlighted coordinates before making edits.",
                         "protein": "", "host_query": ""}
                response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}
                return io.BytesIO(json.dumps(response).encode())

        config = ProviderConfig.from_payload({"provider": "gemini", "model": "simulated-image-model", "api_key": "not-a-real-key"})
        self.conversation = ConversationModel(transport=ProviderTransport(config, opener=RecordingOpener()))
        self.service = Service(self.root, engine=self.engine, conversation=self.conversation)
        self.server = LocalServer(("127.0.0.1", 0), self.service)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.addCleanup(self.cleanup)
        self.base = "http://127.0.0.1:" + str(self.server.server_address[1])
        self.client = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
        try:
            with self.client.open(self.base + "/api/state", timeout=3) as response:
                self.sid = json.load(response)["session_id"]
        except URLError as exc:
            if isinstance(exc.reason, PermissionError):
                self.skipTest("Loopback client sockets are disabled in this environment.")
            raise

    def cleanup(self):
        self.service.tasks.join()
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def post(self, path, value, origin=None):
        request = Request(self.base + path, data=json.dumps(value).encode(), headers={
            "Content-Type": "application/json", "Origin": origin or self.base})
        with self.client.open(request, timeout=3) as response:
            return json.load(response)

    def done(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = self.service.snapshot(self.sid)
            if not state["busy"]:
                self.assertIsNone(state["error"], state["error"])
                return state
            time.sleep(.01)
        self.fail("The simulated image turn did not finish")

    def attachment(self):
        return {"name": "twist-report.png", "mime_type": "image/png", "data_base64": PNG}

    def test_screenshot_reaches_provider_but_not_state_or_disk_and_is_not_resent(self):
        self.post("/api/message", {"text": "", "attachments": [self.attachment()]})
        state = self.done()
        blocks = self.requests[0]["messages"][-1]["content"]
        image_blocks = [part for part in blocks if part["type"] == "image_url"]
        self.assertEqual(len(image_blocks), 1)
        self.assertEqual(image_blocks[0]["image_url"]["url"], "data:image/png;base64," + PNG)
        self.assertIn("twist-report.png", json.dumps(state))
        self.assertNotIn(PNG, json.dumps(state))
        self.assertNotIn(PNG, json.dumps(self.conversation.events))
        self.assertEqual(self.engine.generation_count, 0)
        self.assertEqual(self.engine.refinement_count, 0)
        self.post("/api/message", {"text": "What does that warning mean?"})
        self.done()
        followup = json.dumps(self.requests[1])
        self.assertNotIn(PNG, followup)
        self.assertIn("local GC warning", followup)
        for path in self.root.rglob("*.json"):
            self.assertNotIn(PNG, path.read_text(encoding="utf-8"), str(path))

    def test_cross_origin_image_submission_never_reaches_model(self):
        with self.assertRaises(HTTPError) as caught:
            self.post("/api/message", {"text": "Read this", "attachments": [self.attachment()]},
                      origin="https://unrelated.example")
        self.assertEqual(caught.exception.code, 403)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
