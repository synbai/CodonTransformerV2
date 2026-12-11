"""Offline provider tests: request contracts, user-key isolation and failures."""
import base64
import errno
from email.utils import formatdate
from http.client import IncompleteRead, RemoteDisconnected
import io
import json
from pathlib import Path
import struct
import socket
import ssl
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from providers import ProviderConfig, ProviderError, ProviderTransport, provider_catalog, test_connection, _NoRedirect
from conversation import ConversationModel


KEY = "fixture-only-fake-credential"
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"status": {"type": "string"}}, "required": ["status"]}
PAYLOAD = {"model": "old-local-model", "messages": [{"role": "system", "content": "Be helpful."},
           {"role": "user", "content": "Return JSON."}], "format": SCHEMA,
           "options": {"num_predict": 512}, "stream": False, "think": False}


def screenshot(name="twist-report.png", pixel=b"\x00\x00\x00\xff"):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00" + pixel)) + chunk(b"IEND", b""))
    return {"name": name, "mime_type": "image/png", "data_base64": base64.b64encode(raw).decode("ascii")}


def image_payload(*attachments, text="Explain these Twist warnings."):
    payload = json.loads(json.dumps(PAYLOAD))
    payload["messages"].insert(1, {"role": "assistant", "content": "Please send the screenshot."})
    payload["messages"][-1].update(content=text, attachments=list(attachments or [screenshot()]))
    return payload


def cfg(provider="openai", **kwargs):
    values = {"provider": provider, "model": "test-model", "api_key": KEY}
    if provider == "compatible":
        values["base_url"] = "https://example.test/v1"
    values.update(kwargs)
    return ProviderConfig.from_payload(values)


def completion(content='{"status":"ok"}', finish_reason="stop", **extra):
    return {"choices": [{"finish_reason": finish_reason, "message": {"content": content, **extra}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 8}}


class Opener:
    def __init__(self, value=None, error=None, raw=None):
        self.value, self.error, self.raw, self.calls = value, error, raw, []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error:
            raise self.error
        return io.BytesIO(self.raw if self.raw is not None else json.dumps(self.value).encode())


class ErrorBody(io.BytesIO):
    def __init__(self, value=b"", read_error=None):
        super().__init__(value)
        self.read_sizes = []
        self.read_error = read_error

    def read(self, size=-1):
        self.read_sizes.append(size)
        if self.read_error:
            raise self.read_error
        return super().read(size)


class SequenceOpener:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []
        self.responses = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        response = outcome if hasattr(outcome, "read") else io.BytesIO(
            outcome if isinstance(outcome, bytes) else json.dumps(outcome).encode())
        self.responses.append(response)
        return response


class ProviderConfigTest(unittest.TestCase):
    def test_catalog_is_copied_and_has_all_providers(self):
        catalog = provider_catalog()
        self.assertEqual({x["id"] for x in catalog}, {"openai", "gemini", "anthropic", "compatible", "ollama",
                                                       "lmstudio", "mistral", "deepseek", "kimi", "qwen"})
        catalog[0]["base_url"] = "tampered"
        self.assertEqual(provider_catalog()[0]["base_url"], "https://api.openai.com/v1")

    def test_gemini_model_suggestion_keeps_user_choice(self):
        gemini = next(item for item in provider_catalog() if item["id"] == "gemini")
        self.assertEqual(gemini["default_model"], "gemini-3.5-flash-lite")
        self.assertEqual(cfg("gemini", model="my-account-model").model, "my-account-model")
        with self.assertRaises(ValueError):
            cfg("gemini", model="")

    def test_key_is_not_public_or_repr(self):
        config = cfg()
        self.assertNotIn(KEY, repr(config))
        self.assertNotIn(KEY, repr(ProviderTransport(config)))
        self.assertNotIn(KEY, json.dumps(config.public()))
        self.assertNotIn("api_key", config.public())

    def test_invalid_key_or_model(self):
        for values in ({"model": ""}, {"model": "\n"}, {"api_key": ""}, {"api_key": KEY + "\nheader: x"},
                       {"model": KEY}, {"structured_output": "yaml"}, {"max_output_tokens": True},
                       {"max_output_tokens": 10}, {"provider": "unknown"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                cfg(**values)

    def test_official_provider_does_not_accept_custom_url(self):
        for provider in ("openai", "gemini", "anthropic", "mistral", "deepseek", "kimi", "qwen"):
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                cfg(provider, base_url="https://example.test/v1")
            with self.subTest(provider=provider), self.assertRaisesRegex(ValueError, "API key"):
                cfg(provider, api_key="")

    def test_http_only_on_loopback_and_no_url_secrets(self):
        for url in ("http://127.0.0.1:8000/v1", "http://localhost:8000/v1", "http://[::1]:8000/v1"):
            self.assertEqual(cfg("compatible", base_url=url, api_key="").base_url, url)
        for url in ("http://example.test/v1", "https://user:pass@example.test/v1", "https://example.test/v1?key=x",
                    "https://example.test/#secret", "file:///tmp/model", "https://example.test/v1/chat/completions",
                    "https://example.test\n/v1", "https://example.test/v1/" + KEY):
            with self.subTest(url=url), self.assertRaises(ValueError):
                cfg("compatible", base_url=url)


class ProviderTransportTest(unittest.TestCase):
    def http_failure(self, raw, *, provider="gemini", code=503, read_error=None):
        body = ErrorBody(raw, read_error=read_error) if raw is not None else None
        error = HTTPError("https://hidden-error-url.test/" + KEY, code, KEY,
                          {"X-Private": KEY, "Retry-After": "3600"}, body)
        opener = Opener(error=error)
        with patch.object(error, "close", wraps=error.close) as closed:
            with self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg(provider), opener=opener)(PAYLOAD)
            closed.assert_called_once()
        self.assertEqual(len(opener.calls), 1, "A long Retry-After must not trigger another request")
        if body is not None:
            self.assertTrue(body.closed)
            self.assertEqual(body.read_sizes, [16_385])
        message = str(caught.exception)
        self.assertNotIn(KEY, message)
        self.assertNotIn("hidden-error-url.test", message)
        return message

    def test_openai_request_uses_user_model_and_header_key(self):
        opener = Opener(completion())
        result = ProviderTransport(cfg(), opener=opener)(PAYLOAD, 30)
        request, timeout = opener.calls[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
        self.assertNotIn(KEY, request.data.decode())
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["response_format"]["json_schema"]["schema"], SCHEMA)
        self.assertEqual(body["max_completion_tokens"], 4096)
        self.assertIs(body["store"], False)
        self.assertNotIn("think", body)
        self.assertNotIn("temperature", body)
        self.assertGreater(timeout, 0)
        self.assertLessEqual(timeout, 30)
        self.assertEqual(result["eval_count"], 8)
        self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})

    def test_gemini_compatibility_endpoint(self):
        opener = Opener(completion())
        ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 30)
        request = opener.calls[0][0]
        self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        self.assertIn("max_tokens", json.loads(request.data))

    def test_new_hosted_presets_route_text_and_images_to_selected_model(self):
        expected = {
            "mistral": ("https://api.mistral.ai/openai/v1", "mistral-small-latest"),
            "deepseek": ("https://api.deepseek.com", "deepseek-flash"),
            "kimi": ("https://api.moonshot.ai/v1", "kimi-k3.1-pro"),
            "qwen": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen3-vl-plus"),
        }
        catalog = {item["id"]: item for item in provider_catalog()}
        picture = screenshot("chart.png")
        for provider, (base, model) in expected.items():
            with self.subTest(provider=provider):
                self.assertEqual(catalog[provider]["default_model"], model)
                config = cfg(provider, model=model)
                opener = Opener(completion())
                result = ProviderTransport(config, opener=opener)(image_payload(picture, text="Read the title."))
                request = opener.calls[0][0]
                body = json.loads(request.data)
                self.assertEqual(request.full_url, base + "/chat/completions")
                self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertEqual(body["model"], model)
                self.assertIn("Be helpful.", body["messages"][0]["content"])
                content = body["messages"][-1]["content"]
                self.assertIn({"type": "text", "text": "Read the title."}, content)
                self.assertIn({"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture["data_base64"]}}, content)
                self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})
                if provider == "deepseek":
                    self.assertEqual(body["thinking"], {"type": "disabled"})
                if provider == "kimi":
                    self.assertEqual(body["max_completion_tokens"], 4096)
                    self.assertEqual(body["reasoning_effort"], "low")
                    self.assertNotIn("temperature", body)
                    self.assertNotIn("max_tokens", body)
                    self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
                    self.assertIn("Please send the screenshot.", json.dumps(content))

    def test_local_lmstudio_uses_selected_port_and_optional_server_token(self):
        for token in ("", KEY):
            with self.subTest(has_token=bool(token)):
                config = cfg("lmstudio", api_key=token, base_url="http://localhost:6789/v1/")
                opener = Opener(completion())
                ProviderTransport(config, opener=opener)(image_payload(text="What color is this?"))
                request = opener.calls[0][0]
                self.assertEqual(request.full_url, "http://localhost:6789/v1/chat/completions")
                self.assertEqual(request.get_header("Authorization"), "Bearer " + token if token else None)
                self.assertEqual(json.loads(request.data)["response_format"]["json_schema"]["schema"], SCHEMA)
        self.assertEqual(cfg("lmstudio", api_key="").base_url, "http://127.0.0.1:1234/v1")

    def test_openai_gemini_and_compatible_images_preserve_text_and_roles(self):
        pictures = [screenshot(), screenshot("twist-second.png", b"\xff\x00\x00\xff")]
        payload = image_payload(*pictures)
        original = json.loads(json.dumps(payload))
        for provider in ("openai", "gemini", "compatible"):
            with self.subTest(provider=provider):
                opener = Opener(completion())
                ProviderTransport(cfg(provider), opener=opener)(payload)
                body = json.loads(opener.calls[0][0].data)
                self.assertEqual([message["role"] for message in body["messages"]], ["system", "system", "assistant", "user"])
                self.assertTrue(all(isinstance(message["content"], str) for message in body["messages"][:-1]))
                self.assertEqual(body["messages"][-1]["content"], [
                    {"type": "text", "text": "Explain these Twist warnings."},
                    *[{"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture["data_base64"]}}
                      for picture in pictures],
                ])
                self.assertNotIn("attachments", json.dumps(body))
                self.assertNotIn("twist-report.png", json.dumps(body))
                self.assertNotIn(KEY, json.dumps(body))
                self.assertEqual(payload, original)

    def test_claude_images_use_base64_source_blocks(self):
        picture = screenshot()
        opener = Opener({"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "ct2_response", "input": {"status": "ok"}}]})
        ProviderTransport(cfg("anthropic"), opener=opener)(image_payload(picture))
        body = json.loads(opener.calls[0][0].data)
        self.assertEqual([message["role"] for message in body["messages"]], ["assistant", "user"])
        self.assertEqual(body["messages"][-1]["content"], [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": picture["data_base64"]}},
            {"type": "text", "text": "Explain these Twist warnings."},
        ])
        self.assertIsInstance(body["system"], str)
        self.assertNotIn(picture["data_base64"], body["system"])
        self.assertEqual(body["tool_choice"], {"type": "tool", "name": "ct2_response"})

    def test_ollama_images_use_base64_array_with_string_content(self):
        picture = screenshot()
        opener = Opener({"done": True, "message": {"content": '{"status":"ok"}'}})
        ProviderTransport(cfg("ollama", api_key=""), opener=opener)(image_payload(picture))
        body = json.loads(opener.calls[0][0].data)
        self.assertEqual(body["messages"][-1], {"role": "user", "content": "Explain these Twist warnings.",
                                               "images": [picture["data_base64"]]})
        self.assertTrue(all("images" not in message for message in body["messages"][:-1]))

    def test_image_only_messages_do_not_add_empty_text_blocks(self):
        for provider in ("openai", "gemini", "compatible", "anthropic", "ollama"):
            with self.subTest(provider=provider):
                _, body, _ = ProviderTransport(cfg(provider))._request_spec(image_payload(text=""))
                message = body["messages"][-1]
                if provider == "ollama":
                    self.assertEqual(message["content"], "")
                    self.assertEqual(len(message["images"]), 1)
                else:
                    self.assertEqual(len(message["content"]), 1)
                    self.assertIn(message["content"][0]["type"], {"image", "image_url"})

    def test_empty_attachments_leave_text_only_requests_unchanged(self):
        for provider in ("openai", "gemini", "compatible", "anthropic", "ollama"):
            transport = ProviderTransport(cfg(provider))
            expected = transport._request_spec(PAYLOAD)
            for attachments in (None, []):
                with self.subTest(provider=provider, attachments=attachments):
                    payload = json.loads(json.dumps(PAYLOAD))
                    payload["messages"][-1]["attachments"] = attachments
                    self.assertEqual(transport._request_spec(payload), expected)

    def test_images_are_revalidated_and_rejected_before_provider_request(self):
        invalid = ["not-a-list", {}, [None], [dict(screenshot(), mime_type="image/svg+xml")],
                   [dict(screenshot(), data_base64="data:image/png;base64," + screenshot()["data_base64"])],
                   [dict(screenshot(), data_base64=KEY)],
                   [dict(screenshot(), data_base64=base64.b64encode(b"not an image").decode())],
                   [screenshot()] * 4]
        for attachments in invalid:
            with self.subTest(kind=type(attachments).__name__):
                payload = image_payload()
                payload["messages"][-1]["attachments"] = attachments
                opener = Opener(completion())
                with self.assertRaises(ProviderError) as caught:
                    ProviderTransport(cfg(), opener=opener)(payload)
                self.assertEqual(opener.calls, [])
                self.assertNotIn(KEY, str(caught.exception))
                self.assertNotIn(screenshot()["data_base64"], str(caught.exception))
        for role in ("system", "assistant"):
            payload = image_payload()
            payload["messages"][-1]["role"] = role
            with self.subTest(role=role), self.assertRaisesRegex(ProviderError, "only on user messages"):
                ProviderTransport(cfg())._request_spec(payload)

    def test_image_limits_apply_to_whole_request(self):
        payload = image_payload(screenshot(), screenshot())
        payload["messages"].append({"role": "user", "content": "More", "attachments": [screenshot(), screenshot()]})
        with self.assertRaisesRegex(ProviderError, "one request"):
            ProviderTransport(cfg())._request_spec(payload)
        payload = image_payload()
        payload["messages"].append({"role": "user", "content": "More", "attachments": [screenshot()]})
        size = len(base64.b64decode(screenshot()["data_base64"]))
        with patch("images.MAX_TOTAL_BYTES", size + 1), self.assertRaisesRegex(ProviderError, "one request"):
            ProviderTransport(cfg())._request_spec(payload)

    def test_image_http_errors_never_expose_reflected_image_data(self):
        picture = screenshot()
        for code in (400, 503):
            with self.subTest(code=code):
                raw = json.dumps({"error": {"message": picture["name"] + " " + picture["data_base64"] + " " + KEY}}).encode()
                stream = ErrorBody(raw)
                error = HTTPError("https://example.test/" + KEY, code, KEY, {"Retry-After": "3600"}, stream)
                transport = ProviderTransport(cfg("gemini"), opener=Opener(error=error))
                with self.assertRaises(ProviderError) as caught:
                    transport(image_payload(picture))
                message = str(caught.exception)
                for hidden in (KEY, picture["name"], picture["data_base64"], picture["data_base64"][:24]):
                    self.assertNotIn(hidden, message)
                    self.assertNotIn(hidden, repr(transport))
                self.assertTrue(stream.closed)
                if code == 400:
                    self.assertIn("supports image input", message)
                    self.assertIn("paste the report text", message)
                else:
                    self.assertIn("temporarily unavailable", message)

    def test_echoed_image_payload_and_key_are_redacted_from_responses(self):
        picture = screenshot()
        encoded_image = "".join("\\u%04x" % ord(char) for char in picture["data_base64"])
        for value in (picture["data_base64"], encoded_image):
            with self.subTest(escaped=value != picture["data_base64"]):
                content = '{"reply":"' + value + '","secret":"' + KEY + '"}'
                transport = ProviderTransport(cfg(), opener=Opener(completion(content)))
                result = transport(image_payload(picture))
                self.assertEqual(json.loads(result["message"]["content"]), {"reply": "[redacted]", "secret": "[redacted]"})
                self.assertNotIn(picture["data_base64"], repr(transport))

    def test_compatible_modes(self):
        for mode in ("json_schema", "json_object", "text"):
            opener = Opener(completion())
            ProviderTransport(cfg("compatible", structured_output=mode), opener=opener)(PAYLOAD, 30)
            body = json.loads(opener.calls[0][0].data)
            if mode == "text":
                self.assertNotIn("response_format", body)
            else:
                self.assertEqual(body["response_format"]["type"], mode)
            self.assertIn("Return only a JSON object", body["messages"][0]["content"])

    def test_anthropic_forced_tool_and_headers(self):
        opener = Opener({"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "ct2_response", "input": {"status": "ok"}}]})
        result = ProviderTransport(cfg("anthropic"), opener=opener)(PAYLOAD, 30)
        request = opener.calls[0][0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(request.get_header("X-api-key"), KEY)
        self.assertEqual(request.get_header("Anthropic-version"), "2023-06-01")
        self.assertNotIn("Authorization", request.headers)
        self.assertTrue(all(m["role"] != "system" for m in body["messages"]))
        self.assertEqual(body["tools"][0]["input_schema"], SCHEMA)
        self.assertEqual(body["tool_choice"], {"type": "tool", "name": "ct2_response"})
        self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})

    def test_anthropic_prompted_json(self):
        opener = Opener({"stop_reason": "end_turn", "content": [{"type": "text", "text": '```json\n{"status":"ok"}\n```'}]})
        result = ProviderTransport(cfg("anthropic", structured_output="text"), opener=opener)(PAYLOAD)
        self.assertNotIn("tools", json.loads(opener.calls[0][0].data))
        self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})

    def test_ollama_schema_and_timing(self):
        opener = Opener({"done": True, "done_reason": "stop", "message": {"content": '{"status":"ok"}'},
                         "eval_duration": 25, "eval_count": 8})
        result = ProviderTransport(cfg("ollama", api_key=""), opener=opener)(PAYLOAD)
        request = opener.calls[0][0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertNotIn("Authorization", request.headers)
        self.assertEqual(json.loads(request.data)["format"], SCHEMA)
        self.assertEqual(result["eval_duration"], 25)

    def test_echoed_key_redacted_from_plain_and_escaped_json(self):
        for content in ('A response echoing ' + KEY, json.dumps({"reply": KEY}),
                        '{"reply":"' + ''.join('\\u%04x' % ord(c) for c in KEY) + '"}'):
            result = ProviderTransport(cfg(), opener=Opener(completion(content)))(PAYLOAD)
            self.assertNotIn(KEY, json.dumps(result))
            self.assertIn("[redacted]", result["message"]["content"])

    def test_http_error_does_not_expose_provider_body_or_url(self):
        error = HTTPError("https://example.test/" + KEY, 401, KEY, {}, io.BytesIO(KEY.encode()))
        with self.assertRaises(ProviderError) as caught:
            ProviderTransport(cfg(), opener=Opener(error=error))(PAYLOAD)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIn("401", str(caught.exception))

    def test_structured_http_errors_preserve_safe_provider_details(self):
        cases = [
            ("gemini", {"message": "Model is overloaded.", "status": "UNAVAILABLE", "code": 503},
             ("Model is overloaded.", "status=UNAVAILABLE", "code=503")),
            ("openai", {"message": "Please check API quota.", "type": "insufficient_quota", "code": "quota_exceeded"},
             ("Please check API quota.", "type=insufficient_quota", "code=quota_exceeded")),
            ("anthropic", {"message": "Overloaded", "type": "overloaded_error"},
             ("Overloaded", "type=overloaded_error")),
        ]
        for provider, fields, expected in cases:
            with self.subTest(provider=provider):
                raw = json.dumps({"error": fields, "ignored": KEY}).encode()
                message = self.http_failure(raw, provider=provider)
                for text in expected:
                    self.assertIn(text, message)
                self.assertIn("temporarily unavailable", message)
                self.assertIn("another model available in your API account", message)

    def test_http_error_redacts_json_decoded_keys_and_ignores_urls(self):
        encoded_key = "".join("\\u%04x" % ord(c) for c in KEY)
        raw = ('{"error":{"message":"Unavailable ' + encoded_key +
               ' https://private-link.test/?key=' + encoded_key +
               '","status":"' + encoded_key + '","type":"' + encoded_key +
               '","code":"' + encoded_key + '","url":"https://ignored-field.test/' +
               encoded_key + '"},"headers":{"Authorization":"' + encoded_key + '"}}').encode()
        message = self.http_failure(raw)
        self.assertIn("Unavailable [redacted]", message)
        self.assertIn("[URL omitted]", message)
        self.assertIn("status=[redacted]", message)
        self.assertIn("type=[redacted]", message)
        self.assertIn("code=[redacted]", message)
        for hidden in ("private-link.test", "ignored-field.test", "Authorization", encoded_key):
            self.assertNotIn(hidden, message)

    def test_http_error_redacts_before_display_truncation(self):
        for fields in ({"message": "x" * 500 + KEY + "y" * 100},
                       {"type": "x" * 75 + KEY + "y" * 100}):
            with self.subTest(field=next(iter(fields))):
                message = self.http_failure(json.dumps({"error": fields}).encode())
                self.assertNotIn(KEY[:5], message)
                detail = message.split("Provider details: ", 1)[1]
                self.assertLessEqual(len(detail), 515)
        message = self.http_failure(json.dumps({"error": {"message": "x" * 500 + KEY + "y" * 100}}).encode())
        self.assertIn("[redacted]", message)
        self.assertTrue(message.endswith("..."))

    def test_http_error_ignores_non_json_html_oversize_and_invalid_fields(self):
        cases = [
            None, b"", b"not JSON", b"\xff", b"null", b"[]", b'{"error":null}',
            ("<html>" + KEY + "</html>").encode(),
            json.dumps({"error": {"message": "<html>" + KEY + "</html>"}}).encode(),
            json.dumps({"error": {"message": None, "status": [], "type": {}, "code": True}}).encode(),
            json.dumps({"error": {"message": "x" * 16_384 + KEY}}).encode(),
            ("[" * 2000 + "0" + "]" * 2000).encode(),
        ]
        for raw in cases:
            with self.subTest(raw_length=None if raw is None else len(raw)):
                message = self.http_failure(raw)
                self.assertNotIn("Provider details:", message)
                self.assertNotIn("<html>", message)

    def test_http_error_body_read_failure_still_closes_and_keeps_status(self):
        message = self.http_failure(b"", read_error=OSError(KEY), code=401)
        self.assertIn("HTTP 401", message)
        self.assertIn("Check your API key", message)
        self.assertNotIn("Provider details:", message)

    def test_incomplete_http_error_body_keeps_status_and_honors_long_retry_after(self):
        with patch("providers.time.sleep") as sleep:
            message = self.http_failure(b"", read_error=IncompleteRead(KEY.encode(), 100), code=503)
        sleep.assert_not_called()
        self.assertIn("Google Gemini returned HTTP 503", message)
        self.assertIn("temporarily unavailable", message)
        self.assertNotIn("Provider details:", message)

    def test_http_error_normalizes_control_characters(self):
        raw = json.dumps({"error": {"message": "Too\nmany\trequests\x00now", "status": " UNAVAILABLE "}}).encode()
        message = self.http_failure(raw)
        self.assertIn("Too many requests now", message)
        self.assertNotIn("\n", message)
        self.assertNotIn("\x00", message)

    def test_timeout_advice_is_specific_and_does_not_retry(self):
        for error in (TimeoutError(KEY), URLError(TimeoutError(KEY))):
            with self.subTest(error=type(error).__name__):
                opener = Opener(error=error)
                with self.assertRaises(ProviderError) as caught:
                    ProviderTransport(cfg(), opener=opener)(PAYLOAD)
                self.assertIn("timed out", str(caught.exception))
                self.assertNotIn(KEY, str(caught.exception))
                self.assertEqual(len(opener.calls), 1)

    def test_confirmed_dropped_connections_retry_same_request_once(self):
        windows_error = OSError(KEY)
        windows_error.winerror = 10054
        errors = [ConnectionResetError(errno.ECONNRESET, KEY), ConnectionAbortedError(KEY),
                  BrokenPipeError(KEY), RemoteDisconnected(KEY), IncompleteRead(KEY.encode(), 100),
                  ssl.SSLEOFError(ssl.SSL_ERROR_EOF, KEY), URLError(ConnectionResetError(10054, KEY)),
                  URLError(OSError(10053, KEY)), URLError(windows_error)]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                opener = SequenceOpener(error, completion())
                with patch("providers.time.sleep") as sleep:
                    result = ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 30)
                self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})
                sleep.assert_called_once_with(0.5)
                self.assertEqual(len(opener.calls), 2)
                first, second = [entry[0] for entry in opener.calls]
                self.assertIs(first, second)
                self.assertEqual(json.loads(second.data)["model"], "test-model")
                self.assertEqual(second.full_url, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
                self.assertTrue(all(response.closed for response in opener.responses))

    def test_dropped_connection_retry_stops_after_two_attempts(self):
        opener = SequenceOpener(ConnectionResetError(KEY), URLError(ConnectionAbortedError(KEY)), completion())
        with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError) as caught:
            ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD)
        self.assertEqual(len(opener.calls), 2)
        sleep.assert_called_once_with(0.5)
        self.assertEqual(caught.exception.category, "connection_reset")
        self.assertEqual(caught.exception.provider, "gemini")
        self.assertEqual(caught.exception.error_component, "model_provider")
        self.assertIn("Google Gemini", str(caught.exception))
        self.assertIn("after one retry", str(caught.exception))
        self.assertNotIn(KEY, repr(caught.exception))
        self.assertNotIn("local", str(caught.exception).lower())

    def test_incomplete_read_closes_each_response_and_redacts_after_retry(self):
        picture = screenshot()
        broken = ErrorBody(read_error=IncompleteRead((KEY + picture["data_base64"]).encode(), 100))
        content = json.dumps({"reply": picture["data_base64"], "key": KEY})
        opener = SequenceOpener(broken, completion(content))
        with patch("providers.time.sleep"):
            result = ProviderTransport(cfg("gemini"), opener=opener)(image_payload(picture))
        self.assertTrue(broken.closed)
        self.assertTrue(all(response.closed for response in opener.responses))
        self.assertEqual(json.loads(result["message"]["content"]), {"reply": "[redacted]", "key": "[redacted]"})

    def test_retry_uses_remaining_original_timeout_budget(self):
        opener = SequenceOpener(ConnectionResetError(KEY), completion())
        with patch("providers.time.monotonic", side_effect=[100.0, 100.0, 102.0, 102.5]), patch("providers.time.sleep") as sleep:
            ProviderTransport(cfg(), opener=opener)(PAYLOAD, 10)
        self.assertEqual([timeout for _, timeout in opener.calls], [10.0, 7.5])
        sleep.assert_called_once_with(0.5)

    def test_no_retry_when_original_timeout_budget_cannot_fit_backoff(self):
        opener = SequenceOpener(ConnectionResetError(KEY), completion())
        with patch("providers.time.monotonic", side_effect=[100.0, 100.0, 109.8]), patch("providers.time.sleep") as sleep:
            with self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg(), opener=opener)(PAYLOAD, 10)
        self.assertEqual(len(opener.calls), 1)
        sleep.assert_not_called()
        self.assertEqual(caught.exception.category, "connection_reset")

    def test_expired_budget_does_not_start_second_request(self):
        opener = SequenceOpener(ConnectionResetError(KEY), completion())
        with patch("providers.time.monotonic", side_effect=[100.0, 100.0, 101.0, 111.0]), patch("providers.time.sleep"):
            with self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg(), opener=opener)(PAYLOAD, 10)
        self.assertEqual(len(opener.calls), 1)
        self.assertEqual(caught.exception.category, "timeout")
        self.assertNotIn("failed again", str(caught.exception))

    def test_permanent_or_unknown_network_failures_never_retry(self):
        cases = [(ssl.SSLCertVerificationError(1, KEY), "tls_certificate"),
                 (URLError(ssl.SSLCertVerificationError(1, KEY)), "tls_certificate"),
                 (ssl.SSLError(ssl.SSL_ERROR_SSL, KEY), "tls"),
                 (socket.gaierror(socket.EAI_NONAME, KEY), "dns"),
                 (URLError(socket.gaierror(socket.EAI_AGAIN, KEY)), "dns"),
                 (TimeoutError(KEY), "timeout"), (URLError(OSError(10060, KEY)), "timeout"),
                 (ConnectionRefusedError(errno.ECONNREFUSED, KEY), "connection_refused"),
                 (PermissionError(errno.EACCES, KEY), "network"), (OSError(KEY), "network"),
                 (URLError(KEY + " connection reset"), "network")]
        for error, category in cases:
            with self.subTest(error=type(error).__name__, category=category):
                opener = SequenceOpener(error, completion())
                with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError) as caught:
                    ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD)
                self.assertEqual(len(opener.calls), 1)
                sleep.assert_not_called()
                self.assertEqual(caught.exception.category, category)
                self.assertEqual(caught.exception.provider, "gemini")
                self.assertIn("Google Gemini", str(caught.exception))
                self.assertNotIn(KEY, repr(caught.exception))
                self.assertNotIn("local", str(caught.exception).lower())

    def test_503_retries_same_request_within_original_timeout(self):
        bodies = [ErrorBody(b'{}'), ErrorBody(b'{}')]
        errors = [HTTPError("https://example.test", 503, "Unavailable", {}, body) for body in bodies]
        opener = SequenceOpener(*errors, completion())
        now = [100.0]
        waits = []

        def advance(seconds):
            self.assertTrue(bodies[len(waits)].closed, "Close the HTTP response before sleeping")
            waits.append(seconds)
            now[0] += seconds

        with patch("providers.time.monotonic", side_effect=lambda: now[0]), patch("providers.time.sleep", side_effect=advance):
            result = ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 30)
        self.assertEqual(json.loads(result["message"]["content"]), {"status": "ok"})
        self.assertEqual(len(opener.calls), 3)
        self.assertEqual(len(waits), 2)
        self.assertTrue(1 <= waits[0] <= 1.25)
        self.assertTrue(2 <= waits[1] <= 2.25)
        for request, _ in opener.calls:
            self.assertIs(request, opener.calls[0][0])
        self.assertAlmostEqual(opener.calls[1][1], 30 - waits[0])
        self.assertAlmostEqual(opener.calls[2][1], 30 - sum(waits))
        self.assertTrue(all(response.closed for response in opener.responses))

    def test_persistent_503_exhausts_three_attempts_and_redacts_reflected_image_and_key(self):
        picture = screenshot(name="chart.png")
        leaked = f"{KEY} {picture['name']} {picture['data_base64']}"
        bodies = [ErrorBody(json.dumps({"error": {"message": leaked}}).encode()) for _ in range(3)]
        opener = SequenceOpener(*(HTTPError("https://example.test/" + KEY, 503, KEY, {}, body) for body in bodies))
        with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError) as caught:
            ProviderTransport(cfg("gemini"), opener=opener)(image_payload(picture, text="Describe the chart."))
        self.assertEqual(len(opener.calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertTrue(all(body.closed for body in bodies))
        self.assertEqual(caught.exception.category, "http")
        self.assertEqual(caught.exception.provider, "gemini")
        self.assertIn("Google Gemini returned HTTP 503", str(caught.exception))
        self.assertIn("after 2 retries", str(caught.exception))
        for secret in (KEY, picture["data_base64"], picture["name"]):
            self.assertNotIn(secret, str(caught.exception))

    def test_503_retry_after_seconds_date_and_malformed(self):
        wall_clock = 1_800_000_000
        for header, minimum, maximum in [("6", 6, 6.25), (formatdate(wall_clock + 6, usegmt=True), 6, 6.25),
                                         ("not a date", 1, 1.25), ("0", 1, 1.25)]:
            with self.subTest(header=header):
                error = HTTPError("https://example.test", 503, "", {"Retry-After": header}, ErrorBody(b'{}'))
                opener = SequenceOpener(error, completion())
                with patch("providers.time.time", return_value=wall_clock), patch("providers.time.sleep") as sleep:
                    ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 30)
                self.assertEqual(len(opener.calls), 2)
                sleep.assert_called_once()
                self.assertTrue(minimum <= sleep.call_args.args[0] <= maximum)

    def test_503_long_retry_after_and_insufficient_deadline_return_http_status(self):
        for retry_after, budget in [("16", 120), ("5", 4)]:
            with self.subTest(retry_after=retry_after, budget=budget):
                reason = b'{"error":{"message":"Busy, try later"}}'
                body = ErrorBody(reason)
                error = HTTPError("https://example.test", 503, "", {"Retry-After": retry_after}, body)
                opener = SequenceOpener(error, completion())
                with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError) as caught:
                    ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, budget)
                sleep.assert_not_called()
                self.assertEqual(len(opener.calls), 1)
                self.assertTrue(body.closed)
                self.assertIn("Google Gemini returned HTTP 503", str(caught.exception))
                self.assertIn("Busy, try later", str(caught.exception))

    def test_deadline_expiring_during_503_backoff_preserves_last_status(self):
        error = HTTPError("https://example.test", 503, "", {}, ErrorBody(b'{}'))
        opener = SequenceOpener(error, completion())
        now = [100.0]
        def oversleep(_):
            now[0] += 11
        with patch("providers.time.monotonic", side_effect=lambda: now[0]), patch("providers.time.sleep", side_effect=oversleep):
            with self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 10)
        self.assertEqual(len(opener.calls), 1)
        self.assertIn("Google Gemini returned HTTP 503", str(caught.exception))
        self.assertNotIn("after one retry", str(caught.exception))

    def test_503_and_disconnect_retries_share_attempt_limit(self):
        def unavailable():
            return HTTPError("https://example.test", 503, "", {}, ErrorBody(b'{}'))
        for outcomes in ((ConnectionResetError(KEY), unavailable(), unavailable()),
                         (unavailable(), ConnectionResetError(KEY), ConnectionResetError(KEY))):
            opener = SequenceOpener(*outcomes, completion())
            with self.subTest(last=type(outcomes[-1]).__name__), patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError):
                ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD, 30)
            self.assertEqual(len(opener.calls), 3)
            self.assertEqual(sleep.call_count, 2)

    def test_other_http_and_malformed_responses_never_retry(self):
        for status in (400, 401, 403, 404, 429, 500, 502, 504):
            with self.subTest(status=status):
                body = ErrorBody(b'{}')
                error = HTTPError("https://example.test/" + KEY, status, KEY, {}, body)
                opener = SequenceOpener(error, completion())
                with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError) as caught:
                    ProviderTransport(cfg("gemini"), opener=opener)(PAYLOAD)
                self.assertEqual(len(opener.calls), 1)
                self.assertTrue(body.closed)
                sleep.assert_not_called()
                self.assertEqual(caught.exception.category, "http")
                self.assertIn("Google Gemini returned HTTP", str(caught.exception))
        for response in (b"not JSON", b"\xff", [], completion(finish_reason="length")):
            with self.subTest(response_type=type(response).__name__):
                opener = SequenceOpener(response, completion())
                with patch("providers.time.sleep") as sleep, self.assertRaises(ProviderError):
                    ProviderTransport(cfg(), opener=opener)(PAYLOAD)
                self.assertEqual(len(opener.calls), 1)
                self.assertTrue(all(response.closed for response in opener.responses))
                sleep.assert_not_called()

    def test_local_language_model_server_advice_only_for_loopback(self):
        cases = [(cfg("ollama", api_key=""), True), (cfg("lmstudio", api_key=""), True),
                 (cfg("compatible", base_url="http://127.0.0.1:8000/v1"), True),
                 (cfg("compatible", base_url="http://[::1]:8000/v1"), True),
                 (cfg("compatible"), False),
                 (cfg("ollama", base_url="https://remote.test"), False),
                 (cfg("openai"), False), (cfg("anthropic"), False), (cfg("gemini"), False)]
        for config, local in cases:
            with self.subTest(provider=config.provider, local=local):
                with self.assertRaises(ProviderError) as caught:
                    ProviderTransport(config, opener=Opener(error=OSError(KEY)))(PAYLOAD)
                self.assertEqual("local language-model server" in str(caught.exception), local)
                self.assertNotIn("CT2", str(caught.exception))
                self.assertNotIn("remote.test", str(caught.exception))

    def test_connection_errors_are_sanitized(self):
        for error in (URLError(KEY), TimeoutError(KEY), OSError(KEY)):
            with self.subTest(error=type(error).__name__), self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg(), opener=Opener(error=error))(PAYLOAD)
            self.assertNotIn(KEY, str(caught.exception))

    def test_refusal_truncation_empty_and_malformed_rejected(self):
        cases = [completion(finish_reason="length"), completion(refusal=KEY), completion(finish_reason="content_filter"),
                 completion(content=None), {"error": {"message": KEY}}, {"choices": []}, []]
        for response in cases:
            with self.subTest(response=response), self.assertRaises(ProviderError) as caught:
                ProviderTransport(cfg(), opener=Opener(response))(PAYLOAD)
            self.assertNotIn(KEY, str(caught.exception))

    def test_response_byte_limit_and_invalid_json(self):
        for raw in (b"x" * 2_000_001, b"not json", b"\xff"):
            with self.subTest(size=len(raw)), self.assertRaises(ProviderError):
                ProviderTransport(cfg(), opener=Opener(raw=raw))(PAYLOAD)

    def test_anthropic_wrong_tool_rejected(self):
        response = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "run_shell", "input": {}}]}
        with self.assertRaises(ProviderError):
            ProviderTransport(cfg("anthropic"), opener=Opener(response))(PAYLOAD)

    def test_test_connection_validates_json(self):
        with patch("providers.ProviderTransport", return_value=lambda payload, timeout: {"message": {"content": '{"status":"ok"}'}}):
            result = test_connection(cfg())
            self.assertTrue(result["ok"])
            self.assertNotIn(KEY, json.dumps(result))
        with patch("providers.ProviderTransport", return_value=lambda payload, timeout: {"message": {"content": "hello"}}):
            with self.assertRaises(ProviderError):
                test_connection(cfg())

    def test_existing_conversation_validates_provider_response(self):
        content = json.dumps({"action": "chat", "reply": "Hello!", "protein": "", "host_query": ""})
        transport = ProviderTransport(cfg(), opener=Opener(completion(content)))
        conversation = ConversationModel(model="test-model", transport=transport)
        decision = conversation.respond([{"role": "user", "text": "Hi"}], {})
        self.assertEqual(decision["reply"], "Hello!")
        self.assertNotIn(KEY, json.dumps(conversation.events))

    def test_redirect_is_not_followed(self):
        transport = ProviderTransport(cfg())
        handler = next(h for h in transport.opener.handlers if isinstance(h, _NoRedirect))
        request = Request("https://api.openai.com/v1/chat/completions", data=b"{}", headers={"Authorization": "Bearer " + KEY})
        for code in (301, 302, 303, 307, 308):
            with self.assertRaises(ProviderError):
                handler.http_error_302(request, io.BytesIO(), code, "Redirect", {"location": "https://unrelated.test/secret-target"})

    def test_ct2_availability_reaches_model_context(self):
        opener = Opener(completion(json.dumps({"action": "chat", "reply": "Please install CT2 in Settings.", "protein": "", "host_query": ""})))
        conversation = ConversationModel(model="test-model", transport=ProviderTransport(cfg(), opener=opener))
        conversation.respond([{"role": "user", "text": "How can I generate DNA?"}], {"ct2_available": False, "capabilities": ["chat"]})
        request = json.loads(opener.calls[0][0].data)
        self.assertIn('"ct2_available":false', json.dumps(request["messages"], ensure_ascii=False).replace('\\"', '"'))


if __name__ == "__main__":
    unittest.main()
