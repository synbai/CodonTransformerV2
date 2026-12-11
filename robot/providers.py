"""User-owned model connections for CodonTransformer Robot, using only Python's standard library.

API keys live in ProviderConfig objects held in memory. public() is the only
representation intended for UI responses or provenance. The callable transport
adapts the existing CT2 conversation and repair protocol without changing the
validators which decide whether a model action is allowed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
import errno
from http.client import IncompleteRead, RemoteDisconnected
import ipaddress
import json
import math
import random
import re
import socket
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from images import normalize_attachments


class ProviderError(RuntimeError):
    """A safe, user-facing provider failure, without credentials or raw bodies."""

    error_component = "model_provider"

    def __init__(self, message, *, category=None, provider=None):
        super().__init__(message)
        self.category = category
        self.provider = provider


_CATALOG = (
    {"id": "openai", "label": "OpenAI", "base_url": "https://api.openai.com/v1",
     "requires_key": True, "key_url": "https://platform.openai.com/api-keys",
     "default_model": "", "structured_output": "json_schema"},
    {"id": "gemini", "label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
     "requires_key": True, "key_url": "https://aistudio.google.com/apikey",
     "default_model": "gemini-3.5-flash-lite", "structured_output": "json_schema"},
    {"id": "anthropic", "label": "Anthropic Claude", "base_url": "https://api.anthropic.com/v1",
     "requires_key": True, "key_url": "https://console.anthropic.com/settings/keys",
     "default_model": "", "structured_output": "json_schema"},
    {"id": "mistral", "label": "Mistral", "base_url": "https://api.mistral.ai/openai/v1",
     "requires_key": True, "key_url": "https://console.mistral.ai/api-keys",
     "default_model": "mistral-small-latest", "structured_output": "json_object"},
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com",
     "requires_key": True, "key_url": "https://platform.deepseek.com/api_keys",
     "default_model": "deepseek-flash", "structured_output": "json_object"},
    {"id": "kimi", "label": "Kimi (Moonshot AI)", "base_url": "https://api.moonshot.ai/v1",
     "requires_key": True, "key_url": "https://platform.kimi.ai/console/api-keys",
     "default_model": "kimi-k3.1-pro", "structured_output": "json_object"},
    {"id": "qwen", "label": "Qwen (Alibaba Cloud Singapore)", "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
     "requires_key": True, "key_url": "https://www.alibabacloud.com/help/en/model-studio/get-api-key",
     "default_model": "qwen3-vl-plus", "structured_output": "json_object"},
    {"id": "lmstudio", "label": "Local LM Studio (Bionic)", "base_url": "http://127.0.0.1:1234/v1", "editable_base_url": True,
     "requires_key": False, "key_url": "", "default_model": "", "structured_output": "json_schema"},
    {"id": "compatible", "label": "OpenAI-compatible API", "base_url": "", "editable_base_url": True,
     "requires_key": False, "key_url": "", "default_model": "", "structured_output": "json_object"},
    {"id": "ollama", "label": "Local Ollama", "base_url": "http://127.0.0.1:11434", "editable_base_url": True,
     "requires_key": False, "key_url": "https://ollama.com/", "default_model": "", "structured_output": "json_schema"},
)
_PROVIDERS = {item["id"]: item for item in _CATALOG}
_MODES = {"json_schema", "json_object", "text"}
_ERROR_BODY_LIMIT = 16_384
_ERROR_DETAIL_LIMIT = 512
_CONNECTION_RETRY_DELAY = 0.5
_MAX_ATTEMPTS = 3
_MAX_RETRY_WAIT = 15.0


def provider_catalog():
    return [dict(item) for item in _CATALOG]


def _base_url(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise ValueError("Enter the provider's API base URL.")
    value = value.strip().rstrip("/")
    if any(ord(c) < 33 or ord(c) == 127 for c in value) or "\\" in value:
        raise ValueError("The API base URL contains invalid characters.")
    try:
        parts = urlsplit(value)
        hostname, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("The API base URL is invalid.") from None
    if not hostname or parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("Use a base URL without a username, password, query string or fragment.")
    if parts.scheme not in {"http", "https"} or (port is not None and not 1 <= port <= 65535):
        raise ValueError("Use an HTTPS API base URL, or HTTP for a local model.")
    try:
        local = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        local = hostname.lower() == "localhost"
    if parts.scheme == "http" and not local:
        raise ValueError("Remote model endpoints require HTTPS. HTTP is allowed only on localhost.")
    if re.search(r"/(?:chat/completions|messages|api/chat)$", parts.path):
        raise ValueError("Enter the API base URL, without /chat/completions, /messages or /api/chat.")
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    model: str
    base_url: str
    structured_output: str = "json_schema"
    api_key: str = field(default="", repr=False, compare=False)
    max_output_tokens: int = 4096

    @staticmethod
    def resolve_base_url(provider, requested_url):
        if not isinstance(provider, str) or provider not in _PROVIDERS:
            raise ValueError("Choose a supported model provider.")
        meta = _PROVIDERS[provider]
        if requested_url is None:
            requested_url = ""
        if not isinstance(requested_url, str):
            raise ValueError("The API base URL must be text.")
        base = _base_url(requested_url or meta["base_url"])
        if not meta.get("editable_base_url") and base != meta["base_url"]:
            raise ValueError("This provider uses its official API address. Choose OpenAI-compatible API for a custom address.")
        return base

    @classmethod
    def from_payload(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("Send a model connection object.")
        provider = payload.get("provider", "openai")
        base = cls.resolve_base_url(provider, payload.get("base_url"))
        meta = _PROVIDERS[provider]
        model = payload.get("model", "")
        if not isinstance(model, str) or not model.strip() or len(model) > 200 or any(ord(c) < 32 for c in model):
            raise ValueError("Enter a model ID available in your provider account.")
        model = model.strip()
        key = payload.get("api_key", "")
        if not isinstance(key, str) or len(key) > 4096 or any(ord(c) < 32 or ord(c) > 126 for c in key):
            raise ValueError("The API key is invalid.")
        key = key.strip()
        if meta["requires_key"] and not key:
            raise ValueError("Enter your API key for this provider.")
        mode = payload.get("structured_output", meta["structured_output"])
        if not isinstance(mode, str) or mode not in _MODES:
            raise ValueError("Choose JSON schema, JSON object or prompted JSON mode.")
        maximum = payload.get("max_output_tokens", 4096)
        if type(maximum) is not int or not 256 <= maximum <= 16384:
            raise ValueError("The output token limit must be an integer from 256 to 16384.")
        if key and (key in model or key in base):
            raise ValueError("Enter the API key only in the API-key field.")
        return cls(provider, model, base, mode, key, maximum)

    def public(self):
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url,
                "structured_output": self.structured_output, "configured": True,
                "max_output_tokens": self.max_output_tokens}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError("The model endpoint redirected the request. Check the API base URL; no credentials were forwarded.")


def _redact(value, secret):
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, dict):
        return {_redact(k, secret): _redact(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, secret) for v in value]
    return value


def _json_text(content, secret):
    if not isinstance(content, str) or not content.strip():
        raise ProviderError("The model returned no text. Choose a text model that supports JSON responses.")
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced.group(1).strip()
    # Redact decoded JSON too, so escaped versions of the key cannot reach logs.
    try:
        decoded = json.loads(content)
    except (ValueError, TypeError):
        return _redact(content, secret)
    return json.dumps(_redact(decoded, secret), ensure_ascii=False, allow_nan=False)


def _http_error_detail(error, secret):
    """Read only bounded JSON error fields; never expose raw bodies or headers."""
    try:
        raw = error.read(_ERROR_BODY_LIMIT + 1)
        if not isinstance(raw, bytes) or not raw or len(raw) > _ERROR_BODY_LIMIT:
            return ""
        data = json.loads(raw.decode("utf-8"))
        fields = data.get("error") if isinstance(data, dict) else None
        if not isinstance(fields, dict):
            return ""
        details = []
        for name in ("message", "status", "type", "code"):
            value = fields.get(name)
            if name == "code" and type(value) is int:
                value = str(value)
            if not isinstance(value, str):
                continue
            # Decode JSON first, then redact the complete value before any
            # truncation, including when a key straddles the display limit.
            value = _redact(value, secret)
            if "<" in value or ">" in value:
                continue
            value = re.sub(r"(?:\b[a-z][a-z0-9+.-]*://|(?<!\w)//|\bwww\.)\S+",
                           "[URL omitted]", value, flags=re.IGNORECASE)
            value = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", value).split())
            if not value:
                continue
            if name != "message":
                value = name + "=" + value[:80]
            details.append(value)
        detail = "; ".join(details)
        if len(detail) > _ERROR_DETAIL_LIMIT:
            detail = detail[:_ERROR_DETAIL_LIMIT] + "..."
        return detail
    except (OSError, IncompleteRead, ValueError, TypeError, UnicodeError, RecursionError, AttributeError, KeyError):
        return ""
    finally:
        try:
            error.close()
        except (OSError, ValueError, KeyError):
            pass


def _network_category(error):
    """Classify exception types/numeric codes without reading private messages."""
    seen = set()
    while isinstance(error, URLError) and id(error) not in seen:
        seen.add(id(error))
        error = error.reason
    codes = [value for value in (getattr(error, "errno", None), getattr(error, "winerror", None),
                                 error if type(error) is int else None) if type(value) is int]
    if isinstance(error, ssl.SSLCertVerificationError):
        return "tls_certificate", False
    if isinstance(error, socket.gaierror):
        return "dns", False
    if isinstance(error, TimeoutError) or any(code in {errno.ETIMEDOUT, 10060} for code in codes):
        return "timeout", False
    if isinstance(error, ssl.SSLEOFError):
        return "tls_eof", True
    if isinstance(error, IncompleteRead):
        return "incomplete_response", True
    reset_codes = {errno.ECONNRESET, errno.ECONNABORTED, errno.EPIPE, 10052, 10053, 10054}
    if hasattr(errno, "ENETRESET"):
        reset_codes.add(errno.ENETRESET)
    if isinstance(error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, RemoteDisconnected)) or any(code in reset_codes for code in codes):
        return "connection_reset", True
    if isinstance(error, ssl.SSLError):
        return "tls", False
    if isinstance(error, ConnectionRefusedError) or any(code in {errno.ECONNREFUSED, 10061} for code in codes):
        return "connection_refused", False
    return "network", False


def _local_provider(config):
    hostname = urlsplit(config.base_url).hostname
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return hostname == "localhost"


def _provider_name(config):
    if config.provider == "compatible":
        return "Your local language-model API" if _local_provider(config) else "Your configured model API"
    if config.provider == "ollama":
        return "Ollama"
    return _PROVIDERS[config.provider]["label"]


def _retry_suffix(attempt):
    if attempt == 1:
        return ""
    return " after one retry" if attempt == 2 else f" after {attempt - 1} retries"


def _unavailable_delay(retry_after, attempt):
    """Honor an HTTP delay or date as a minimum. The caller enforces the wait limit."""
    backoff = 2 ** (attempt - 1) + random.uniform(0, 0.25)
    if not isinstance(retry_after, str):
        return backoff
    value = retry_after.strip()
    if re.fullmatch(r"[0-9]+", value):
        digits = value.lstrip("0") or "0"
        if len(digits) > 2:
            return math.inf
        return max(backoff, int(digits))
    if len(value) > 128:
        return backoff
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(backoff, when.timestamp() - time.time())
    except (ValueError, OverflowError, OSError, TypeError):
        return backoff


def _network_error(config, category, attempts=1):
    summaries = {
        "dns": "its API address could not be resolved (DNS failure).",
        "tls_certificate": "the secure connection's certificate could not be verified.",
        "tls": "the secure TLS connection failed.",
        "tls_eof": "the secure TLS connection closed unexpectedly.",
        "connection_reset": "the connection was interrupted before a complete response arrived.",
        "incomplete_response": "the connection closed before the full response arrived.",
        "timeout": "the request timed out before a complete response arrived.",
        "connection_refused": "the connection was refused.",
        "network": "the request could not reach the provider.",
    }
    message = _provider_name(config) + " connection failed: " + summaries[category]
    if attempts > 1:
        message += " The same request failed again" + _retry_suffix(attempts) + "."
    if _local_provider(config):
        message += " Check that your local language-model server is running and that its API address is correct."
    elif category == "tls_certificate":
        message += " Check this computer's certificate trust and the provider connection."
    else:
        message += " Check your internet connection and the provider's service status."
    return ProviderError(message, category=category, provider=config.provider)


def _kimi_user_turn(turns):
    """Use visible Robot history as context for a fresh Kimi request.

    Robot's assistant messages are its own rendered replies. They cannot be
    replayed as native Kimi assistant messages, which need the original metadata.
    """
    if len(turns) <= 1:
        return turns
    parts = []
    for index, turn in enumerate(turns):
        label = "Current request" if index == len(turns) - 1 else "Earlier " + turn["role"] + " message"
        content = turn["content"]
        if isinstance(content, str):
            parts.append({"type": "text", "text": label + ":\n" + content})
        else:
            parts.append({"type": "text", "text": label + ":"})
            parts.extend(content)
    if all(part["type"] == "text" for part in parts):
        return [{"role": "user", "content": "\n\n".join(part["text"] for part in parts)}]
    return [{"role": "user", "content": parts}]


class ProviderTransport:
    def __init__(self, config, *, opener=None):
        if not isinstance(config, ProviderConfig):
            raise TypeError("A validated ProviderConfig is required.")
        self.config = config
        self.opener = opener or build_opener(ProxyHandler({}), _NoRedirect())

    def __repr__(self):
        return f"ProviderTransport(provider={self.config.provider!r}, model={self.config.model!r})"

    def _request_spec(self, payload):
        cfg = self.config
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ProviderError("The model request is invalid.")
        messages = []
        request_attachments = []
        for item in payload["messages"]:
            if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"} or not isinstance(item.get("content"), str):
                raise ProviderError("The model request contains an invalid message.")
            try:
                attachments = normalize_attachments(item.get("attachments"))
            except ValueError:
                raise ProviderError("The image attachments are invalid. Use PNG, JPEG or WebP files within the upload limits.") from None
            message = {"role": item["role"], "content": item["content"]}
            if attachments:
                if item["role"] != "user":
                    raise ProviderError("Image attachments are allowed only on user messages.")
                request_attachments.extend(attachments)
                if cfg.provider == "ollama":
                    message["images"] = [attachment["data_base64"] for attachment in attachments]
                elif cfg.provider == "anthropic":
                    message["content"] = [
                        {"type": "image", "source": {"type": "base64", "media_type": attachment["mime_type"],
                                                      "data": attachment["data_base64"]}}
                        for attachment in attachments
                    ]
                    if item["content"]:
                        message["content"].append({"type": "text", "text": item["content"]})
                else:
                    message["content"] = [{"type": "text", "text": item["content"]}] if item["content"] else []
                    message["content"].extend(
                        {"type": "image_url", "image_url": {"url": "data:" + attachment["mime_type"] +
                                                           ";base64," + attachment["data_base64"]}}
                        for attachment in attachments
                    )
            messages.append(message)
        # Also apply the shared count/size limits to the complete request,
        # rather than permitting every historical turn its own image budget.
        if request_attachments:
            try:
                normalize_attachments(request_attachments)
            except ValueError:
                raise ProviderError("The image attachments exceed the upload limits for one request.") from None
        schema = payload.get("format")
        schema = schema if isinstance(schema, dict) else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        # Explicit JSON instructions make the text/JSON-object compatibility modes useful.
        if schema:
            messages.insert(0, {"role": "system", "content": "Return only a JSON object matching this schema. Do not include markdown: " + json.dumps(schema, separators=(",", ":"))})
        if cfg.provider == "ollama":
            body = {"model": cfg.model, "messages": messages, "stream": False,
                    "options": {"num_predict": cfg.max_output_tokens}, "keep_alive": "5m"}
            if cfg.structured_output == "json_schema" and schema:
                body["format"] = schema
            elif cfg.structured_output == "json_object":
                body["format"] = "json"
            if cfg.api_key:
                headers["Authorization"] = "Bearer " + cfg.api_key
            return cfg.base_url + "/api/chat", body, headers
        if cfg.provider == "anthropic":
            body = {"model": cfg.model, "max_tokens": cfg.max_output_tokens,
                    "messages": [m for m in messages if m["role"] != "system"]}
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            if system:
                body["system"] = system
            if cfg.structured_output == "json_schema" and schema:
                body["tools"] = [{"name": "ct2_response", "description": "Return the requested CodonTransformer Robot JSON response.", "input_schema": schema}]
                body["tool_choice"] = {"type": "tool", "name": "ct2_response"}
            headers.update({"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01"})
            return cfg.base_url + "/messages", body, headers
        if cfg.provider in {"mistral", "deepseek", "qwen", "lmstudio", "kimi"}:
            # Some chat templates accept a single leading system message.
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            turns = [m for m in messages if m["role"] != "system"]
            if cfg.provider == "kimi":
                turns = _kimi_user_turn(turns)
            messages = ([{"role": "system", "content": system}] if system else []) + turns
        body = {"model": cfg.model, "messages": messages, "stream": False}
        if cfg.provider == "kimi" and cfg.model in {"kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"}:
            body["reasoning_effort"] = "low"
        if cfg.provider == "deepseek" and payload.get("think") is False:
            body["thinking"] = {"type": "disabled"}
        body["max_completion_tokens" if cfg.provider in {"openai", "kimi"} else "max_tokens"] = cfg.max_output_tokens
        if cfg.provider == "openai":
            body["store"] = False
        if cfg.structured_output == "json_schema" and schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "ct2_response", "strict": True, "schema": schema}}
        elif cfg.structured_output == "json_object":
            body["response_format"] = {"type": "json_object"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        return cfg.base_url + "/chat/completions", body, headers

    def __call__(self, payload, timeout=120):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 1800:
            raise ValueError("Choose a finite request timeout of at most 1800 seconds.")
        url, body, headers = self._request_spec(payload)
        image_values = [attachment["data_base64"] for message in payload["messages"]
                        for attachment in (message.get("attachments") or [])]
        request = Request(url, data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"), headers=headers, method="POST")
        deadline = time.monotonic() + timeout
        disconnect_retried = False
        pending_503 = None
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if pending_503 is not None:
                    raise pending_503 from None
                raise _network_error(self.config, "timeout") from None
            pending_503 = None
            try:
                with self.opener.open(request, timeout=remaining) as response:
                    raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise ProviderError("The model response exceeded the size limit.")
                data = json.loads(raw.decode("utf-8"))
                break
            except HTTPError as exc:
                code = exc.code
                retry_after = exc.headers.get("Retry-After") if code == 503 and exc.headers else None
                detail = _http_error_detail(exc, self.config.api_key)
                # A provider may reflect input image data, including partial
                # data, in an error body. Keep status guidance without that body.
                if image_values:
                    detail = ""
                advice = {
                    400: "Check the model ID and output mode. Some models need JSON-object or prompted JSON mode.",
                    401: "Check your API key.", 403: "Check account access, permissions and regional availability.",
                    404: "Check the model ID and API base URL.",
                    429: "Your provider's quota or rate limit was reached. Check API billing or retry later.",
                    503: "The service or selected model is temporarily unavailable. Retry later, or choose another model available in your API account.",
                }.get(code, "The provider could not complete the request. Retry later or check its status.")
                if image_values and code in {400, 404, 413, 415, 422}:
                    advice += " For screenshots, choose a model that supports image input, or remove the attachments and paste the report text. Check the provider's image size limits too."
                if detail:
                    advice += " Provider details: " + detail
                failure = ProviderError(f"{_provider_name(self.config)} returned HTTP {code}{_retry_suffix(attempt)}. {advice}",
                                        category="http", provider=self.config.provider)
                if code == 503 and attempt < _MAX_ATTEMPTS:
                    delay = _unavailable_delay(retry_after, attempt)
                    if delay <= _MAX_RETRY_WAIT and delay < deadline - time.monotonic():
                        pending_503 = failure
                        time.sleep(delay)
                        continue
                raise failure from None
            except (URLError, OSError, RemoteDisconnected, IncompleteRead) as exc:
                category, retryable = _network_category(exc)
                if retryable and not disconnect_retried and attempt < _MAX_ATTEMPTS and deadline - time.monotonic() > _CONNECTION_RETRY_DELAY:
                    disconnect_retried = True
                    time.sleep(_CONNECTION_RETRY_DELAY)
                    continue
                raise _network_error(self.config, category, attempt) from None
            except (ValueError, UnicodeError):
                raise ProviderError(f"{_provider_name(self.config)} returned an unreadable response. Check the API address and model compatibility.",
                                    category="response", provider=self.config.provider) from None
        result = self._normalize(data)
        for value in image_values:
            result = _redact(result, value)
        return result

    def _normalize(self, data):
        if not isinstance(data, dict) or data.get("error"):
            raise ProviderError("The model provider returned an error or invalid response.")
        cfg = self.config
        counts = {}
        if cfg.provider == "ollama":
            if data.get("done") is not True or data.get("done_reason") == "length":
                raise ProviderError("The model response was incomplete. Increase the output token limit or choose another model.")
            content = data.get("message", {}).get("content") if isinstance(data.get("message"), dict) else None
            for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration", "prompt_eval_count", "eval_count"):
                if type(data.get(key)) is int and data[key] >= 0:
                    counts[key] = data[key]
        elif cfg.provider == "anthropic":
            if data.get("stop_reason") not in {"end_turn", "tool_use", "stop_sequence"}:
                raise ProviderError("The model response was refused or incomplete. Increase the output token limit or choose another model.")
            blocks = data.get("content")
            if not isinstance(blocks, list):
                raise ProviderError("The model returned no response content.")
            calls = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            if calls:
                if len(calls) != 1 or calls[0].get("name") != "ct2_response" or not isinstance(calls[0].get("input"), dict):
                    raise ProviderError("The model returned an unsupported tool response.")
                content = json.dumps(_redact(calls[0]["input"], cfg.api_key), ensure_ascii=False)
            else:
                content = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
            usage = data.get("usage", {})
            if isinstance(usage, dict):
                for source, target in (("input_tokens", "prompt_eval_count"), ("output_tokens", "eval_count")):
                    if type(usage.get(source)) is int and usage[source] >= 0:
                        counts[target] = usage[source]
        else:
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ProviderError("The model returned no completion. Choose a compatible text model.")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, dict):
                raise ProviderError("The model returned an invalid completion.")
            if message.get("refusal") or choice.get("finish_reason") == "content_filter":
                raise ProviderError("The model provider declined this request.")
            if choice.get("finish_reason") != "stop":
                raise ProviderError("The model response was incomplete. Increase the output token limit or choose another model.")
            content = message.get("content")
            usage = data.get("usage", {})
            if isinstance(usage, dict):
                for source, target in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")):
                    if type(usage.get(source)) is int and usage[source] >= 0:
                        counts[target] = usage[source]
        return {"done": True, "message": {"role": "assistant", "content": _json_text(content, cfg.api_key)}, **counts}


def test_connection(config):
    """Make one explicit, billable test request; never run automatically on save."""
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"status": {"type": "string", "enum": ["ok"]}}, "required": ["status"]}
    result = ProviderTransport(config)({"messages": [{"role": "user", "content": 'Return the JSON object {"status":"ok"}.'}], "format": schema}, 120)
    try:
        if json.loads(result["message"]["content"]) != {"status": "ok"}:
            raise ValueError()
    except (ValueError, TypeError, KeyError):
        raise ProviderError("The provider responded, but this model/output mode did not return valid test JSON. Try JSON schema or another model.") from None
    return {"ok": True, "message": "Connected. The model returned valid JSON.", **config.public()}
