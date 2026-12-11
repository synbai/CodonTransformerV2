#!/usr/bin/env python3
"""CodonTransformer Robot: a local application with user-supplied model API connections."""
from __future__ import annotations

import argparse
import copy
import errno
from datetime import datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import ProxyHandler, Request, build_opener
import uuid
import zipfile

from conversation import ConversationModel, extract_protein
from engine import Engine, validate_protein
import ct2_core as core
from images import IMAGE_ONLY_PROMPT, MAX_CHAT_BODY_BYTES, attachment_metadata, normalize_attachments
from providers import ProviderConfig, ProviderError, ProviderTransport, provider_catalog, test_connection

VERSION = "0.2.7"
DEFAULT_HOST = {"name": "Escherichia coli str. K-12 substr. MG1655", "id": 7917}
EGFP = "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
ISSUE_NAMES = {"homopolymer": "long runs of one nucleotide", "direct_repeat": "repeated DNA segments",
               "tandem_repeat": "short repeated motifs", "gc_window": "local GC content",
               "gc_global": "overall GC content"}


def now():
    return datetime.now(timezone.utc).isoformat()


def has_report_context(session):
    design = session["design"]
    if not design:
        return False
    design_id = design["id"]
    return session["feedback_design_id"] == design_id or any(
        message.get("reference_design_id") == design_id and message.get("attachments")
        for message in session["messages"])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


class Service:
    """One model worker; browser requests stay responsive during long model calls."""

    def __init__(self, root, engine=None, conversation=None, warmup=False, device="auto"):
        self.root = Path(root).expanduser().resolve()
        self.output_root = self.root / "outputs" / "chat_demo_runs"
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.engine = engine or Engine(self.root, self.output_root, device=device)
        # A supplied model is used only by explicit integration tests. Production
        # connections belong to individual browser sessions and stay in memory.
        self.conversation = conversation
        self.connections = {}
        self.configuring = set()
        self.sessions = {}
        self.lock = threading.RLock()
        self.tasks = queue.Queue()
        self.warming = False
        self.warmup_error = None
        self._health_cache = (0, {})
        self.worker = threading.Thread(target=self._work, name="ct2-model-worker", daemon=True)
        self.worker.start()

    def session(self, session_id=None):
        with self.lock:
            if session_id in self.sessions:
                return session_id
            if len(self.sessions) >= 40:
                idle = [k for k, v in self.sessions.items() if not v["busy"] and k not in self.configuring]
                if idle:
                    self.connections.pop(idle[0], None)
                    del self.sessions[idle[0]]
                else:
                    raise ValueError("All demonstration sessions are busy. Try again shortly.")
            sid = secrets.token_urlsafe(24)
            self.sessions[sid] = {"session_id": sid, "messages": [], "busy": False, "job": None,
                                  "error": None, "host": DEFAULT_HOST.copy(), "design": None,
                                  "designs": [], "protein": "", "pending_refinement": False,
                                  "feedback_text": "", "feedback_design_id": None,
                                  "last_operation": None, "last_successful_generation": None}
            return sid

    def settings(self, sid):
        with self.lock:
            connection = self.connections.get(sid)
            public = connection["config"].public() if connection else {"configured": False}
            public["tested"] = bool(connection and connection["tested"])
        return {"providers": provider_catalog(), "connection": public,
                "ct2": self.engine.health()["ct2"], "asset_root": str(self.root)}

    def configure(self, sid, payload, test=False):
        if not isinstance(payload, dict):
            raise ValueError("Send connection settings as a JSON object.")
        with self.lock:
            if self.sessions[sid]["busy"] or sid in self.configuring:
                raise RuntimeError("Wait for the current operation before changing the connection.")
            values = dict(payload)
            previous = self.connections.get(sid)
            # A blank password field can retain the current key only for the
            # same provider and destination. Never carry it to another endpoint.
            if not values.get("api_key") and previous:
                old = previous["config"]
                if values.get("provider") == old.provider:
                    destination = ProviderConfig.resolve_base_url(old.provider, values.get("base_url"))
                    if destination == old.base_url:
                        values["api_key"] = old.api_key
            config = ProviderConfig.from_payload(values)
            self.configuring.add(sid)
        try:
            if test:
                test_connection(config)
            model = ConversationModel(model=config.model, timeout=120, transport=ProviderTransport(config))
            with self.lock:
                self.connections[sid] = {"config": config, "conversation": model, "tested": test}
            return self.settings(sid)
        finally:
            with self.lock:
                self.configuring.discard(sid)

    def clear_connection(self, sid):
        with self.lock:
            if self.sessions[sid]["busy"] or sid in self.configuring:
                raise RuntimeError("Wait for the current operation before disconnecting.")
            self.connections.pop(sid, None)
        return self.settings(sid)

    def snapshot(self, sid):
        with self.lock:
            data = copy.deepcopy(self.sessions[sid])
        data["has_feedback"] = bool(data.pop("feedback_text", ""))
        data.pop("feedback_design_id", None)
        data.pop("protein", None)
        if data["job"]:
            started = data["job"].pop("_monotonic", time.monotonic())
            data["job"]["elapsed_seconds"] = round(time.monotonic() - started, 1)
        return data

    def _message(self, session, role, text, design_id=None, attachments=None):
        message = {"id": uuid.uuid4().hex, "role": role, "text": str(text), "created_at": now()}
        if design_id:
            message["design_id"] = design_id
        if attachments:
            message["attachments"] = attachment_metadata(attachments)
            if session["design"]:
                message["reference_design_id"] = session["design"]["id"]
        session["messages"].append(message)

    def submit(self, sid, payload, action=None):
        if not isinstance(payload, dict):
            raise ValueError("Send a JSON object.")
        attachments = normalize_attachments(payload.get("attachments"))
        if attachments and action is not None:
            raise ValueError("Send screenshots in a chat message, not with a design action.")
        with self.lock:
            s = self.sessions[sid]
            if s["busy"] or sid in self.configuring:
                raise RuntimeError("This conversation is already working. Let the current step finish.")
            if action == "new_chat":
                s.update(messages=[], design=None, designs=[], protein="", pending_refinement=False,
                         feedback_text="", feedback_design_id=None, error=None, job=None,
                         last_operation=None, last_successful_generation=None)
                return self.snapshot(sid)
            if not self.conversation and sid not in self.connections:
                raise ValueError("Connect a model in Settings before starting the conversation.")
            if action == "example":
                text = "Please use CT2 to design coding DNA for this EGFP protein in the selected expression host.\n\n>EGFP\n" + EGFP
            elif action in ("refine", "review"):
                if not s["design"] or payload.get("design_id") != s["design"]["id"]:
                    raise ValueError("Select the current design before continuing.")
                text = "Please refine this DNA while preserving the protein." if action == "refine" else "Please review the synthesis concerns in this DNA."
            elif action is not None:
                raise ValueError("Unknown action.")
            else:
                text = payload.get("text", "")
                if isinstance(text, str) and not text.strip() and attachments:
                    text = IMAGE_ONLY_PROMPT
            if not isinstance(text, str) or not text.strip() or len(text) > 16000:
                raise ValueError("Enter a message of between 1 and 16,000 characters.")
            host_query = payload.get("host_query", "")
            if not isinstance(host_query, str) or len(host_query) > 200:
                raise ValueError("The expression host name is too long.")
            self._message(s, "user", text.strip(), attachments=attachments)
            s.update(busy=True, error=None, job={"id": uuid.uuid4().hex, "phase": "queued",
                     "operation": action or "chat",
                     "label": "Preparing the conversation" if self.warming else "Waiting for the model",
                     "detail": "The local model may need a few minutes to load." if self.warming else "",
                     "started_at": now(), "_monotonic": time.monotonic()})
            self.tasks.put((sid, text.strip(), host_query, action, attachments))
            return self.snapshot(sid)

    def _progress(self, sid, event):
        if not isinstance(event, dict):
            event = {"detail": str(event)}
        with self.lock:
            job = self.sessions[sid].get("job")
            if job:
                for field in ("phase", "label", "detail"):
                    if field in event:
                        job[field] = str(event[field])[:2000]

    def _work(self):
        while True:
            sid, text, host_query, action, attachments = self.tasks.get()
            try:
                self._turn(sid, text, host_query, action, attachments)
            except Exception as exc:
                detail = str(exc) or type(exc).__name__
                with self.lock:
                    s = self.sessions[sid]
                    s["error"] = detail
                    operation = s["job"].get("operation", action or "chat")
                    component = "model_provider" if isinstance(exc, ProviderError) else "unknown"
                    s["last_operation"] = self._operation_state(s, operation, "failed", detail, component)
                    recovery = "Your last completed design is still available. " if s["design"] else ""
                    reply = self._provider_failure_reply(operation, detail, self._connection_state(s)) if component == "model_provider" else \
                        "I couldn't complete that step. " + detail + "\n\n" + recovery + "You can retry once the issue is resolved."
                    self._message(s, "assistant", reply)
            finally:
                attachments.clear()
                with self.lock:
                    s = self.sessions[sid]
                    saved = copy.deepcopy(s)
                    saved.update(busy=False, job=None)
                try:
                    atomic_json(self.output_root / "sessions" / (sid + ".json"), saved)
                except OSError as exc:
                    print("Could not save conversation log: " + str(exc), flush=True)
                with self.lock:
                    s.update(busy=False, job=None)
                self.tasks.task_done()

    def _connection_state(self, s):
        connection = self.connections.get(s["session_id"])
        if not connection:
            return {"configured": bool(self.conversation), "provider": "injected" if self.conversation else "",
                    "model": self.conversation.model if self.conversation else "", "connection_kind": "unknown"}
        public = connection["config"].public()
        hostname = urlparse(public.get("base_url", "")).hostname or ""
        try:
            loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            loopback = hostname.lower() == "localhost"
        return {"configured": True, "provider": public["provider"], "model": public["model"],
                "connection_kind": "loopback_api" if loopback else "remote_api",
                "connection_test_passed": bool(connection["tested"])}

    def _operation_state(self, s, operation, status, error=None, error_component=None):
        connection = self._connection_state(s)
        return {"operation": operation, "status": status, "error": str(error)[:1000] if error else None,
                "error_component": error_component, "provider": connection["provider"],
                "model": connection["model"], "connection_kind": connection["connection_kind"], "recorded_at": now()}

    def _provider_failure_reply(self, operation, error, connection):
        labels = {item["id"]: item["label"] for item in provider_catalog()}
        provider = labels.get(connection.get("provider"), "the selected model provider")
        model = connection.get("model", "")
        target = provider + (" (" + model + ")" if model else "")
        activity = "Refinement" if operation == "refine" else "The model request"
        retry = "Retry refinement" if operation == "refine" else "Send your message again"
        detail = f"{activity} stopped while contacting {target}. {error}"
        if operation == "refine":
            detail += " Your last validated DNA was retained."
        loaded = self.engine.health().get("ct2", {}).get("loaded") is True
        detail += " CT2 is still loaded in CodonTransformer Robot." if loaded else " CT2 runs inside CodonTransformer Robot."
        detail += " It does not require a separate CT2 server."
        detail += f" {retry}, or use Test connection in Settings to check {provider}."
        return detail

    def _state_for_model(self, s):
        d = s["design"]
        ct2 = self.engine.health()["ct2"]
        return {"preferred_host": s["host"], "protein": s["protein"],
                "design": None if not d else {"id": d["id"], "host": d["host"], "protein": d["protein"],
                 "protein_length_aa": d["protein_length_aa"], "length_nt": d["length_nt"],
                 "protein_preserved": d["protein_preserved"], "audit": d["audit"],
                 "operation": d["operation"], "changes_count": d.get("changes_count", 0),
                 "status": d.get("status", "completed"), "error": d.get("error"),
                 "error_component": d.get("error_component"),
                 "twist_status": "not_checked"},
                "model_connection": self._connection_state(s),
                "last_operation": copy.deepcopy(s["last_operation"]),
                "ct2_status": {"files_available": bool(ct2.get("files_available", ct2.get("ready", False))),
                    "loaded": ct2.get("loaded") is True, "runtime": "in_process",
                    "last_successful_generation": copy.deepcopy(s["last_successful_generation"])},
                "repair_scope": {"method": "local_insert_heuristics", "vendor_coordinates_mapped": False,
                    "screenshot_context_present": bool(d and any(
                        m.get("reference_design_id") == d["id"] and m.get("attachments") for m in s["messages"])),
                    "manual_feedback_present": bool(d and s["feedback_design_id"] == d["id"])},
                "pending_refinement": s["pending_refinement"],
                "manual_feedback": {"text": s["feedback_text"][:4000],
                 "matches_current_design": bool(d and s["feedback_design_id"] == d["id"])},
                "capabilities": ["chat", "generate", "refine", "review", "attach_feedback"]
                    if ct2["ready"] else ["chat"],
                "ct2_available": ct2["ready"]}

    def _turn(self, sid, text, host_query, forced_action, attachments=None):
        progress = lambda event: self._progress(sid, event)
        with self.lock:
            s = self.sessions[sid]
            connection = self.connections.get(sid)
        conversation = self.conversation or (connection and connection["conversation"])
        if conversation is None:
            raise ValueError("Connect a model in Settings before starting the conversation.")
        ct2_ready = self.engine.health()["ct2"]["ready"]
        if host_query and ct2_ready:
            host = self.engine.resolve_host(host_query)
            with self.lock:
                s["host"] = host
        raw_protein = extract_protein(text)
        if raw_protein:
            protein = validate_protein(raw_protein)
            with self.lock:
                s["protein"] = protein
        if forced_action in ("refine", "review"):
            decision = {"action": forced_action, "reply": "", "protein": "", "host_query": ""}
        else:
            progress({"phase": "chat", "label": "Your model is reading your message", "detail": ""})
            event_start = len(getattr(conversation, "events", []))
            try:
                kwargs = {"attachments": attachments} if attachments else {}
                decision = conversation.respond(copy.deepcopy(s["messages"]), self._state_for_model(s), progress, **kwargs)
            finally:
                if attachments:
                    attachments.clear()
                events = getattr(conversation, "events", [])[event_start:]
                if events:
                    atomic_json(self.output_root / "sessions" / (sid + "_" + s["job"]["id"] + "_model_turn.json"), events)
        action = decision["action"]
        with self.lock:
            s["job"]["operation"] = action
        if action == "chat":
            with self.lock:
                self._message(s, "assistant", decision["reply"])
            return
        if action == "attach_feedback":
            if not s["design"]:
                with self.lock:
                    self._message(s, "assistant", "Let's create a DNA design first, so I can keep the Twist feedback attached to the correct sequence.")
                return
            with self.lock:
                s.update(feedback_text=text, feedback_design_id=s["design"]["id"], pending_refinement=True)
                self._message(s, "assistant", "I've attached that feedback to the current DNA. I can use its warning categories to guide a repair. Positions from a full construct need a confirmed offset before they can guide edits.\n\nWould you like me to try a synonymous repair?")
            return
        if action == "generate":
            if not ct2_ready:
                raise ValueError("CT2 model files are not installed. Chat is available; open Settings for CT2 setup before generating DNA.")
            requested = decision.get("protein", "")
            if requested:
                requested = validate_protein(requested)
                if requested != s["protein"]:
                    raise ValueError("The requested protein did not exactly match your submitted sequence. Please paste the protein again.")
            protein = requested or s["protein"]
            if not protein:
                with self.lock:
                    self._message(s, "assistant", "Please send the protein sequence in one-letter amino-acid notation or as a single FASTA record. Which expression host would you like to use?")
                return
            selected_host = self.engine.resolve_host(decision.get("host_query") or s["host"]["name"])
            with self.lock:
                s["host"] = selected_host
            progress({"phase": "generate", "label": "CT2 is designing your coding DNA", "detail": "Using your exact protein and selected expression host."})
            design = self.engine.generate(protein, selected_host, progress)
            self._store_design(s, design, expected_protein=protein)
            return
        if not s["design"]:
            with self.lock:
                self._message(s, "assistant", "Please send a protein sequence first. I'll use CT2 to generate the DNA, then we can review or refine it.")
            return
        if action == "review":
            review = self.engine.review(s["design"])
            with self.lock:
                s["design"]["audit"] = review
                s["pending_refinement"] = not review["local_pass"]
                s["last_operation"] = self._operation_state(s, "review", "completed")
                self._message(s, "assistant", self._design_reply(s["design"], review_only=True), s["design"]["id"])
            return
        if action == "refine":
            vendor_named = re.search(r"\b(?:twist|vendor|synthesis report)\b", text, re.I)
            local_requested = re.search(r"\blocal (?:checks?|review|refinement|heuristics?)\b", text, re.I)
            if not forced_action and (vendor_named or (has_report_context(s) and not local_requested)):
                reply = ("The vendor report and Robot’s local review use different checks. "
                         "Robot can explain the report, but it cannot verify that its warnings have been resolved. "
                         "I kept this design unchanged.")
                if s["design"]["audit"]["issues"]:
                    reply += " To work on the issues listed in the local review, select Refine this sequence on the current design."
                with self.lock:
                    self._message(s, "assistant", reply)
                return
            if not ct2_ready:
                raise ValueError("CT2 model files are not installed. Open Settings for CT2 setup before refining DNA.")
            source_protein = s["design"]["protein"]
            feedback = s["feedback_text"] if s["feedback_design_id"] == s["design"]["id"] else ""
            progress({"phase": "refine", "label": "Your model and CT2 are refining the DNA", "detail": "The protein and terminal codons remain fixed."})
            kwargs = {}
            if connection and not self.conversation:
                config = connection["config"]
                transport = ProviderTransport(config)
                def planner_factory(directory, model, callback):
                    planner = core.QwenPlanner(directory, model=config.model, timeout=120, transport=transport)
                    return planner
                kwargs = {"planner_factory": planner_factory, "llm_metadata": config.public()}
            design = self.engine.refine(copy.deepcopy(s["design"]), progress, feedback_text=feedback, **kwargs)
            self._store_design(s, design, expected_protein=source_protein)
            return
        raise ValueError("The model requested an unsupported operation.")

    def _store_design(self, s, design, expected_protein):
        if design.get("protein") != expected_protein or not design.get("protein_preserved"):
            raise ValueError("The returned design did not preserve your submitted protein.")
        with self.lock:
            vendor_context = has_report_context(s)
            s["design"] = design
            s["designs"].append(design)
            s["last_operation"] = self._operation_state(s, design["operation"], design.get("status", "completed"),
                design.get("error"), design.get("error_component"))
            if design["operation"] == "generate" and design.get("status") not in ("failed", "interrupted"):
                s["last_successful_generation"] = {"design_id": design["id"], "length_nt": design["length_nt"],
                    "protein_preserved": True, "created_at": now()}
            if design.get("status") in ("failed", "interrupted"):
                s["error"] = design.get("error") or "Refinement did not complete. The last validated DNA was retained."
            s["pending_refinement"] = not design["audit"]["local_pass"] and design.get("status") not in ("failed", "interrupted", "stalled", "round_limit")
            self._message(s, "assistant", self._design_reply(design, connection=self._connection_state(s),
                unmapped_vendor_context=vendor_context), design["id"])
            transcript = copy.deepcopy(s["messages"])
        atomic_json(self.output_root / design["report_id"] / "conversation.json", transcript)

    def _design_reply(self, design, review_only=False, connection=None, unmapped_vendor_context=False):
        audit = design["audit"]
        if design.get("status") in ("failed", "interrupted") and not review_only:
            intro = self._provider_failure_reply("refine", design["error"], connection or {}) if design.get("error_component") == "model_provider" else \
                "The refinement stopped before completion. " + str(design.get("error") or "See the report for details.") + " I've retained the last validated DNA."
            accepted = design.get("changes_count", 0)
            if type(accepted) is int and accepted > 0:
                intro += f" The retained candidate includes {accepted} accepted synonymous codon changes from this attempt; the complete protein is preserved."
        elif review_only:
            intro = "I've checked the current DNA again."
        elif design["operation"] == "refine":
            count = design.get("changes_count", 0)
            intro = f"The repair changed {count} codons and preserved the complete protein." if count else "The repair didn't find an acceptable improvement, so I've kept the previous DNA."
        else:
            intro = f"CT2 generated {design['length_nt']} bases of coding DNA for your {design['protein_length_aa']}-amino-acid protein, including a terminal stop codon. The translation matches your input exactly."
        if design["operation"] == "refine" and unmapped_vendor_context and not review_only:
            intro += "\n\nThis attempt uses local checks on the coding insert. Screenshot and vendor coordinates have not been mapped to it, so this is not a targeted repair of the reported Twist regions."
        concerns = list(dict.fromkeys(ISSUE_NAMES.get(i["kind"], i["kind"].replace("_", " ")) for i in audit["issues"]))
        if concerns:
            next_step = ("The search stopped with concerns remaining. We can inspect those regions and compare the candidate with actual Twist feedback before choosing another edit."
                         if design.get("status") in ("failed", "interrupted", "stalled", "round_limit") and not review_only
                         else "Would you like me to try a synonymous repair?")
            return intro + "\n\nThe local review flagged " + ", ".join(concerns) + ". Select a region below to inspect it. These local checks do not establish Twist acceptance.\n\n" + next_step
        return intro + "\n\nThe local checks didn't flag any remaining concerns under this demo's rules. You can copy the DNA or open the report. A fresh Twist assessment is still needed before treating it as accepted for synthesis."

    def health(self, sid=None):
        timestamp, cached = self._health_cache
        if time.monotonic() - timestamp < 10:
            data = copy.deepcopy(cached)
        else:
            data = self.engine.health()
            data.update(mode="live", version=VERSION)
            self._health_cache = (time.monotonic(), copy.deepcopy(data))
        data["warming"] = self.warming
        with self.lock:
            connection = self.connections.get(sid)
            if connection:
                config = connection["config"]
                data["llm"] = {"ready": True, "configured": True, "model": config.model,
                               "provider": config.provider, "tested": connection["tested"],
                               "detail": "Connection test passed." if connection["tested"] else "Configured; use Test connection to verify API access."}
            elif self.conversation:
                data["llm"] = {"ready": True, "configured": True, "model": self.conversation.model, "detail": "Injected integration-test model."}
            else:
                data["llm"] = {"ready": False, "configured": False, "detail": "Choose a provider and connect your model in Settings."}
        data.pop("qwen", None)
        if self.warmup_error:
            data["warmup_note"] = self.warmup_error
        return data


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def server_bind(self):
        # On Windows SO_REUSEADDR lets a second process bind a live listener's port.
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, address, service, web_root=None, preview=False):
        self.service = service
        self.web_root = Path(web_root or Path(__file__).parent / "web").resolve()
        self.preview = preview
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "CodonTransformerRobot/" + VERSION

    def log_message(self, *args):
        pass

    def _trusted_request(self):
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if not self.server.preview and host not in allowed:
            return False
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + host:
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return False
        return True

    def _session(self):
        jar = cookies.SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except cookies.CookieError:
            pass
        sid = jar.get("ct2_session")
        return self.server.service.session(sid.value if sid else None)

    def _send(self, data, status=200, content_type="application/json; charset=utf-8", sid=None, filename=None):
        if isinstance(data, (dict, list)):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        elif isinstance(data, str):
            data = data.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        if sid:
            self.send_header("Set-Cookie", f"ct2_session={sid}; HttpOnly; SameSite=Strict; Path=/")
        if filename:
            self.send_header("Content-Disposition", 'attachment; filename="' + filename + '"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._trusted_request():
            self._send({"error": "This demo accepts local, same-origin requests only."}, 403)
            return
        route = urlparse(self.path)
        try:
            sid = self._session()
            if route.path == "/api/state":
                self._send(self.server.service.snapshot(sid), sid=sid)
            elif route.path == "/api/health":
                self._send(self.server.service.health(sid), sid=sid)
            elif route.path == "/api/settings":
                self._send(self.server.service.settings(sid), sid=sid)
            elif route.path == "/api/hosts":
                query = parse_qs(route.query).get("q", [""])[0][:200]
                ready = self.server.service.engine.health()["ct2"]["ready"]
                self._send({"matches": self.server.service.engine.hosts(query) if ready else [], "default_host": DEFAULT_HOST}, sid=sid)
            elif route.path.startswith("/download/"):
                self._download(route.path, sid)
            elif route.path in ("/", "/index.html", "/style.css", "/app.js", "/codontransformer-logo.png"):
                name = "index.html" if route.path == "/" else route.path[1:]
                path = self.server.web_root / name
                mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
                content_type = mime if mime.startswith("image/") else mime + "; charset=utf-8"
                self._send(path.read_bytes(), content_type=content_type, sid=sid)
            else:
                self._send({"error": "Not found"}, 404)
        except (ValueError, OSError, KeyError) as exc:
            self._send({"error": str(exc)}, 400)

    def _download(self, path, sid):
        parts = path.split("/")
        if len(parts) != 4 or not re.fullmatch(r"[a-f0-9]{32}", parts[2]):
            self._send({"error": "Invalid report address"}, 404)
            return
        report_id, name = parts[2:]
        known = {d["report_id"] for d in self.server.service.snapshot(sid)["designs"]}
        if report_id not in known:
            self._send({"error": "That report does not belong to this conversation."}, 404)
            return
        directory = (self.server.service.output_root / report_id).resolve()
        if directory.parent != self.server.service.output_root.resolve():
            raise ValueError("Invalid report path")
        if name == "bundle.zip":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(directory.iterdir()):
                    if file.is_file() and not file.is_symlink() and file.suffix in {".json", ".html", ".txt", ".tsv", ".fasta"}:
                        archive.write(file, "ct2_design_" + report_id[:8] + "/" + file.name)
            self._send(buffer.getvalue(), content_type="application/zip", filename="ct2_design_" + report_id[:8] + ".zip")
        elif name in {"report.html", "report.json", "candidate.fasta", "protein.fasta", "changes.tsv", "candidate_dna.txt", "original.fasta"} or re.fullmatch(r"(?:round_\d+|llm_\d+_[a-z]+_(?:request|response|validation))\.json", name):
            file = directory / name
            if file.is_symlink() or not file.is_file():
                self._send({"error": "Report file not found"}, 404)
                return
            self._send(file.read_bytes(), content_type="text/html; charset=utf-8" if name.endswith(".html") else "text/plain; charset=utf-8",
                       filename=None if name.endswith(".html") else name)
        else:
            self._send({"error": "Report file not found"}, 404)

    def do_POST(self):
        if not self._trusted_request():
            self._send({"error": "This demo accepts local, same-origin requests only."}, 403)
            return
        try:
            path = urlparse(self.path).path
            client_version = self.headers.get("X-Robot-Client-Version")
            browser_call = self.headers.get("Sec-Fetch-Mode") is not None
            if path != "/api/settings/clear" and (browser_call or client_version is not None) and client_version != VERSION:
                self._send({"error": f"The running server is v{VERSION}. Refresh this tab to load its matching interface, then send again."}, 409)
                return
            count = int(self.headers.get("Content-Length", "0"))
            limit = MAX_CHAT_BODY_BYTES if path == "/api/message" else 70000
            if not 0 < count <= limit or "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("The screenshot chat request exceeds its size limit." if path == "/api/message" else "Send a JSON message of at most 70 KB.")
            payload = json.loads(self.rfile.read(count).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Send a JSON object.")
            sid = self._session()
            if path == "/api/message":
                result = self.server.service.submit(sid, payload)
            elif path == "/api/action":
                result = self.server.service.submit(sid, payload, action=payload.get("action"))
            elif path in ("/api/settings", "/api/settings/test"):
                result = self.server.service.configure(sid, payload, test=path.endswith("/test"))
            elif path == "/api/settings/clear":
                result = self.server.service.clear_connection(sid)
            else:
                self._send({"error": "Not found"}, 404)
                return
            self._send(result, sid=sid)
        except RuntimeError as exc:
            self._send({"error": str(exc)}, 409)
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            self._send({"error": str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(os.environ.get("CT2_STUDIO_ROOT", str(Path.home() / "ct2-robot")))
    parser.add_argument("--root", type=Path, default=default_root, help="Folder containing CT2 assets and saved reports")
    parser.add_argument("--port", type=int, default=11436)
    parser.add_argument("--no-warmup", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--open-browser", action="store_true", help="Open CodonTransformer Robot in your default browser")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535.")
    service = Service(args.root, device=args.device)
    try:
        server = LocalServer(("127.0.0.1", args.port), service)
    except OSError as exc:
        winerror = getattr(exc, "winerror", None)
        if exc.errno == errno.EADDRINUSE or winerror == 10048:
            reason = f"Local port {args.port} is already in use."
        elif winerror == 10013:
            reason = f"Windows denied access to local port {args.port}. Another process may be using it."
        else:
            raise SystemExit(f"Could not open local port {args.port}: {exc}") from None
        raise SystemExit(f"{reason} CodonTransformer Robot v{VERSION} did not start. "
                         "If Robot is open, press Ctrl+C in its launch terminal, then run the launch command again. "
                         "If another application uses this port, choose a different port with --port.") from None
    print(f"\nCodonTransformer Robot v{VERSION} is serving at http://127.0.0.1:{args.port}\nKeep this terminal open during the demo. Press Ctrl+C to stop.\n", flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nCodonTransformer Robot stopped. Completed reports remain on disk.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
