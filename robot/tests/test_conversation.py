"""Conversation tests use injected model responses. No live Ollama calls."""
import base64
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conversation import ConversationError, ConversationModel, _compact_state, extract_protein, refinement_authorized
from images import IMAGE_ONLY_PROMPT


PROTEIN = "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEG"
STATE = {"host": {"name": "Escherichia coli str. K-12 substr. MG1655", "id": 7917},
         "protein": PROTEIN, "design": {"id": "d1", "audit": {}}, "pending_refinement": True}


def answer(action="chat", reply="Hello! What are you working on?", protein="", host_query=""):
    return {"done": True, "message": {"content": json.dumps({"action": action, "reply": reply,
            "protein": protein, "host_query": host_query})}, "load_duration": 250000000,
            "eval_duration": 1000000000, "eval_count": 10}


class ProteinExtractionTest(unittest.TestCase):
    def test_plain_wrapped_fasta_and_inline(self):
        self.assertEqual(extract_protein(PROTEIN), PROTEIN)
        self.assertEqual(extract_protein(PROTEIN.lower()), PROTEIN)
        self.assertEqual(extract_protein(PROTEIN[:20] + "\n" + PROTEIN[20:]), PROTEIN)
        self.assertEqual(extract_protein(">my-protein\n" + PROTEIN + "*\n"), PROTEIN)
        self.assertEqual(extract_protein("Please optimize this: " + PROTEIN), PROTEIN)

    def test_no_inference_from_conversation_or_dna(self):
        for text in ("Hello", "Hi there", "MAKE IT A REPEAT", "PLEASE MAKE IT", "Could you explain codon usage?", "ATG" + "GCT" * 30 + "TAA"):
            self.assertIsNone(extract_protein(text))

    def test_ambiguous_and_invalid_fasta_rejected(self):
        for text in (">one\n" + PROTEIN + "\n>two\n" + PROTEIN,
                     ">one\nMXZ?", ">one", PROTEIN + "\nand another:\n" + PROTEIN):
            with self.assertRaises(ValueError):
                extract_protein(text)


class ConversationTest(unittest.TestCase):
    def test_explicit_retry_requires_a_failed_refinement_and_preserves_intent_guards(self):
        state = {**STATE, "pending_refinement": False, "last_operation": {"operation": "refine", "status": "failed"}}
        for text in ("Please retry", "Try again", "Can you retry the refinement?"):
            self.assertTrue(refinement_authorized(text, state), text)
        for text in ("Hello", "How does retry work?", "Do not retry", "Retry the connection", "Yes"):
            self.assertFalse(refinement_authorized(text, state), text)
        self.assertFalse(refinement_authorized("Try again", {**state, "last_operation": {"operation": "chat", "status": "failed"}}))
        model = ConversationModel(transport=lambda payload, timeout: answer("refine"))
        result = model.respond([{"role": "user", "text": "Please retry"}], state)
        self.assertEqual(result["action"], "refine")

    def test_grounding_fields_are_bounded_and_do_not_forward_unknown_secrets(self):
        compact = _compact_state({**STATE, "model_connection": {"provider": "gemini", "model": "x" * 400,
            "configured": True, "api_key": "DO-NOT-FORWARD"}, "last_operation": {"operation": "refine",
            "status": "failed", "error_component": "model_provider", "error": "x" * 2000, "secret": "DO-NOT-FORWARD"},
            "ct2_status": {"files_available": True, "loaded": False, "api_key": "DO-NOT-FORWARD"},
            "repair_scope": {"method": "local_insert_heuristics", "vendor_coordinates_mapped": False}})
        self.assertEqual(len(compact["model_connection"]["model"]), 200)
        self.assertEqual(len(compact["last_operation"]["error"]), 1000)
        self.assertFalse(compact["ct2_status"]["loaded"])
        self.assertFalse(compact["repair_scope"]["vendor_coordinates_mapped"])
        self.assertNotIn("DO-NOT-FORWARD", json.dumps(compact))

    def image(self, data=b"\x89PNG\r\n\x1a\nTEST-IMAGE"):
        return {"name": "warning.png", "mime_type": "image/png", "data_base64": base64.b64encode(data).decode("ascii")}

    def test_images_reach_only_current_user_request_and_are_not_logged(self):
        image = self.image(b"\x89PNG\r\n\x1a\n" + b"IMAGE" * 4000)
        seen = []
        model = ConversationModel(transport=lambda payload, timeout: seen.append(payload) or answer())
        model.respond([{"role": "user", "text": "Earlier screenshot", "attachments": [{"name": "old.png"}]},
                       {"role": "assistant", "text": "Earlier interpretation."},
                       {"role": "user", "text": "What warning is visible?"}], {}, attachments=[image])
        self.assertEqual(seen[0]["messages"][-1]["attachments"], [image])
        self.assertFalse(any("attachments" in item for item in seen[0]["messages"][:-1]))
        self.assertIn("never guess text, offsets or vendor", seen[0]["messages"][0]["content"])
        logged = json.dumps(model.events)
        self.assertNotIn(image["data_base64"], logged)
        self.assertNotIn("data_base64", logged)
        self.assertEqual(model.events[0]["request"]["messages"][-1]["attachments"][0]["size_bytes"], 20008)

    def test_image_only_prompt_allows_chat_but_never_an_action(self):
        seen = []
        model = ConversationModel(transport=lambda payload, timeout: seen.append(payload) or answer())
        self.assertEqual(model.respond([{"role": "user", "text": ""}], STATE, attachments=[self.image()])["action"], "chat")
        self.assertEqual(seen[0]["messages"][-1]["content"], IMAGE_ONLY_PROMPT)
        for action in ("generate", "refine", "review", "attach_feedback"):
            model = ConversationModel(transport=lambda payload, timeout: answer(action))
            with self.subTest(action=action), self.assertRaises(ConversationError):
                model.respond([{"role": "user", "text": ""}], STATE, attachments=[self.image()])
            self.assertEqual(len(model.events), 1)

    def test_explicit_refinement_still_uses_existing_intent_gate_with_an_image(self):
        model = ConversationModel(transport=lambda payload, timeout: answer("refine"))
        result = model.respond([{"role": "user", "text": "Please refine this DNA."}], STATE, attachments=[self.image()])
        self.assertEqual(result["action"], "refine")

    def test_echoed_image_data_is_removed_from_reply_and_response_events(self):
        image = self.image()
        model = ConversationModel(transport=lambda payload, timeout: answer(reply="Visible data: " + image["data_base64"]))
        result = model.respond([{"role": "user", "text": "Read this screenshot."}], {}, attachments=[image])
        self.assertIn("[image data omitted]", result["reply"])
        self.assertNotIn(image["data_base64"], json.dumps(model.events))

    def test_image_http_error_never_logs_a_truncated_response_body(self):
        image = self.image(b"\x89PNG\r\n\x1a\n" + b"PRIVATE-SCREENSHOT" * 1000)
        def fail(payload, timeout):
            raise HTTPError("http://localhost/model", 503, "Unavailable", {},
                            io.BytesIO(image["data_base64"][:4096].encode("ascii")))
        model = ConversationModel(transport=fail)
        with self.assertRaisesRegex(ConversationError, "HTTP 503"):
            model.respond([{"role": "user", "text": "Read this screenshot."}], {}, attachments=[image])
        self.assertNotIn(image["data_base64"][:100], json.dumps(model.events))
        self.assertEqual(model.events[0]["error"]["body"], "Response body omitted for an image request.")

    def test_normal_chat_and_actual_metrics(self):
        model = ConversationModel(transport=lambda p, t: answer())
        result = model.respond([{"role": "user", "text": "Hello"}], {})
        self.assertEqual(result["action"], "chat")
        self.assertEqual(result["reply"], "Hello! What are you working on?")
        self.assertEqual(model.events[0]["timing"]["load_seconds"], .25)

    def test_generation_binds_exact_input_without_model_copy(self):
        model = ConversationModel(transport=lambda p, t: answer("generate", "I will ask CT2 to design it."))
        result = model.respond([{"role": "user", "text": "Optimize this protein: " + PROTEIN}],
                               {"host": STATE["host"]})
        self.assertEqual(result["protein"], PROTEIN)
        self.assertEqual(result["action"], "generate")

    def test_invented_protein_and_missing_protein_rejected(self):
        for state, text, response, calls in (({}, "Generate some DNA", answer("generate"), 2),
                                     (STATE, "Optimize this protein: " + PROTEIN,
                                      answer("generate", protein=PROTEIN[:-1] + "A"), 1)):
            model = ConversationModel(transport=lambda p, t: response)
            with self.assertRaises(ConversationError):
                model.respond([{"role": "user", "text": text}], state)
            self.assertEqual(len(model.events), calls)

    def test_unrequested_host_fails_immediately(self):
        model = ConversationModel(transport=lambda p, t: answer("generate", host_query="Homo sapiens"))
        with self.assertRaises(ConversationError):
            model.respond([{"role": "user", "text": "Please optimize this protein: " + PROTEIN}], STATE)
        self.assertEqual(len(model.events), 1)

    def test_supervisor_demo_conversation(self):
        responses = [answer("chat", "Hello! What are you working on?"),
                     answer("chat", "Send the protein sequence. I can use the selected E. coli host."),
                     answer("generate", "I'll ask CT2 to design coding DNA for that protein."),
                     answer("refine", "I'll try a synonymous repair while preserving the protein.")]
        model = ConversationModel(transport=lambda p, t: responses.pop(0))
        state = {"preferred_host": STATE["host"], "protein": "", "design": None, "pending_refinement": False}
        messages = []
        for text, expected in (("Hi", "chat"), ("Can you optimize a protein using CT2?", "chat"),
                               (">protein\n" + PROTEIN, "generate"), ("Yes, please", "refine")):
            messages.append({"role": "user", "text": text})
            decision = model.respond(messages, state)
            self.assertEqual(decision["action"], expected)
            messages.append({"role": "assistant", "text": decision["reply"]})
            if expected == "generate":
                self.assertEqual(decision["protein"], PROTEIN)
                state.update(protein=PROTEIN, design=STATE["design"], pending_refinement=True)

    def test_refinement_gate(self):
        for text in ("Yes please", "Yes, please", "Sure, go ahead", "Please refine it", "Can you fix the repeats?", "Let's improve this sequence", "Optimize it further"):
            self.assertTrue(refinement_authorized(text, STATE), text)
        for text in ("Hello", "No thanks", "Don't refine it", "How would you refine it?",
                     "Can you explain how you fix repeats?", "Should we refine it?"):
            self.assertFalse(refinement_authorized(text, STATE), text)
        self.assertFalse(refinement_authorized("Yes", {**STATE, "pending_refinement": False}))
        model = ConversationModel(transport=lambda p, t: answer("refine", "I will refine it."))
        with self.assertRaises(ConversationError):
            model.respond([{"role": "user", "text": "How does refinement work?"}], STATE)

    def test_invalid_action_reprompts_without_execution(self):
        responses = [answer("delete_everything"), answer("chat", "Please send your protein sequence.")]
        model = ConversationModel(transport=lambda p, t: responses.pop(0))
        self.assertEqual(model.respond([{"role": "user", "text": "Hello"}], {})["action"], "chat")
        self.assertEqual(len(model.events), 2)

    def test_punctuated_confirmations_require_pending_offer(self):
        positives = ("Yes, please.", "sure, go ahead", "okay, let's do it", "Okay; let's do it!", "Yes: please.")
        for text in positives:
            self.assertTrue(refinement_authorized(text, STATE), text)
            self.assertFalse(refinement_authorized(text, {**STATE, "pending_refinement": False}), text)
        for text in ("yes, but don't change it", "Yes, but don’t change it.", "Okay, but do not edit the DNA.",
                     "Yes, but explain how you'd fix it first."):
            self.assertFalse(refinement_authorized(text, STATE), text)

    def test_feedback_is_explicit_and_bound_to_a_design(self):
        model = ConversationModel(transport=lambda p, t: answer("attach_feedback", "I will save that feedback."))
        result = model.respond([{"role": "user", "text": "Twist says: sequence fails homopolymer check 23-40"}], STATE)
        self.assertEqual(result["action"], "attach_feedback")
        with self.assertRaises(ConversationError):
            model.respond([{"role": "user", "text": "Does Twist check homopolymers?"}], STATE)

    def test_progress_thread_stops_after_timeout(self):
        progress = []
        def timeout(payload, seconds):
            time.sleep(.035)
            raise TimeoutError("TEST ONLY")
        model = ConversationModel(transport=timeout)
        model.progress_interval = .01
        with self.assertRaises(ConversationError):
            model.respond([{"role": "user", "text": "Hello"}], {}, progress.append)
        size = len(progress)
        time.sleep(.03)
        self.assertGreaterEqual(size, 2)
        self.assertEqual(len(progress), size)
        self.assertFalse(any(t.name == "ct2-conversation-progress" for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
