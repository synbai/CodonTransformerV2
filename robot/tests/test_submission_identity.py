"""Conversation routing tests. All model responses are stubbed."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conversation import ConversationIntentError, ConversationModel


OLD = "MVSKGEELFTGVVPILVELD"
LONGER = "MSKT" + OLD
DEFAULT = {"id": 7917, "name": "Escherichia coli str. K-12 substr. MG1655"}
OTHER = {"name": "Saccharomyces cerevisiae"}


class SubmissionIdentityTest(unittest.TestCase):
    def state(self, submitted, host=OTHER):
        return {"protein": submitted, "preferred_host": host, "ct2_available": True,
                "design": {"protein": OLD, "host": DEFAULT, "protein_length_aa": len(OLD)}}

    def model(self, action="chat", host_query=""):
        self.calls = []
        def transport(request, timeout):
            self.calls.append(request)
            result = {"action": action, "protein": "", "host_query": host_query,
                      "reply": "The current design already covers this sequence."}
            return {"done": True, "message": {"content": json.dumps(result)}}
        return ConversationModel(transport=transport)

    def test_bare_submissions_use_exact_design_protein(self):
        for submitted in (LONGER, OLD[:-1] + "A", OLD):
            with self.subTest(submitted=submitted):
                model = self.model("refine")
                text = ">sample\n" + submitted.lower() + "*"
                result = model.respond([{"role": "user", "text": text}], self.state(submitted))
                self.assertEqual(result["action"], "chat")
                self.assertEqual(result["protein"], submitted)
                self.assertIn("exactly matches" if submitted == OLD else "differs", result["reply"])
                self.assertFalse(self.calls)

    def test_followup_uses_new_protein_and_requested_host_after_ui_default(self):
        for host in ("", "E. coli", DEFAULT["name"], OTHER["name"]):
            with self.subTest(host=host):
                result = self.model("chat", host).respond([{"role": "user", "text":
                    "this is sligtly different that I need optimization for E. coli for this sequnce"}],
                    self.state(LONGER))
                self.assertEqual(result["action"], "generate")
                self.assertEqual(result["protein"], LONGER)
                self.assertEqual(result["host_query"], "E. coli")

    def test_no_explicit_host_keeps_selected_host(self):
        result = self.model().respond([{"role": "user", "text": "Please optimize this protein."}],
                                      self.state(LONGER))
        self.assertEqual(result["action"], "generate")
        self.assertEqual(result["host_query"], "")

    def test_bare_reply_to_request_for_design_input(self):
        result = self.model("generate").respond([
            {"role": "user", "text": "Could you design DNA for a new protein?"},
            {"role": "assistant", "text": "Please send the new protein sequence."},
            {"role": "user", "text": LONGER}], self.state(LONGER))
        self.assertEqual(result["action"], "generate")
        self.assertEqual(result["protein"], LONGER)

    def test_unrelated_model_host_remains_rejected(self):
        with self.assertRaises(ConversationIntentError):
            self.model("generate", "Homo sapiens").respond(
                [{"role": "user", "text": "Please optimize for E.coli"}], self.state(LONGER))

    def test_explanation_with_protein_reaches_model_with_verified_identity(self):
        model = self.model("chat")
        result = model.respond([{"role": "user", "text": "How does this differ?\n" + LONGER}],
                               self.state(LONGER))
        self.assertEqual(result["action"], "chat")
        context = model.events[0]["request"]["messages"][0]["content"]
        self.assertIn('"protein_matches_current_design":false', context)
        self.assertIn('"submitted_protein":"' + LONGER + '"', context)

    def test_ambiguous_followup_cannot_edit_other_proteins_design(self):
        result = self.model("refine").respond([{"role": "user", "text": "Please edit it."}],
                                               self.state(LONGER))
        self.assertEqual(result["action"], "chat")
        self.assertIn("different protein", result["reply"])

    def test_strain_qualifier_is_preserved(self):
        result = self.model("generate", "E. coli BL21").respond(
            [{"role": "user", "text": "Please optimize for E. coli BL21."}], self.state(LONGER))
        self.assertEqual(result["host_query"], "E. coli BL21")

    def test_species_only_request_keeps_selected_strain(self):
        host = {"name": "Escherichia coli BL21(DE3)"}
        result = self.model().respond([{"role": "user", "text": "I need optimization for E. coli."}],
                                      self.state(LONGER, host))
        self.assertEqual(result["action"], "generate")
        self.assertEqual(result["host_query"], host["name"])

    def test_ambiguous_and_negated_requests_do_not_force_design(self):
        for text in ("How would optimization for E. coli work?",
                     "If I need optimization for E. coli, what happens?",
                     "Can you design a test for this sequence?", "Please generate a plot.",
                     "Please do not generate", "Can you design DNA or show me a diagram?",
                     "I need optimization for E. coli, but not now.",
                     "I need optimization for E. coli or yeast."):
            with self.subTest(text=text):
                result = self.model().respond([{"role": "user", "text": text}], self.state(LONGER))
                self.assertEqual(result["action"], "chat")
