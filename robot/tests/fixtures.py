"""Explicitly simulated adapters for software tests; no live inference."""
import json
from types import SimpleNamespace
import ct2_core as core
from engine import Engine, DEFAULT_HOST
from conversation import extract_protein


class SimulatedEngine(Engine):
    def __init__(self, root, output_root):
        super().__init__(root, output_root)
        self._mapping_cache = {DEFAULT_HOST["name"]: 7917, "Saccharomyces cerevisiae": 10}
        self.generation_count = 0
        self.refinement_count = 0

    def health(self):
        return {"mode": "interface_test", "qwen": {"ready": True, "model": "SIMULATED", "detail": "Interface test; no Qwen model is running."},
                "ct2": {"ready": True, "detail": "Interface test; no CT2 model is running."}, "twist": {"connected": False}}

    def _get_adapter(self, host, progress):
        return SimpleNamespace(provenance={"TEST_ONLY": True, "host": host["name"], "host_id": host["id"]})

    def _infer_generation(self, adapter, protein):
        self.generation_count += 1
        dna = "".join(sorted(c for c, aa in core.CODE.items() if aa == residue)[0] for residue in protein + "*")
        return {"dna": dna, "mean_synonym_normalized_logp": 0, "forward_seconds": 0, "TEST_ONLY": True}

    def refine(self, design, progress=None, feedback_text=""):
        self.refinement_count += 1
        if progress:
            progress({"phase": "refine", "label": "Testing the refinement interface", "detail": "SIMULATED; no models are running."})
        rid, directory = self._new_directory()
        updated = self._design(design["dna"], design["protein"], design["host"], rid, "refine", {"TEST_ONLY": True}, design["dna"])
        updated.update(status="stalled", error=None)
        self._write_generation_report(updated, directory)
        self._finalize_files(updated, directory)
        return updated


def simulated_transport(payload, timeout):
    """Controlled UI fixture response, passed through the real intent validator."""
    text = next(m["content"] for m in reversed(payload["messages"]) if m["role"] == "user")
    protein = extract_protein(text)
    lower = text.lower()
    if protein:
        action, reply = "generate", "I'll request a CT2 design for that exact protein."
    elif lower.strip().rstrip("!.") in ("yes", "yes please", "refine", "please refine this dna"):
        action, reply = "refine", "I'll request a protein-preserving repair."
    elif "review" in lower:
        action, reply = "review", "I'll review the local measurements."
    else:
        action, reply = "chat", "Hello! Tell me about the protein you're working with, or paste a protein sequence and we can design its coding DNA together. This is an interface test with simulated model responses."
    value = {"action": action, "reply": reply, "protein": "", "host_query": ""}
    return {"done": True, "message": {"content": json.dumps(value)}, "eval_count": 25, "eval_duration": 100000000}
