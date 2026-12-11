"""Real local CT2 generation and bounded LLM-guided refinement.

The production path always uses the verified checkpoint in the configured
model directory. Per-run planner factories bind each browser's LLM connection;
model-adapter injection also supports offline software tests.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
import threading
import time
import uuid
import zipfile

import ct2_core as core


DEFAULT_HOST = {"name": core._CT2_HOST, "id": 7917}
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
VERSION = "ct2-studio-public-demo-0.2.7"
K12_ALIASES = frozenset({
    "ecoli", "escherichiacoli", "k12", "mg1655", "ecolik12", "escherichiacolik12",
    "ecolik12mg1655", "escherichiacolik12mg1655",
    "ecolistrk12substrmg1655", "escherichiacolistrk12substrmg1655",
    "ecolistraink12substrainmg1655", "escherichiacolistraink12substrainmg1655",
})


def validate_protein(value: str) -> str:
    """Normalize one complete protein without adding or substituting residues."""
    if not isinstance(value, str):
        raise ValueError("Please provide the protein as a one-letter amino-acid sequence.")
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if lines and lines[0].startswith(">"):
        lines = lines[1:]
    if any(line.startswith(">") for line in lines):
        raise ValueError("This demo accepts one protein per design. Please provide one FASTA record.")
    protein = "".join("".join(lines).split()).upper()
    if protein.endswith("*"):
        protein = protein[:-1]
    if not protein:
        raise ValueError("The protein sequence is empty.")
    invalid = sorted(set(protein) - AMINO_ACIDS)
    if invalid:
        raise ValueError("This demo accepts the standard 20 amino acids. Unsupported symbols: " + ", ".join(invalid))
    if not protein.startswith("M"):
        raise ValueError("This demo expects a complete protein starting with methionine (M). Please supply the complete sequence; it will not add an M automatically.")
    if len(protein) > 509:
        raise ValueError("This tested CT2 configuration supports up to 509 amino acids, plus a terminal stop codon.")
    return protein


def _sha(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _progress(callback, phase, label, detail=""):
    if callback:
        callback({"phase": phase, "label": label, "detail": detail})


def _host_key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def decode_synonymous_argmax(protein, rows):
    """Decode actual CT2 codon logits, restricting every position to synonyms."""
    target = validate_protein(protein) + "*"
    if len(rows) != len(target):
        raise ValueError("CT2 output length does not match the supplied protein and stop.")
    codons, logps = [], []
    for amino_acid, row in zip(target, rows):
        synonyms = sorted(codon for codon, aa in core.CODE.items() if aa == amino_acid)
        if set(row) != set(synonyms) or any(type(row[c]) not in (int, float) or not math.isfinite(row[c]) for c in synonyms):
            raise ValueError("Each CT2 output row must contain finite logits for all synonymous codons.")
        best = max(synonyms, key=lambda codon: row[codon])
        maximum = max(row.values())
        normalization = math.log(sum(math.exp(row[c] - maximum) for c in synonyms))
        logps.append(row[best] - maximum - normalization)
        codons.append(best)
    dna = "".join(codons)
    if core.translate(dna) != target:
        raise RuntimeError("Generated DNA failed the independent protein-preservation check.")
    return {"dna": dna, "mean_synonym_normalized_logp": sum(logps) / len(logps)}


class _RunAdapter:
    """Report per-operation forward counts while reusing the cached model."""
    def __init__(self, adapter):
        self.adapter = adapter
        self.initial_calls = adapter.calls
        self.provenance = dict(adapter.provenance)

    @property
    def calls(self):
        return self.adapter.calls - self.initial_calls

    @property
    def last_call(self):
        return self.adapter.last_call

    def propose(self, *args, **kwargs):
        return self.adapter.propose(*args, **kwargs)


class _ProgressPlanner(core.QwenPlanner):
    def __init__(self, run_dir, model, progress):
        super().__init__(run_dir, model=model)
        self.progress_callback = progress

    def plan(self, state):
        _progress(self.progress_callback, "refine", f"Planning repair round {state['round']} of {state['round_limit']}",
                  "The assistant is reviewing the measured local concerns.")
        return super().plan(state)

    def choose(self, state, candidates):
        _progress(self.progress_callback, "refine", "Comparing eligible CT2 candidates",
                  f"The assistant is choosing among {len(candidates)} protein-preserving candidates that improved the local objective.")
        return super().choose(state, candidates)


class Engine:
    def __init__(self, root: Path, output_root: Path, model="qwen3.5:122b", *,
                 adapter_factory=None, planner_factory=None, device="auto"):
        self.root = Path(root).expanduser().resolve()
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.model = model
        if device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("Choose a CT2 device: auto, cpu, mps or cuda.")
        self.device = device
        self._adapter_factory = adapter_factory or (lambda root: core.CT2Adapter(root, device=self.device))
        self._planner_factory = planner_factory or _ProgressPlanner
        self._adapter = None
        self._mapping_cache = None
        self._lock = threading.RLock()
        self._health_cache = None
        self._health_at = 0.0

    def _mapping(self):
        if self._mapping_cache is not None:
            return self._mapping_cache
        assets = core.assets_directory(self.root)
        path = assets / "source/species_to_id.json"
        manifest = core.asset_manifest(assets)
        if not path.is_file() or not manifest.is_file():
            raise FileNotFoundError("CT2's supporting assets are missing or incomplete. Restore the bundled assets or provide ct2_assets_222395/ under CT2_STUDIO_ROOT or --root. The app download does not include checkpoint weights.")
        expected = None
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                if name.strip().lstrip("*") == "source/species_to_id.json":
                    expected = digest.lower()
        if expected is None or core._ct2_sha256(path) != expected:
            raise ValueError("The CT2 species map does not match its verified asset manifest.")
        mapping = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or not mapping or any(
            not isinstance(name, str) or type(index) is not int or not 0 <= index < 26678
            for name, index in mapping.items()
        ):
            raise ValueError("The CT2 species map contains invalid host indices.")
        if mapping.get(DEFAULT_HOST["name"]) != DEFAULT_HOST["id"]:
            raise ValueError("The expected K-12 MG1655 host is absent from this CT2 release.")
        self._mapping_cache = mapping
        return mapping

    def hosts(self, query=""):
        mapping = self._mapping()
        query = str(query).strip()[:120]
        key = _host_key(query)
        if not key:
            names = [DEFAULT_HOST["name"]]
            names += [name for name in ("Saccharomyces cerevisiae", "Bacillus subtilis", "Homo sapiens") if name in mapping]
        else:
            if key in K12_ALIASES:
                names = [DEFAULT_HOST["name"]]
                names += [name for name in mapping if "escherichia coli" in name.lower() and name != names[0]]
            else:
                exact = [name for name in mapping if name.casefold() == query.casefold()]
                names = exact or [name for name in mapping if key in _host_key(name)]
        return [{"name": name, "id": mapping[name]} for name in sorted(names, key=lambda name: (name != DEFAULT_HOST["name"], len(name), name))[:20]]

    def resolve_host(self, query):
        mapping = self._mapping()
        if isinstance(query, dict):
            name, index = query.get("name"), query.get("id")
            if type(index) is not int or mapping.get(name) != index:
                raise ValueError("The selected host name and index do not match this CT2 release.")
            return {"name": name, "id": index}
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Which expression host should CT2 use?")
        query = query.strip()
        if _host_key(query) in K12_ALIASES:
            return dict(DEFAULT_HOST)
        exact = [name for name in mapping if name.casefold() == query.casefold()]
        if len(exact) == 1:
            return {"name": exact[0], "id": mapping[exact[0]]}
        matches = self.hosts(query)
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"I could not find '{query}' in this CT2 host map. Please choose a listed organism.")
        raise ValueError("Several CT2 hosts match that name. Please choose the exact organism or strain: " + "; ".join(item["name"] for item in matches[:5]))

    def health(self):
        now = time.monotonic()
        if self._health_cache is not None and now - self._health_at < 8:
            return json.loads(json.dumps(self._health_cache))
        checkpoint, checkpoint_spec = core.select_checkpoint(self.root)
        assets = core.assets_directory(self.root)
        tokenizer = assets / "source/tokenizer.json"
        legacy_tokenizer = assets / "source/CodonTransformerTokenizer.json"
        if not tokenizer.exists() and legacy_tokenizer.is_file():
            tokenizer = legacy_tokenizer
        files = [checkpoint, core.asset_manifest(assets), tokenizer,
                 assets / "candidate_model.py", assets / "candidate_collator.py", assets / "source/species_to_id.json"]
        missing = [path.name for path in files if not path.is_file()]
        ct2 = {"ready": not missing, "files_available": not missing,
               "loaded": self._adapter is not None, "runtime": "in_process",
               "detail": "Frozen CT2 is loaded." if self._adapter is not None else
                         "CT2 files are available; hashes are checked before first inference." if not missing else
                         "CT2 setup is incomplete. Place the checkpoint under your model folder's checkpoints/ directory. Missing: " + ", ".join(missing),
               "device": self.device, "checkpoint_available": checkpoint.is_file(),
               "assets_available": all(path.is_file() for path in files[1:]),
               "selected_update": checkpoint_spec["update"],
               "loaded_update": self._adapter.provenance.get("completed_updates") if self._adapter is not None else None}
        result = {"mode": "live", "ct2": ct2, "twist": {"connected": False}, "version": VERSION}
        self._health_cache, self._health_at = result, now
        return json.loads(json.dumps(result))

    def _get_adapter(self, host, progress):
        if self._adapter is None:
            _progress(progress, "ct2_load", "Loading the frozen CT2 model", "Checking the checkpoint and tokenizer before inference.")
            self._adapter = self._adapter_factory(self.root)
            self._health_cache = None
        self._adapter.use_host(host["name"], host["id"])
        return self._adapter

    def _infer_generation(self, adapter, protein):
        target = protein + "*"
        tokenizer, vocab, torch = adapter.tokenizer, adapter.vocab, adapter.torch
        tokens = [tokenizer.cls_token_id] + [vocab["__unk" if aa == "*" else aa.lower() + "_unk"] for aa in target] + [tokenizer.sep_token_id]
        if len(tokens) > 512:
            raise ValueError("The complete sequence exceeds the tested 512-position CT2 context.")
        ids = torch.full((1, 512), tokenizer.pad_token_id, dtype=torch.long, device=adapter.device)
        ids[0, :len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=adapter.device)
        attention = torch.zeros_like(ids)
        attention[0, :len(tokens)] = 1
        hosts = torch.tensor([adapter.host_id], dtype=torch.long, device=adapter.device)
        started = time.monotonic()
        with torch.inference_mode():
            logits = adapter.model(ids, attention, hosts)
            if tuple(logits.shape) != (1, 512, 90) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("CT2 returned invalid logits; no DNA was accepted.")
            logits = logits[0, 1:len(target) + 1].to("cpu").double()
        adapter.calls += 1
        rows = [{codon: float(logits[i, vocab[adapter.codon_token(codon)]]) for codon, aa in core.CODE.items() if aa == residue}
                for i, residue in enumerate(target)]
        result = decode_synonymous_argmax(protein, rows)
        result["forward_seconds"] = time.monotonic() - started
        return result

    def _new_directory(self):
        report_id = uuid.uuid4().hex
        directory = self.output_root / report_id
        directory.mkdir()
        return report_id, directory

    def _design(self, dna, protein, host, report_id, operation, provenance, previous_dna=None):
        if core.translate(dna) != protein + "*":
            raise RuntimeError("Final DNA does not exactly encode the user's protein.")
        changes = core._codon_changes(previous_dna, dna) if previous_dna else []
        return {"id": report_id, "protein": protein, "dna": dna, "host": dict(host),
                "length_nt": len(dna), "protein_length_aa": len(protein), "protein_preserved": True,
                "audit": core.audit(dna), "report_id": report_id,
                "report_url": f"/download/{report_id}/report.html", "operation": operation,
                "changes_count": len(changes), "previous_dna": previous_dna,
                "provenance": provenance, "twist_status": "not_checked"}

    def generate(self, protein, host, progress=None):
        protein = validate_protein(protein)
        host = self.resolve_host(host)
        with self._lock:
            adapter = self._get_adapter(host, progress)
            _progress(progress, "generate", "Designing DNA with CT2", "The selected organism conditions the model; only codons encoding your protein are eligible.")
            started = time.monotonic()
            result = self._infer_generation(adapter, protein)
            dna = result["dna"]
            if core.translate(dna) != protein + "*":
                raise RuntimeError("CT2 output failed protein preservation. No design was saved.")
            report_id, directory = self._new_directory()
            provenance = {"application": VERSION, "created_at": _utc(), "operation": "full_mask_synonym_restricted_argmax",
                          "translation_code": "standard genetic code",
                          "ct2": dict(adapter.provenance), "ct2_forward_calls": 1,
                          "generation": result, "protein_sha256": _sha(protein), "dna_sha256": _sha(dna),
                          "elapsed_seconds": time.monotonic() - started,
                          "interpretation": "CT2 conditional codon choice is not a measured expression prediction; local checks are not vendor acceptance."}
            design = self._design(dna, protein, host, report_id, "generate", provenance)
            _progress(progress, "review", "Reviewing the DNA sequence", "Checking local repeats, homopolymers, and GC windows; confirming the protein is unchanged.")
            self._write_generation_report(design, directory)
            self._finalize_files(design, directory)
            return design

    def refine(self, design, progress=None, feedback_text="", *, planner_factory=None, llm_metadata=None):
        if not isinstance(design, dict):
            raise ValueError("Generate a CT2 design before asking for refinement.")
        protein = validate_protein(design.get("protein", ""))
        dna = core.normalize_dna(design.get("dna", ""))
        if core.translate(dna) != protein + "*":
            raise ValueError("The selected DNA does not match the stored protein.")
        host = self.resolve_host(design["host"])
        if not isinstance(feedback_text, str) or len(feedback_text) > 10000:
            raise ValueError("Please keep manually supplied Twist feedback under 10,000 characters.")
        if llm_metadata is not None and not isinstance(llm_metadata, dict):
            raise ValueError("LLM metadata must be an object.")
        # Credentials and arbitrary caller fields never enter scientific reports.
        llm = {key: value for key, value in (llm_metadata or {}).items()
               if key in {"provider", "model", "base_url", "structured_output"} and isinstance(value, str)}
        model = llm.get("model") or self.model
        llm.setdefault("model", model)
        with self._lock:
            adapter = self._get_adapter(host, progress)
            report_id, directory = self._new_directory()
            _progress(progress, "refine", "Preparing a protein-preserving refinement", "The assistant will choose bounded CT2 repairs. The best validated DNA is retained if progress stops.")
            planner = (planner_factory or self._planner_factory)(directory, model, progress)
            configuration = {"max_rounds": 6, "stall_limit": 3, "seed": 20261130,
                             "host": host["name"], "host_id": host["id"], "llm": llm,
                             "manual_twist_feedback": feedback_text, "source_design_id": design["id"],
                             "local_targets": core.LIMITS, "shortlist_size": 6,
                             "application": VERSION, "core_sha256": core._ct2_sha256(Path(core.__file__))}
            data = core.run_repair(dna, directory, configuration, planner, lambda: _RunAdapter(adapter))
            candidate = data["current_dna"]
            # run_repair preserves the controlled exception type prefix. A
            # provider failure does not invalidate the cached CT2 adapter.
            error = data.get("error")
            error_component = "model_provider" if isinstance(error, str) and error.startswith("ProviderError:") else "unknown" if error else None
            repair_scope = {"method": "local_insert_heuristics", "vendor_coordinates_mapped": False}
            provenance = {"application": VERSION, "created_at": _utc(), "operation": "llm_guided_ct2_refinement",
                          "translation_code": "standard genetic code",
                          "source_design_id": design["id"], "source_dna_sha256": _sha(dna),
                          "ct2": dict(adapter.provenance), "ct2_forward_calls": data["ct2_forward_calls"],
                          "llm": llm, "rounds": len(data["rounds"]), "status": data["status"],
                          "elapsed_seconds": data["elapsed_seconds"], "dna_sha256": _sha(candidate),
                          "protein_sha256": _sha(protein), "manual_feedback_supplied": bool(feedback_text),
                          "error_component": error_component, "repair_scope": dict(repair_scope)}
            new_design = self._design(candidate, protein, host, report_id, "refine", provenance, dna)
            new_design["status"] = data["status"]
            new_design["error"] = error
            new_design["error_component"] = error_component
            data["error_component"] = error_component
            data["chat_demo"] = {"design_id": report_id, "source_design_id": design["id"], "host": host,
                                 "protein": protein, "manual_feedback_used_as": "unverified context only" if feedback_text else "not supplied",
                                 "error_component": error_component, "repair_scope": dict(repair_scope)}
            core._dump(directory / "report.json", data)
            self._finalize_files(new_design, directory, preserve_changes=True)
            _progress(progress, "complete", "Refinement report is ready", core.STATUS_LABELS.get(data["status"], data["status"]))
            return new_design

    def review(self, design):
        protein = validate_protein(design.get("protein", ""))
        dna = core.normalize_dna(design.get("dna", ""))
        if core.translate(dna) != protein + "*":
            raise ValueError("The selected DNA does not encode the stored protein.")
        return core.audit(dna)

    def _finalize_files(self, design, directory, preserve_changes=False):
        (directory / "protein.fasta").write_text(">user_supplied_protein\n" + design["protein"] + "\n", encoding="utf-8")
        (directory / "candidate.fasta").write_text(">CT2_" + design["id"] + "\n" + design["dna"] + "\n", encoding="utf-8")
        (directory / "candidate_dna.txt").write_text(design["dna"] + "\n", encoding="utf-8")
        if not preserve_changes:
            (directory / "changes.tsv").write_text("codon\tstart_nt\tend_nt\tamino_acid\tbefore\tafter\n", encoding="utf-8")
        core._dump(directory / "design.json", design)
        with zipfile.ZipFile(directory / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.name != "bundle.zip":
                    archive.write(path, arcname=path.name)

    def _write_generation_report(self, design, directory):
        report = {"type": "ct2_protein_to_dna_generation", "version": VERSION,
                  "created_at": _utc(), "design": design, "local_targets": core.LIMITS,
                  "twist": {"status": "not_checked", "live_calls": 0},
                  "limitations": ["The coding insert was checked without vector, adapter, or homology-arm context.",
                                  "Translation and synonymous choices use the standard genetic code; alternative nuclear or organellar genetic codes are not supported.",
                                  "Local thresholds are heuristics and do not reproduce Twist's proprietary scoring.",
                                  "Host-conditioned codon generation does not establish improved expression.",
                                  "The selected frozen checkpoint is intermediate update " + str(design["provenance"].get("ct2", {}).get("completed_updates", "unknown")) + ", not a claim of completed training."]}
        core._dump(directory / "report.json", report)
        audit = design["audit"]
        metrics = audit["metrics"]
        rows = []
        for issue in audit["issues"]:
            span = f"{issue['start']}–{issue['end']}"
            if "other_start" in issue:
                span += f" and {issue['other_start']}–{issue['other_end']}"
            rows.append([issue["kind"].replace("_", " "), span,
                         {key: value for key, value in issue.items() if key not in ("kind", "start", "end", "other_start", "other_end")}])
        issues_html = core._table(["Potential concern", "Insert bases (1-based inclusive)", "Local measurement"], rows) if rows else \
            '<p>No concerns were found under the stated local checks.</p>'
        measurements = core._table(["Measurement", "Result"], [
            ["Protein length", f"{design['protein_length_aa']} amino acids"],
            ["DNA length including stop", f"{design['length_nt']} nt"],
            ["Protein preservation", "Exact match"], ["GC content", f"{metrics['gc_percent']}%"],
            ["Longest homopolymer", f"{metrics['homopolymer_max_nt']} nt"],
            ["Longest non-overlapping direct repeat", f"{metrics['direct_repeat_max_nt']} nt"],
            ["Local issue groups", metrics["issue_count"]]])
        e = html.escape
        body = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CodonTransformer Robot design report</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#193149;background:#f3f6fa;margin:0}}main{{max-width:1050px;margin:auto;padding:36px 22px}}h1{{line-height:1.2}}h2{{font-size:21px}}section{{background:white;padding:24px;border:1px solid #dfe6ee;border-radius:14px;margin:20px 0}}.badge{{background:#fff4db;padding:12px 16px;border-radius:8px}}.muted{{color:#62738a}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #e5eaf2}}th{{background:#eef3fa}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fb;padding:16px;border-radius:9px;font-size:13px}}a{{color:#244fc3}}.sequence{{letter-spacing:.04em}}@media print{{body{{background:white}}section{{break-inside:avoid}}}}</style></head><body><main>
<p class="muted">CODONTRANSFORMER ROBOT · DESIGN REPORT</p><h1>Protein to host-conditioned DNA</h1><p>{e(design['host']['name'])} · CT2 host index {design['host']['id']}</p>
<div class="badge"><strong>Local sequence review complete.</strong> Twist assessment has not been performed.</div>
<section><h2>What happened</h2><p>The submitted protein was encoded with amino-acid-specific mask tokens. Frozen CT2 produced codon logits conditioned on the chosen host. At each position, decoding selected the highest-scoring codon among those encoding the required amino acid. An independent standard-code translation then confirmed exact protein preservation.</p><p>One CT2 forward pass was performed. No model was trained, and the local review did not submit DNA to Twist.</p>{measurements}</section>
<section><h2>Potential synthesis concerns</h2><p>These are local heuristics on the coding insert. They are not vendor warnings or a prediction of vendor acceptance.</p>{issues_html}<details><summary>Exact local thresholds</summary><pre>{e(json.dumps(core.LIMITS,indent=2))}</pre></details></section>
<section><h2>Your protein</h2><pre class="sequence">{e(design['protein'])}</pre><h2>CT2 DNA candidate</h2><pre class="sequence">{e(design['dna'])}</pre><p><a href="candidate.fasta">DNA FASTA</a> · <a href="protein.fasta">Protein FASTA</a> · <a href="candidate_dna.txt">Plain DNA</a> · <a href="report.json">Complete data</a></p></section>
<section><h2>What to do next</h2><p>You can ask the chat to refine this candidate while preserving the protein. After choosing a candidate, assess it in the intended Twist product and vector configuration. Expression performance requires its own evaluation.</p></section>
<section><h2>Provenance</h2><pre>{e(json.dumps(design['provenance'],indent=2))}</pre><h2>Interpretation limits</h2><ul>{''.join('<li>'+e(item)+'</li>' for item in report['limitations'])}</ul></section>
</main></body></html>'''
        (directory / "report.html").write_text(body, encoding="utf-8")
