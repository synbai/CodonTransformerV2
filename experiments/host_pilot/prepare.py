"""Cache frozen CT2 prediction scores on a pinned four-host native-gene panel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile

from cohort import COHORT_SHA, cohort_files

import numpy as np


# These names, assemblies and model IDs come from the released mapping + cohort.
PANEL = {
    "Arabidopsis thaliana": ("GCF_000001735.4", 2111),
    "Caenorhabditis elegans": ("GCF_000002985.6", 3918),
    "Chlamydomonas reinhardtii": ("GCF_000002595.2", 5069),
    "Saccharomyces cerevisiae S288C": ("GCF_000146045.2", 21095),
}
CODON_INDEX = {"".join(t): i for i, t in enumerate(itertools.product("ACGT", repeat=3))}
SCHEMA = "ct2-four-host-cache-v1"
N_FIT, N_TEST = 70, 30


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_text(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def select_panel(assets):
    from candidate_collator import CODE
    cohort, _ = cohort_files(assets)
    proteins = defaultdict(dict)
    qc = Counter()
    with gzip.open(cohort, mode="rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            species = row["species"]
            if species not in PANEL:
                continue
            if (row["genome_id"], row["species_id"]) != PANEL[species]:
                raise ValueError(f"Unexpected assembly or species ID for {species}")
            if row["cohort"] != "legacy_common_valid" or row["source_protocol"] != "legacy_fixed_prefix2046_no_stop_v1":
                raise ValueError("Unexpected native cohort protocol")
            if row["source_was_truncated"] or row["native_qc_status"] != "accepted" or row["native_ignored_positions"]:
                qc["incomplete_or_unverified"] += 1
                continue
            protein, dna = row["protein_sequence"], row["native_dna"]
            # Some source rows include a terminal stop and some omit it. The pilot
            # scores the native, standard-code sense codons only in both cases.
            if len(dna) == len(protein) * 3 + 3 and CODE.get(dna[-3:]) == "*":
                dna = dna[:-3]
            if (len(dna) != 3 * len(protein) or not 1 <= len(protein) <= 2046
                    or any(CODE.get(dna[3*i:3*i+3]) != aa or aa == "*" for i, aa in enumerate(protein))):
                qc["unaligned"] += 1
                continue
            if sum(aa not in "MW" for aa in protein) < 40:
                qc["too_few_variable_sites"] += 1
                continue
            gene = digest_text(protein)
            entries = proteins[gene]
            old = entries.get(species)
            if old is None or row["eval_id"] < old["eval_id"]:
                entries[species] = {**row, "native_dna": dna, "gene": gene}
    candidates = defaultdict(list)
    for gene, hosts in proteins.items():
        if len(hosts) == 1:
            host, row = next(iter(hosts.items()))
            candidates[host].append(row)
        else:
            qc["shared_exact_protein_excluded"] += 1
    chosen = []
    for host in PANEL:
        ordered = sorted(candidates[host], key=lambda r: digest_text("ct2-pilot-order-v1:" + r["gene"]))
        if len(ordered) < N_FIT + N_TEST:
            raise ValueError(f"{host}: {len(ordered)} distinct eligible genes; expected at least {N_FIT+N_TEST}")
        for i, row in enumerate(ordered[:N_FIT+N_TEST]):
            chosen.append({**row, "split": "train" if i < N_FIT else "test"})
    return chosen, dict(qc), {host: len(candidates[host]) for host in PANEL}


def score_modes(record, model, tokenizer, condition_ids, device, collator):
    """Emit compact per-site alternative logits and native full-vocabulary NLL sums."""
    import torch
    from candidate_collator import CODE, codon_token, stable_seed
    vocab = tokenizer.get_vocab()
    protein = record["protein_sequence"]
    dna = record["native_dna"]
    codons = [dna[3*i:3*i+3] for i in range(len(protein))]
    native = [vocab[codon_token(c)] for c in codons]
    full = torch.tensor([[tokenizer.cls_token_id, *[vocab[a.lower()+"_unk"] for a in protein],
                          tokenizer.sep_token_id]])
    wid = str(record["eval_id"]) + ":0"
    partial = collator([{"token_ids": native, "species_id": record["species_id"], "identity": wid}],
                       2048, 0., stable_seed("ct2-eval-mask:" + wid), 0)
    partial_positions = (partial["labels"][0, 1:1+len(protein)] != -100).nonzero().flatten().tolist()
    families = {aa: sorted(c for c, residue in CODE.items() if residue == aa) for aa in set(protein)}
    sids = torch.tensor(condition_ids, dtype=torch.long, device=device)
    for mode, tokens, positions in (("full", full, range(len(protein))),
                                   ("partial", partial["input_ids"][:, :len(protein)+2], partial_positions)):
        sites = [i for i in positions if len(families[protein[i]]) > 1]
        if not sites:
            raise ValueError(f"No variable masked codons for {record['eval_id']} in {mode}")
        targets = np.empty(len(sites), np.int64)
        codon_ids = np.full((len(sites), 6), -1, dtype=np.int16)
        token_ids = np.zeros_like(codon_ids, dtype=np.int64)
        for k, i in enumerate(sites):
            family = families[protein[i]]
            codon_ids[k, :len(family)] = [CODON_INDEX[c] for c in family]
            token_ids[k, :len(family)] = [vocab[codon_token(c)] for c in family]
            targets[k] = family.index(codons[i])
        inputs = tokens.to(device).expand(len(sids), -1).contiguous()
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with torch.inference_mode(), autocast:
            raw = model(inputs, torch.ones_like(inputs), sids)
        if raw.shape != (len(sids), tokens.shape[1], len(vocab)):
            raise ValueError("Unexpected model output shape")
        selected = raw[:, torch.tensor(sites, device=device) + 1].float()
        if not torch.isfinite(selected).all():
            raise ValueError("Nonfinite frozen checkpoint prediction")
        lookup = torch.from_numpy(token_ids).to(device).expand(len(sids), -1, -1)
        scores = torch.gather(selected, 2, lookup)
        true_tokens = torch.tensor([native[i] for i in sites], device=device)[None, :, None].expand(len(sids), -1, -1)
        nll = torch.logsumexp(selected, dim=-1) - torch.gather(selected, 2, true_tokens).squeeze(-1)
        compact = scores.cpu().numpy()
        compact[:, codon_ids == -1] = -np.inf
        yield mode, dict(logits=compact, target=targets, codon_ids=codon_ids,
                         raw_vocab_nll_sum=nll.double().sum(1).cpu().numpy())


def load_model(production, source_run, checkpoint, device):
    sys.path.insert(0, str(production))
    from candidate_model import (UNKNOWN_SPECIES, build_from_state, tokenizer_at,
                                 validate_plan_identity, validate_repo)
    from execution_profile import assert_profile, configure, validate_snapshot
    from production_trainer import read_checkpoint, validate_progress

    plan = json_read(source_run / "finite_plan.json")
    release = json_read(source_run / "release.json")
    validate_plan_identity(plan)
    repo, _ = validate_repo(plan["source"])
    state = read_checkpoint(checkpoint)
    validate_progress(state, plan, "production", release["release_id"])
    validate_snapshot(state["execution_settings"])
    receipt = json_read(checkpoint.with_suffix(checkpoint.suffix + ".sha256.json"))
    for key in ("completed_updates", "release_id", "plan_identity"):
        if key in receipt and receipt[key] != state[key]:
            raise ValueError("Pinned receipt disagrees with checkpoint: " + key)
    tokenizer = tokenizer_at(repo)
    configure(require_workspace=device.type == "cuda")
    model = build_from_state(state["model_config"], state["state_dict"], state["species_embed_scale"],
                             tokenizer, device).eval().requires_grad_(False)
    metadata = {k: state[k] for k in ("completed_updates", "plan_identity", "release_id", "stage", "stage_step")}
    metadata.update(sha256=receipt["sha256"], bytes=checkpoint.stat().st_size, pinned_path=str(checkpoint))
    metadata["execution_profile"] = assert_profile(model)
    mapping = json_read(repo / "source/species_to_id.json")
    for host, (_, model_id) in PANEL.items():
        if mapping.get(host) != model_id:
            raise ValueError("Species mapping does not match the pinned panel")
    return model, tokenizer, [mapping[h] for h in PANEL] + [UNKNOWN_SPECIES], metadata


def score_panel(cache, records, model, tokenizer, condition_ids, device, metadata, qc, eligible):
    from candidate_collator import CandidateCollator
    files, hashes, sample_info = [], {}, []
    collator = CandidateCollator(tokenizer, seed=20261027, rank=0, stage=0, unknown_probability=0.)
    for i, record in enumerate(records):
        if i % 25 == 0:
            print(f"Scoring gene {i+1}/{len(records)}", flush=True)
        gene, host = record["gene"], list(PANEL).index(record["species"])
        for mode, arrays in score_modes(record, model, tokenizer, condition_ids, device, collator):
            filename = f"{gene}.{mode}.npz"
            np.savez_compressed(cache / filename, **arrays, gene=gene, mode=mode, split=record["split"], native_host=host)
            files.append(filename)
            hashes[filename] = sha(cache / filename)
        sample_info.append({k: record[k] for k in ("gene", "species", "species_id", "genome_id", "protein_id", "eval_id", "split")})
    manifest = dict(format=SCHEMA, hosts=list(PANEL), model_species_ids=condition_ids,
                    files=files, sha256_by_file=hashes, checkpoint=metadata, samples=sample_info,
                    cohort_sha256=COHORT_SHA, src_cohort="legacy_common_valid",
                    qc_exclusions=qc, eligible_distinct_proteins=eligible,
                    fit_genes_per_species=N_FIT, test_genes_per_species=N_TEST,
                    scoring="Conditional softmax among synonymous codons; 2+ synonyms, accepted native sense positions.",
                    raw_vocab_nll_sum="Additional frozen CT2 all-90-token NLL sums on the same pilot sites; no legacy headline comparability.",
                    mask="Released partial collator at width 2048; model input trimmed after SEP. Full protein, no terminal stop.",
                    split="Fixed split of historical benchmark for this probe; independent of probe fitting by exact protein, not homology-clustered.")
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run-dir", "production", "source-run", "checkpoint"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    cache = args.run_dir.resolve() / "cache"
    checkpoint = args.checkpoint.resolve()
    production = args.production.resolve()
    if cache.exists():
        manifest = json_read(cache / "manifest.json")
        if (manifest.get("format") != SCHEMA or manifest["checkpoint"]["sha256"] != sha(checkpoint)
                or len(manifest["files"]) != (N_FIT+N_TEST)*len(PANEL)*2 or
                any(sha(cache / fn) != manifest["sha256_by_file"][fn] for fn in manifest["files"])):
            raise ValueError("Existing cache failed validation; use a new run directory")
        print("Validated completed cache", cache)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen CT2 scoring requires the scheduled GPU")
    device = torch.device("cuda")
    model, tokenizer, conditions, meta = load_model(production, args.source_run.resolve(), checkpoint, device)
    records, qc, eligible = select_panel(production / "evaluation_assets")
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix="prepare-") as staging:
        stage = Path(staging) / "cache"
        stage.mkdir()
        score_panel(stage, records, model, tokenizer, conditions, device, meta, qc, eligible)
        stage.rename(cache)
    print(f"Cached {len(records)} distinct native proteins for checkpoint {meta['completed_updates']}", flush=True)


if __name__ == "__main__":
    main()
