"""Build the one shared native-CDS panel used by all continuation branches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from pilot_reference import COHORT_SHA, PANEL, cohort_files, select_panel, sha

FORMAT = "ct2-four-host-training-panel-v1"
TRAIN, VAL, TEST_MAX, TEST_MIN = 512, 64, 64, 12
MAX_LENGTH = 510
SIDS = {v[1]: k for k, v in PANEL.items()}


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def protein_text(s):
    return "".join(s.split()).upper().removesuffix("*").removesuffix("_") if isinstance(s, str) else ""


def native_row(host, protein, dna, eval_id):
    from candidate_collator import CODE
    protein = protein_text(protein)
    if not 40 <= len(protein) <= MAX_LENGTH or sum(a not in "MW" for a in protein) < 40:
        return None
    if not isinstance(dna, str):
        return None
    dna = "".join(dna.split()).upper().replace("U", "T")
    if len(dna) == 3 * len(protein) + 3 and CODE.get(dna[-3:]) == "*":
        dna = dna[:-3]
    if len(dna) != 3 * len(protein) or any(
        a == "*" or CODE.get(dna[3*i:3*i+3]) != a for i, a in enumerate(protein)
    ):
        return None
    return dict(gene=hash_text(protein), eval_id=eval_id, species=host,
                species_id=PANEL[host][1], protein_sequence=protein, native_dna=dna)


def evaluation_panel(assets, current_path=None):
    # Replay the prior deterministic selection, including all 280 calibration and 120 test proteins.
    initial, _, _ = select_panel(assets)
    used = {r["gene"] for r in initial}
    current = set()
    if current_path is not None:
        with current_path.open(encoding="utf-8") as f:
            for line in f:
                current.add(hash_text(protein_text(json.loads(line)["protein_sequence"])))
    source, hash_index = cohort_files(assets)
    legacy = set()
    if hash_index is not None:
        with gzip.open(hash_index, mode="rt", encoding="ascii") as stream:
            legacy.update(line.strip() for line in stream)
    candidates = {}
    conflicting_hosts = set()
    with gzip.open(source, mode="rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gene = hash_text(protein_text(r["protein_sequence"]))
            if hash_index is None:
                legacy.add(gene)
            host = r["species"]
            if host not in PANEL or gene in used or gene in current:
                continue
            if (r["genome_id"], r["species_id"]) != PANEL[host]:
                raise ValueError("Native legacy genome or host ID differs: " + host)
            if r["source_was_truncated"] or r["native_qc_status"] != "accepted" or r["native_ignored_positions"]:
                continue
            row = native_row(host, r["protein_sequence"], r["native_dna"], r["eval_id"])
            if row is None:
                continue
            old = candidates.get(gene)
            if old and old["species"] != host:
                conflicting_hosts.add(gene)
            if old is None or row["eval_id"] < old["eval_id"]:
                candidates[gene] = row
    test = []
    for host in PANEL:
        eligible = [r for gene, r in candidates.items() if r["species"] == host and gene not in conflicting_hosts]
        eligible.sort(key=lambda r: hash_text("ct2-new-test:" + r["gene"]))
        if len(eligible) < TEST_MIN:
            raise ValueError(f"Only {len(eligible)} untouched eligible test genes for {host} (minimum {TEST_MIN})")
        test.extend(eligible[:TEST_MAX])
    return test, legacy | current, len(used)


def scan_one(row, data_root, cache_dir, policy_key):
    # Resume from an immutable shard result. All new reads exhaust the verified production iterator.
    from finite_pipeline import _raw_records
    stem = Path(row["name"]).name
    if stem != row["name"]:
        raise ValueError("Unexpected training shard name")
    path = Path(cache_dir) / (stem + ".json")
    if path.exists():
        entry = read(path)
        if (entry["source"] != row["compressed_sha256"] or entry["policy"] != policy_key or
                entry["checksum"] != hash_text(compact(entry["rows"]))):
            raise ValueError("Damaged cached selection receipt for " + stem)
        return entry["rows"]
    records = {}
    for key, doc in _raw_records(Path(data_root) / stem, row):
        value = doc.get("species")
        host = SIDS.get(value) if type(value) is int else value if isinstance(value, str) and value in PANEL else None
        if host is None:
            continue
        dna = doc.get("dna_sequence") or doc.get("seq") or doc.get("dna") or doc.get("sequence")
        record = native_row(host, doc.get("protein_sequence"), dna, f"train:{stem}:{key}")
        if record is not None:
            pair = (host, record["gene"])
            old = records.get(pair)
            if old is None or record["eval_id"] < old["eval_id"]:
                records[pair] = record
    selected = list(records.values())
    payload = dict(source=row["compressed_sha256"], policy=policy_key,
                   checksum=hash_text(compact(selected)), rows=selected)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(payload, f, ensure_ascii=True, separators=(",", ":"))
        tmp = Path(f.name)
    os.replace(tmp, path)
    return selected


def split_training(plan, blocked, scan_dir, workers, n_train=TRAIN, n_val=VAL, group_size=32):
    # Fixed groups make selection independent of Slurm core count, worker order and retries.
    ordered = sorted(plan["shards"], key=lambda r: hash_text("ct2-native-shards-v1:" + r["name"]))
    scan_dir.mkdir(exist_ok=True)
    policy_key = sha(__file__)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    by_gene = {}
    conflicting = set()
    counts = Counter()
    scanned = []
    try:
        for off in range(0, len(ordered), group_size):
            group = ordered[off:off+group_size]
            args = [(row, plan["data_root"], str(scan_dir), policy_key) for row in group]
            if pool is None:
                groups = (scan_one(*a) for a in args)
            else:
                jobs = [pool.submit(scan_one, *a) for a in args]
                groups = (j.result() for j in jobs)
            for rows in groups:
                for row in rows:
                    gene, host = row["gene"], row["species"]
                    if gene in blocked or gene in conflicting:
                        continue
                    old = by_gene.get(gene)
                    if old and old["species"] != host:
                        counts[old["species"]] -= 1
                        del by_gene[gene]
                        conflicting.add(gene)
                    elif old is None:
                        by_gene[gene] = row
                        counts[host] += 1
                    elif row["eval_id"] < old["eval_id"]:
                        by_gene[gene] = row
            scanned.extend(dict(name=r["name"], sha256=r["compressed_sha256"]) for r in group)
            print(f"Verified {len(scanned)}/{len(ordered)} shards; unique eligible genes {dict(counts)}", flush=True)
            if all(counts[h] >= n_train+n_val for h in PANEL):
                break
    finally:
        if pool is not None:
            pool.shutdown()
    if any(counts[h] < n_train+n_val for h in PANEL):
        raise ValueError(f"Source exhausted before quotas. Need {n_train+n_val} per host, found {dict(counts)}")
    train, val = [], []
    for h in PANEL:
        host_rows = [r for r in by_gene.values() if r["species"] == h]
        host_rows.sort(key=lambda r: hash_text("ct2-native-split-v1:" + r["gene"]))
        val.extend(host_rows[:n_val])
        train.extend(host_rows[n_val:n_val+n_train])
    return train, val, scanned


def load_split(run_dir, split):
    run = Path(run_dir)
    if split not in ("train", "val", "test"):
        raise ValueError("Unrecognized split")
    manifest = read(run / "panel/manifest.json")
    path = run / "panel" / (split + ".jsonl")
    if (manifest["format"] != FORMAT or manifest["hosts"] != list(PANEL) or
            manifest["checkpoint_sha256"] != read(run / "pin.json")["sha256"] or
            sha(path) != manifest["sha256"][split]):
        raise ValueError("Panel source, pinned checkpoint or split checksum differs")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if not rows or len(rows) != len({r["gene"] for r in rows}):
        raise ValueError(f"Empty split or repeated protein in {split}")
    if dict(Counter(r["species"] for r in rows)) != manifest["counts"][split]:
        raise ValueError("Panel split counts differ")
    for row in rows:
        if PANEL[row["species"]][1] != row["species_id"] or hash_text(row["protein_sequence"]) != row["gene"]:
            raise ValueError("Stored panel record identity differs")
    return rows


def build(run):
    pin = read(run / "pin.json")
    source, source_run = Path(pin["production"]), Path(pin["source_run"])
    sys.path.insert(0, str(source))
    from finite_pipeline import _check_plan
    from prepare_evaluation import SOURCE_HASHES
    plan = read(source_run / "finite_plan.json")
    _check_plan(plan)
    if plan["identity"] != pin["plan_identity"]:
        raise ValueError("Training inventory and pinned checkpoint disagree")
    if (run / "panel").exists():
        for name in ("train", "val", "test"):
            load_split(run, name)
        print("Verified existing shared panel", flush=True)
        return
    repo = Path(plan["source"]["repo"])
    current_path = repo / "source/eval_panel.jsonl"
    mapping_path = repo / "source/species_to_id.json"
    if sha(current_path) != SOURCE_HASHES["current_panel"] or sha(mapping_path) != SOURCE_HASHES["mapping"]:
        raise ValueError("Current production evaluation panel or mapping changed")
    mapping = read(mapping_path)
    if any(mapping.get(k) != v[1] for k, v in PANEL.items()):
        raise ValueError("Production species IDs differ from fixed four-host mapping")
    test, blocked, old_count = evaluation_panel(source / "evaluation_assets", current_path)
    workers = max(1, min(32, int(os.getenv("SLURM_CPUS_PER_TASK", "1"))))
    train, val, scanned = split_training(plan, blocked, run / "panel_scan", workers)
    splits = dict(train=train, val=val, test=test)
    genes = [r["gene"] for rows in splits.values() for r in rows]
    if len(genes) != len(set(genes)):
        raise ValueError("Exact protein overlap across splits")
    with tempfile.TemporaryDirectory(dir=run, prefix="building-panel-") as temp:
        stage = Path(temp) / "panel"
        stage.mkdir()
        hashes, counts = {}, {}
        for name, rows in splits.items():
            path = stage / (name + ".jsonl")
            with path.open("w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(compact(row)+"\n")
            hashes[name] = sha(path)
            counts[name] = dict(Counter(r["species"] for r in rows))
        manifest = dict(format=FORMAT, hosts=list(PANEL), sha256=hashes, counts=counts,
                        checkpoint_sha256=pin["sha256"], finite_plan_identity=plan["identity"],
                        scanned_training_shards=scanned, current_eval_source_sha256=sha(current_path),
                        legacy_test_source_sha256=COHORT_SHA, prior_pilot_excluded=old_count,
                        blocked_eval_proteins=len(blocked), max_sense_codons=MAX_LENGTH,
                        validation_source="separate fine-tuning validation genes from official pretraining train shards",
                        test_source="original historical common-valid test set; exact prior pilot and current panel excluded",
                        limitations="Exact protein splits; no homolog-family grouping or decontamination of the already pretrained backbone")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        stage.rename(run / "panel")
    print("Panel complete:", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    build(parser.parse_args().run_dir.resolve())
