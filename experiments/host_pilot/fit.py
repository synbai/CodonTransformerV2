"""Fit and compare small predictive readouts on a fixed frozen CT2 cache."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from prepare import PANEL


UNKNOWN = "__unknown__"
EPOCHS = 10
BATCH = 16
LR = 0.025
L2 = 0.001
CONTRAST_WEIGHT = 0.05
TEMPERATURE = 0.1
SEED = 24651


@dataclass
class Record:
    gene: str
    host: int
    mode: str
    split: str
    logits: torch.Tensor
    codons: torch.Tensor
    target: torch.Tensor


def load_cache(cache):
    manifest_bytes = (cache / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    hosts = manifest["hosts"]
    if hosts != list(PANEL):
        raise ValueError("Cache does not use the fixed four-host panel and host order")
    hashes = manifest.get("sha256_by_file")
    if hashes is not None and set(hashes) != set(manifest["files"]):
        raise ValueError("Incomplete cache file hashes")
    records = []
    by_gene, seen = {}, set()
    for filename in manifest["files"]:
        path = (cache / filename).resolve()
        if cache.resolve() not in path.parents:
            raise ValueError("Cache entry outside cache directory")
        payload = path.read_bytes()
        if hashes is not None and hashlib.sha256(payload).hexdigest() != hashes[filename]:
            raise ValueError(f"Cache file hash mismatch: {filename}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            gene = str(data["gene"].item())
            host = int(data["native_host"].item())
            mode = str(data["mode"].item())
            split = str(data["split"].item())
            logits = torch.from_numpy(data["logits"].astype(np.float32, copy=False))
            codons = torch.from_numpy(data["codon_ids"].astype(np.int64, copy=False))
            target = torch.from_numpy(data["target"].astype(np.int64, copy=False))
        if not gene or not 0 <= host < len(hosts) or mode not in ("full", "partial") or split not in ("train", "test"):
            raise ValueError(f"Invalid labels in {filename}")
        if (gene, mode) in seen or by_gene.setdefault(gene, (host, split)) != (host, split):
            raise ValueError(f"Repeated or inconsistent split/host for gene {gene}")
        seen.add((gene, mode))
        if codons.ndim != 2 or not 2 <= codons.shape[1] <= 6 or not len(codons):
            raise ValueError(f"Invalid synonymous candidate set in {filename}")
        if tuple(logits.shape) != (len(hosts) + 1, *codons.shape) or tuple(target.shape) != (len(codons),):
            raise ValueError(f"Incompatible score dimensions in {filename}")
        valid = codons >= 0
        if ((codons < -1) | (codons >= 64)).any() or (valid.sum(dim=1) < 2).any():
            raise ValueError(f"Invalid codon IDs in {filename}")
        if ((target < 0) | (target >= codons.shape[1])).any() or not valid.gather(1, target[:, None]).all():
            raise ValueError(f"Invalid observed codon column in {filename}")
        if not torch.isfinite(logits[:, valid]).all():
            raise ValueError(f"Nonfinite synonymous logits in {filename}")
        # Normalize the K dimension for efficient minibatch concatenation.
        padding = 6 - codons.shape[1]
        if padding:
            codons = torch.nn.functional.pad(codons, (0, padding), value=-1)
            logits = torch.nn.functional.pad(logits, (0, padding))
        records.append(Record(gene, host, mode, split, logits, codons, target))
    if len(seen) != len(by_gene) * 2:
        raise ValueError("A gene lacks full or partial mask scores")
    strata = {(record.host, record.split) for record in records}
    if strata != {(h, s) for h in range(len(hosts)) for s in ("train", "test")}:
        raise ValueError("Every host needs separate fitting and test genes")
    records.sort(key=lambda row: (row.gene, row.mode))
    return manifest, hashlib.sha256(manifest_bytes).hexdigest(), records


def site_losses(raw, codons, target, offsets=None):
    # Compute only synonymous-site prediction scores; never produce a sequence.
    scores = raw if offsets is None else raw + offsets[:, codons.clamp_min(0)]
    scores = scores.masked_fill(codons[None] < 0, -torch.inf)
    observed = scores.gather(2, target[None, :, None].expand(scores.shape[0], -1, 1)).squeeze(2)
    return torch.logsumexp(scores, dim=2) - observed


def train_head(records, n_hosts, arm):
    train = [record for record in records if record.split == "train"]
    shared = torch.zeros(64, requires_grad=True)
    residual = torch.zeros(n_hosts, 64, requires_grad=arm != "shared")
    params = [shared] if arm == "shared" else [shared, residual]
    optimizer = torch.optim.Adam(params, lr=LR)
    rng = np.random.default_rng(SEED)
    history = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(train), BATCH):
            rows = [train[i] for i in order[start:start + BATCH]]
            sizes = [len(row.target) for row in rows]
            observed_hosts = torch.tensor([row.host for row in rows], dtype=torch.long)
            sizes_tensor = torch.tensor(sizes, dtype=torch.long)
            groups = torch.arange(len(rows)).repeat_interleave(sizes_tensor)
            offsets = shared + torch.cat((residual, shared.new_zeros(1, 64)))
            per_site = site_losses(torch.cat([row.logits for row in rows], dim=1),
                                   torch.cat([row.codons for row in rows]),
                                   torch.cat([row.target for row in rows]), offsets)
            mean_nll = torch.zeros(n_hosts + 1, len(rows)).index_add(1, groups, per_site) / sizes_tensor
            own = mean_nll[observed_hosts, torch.arange(len(rows))]
            # Equal weight per gene/mode and explicit supervision of unknown, in every trained arm.
            loss = (own.mean() + mean_nll[-1].mean()) / 2
            if arm == "contrastive":
                species_scores = -mean_nll[:n_hosts].T / TEMPERATURE
                loss = loss + CONTRAST_WEIGHT * torch.nn.functional.cross_entropy(species_scores, observed_hosts)
            loss = loss + L2 * sum(p.square().mean() for p in params)
            if not math.isfinite(loss.item()):
                raise ValueError("Nonfinite training objective")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append((len(rows), loss.item()))
        history.append(sum(n * loss for n, loss in losses) / len(train))
    return (shared + torch.cat((residual, shared.new_zeros(1, 64)))).detach(), history


def frequency_logits(records, n_hosts):
    counts = torch.zeros(n_hosts, 64, dtype=torch.float64)
    for row in records:
        if row.split == "train" and row.mode == "full":
            observed = row.codons.gather(1, row.target[:, None]).flatten()
            counts[row.host] += torch.bincount(observed, minlength=64)
    # One Jeffreys pseudocount per codon, also for the pooled table.
    return (torch.cat((counts, counts.sum(dim=0, keepdim=True))) + 0.5).log()


def atomic_write(path, write):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            write(stream)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def score_arm(run_dir, arm, manifest, manifest_sha, records):
    hosts = manifest["hosts"]
    offsets, history = None, []
    if arm in ("shared", "host", "contrastive"):
        offsets, history = train_head(records, len(hosts), arm)
    table = frequency_logits(records, len(hosts)) if arm == "tables" else None
    directory = run_dir / "arms" / arm
    directory.mkdir(parents=True, exist_ok=True)
    score_path = directory / "scores.csv"

    def write_scores(stream):
        writer = csv.writer(stream)
        writer.writerow(["arm", "gene", "host", "mode", "condition", "n_tokens", "nll_sum"])
        with torch.no_grad():
            for row in records:
                if row.split != "test":
                    continue
                raw = row.logits.double() if table is None else table[:, row.codons.clamp_min(0)]
                nll_sum = site_losses(raw, row.codons, row.target, offsets).sum(dim=1).tolist()
                for condition, nll in zip([*hosts, UNKNOWN], nll_sum):
                    if not math.isfinite(nll):
                        raise ArithmeticError(f"Nonfinite score {arm}/{row.gene}/{condition}")
                    writer.writerow([arm, row.gene, hosts[row.host], row.mode,
                                     condition, len(row.target), format(nll, ".15g")])

    atomic_write(score_path, write_scores)
    meta = dict(arm=arm, completed=True, hosts=hosts, checkpoint=manifest["checkpoint"],
                manifest_sha256=manifest_sha, cache_manifest_sha256=manifest_sha,
                scores_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
                split_gene_counts=dict(Counter(r.split for r in records if r.mode == "full")),
                training_loss_by_epoch=history, torch_version=str(torch.__version__),
                nats_per="masked synonymous-variable position")
    if history:
        meta.update(epochs=EPOCHS, batch_gene_modes=BATCH, lr=LR, l2=L2, seed=SEED,
                    updates=len(history) * math.ceil(sum(r.split == "train" for r in records) / BATCH),
                    contrastive_weight=CONTRAST_WEIGHT if arm == "contrastive" else 0,
                    contrastive_temperature=TEMPERATURE if arm == "contrastive" else None,
                    objective="equal mean own and unknown gene/mode CE plus regularization")
    elif table is not None:
        meta.update(pseudocount=0.5, fitting="full-mask calibration genes counted once")
    atomic_write(directory / "metadata.json", lambda stream: json.dump(meta, stream, indent=2, allow_nan=False))
    print(f"{arm}: {score_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=["frozen", "shared", "host", "contrastive"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, digest, records = load_cache(args.run_dir / "cache")
    score_arm(args.run_dir, args.arm, manifest, digest, records)
    if args.arm == "frozen":
        score_arm(args.run_dir, "tables", manifest, digest, records)


if __name__ == "__main__":
    main()
