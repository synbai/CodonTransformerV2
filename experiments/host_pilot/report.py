"""Summarize paired held-out native codon scores. No model inference here."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ("tables", "frozen", "shared", "host", "contrastive")
TITLES = ("Codon tables", "Frozen CT2", "Shared bias", "Host bias", "Host bias + contrast")
UNKNOWN = "__unknown__"


def read_panel(run):
    # Key by gene rather than row order so retries and different workers stay paired.
    scores = {}
    reference = None
    cache_bytes = (run / "cache" / "manifest.json").read_bytes()
    cache_sha = hashlib.sha256(cache_bytes).hexdigest()
    cache = json.loads(cache_bytes)
    pinpath = run / "pin.json"
    if pinpath.exists() and json.loads(pinpath.read_text(encoding="utf-8"))["sha256"] != cache["checkpoint"]["sha256"]:
        raise ValueError("Cache and run specify different checkpoints")
    for arm in ARMS:
        rows = {}
        arm_dir = run / "arms" / arm
        score_path = arm_dir / "scores.csv"
        meta = json.loads((arm_dir / "metadata.json").read_text(encoding="utf-8"))
        if (meta["arm"] != arm or meta["completed"] is not True or
                meta["cache_manifest_sha256"] != cache_sha or meta["checkpoint"] != cache["checkpoint"] or
                meta["scores_sha256"] != hashlib.sha256(score_path.read_bytes()).hexdigest()):
            raise ValueError(f"Scores or input checkpoint provenance mismatch: {arm}")
        with score_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in ("mode", "host", "gene", "condition"))
                count, loss = int(row["n_tokens"]), float(row["nll_sum"])
                if row["arm"] != arm or key in rows or count <= 0 or not np.isfinite(loss) or loss < 0:
                    raise ValueError(f"Invalid or duplicate score in {arm}: {key}")
                rows[key] = (count, loss)
        counts = {k: v[0] for k, v in rows.items()}
        if reference is None:
            reference = counts
        elif reference != counts:
            raise ValueError(f"{arm} does not score exactly the same genes, conditions and token counts")
        scores[arm] = rows
    modes = sorted({key[0] for key in reference})
    hosts = sorted({key[1] for key in reference})
    if modes != ["full", "partial"] or hosts != sorted(cache["hosts"]) or len(hosts) < 2 or UNKNOWN in hosts:
        raise ValueError("Expected full and partial masks and at least two distinct host names")
    genes = {}
    for mode in modes:
        for host in hosts:
            ids = sorted({k[2] for k in reference if k[:2] == (mode, host)})
            if not ids:
                raise ValueError(f"Empty host/mask: {host}/{mode}")
            genes[mode, host] = ids
            for gene in ids:
                n = [reference[mode, host, gene, cond] for cond in [*hosts, UNKNOWN]]
                if len(set(n)) != 1:
                    raise ValueError(f"Conditions score different numbers of sites: {gene}")
    if {k[3] for k in reference} != {*hosts, UNKNOWN}:
        raise ValueError("Unexpected candidate host name")
    if any(genes["full", host] != genes["partial", host] for host in hosts):
        raise ValueError("Full and partial mask gene sets differ")
    if "samples" in cache:
        expected = sorted((r["species"], r["gene"]) for r in cache["samples"] if r["split"] == "test")
        if expected != sorted((h, g) for h in hosts for g in genes["full", h]):
            raise ValueError("Scores and held-out sample manifest differ")
    return scores, hosts, modes, genes, cache["checkpoint"], cache_sha


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(run, replicates=2000):
    if replicates < 100:
        raise ValueError("At least 100 paired gene resamples required")
    out = run / "report"
    out.mkdir(exist_ok=True)
    (out / "report_manifest.json").unlink(missing_ok=True)
    scores, hosts, modes, genes, checkpoint, cache_sha = read_panel(run)
    rng = np.random.default_rng(14863)
    matrix, per_host, contrasts, overall = [], [], [], []
    pairs = [("frozen", "shared"), ("frozen", "host"), ("shared", "host"),
             ("host", "contrastive"), ("frozen", "contrastive")]
    for mode in modes:
        stats = {arm: [] for arm in ARMS}
        paired = {pair: [] for pair in pairs}
        for host in hosts:
            ids = genes[mode, host]
            n = np.array([scores["frozen"][mode, host, g, host][0] for g in ids])
            idx = rng.integers(len(ids), size=(replicates, len(ids)))
            ndraw = n[idx].sum(axis=1)
            own = {}
            for arm in ARMS:
                data = scores[arm]
                sums = np.array([[data[mode, host, g, c][1] for c in [*hosts, UNKNOWN]]
                                 for g in ids])
                means = sums.sum(axis=0) / n.sum()
                own[arm] = sums[:, hosts.index(host)]
                actual = means[hosts.index(host)]
                wrong = np.delete(means[:-1], hosts.index(host)).mean()
                gain = means[-1] - actual
                stats[arm].append((n.sum(), len(ids), actual, gain, wrong - means[-1]))
                per_host.append(dict(arm=arm, mode=mode, host=host, genes=len(ids), sites=n.sum(),
                                     own_ce=actual, unknown_ce=means[-1], mean_wrong_ce=wrong,
                                     unknown_minus_own=gain, wrong_minus_unknown=wrong - means[-1]))
                for j, candidate in enumerate(hosts):
                    matrix.append(dict(arm=arm, mode=mode, host=host, candidate=candidate,
                                       gain_vs_unknown=means[-1] - means[j]))
            for a, b in pairs:
                diff = own[a] - own[b]
                paired[a, b].append((diff.sum() / n.sum(), diff[idx].sum(axis=1) / ndraw))
        for arm in ARMS:
            values = np.array(stats[arm])
            for aggregation, w in [("equal_hosts", np.ones(len(hosts))), ("token_weighted", values[:, 0])]:
                ce, gain, penalty = np.average(values[:, 2:], axis=0, weights=w)
                overall.append(dict(arm=arm, mode=mode, aggregation=aggregation, hosts=len(hosts),
                                    genes=int(values[:, 1].sum()), sites=int(values[:, 0].sum()),
                                    own_ce=ce, unknown_minus_own=gain, wrong_minus_unknown=penalty))
        for (a, b), results in paired.items():
            delta = np.mean([x[0] for x in results])
            lo, hi = np.percentile(np.mean([x[1] for x in results], axis=0), [2.5, 97.5])
            contrasts.append(dict(mode=mode, reference=a, candidate=b,
                                  own_ce_improvement_nats=delta, ci_low=lo, ci_high=hi))
    for name, rows in [("overall", overall), ("by_host", per_host), ("heatmap_cells", matrix),
                       ("paired_comparisons", contrasts)]:
        write_csv(out / f"{name}.csv", rows)
    figures(out, hosts, modes, matrix, per_host)
    print("Positive values indicate lower native-codon CE under the candidate. Fixed panel, equal host weight.")
    for r in contrasts:
        if r["mode"] == "full":
            print("{candidate} vs {reference}: {own_ce_improvement_nats:+.6f} "
                  "[{ci_low:+.6f}, {ci_high:+.6f}] nats/site".format(**r))
    (out / "report_manifest.json").write_text(json.dumps({
        "status": "complete", "paired_gene_resamples": replicates, "bootstrap_seed": 14863,
        "hosts": hosts, "modes": modes, "checkpoint": checkpoint, "cache_manifest_sha256": cache_sha,
        "interval": "pointwise percentile, genes resampled within fixed hosts",
        "measure": "natural-log cross-entropy renormalized within synonymous candidate codons",
    }, indent=2) + "\n", encoding="utf-8")


def figures(out, hosts, modes, cells, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["mode"], r["arm"], r["host"], r["candidate"]): r["gain_vs_unknown"] for r in cells}
    own_gain = {(r["mode"], r["arm"], r["host"]): r["unknown_minus_own"] for r in rows}
    names = [" ".join([s.split()[0][0] + ".", *s.split()[1:]]) if " " in s else s for s in hosts]
    for mode in modes:
        matrices = [np.array([[lookup[mode, a, h, c] for c in hosts] for h in hosts]) for a in ARMS]
        vmax = max(1e-9, np.max(np.abs(matrices)))
        fig, axes = plt.subplots(1, len(ARMS), figsize=(15.7, 4.7), layout="constrained")
        for i, (ax, data, label) in enumerate(zip(axes, matrices, TITLES)):
            im = ax.imshow(data, cmap="RdBu", vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(len(hosts)), names, rotation=55, ha="right", fontsize=8)
            ax.set_yticks(range(len(hosts)), names if i == 0 else [""] * len(hosts), fontsize=8)
            ax.set_title(label, fontsize=11)
        axes[0].set_ylabel("Actual host")
        fig.colorbar(im, ax=axes, shrink=0.64, label="Gain over unknown (nats/site)")
        fig.supxlabel("Species supplied to the predictor")
        fig.suptitle(f"Native codon prediction under a species swap · {mode} mask")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"heatmap_{mode}.{ext}", dpi=175, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.0, 4.7), layout="constrained")
        x = np.array([own_gain[mode, "tables", h] for h in hosts])
        for a, label, marker in zip(("frozen", "host", "contrastive"),
                                    ("Frozen CT2", "Host bias", "Host bias + contrast"), ("o","s","^")):
            y = [own_gain[mode, a, h] for h in hosts]
            ax.scatter(x, y, label=label, marker=marker, s=54)
        for j, (v, name) in enumerate(zip(x, names)):
            ax.annotate(name, (v, own_gain[mode, "frozen", hosts[j]]), xytext=(4, 4),
                        textcoords="offset points", fontsize=7)
        ax.axhline(0, color="0.65", lw=0.7)
        ax.axline((0,0), slope=1, color="0.65", lw=0.7, ls="--")
        ax.set_xlabel("Codon tables: pooled CE − own-species CE (nats/site)")
        ax.set_ylabel("CT2: unknown CE − own-species CE (nats/site)")
        ax.set_title(f"Benefit of supplying the species · {mode} mask")
        ax.legend(fontsize=8)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"species_gain_{mode}.{ext}", dpi=175, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    summarize(args.run_dir, args.bootstrap)
