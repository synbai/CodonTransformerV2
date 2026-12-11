"""Compare blind native-codon predictions from related four-host training branches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from typing import NamedTuple, Optional

import numpy as np
from pilot_reference import CODON_INDEX, PANEL, score_modes


HOSTS = list(PANEL)
UNKNOWN = "__unknown__"
NAMES = {"frozen": "Starting CT2", "ordinary": "Ordinary training",
         "host": "Host bias", "contrastive": "Host bias + contrast", "tables": "Codon tables"}


class HostEstimates(NamedTuple):
    metrics: dict
    own_by_seed: np.ndarray
    own_bootstrap: np.ndarray
    gain_by_seed: np.ndarray
    gain_bootstrap: np.ndarray
    full_vocab_own: Optional[float]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows for " + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8",
                                     newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def score_folder(run, arm, seed):
    return run / "scores" / (arm if arm in ("frozen", "tables") else f"{arm}_s{seed}")


def identity(run, arm, seed):
    panel = run / "panel/manifest.json"
    pin = read(run / "pin.json")["sha256"]
    if read(panel)["checkpoint_sha256"] != pin:
        raise ValueError("Panel does not match pinned production checkpoint")
    model_sha = pin
    if arm not in ("frozen", "tables"):
        ck = run / "branches" / f"{arm}_s{seed}"
        meta = read(ck / "complete.json")
        if (meta["seed"] != seed or meta["arm"] != arm or meta["source_sha256"] != pin
                or meta["panel_sha256"] != sha(panel)):
            raise ValueError("Training completion does not match this branch")
        model_sha = meta["best_sha256"]
    return dict(arm=arm, seed=None if arm in ("frozen", "tables") else seed, source_sha256=pin,
                model_sha256=model_sha, panel_sha256=sha(panel))


def table_logits(train):
    """Smoothed counts from training genes only. Normalize within the known amino acid at scoring time."""
    counts = np.zeros((len(HOSTS), 64), dtype=np.float64)
    for r in train:
        dna = r["native_dna"]
        if len(dna) != len(r["protein_sequence"]) * 3:
            raise ValueError("Unexpected length in training native CDS")
        ids = np.array([CODON_INDEX[dna[i:i+3]] for i in range(0, len(dna), 3)])
        counts[HOSTS.index(r["species"])] += np.bincount(ids, minlength=64)
    return np.log(np.vstack((counts, counts.sum(axis=0))) + 0.5)


def score_rows(record, mode, arrays, arm, seed, tables=None):
    y = arrays["target"]
    if len(y) == 0:
        return []
    if tables is None:
        logits = arrays["logits"].astype(np.float64, copy=False)
    else:
        ids = arrays["codon_ids"]
        logits = tables[:, ids.clip(min=0)]
        logits[:, ids < 0] = -np.inf
    logz = np.logaddexp.reduce(logits, axis=-1)
    nll = (logz - logits[:, np.arange(len(y)), y]).sum(axis=1)
    if not np.isfinite(nll).all() or np.min(nll) < 0 or len(nll) != len(HOSTS) + 1:
        raise ValueError("Invalid synonymous native-codon score")
    raw = arrays["raw_vocab_nll_sum"] if tables is None else [None] * len(nll)
    if tables is None and (not np.isfinite(raw).all() or np.min(raw) < 0):
        raise ValueError("Invalid full-vocabulary native-codon score")
    return [dict(arm=arm, seed=seed if arm not in ("frozen", "tables") else "",
                 mode=mode, host=record["species"], gene=record["gene"], condition=cond,
                 n_tokens=len(y), nll_sum=float(nll[i]), full_vocab_nll_sum=raw[i])
            for i, cond in enumerate([*HOSTS, UNKNOWN])]


def evaluate(run, arm, seed, device):
    from panel import load_split
    from train_branch import load_for_eval
    ids = identity(run, arm, seed)
    # load_for_eval verifies the selected branch checkpoint before loading its model.
    model, tokenizer, conditions, _ = load_for_eval(run, arm, seed, device)
    from candidate_collator import CandidateCollator
    from candidate_model import UNKNOWN_SPECIES
    if list(conditions) != [x[1] for x in PANEL.values()] + [UNKNOWN_SPECIES]:
        raise ValueError("Model has unexpected condition-ID order")
    test = load_split(run, "test")
    model.eval()
    collator = CandidateCollator(tokenizer, seed=20261027, rank=0, stage=0, unknown_probability=0.)
    tables = table_logits(load_split(run, "train")) if arm == "frozen" else None
    rows, tab = [], []
    for i, record in enumerate(test):
        if i % 100 == 0:
            print(f"Scoring {arm} seed {seed}: {i}/{len(test)}", flush=True)
        for mode, arr in score_modes(record, model, tokenizer, conditions, device, collator):
            rows.extend(score_rows(record, mode, arr, arm, seed))
            if tables is not None:
                tab.extend(score_rows(record, mode, arr, "tables", seed, tables))
    for name, result in [(arm, rows)] + ([("tables", tab)] if tables is not None else []):
        out = score_folder(run, name, seed)
        write_csv(out / "genes.csv", result)
        save(out / "complete.json", dict(ids if name == arm else identity(run,name,seed),
             genes_sha256=sha(out / "genes.csv"), test_genes=len(test), heldout_rows=len(result)))


def read_rows(run, arm, seed):
    folder = score_folder(run, arm, seed)
    meta = read(folder / "complete.json")
    if (any(meta[k] != v for k,v in identity(run, arm, seed).items())
            or meta["genes_sha256"] != sha(folder / "genes.csv")):
        raise ValueError("Stale or mismatched evaluation: " + str(folder))
    rows = {}
    with (folder / "genes.csv").open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = (r["mode"], r["host"], r["gene"], r["condition"])
            n, syn = int(r["n_tokens"]), float(r["nll_sum"])
            raw = None if arm == "tables" else float(r["full_vocab_nll_sum"])
            if (r["arm"] != arm or key in rows or not np.isfinite(syn) or syn < 0 or
                    not n > 0 or (raw is not None and (not np.isfinite(raw) or raw < 0)) or
                    r["host"] not in HOSTS or r["condition"] not in [*HOSTS, UNKNOWN] or
                    r["mode"] not in ("full","partial") or
                    r["seed"] != ("" if arm in ("frozen","tables") else str(seed))):
                raise ValueError("Invalid native score row: " + str(key))
            rows[key] = (n,syn,raw)
    return rows


def summarize(run, reps):
    from panel import load_split
    config = read(run / "config.json")
    arms = ["frozen"] + list(config["arms"]) + ["tables"]
    seeds = list(config["seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or "ordinary" not in arms or len(set(arms)) != len(arms):
        raise ValueError("Invalid training arm/seed configuration")
    reference = None
    scores = {}
    for arm in arms:
        scores[arm] = {}
        for seed in seeds:
            if arm in ("tables", "frozen") and seed != seeds[0]:
                scores[arm][seed] = scores[arm][seeds[0]]
                continue
            data = read_rows(run,arm,seed)
            counts = {k:v[0] for k,v in data.items()}
            if reference is None:
                reference = counts
            if reference != counts:
                raise ValueError("Scored genes, mask modes, hosts or token counts do not match")
            scores[arm][seed] = data
    test = load_split(run, "test")
    genes = {h: sorted(r["gene"] for r in test if r["species"]==h) for h in HOSTS}
    if any(not v or len(v)!=len(set(v)) for v in genes.values()):
        raise ValueError("Incomplete or duplicate test panel")
    expected_full = {("full",h,g,c) for h in HOSTS for g in genes[h] for c in [*HOSTS,UNKNOWN]}
    if expected_full != {k for k in reference if k[0]=="full"}:
        raise ValueError("Missing expected test genes or candidate host labels")
    for (m,h,g,c), n in reference.items():
        if g not in genes[h] or any(reference.get((m,h,g,alt))!=n for alt in [*HOSTS,UNKNOWN]):
            raise ValueError("Host scores must use identical test sites")
    rng = np.random.default_rng(6597)
    byhost, overall, paired, cells, byseed, conditioning, byseed_diff = [], [], [], [], [], [], []
    pairs = [("frozen","ordinary")]
    for arm in ("host", "contrastive"):
        if arm in arms:
            pairs.append(("ordinary",arm))
    if "host" in arms and "contrastive" in arms:
        pairs.append(("host","contrastive"))
    for mode in ("full","partial"):
        counts_byhost = []
        pooled = {}
        for hi,h in enumerate(HOSTS):
            usable = [g for g in genes[h] if (mode,h,g,h) in reference]
            if len(usable) < 2:
                raise ValueError("Fewer than two scored test genes for " + h)
            n = np.array([reference[mode,h,g,h] for g in usable])
            counts_byhost.append((len(usable),int(n.sum())))
            idx = rng.integers(len(n),size=(reps,len(n)))
            nboot = n[idx].sum(axis=1)
            for arm in arms:
                # [seed, condition, gene]. Average the trained-seed losses at each
                # gene before paired bootstrap. A gene is a unit, a seed is not.
                per = np.array([[[scores[arm][s][mode,h,g,c][1] for g in usable]
                                  for c in [*HOSTS,UNKNOWN]] for s in seeds])
                mean = per.mean(axis=0)
                own, unknown = mean[hi], mean[-1]
                wrong = np.delete(mean[:-1],hi,axis=0).mean(axis=0)
                delta = unknown-own
                est = lambda x: float(x.sum()/n.sum())
                boot = lambda x: x[idx].sum(axis=1)/nboot
                gain_boot = boot(delta)
                ci = np.percentile(gain_boot,[2.5,97.5])
                stats = dict(own_ce=est(own),unknown_ce=est(unknown),mean_wrong_ce=est(wrong),
                             unknown_minus_own=est(delta),wrong_minus_unknown=est(wrong-unknown))
                byhost.append(dict(arm=arm,mode=mode,host=h,genes=len(n),sites=int(n.sum()),
                                   **stats,gain_ci_low=ci[0],gain_ci_high=ci[1]))
                rawown = None if arm=="tables" else sum(
                    scores[arm][s][mode,h,g,h][2] for s in seeds for g in usable)/(len(seeds)*n.sum())
                byhost[-1]["own_full_vocab_ce"]=rawown
                pooled[arm,h] = HostEstimates(
                    stats, per[:,hi,:].sum(axis=1)/n.sum(), boot(own),
                    (per[:,-1,:]-per[:,hi,:]).sum(axis=1)/n.sum(), gain_boot, rawown)
                for j,c in enumerate(HOSTS):
                    cells.append(dict(arm=arm,mode=mode,host=h,candidate=c,
                                      gain_vs_unknown=est(unknown-mean[j])))
        gh = np.array(counts_byhost)
        for arm in arms:
            sr = np.array([pooled[arm,h].own_by_seed for h in HOSTS])
            for j,s in enumerate(seeds if arm not in ("frozen","tables") else seeds[:1]):
                byseed.append(dict(arm=arm,mode=mode,seed=s if arm not in ("frozen","tables") else "",
                                   own_ce_equal_hosts=float(sr[:,j].mean())))
            gb = np.mean([pooled[arm,h].gain_bootstrap for h in HOSTS],axis=0)
            lo,hi = np.percentile(gb,[2.5,97.5])
            conditioning.append(dict(arm=arm,mode=mode,unknown_minus_own=np.mean(
                [pooled[arm,h].metrics["unknown_minus_own"] for h in HOSTS]),ci_low=lo,ci_high=hi))
            for agg,w in [("equal_hosts",np.ones(len(HOSTS))),("token_weighted",gh[:,1])]:
                values={k:np.average([pooled[arm,h].metrics[k] for h in HOSTS],weights=w)
                        for k in pooled[arm,HOSTS[0]].metrics}
                raw=None if arm=="tables" else np.average([pooled[arm,h].full_vocab_own for h in HOSTS],weights=w)
                overall.append(dict(arm=arm,mode=mode,aggregation=agg,genes=gh[:,0].sum(),
                                    sites=gh[:,1].sum(),**values,own_full_vocab_ce=raw))
        for a,b in pairs:
            seed_diff=np.mean([pooled[a,h].own_by_seed-pooled[b,h].own_by_seed for h in HOSTS],axis=0)
            boot_diff=np.mean([pooled[a,h].own_bootstrap-pooled[b,h].own_bootstrap for h in HOSTS],axis=0)
            lo,hi=np.percentile(boot_diff,[2.5,97.5])
            # Each paired gain uses the same genes and the same within-host bootstrap indices.
            gain_by_seed=np.mean([pooled[b,h].gain_by_seed-pooled[a,h].gain_by_seed for h in HOSTS],axis=0)
            gain_boot=np.mean([pooled[b,h].gain_bootstrap-pooled[a,h].gain_bootstrap for h in HOSTS],axis=0)
            gain_lo,gain_hi=np.percentile(gain_boot,[2.5,97.5])
            paired.append(dict(mode=mode,reference=a,candidate=b,own_ce_improvement_nats=seed_diff.mean(),
                               ci_low=lo,ci_high=hi,seeds=len(seeds),
                               paired_seed_sd=np.std(seed_diff,ddof=1) if len(seeds)>1 else None,
                               conditioning_gain_improvement_nats=gain_by_seed.mean(),
                               conditioning_gain_ci_low=gain_lo,conditioning_gain_ci_high=gain_hi,
                               conditioning_gain_seed_sd=np.std(gain_by_seed,ddof=1) if len(seeds)>1 else None))
            for s,d,g in zip(seeds,seed_diff,gain_by_seed):
                byseed_diff.append(dict(mode=mode,reference=a,candidate=b,seed=s,own_ce_improvement_nats=d,
                                        conditioning_gain_improvement_nats=g))
    return dict(overall=overall,by_host=byhost,paired_comparisons=paired,conditioning_gain=conditioning,
                heatmap_cells=cells,by_seed=byseed,paired_by_seed=byseed_diff)


def report(run, replicates=2000):
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap realizations")
    out = run/"report"
    out.mkdir(exist_ok=True)
    (out/"complete.json").unlink(missing_ok=True)
    data = summarize(run,replicates)
    for key,rows in data.items():
        write_csv(out/(key+".csv"),rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = data["heatmap_cells"]
    arms = list(dict.fromkeys(r["arm"] for r in cells))
    labels = [h[0]+". "+" ".join(h.split()[1:]) for h in HOSTS]
    for mode in ("full","partial"):
        lookup = {(r["arm"],r["host"],r["candidate"]):r["gain_vs_unknown"] for r in cells if r["mode"]==mode}
        scalar = max(1e-7,max(abs(v) for v in lookup.values()))
        fig, axs=plt.subplots(1,len(arms),figsize=(len(arms)*3.5,4.6),constrained_layout=True)
        for j,(ax,arm) in enumerate(zip(axs,arms)):
            im=ax.imshow([[lookup[arm,h,c] for c in HOSTS] for h in HOSTS],
                         cmap="RdBu",vmin=-scalar,vmax=scalar)
            ax.set_xticks(range(len(HOSTS)),labels,rotation=58,ha="right",fontsize=8)
            ax.set_yticks(range(len(HOSTS)),labels if j==0 else [""]*len(HOSTS),fontsize=8)
            ax.set_title(NAMES[arm],fontsize=11)
        axs[0].set_ylabel("Native host")
        fig.supxlabel("Supplied species")
        fig.suptitle("Native codon prediction by conditioning label: "+mode+" mask")
        fig.colorbar(im,ax=axs,shrink=.60,label="Gain over unknown, nats/site")
        for ext in ("pdf","png"):
            fig.savefig(out/(f"heatmap_{mode}."+ext),dpi=160)
        plt.close(fig)
        byhost={(r["arm"],r["host"]):r for r in data["by_host"] if r["mode"]==mode}
        x=np.array([byhost["tables",h]["unknown_minus_own"] for h in HOSTS])
        fig, ax=plt.subplots(figsize=(8.5,5.6),constrained_layout=True)
        for arm,mk in [(a,m) for a,m in (("frozen","o"),("ordinary","s"),("host","^"),
                                         ("contrastive","D")) if a in arms]:
            y=np.array([byhost[arm,h]["unknown_minus_own"] for h in HOSTS])
            ax.scatter(x,y,s=58,marker=mk,label=NAMES[arm],zorder=3)
        for j,h in enumerate(HOSTS):
            ax.annotate(labels[j],(x[j],byhost["frozen",h]["unknown_minus_own"]),
                        xytext=(4,5),textcoords="offset points",fontsize=8)
        ax.axhline(0,color="0.65",lw=.7)
        ax.axline((0,0),slope=1,color="0.65",lw=.7,ls="--")
        ax.set_xlabel("Benefit of the species-specific table over the pooled table (nats/site)")
        ax.set_ylabel("Benefit of the correct species label over unknown (nats/site)")
        ax.set_title("Species conditioning on held-out native genes: "+mode+" mask")
        ax.legend(fontsize=8)
        for ext in ("pdf","png"):
            fig.savefig(out/(f"species_gain_{mode}."+ext),dpi=160)
        plt.close(fig)
    save(out/"complete.json",dict(source_sha256=read(run/"pin.json")["sha256"],
         panel_sha256=sha(run/"panel/manifest.json"),config=read(run/"config.json"),
         bootstrap_replicates=replicates, estimator="Mean across training seeds. Within each fixed host, ratio of summed native synonymous NLL to scored sites.",
         intervals="Pointwise paired gene bootstrap within fixed hosts and conditional on the fitted seeds; paired seed SD reported separately.",
         comparison="Positive improvement = smaller correct-host CE for candidate.",
         conditioning_comparison="Candidate minus reference change in unknown-minus-own CE. Positive means a larger conditioning benefit.",
         partial_coverage="Genes with zero partially masked synonymous-variable positions contribute only to full-mask scores."))
    for r in data["paired_comparisons"]:
        if r["mode"]=="full":
            print(f"{r['candidate']} vs {r['reference']}: {r['own_ce_improvement_nats']:+.6f} "
                  f"[{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] nats/site")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for name in ("evaluate","report"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir",required=True,type=Path)
        if name=="evaluate":
            sp.add_argument("--arm",required=True,choices=["frozen","ordinary","host","contrastive"])
            sp.add_argument("--seed",type=int,required=True)
        else:
            sp.add_argument("--bootstrap",type=int,default=2000)
    args = p.parse_args()
    if args.action=="evaluate":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Score production-sized CT2 on an allocated GPU")
        evaluate(args.run_dir,args.arm,args.seed,torch.device("cuda"))
    else:
        report(args.run_dir,args.bootstrap)
