"""Strict, streaming summaries of V2 predictive CSV chunks.

Token-weighted overall results AND equally-weighted species summaries are
reported. Confidence intervals resample species rather than individual genes.
Will refuse missing outputs or mismatch to the frozen chunk index.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
from ct2eval.core import sha_file
from .predict import FIELDS,result_paths,verify_existing


def zero():return [0.,0.,0.,0.,0.]


def add(total,row):
    for i,v in enumerate(row):total[i]+=float(v)


def metrics(v):
    if v[0]<=0:raise ValueError('Zero supervised targets')
    return dict(targets=int(round(v[0])),raw_loss=v[1]/v[0],synonymous_loss=v[2]/v[0],
        raw_accuracy=v[3]/v[0],synonymous_accuracy=v[4]/v[0])


def gc_band(x):
    x=float(x)
    if x<.30:return 'GC3_lt_0.30'
    if x<.50:return 'GC3_0.30_to_0.50'
    if x<.70:return 'GC3_0.50_to_0.70'
    return 'GC3_ge_0.70'


def delta_ci(species_pair,bootstrap=400,seed=9321):
    import numpy as np
    # paired species array: (targets, other-minus-correct raw, other-minus-correct syn)
    x=np.asarray(species_pair,dtype='float64')
    if not len(x) or (x[:,0]<=0).any():raise ValueError('Bad paired species contributions')
    total=x.sum(axis=0)
    raw=float(total[1]/total[0]);syn=float(total[2]/total[0])
    rng=np.random.default_rng(seed)
    draws=[]
    for start in range(0,bootstrap,50):
        n=min(50,bootstrap-start)
        choice=rng.integers(0,len(x),size=(n,len(x)))
        sums=x[choice].sum(axis=1)
        draws.append(sums[:,1:]/sums[:,0,None])
    dist=np.concatenate(draws)
    lo=np.quantile(dist,.025,axis=0);hi=np.quantile(dist,.975,axis=0)
    return dict(raw_delta=raw,synonymous_delta=syn,
        raw_ci_low=float(lo[0]),raw_ci_high=float(hi[0]),
        syn_ci_low=float(lo[1]),syn_ci_high=float(hi[1]),
        bootstrap_species=len(x),bootstrap_replicates=bootstrap)


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Cannot write empty scientific summary')
    if path.exists():raise FileExistsError(f'Refusing to overwrite report: {path}')
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(args):
    chunks=Path(args.chunks).resolve()
    index_file=chunks/'chunk_index.json'
    index=json.loads(index_file.read_text());index_hash=sha_file(index_file)
    root=Path(args.results).resolve()
    lengths=tuple(int(x) for x in args.lengths.split(','))
    modes=tuple(x.strip() for x in args.modes.split(',') if x.strip())
    if not lengths or set(lengths)-{512,1024,2048} or len(set(lengths))!=len(lengths):
        raise ValueError('Invalid expected context lengths')
    if not modes or set(modes)-{'mlm','protein_only'} or len(set(modes))!=len(modes):
        raise ValueError('Invalid expected modes')
    combos=[(length,mode) for length in lengths for mode in modes]
    for length,mode in combos:
        first,_=result_paths(root,length,mode,index['chunks'][0]['name'])
        if not first.exists():
            raise RuntimeError(f'Missing expected evaluation context/mode {length}/{mode}; no partial report')
    output=Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Do not overwrite an existing summary; use a new versioned path')
    overall=[];by_length=[];by_exposure=[];by_gc=[];per_species=[];paired=[]
    species_macro=[];gene_macro=[]
    for length,mode in combos:
        totals=defaultdict(zero);by_l=defaultdict(zero);by_e=defaultdict(zero)
        by_g=defaultdict(zero);by_s=defaultdict(zero);gene_pairs=defaultdict(dict)
        condition_names=None;ck_hash=None;fingerprint=None
        for i,c in enumerate(index['chunks']):
            path,meta_path=result_paths(root,length,mode,c['name'])
            if not path.exists() or not meta_path.exists():
                raise RuntimeError(f'Missing expected output for {length}/{mode}: {c["name"]}')
            info=json.loads(meta_path.read_text())
            spec=dict(schema=2,chunk_index_sha256=index_hash,input_sha256=c['sha256'],
                records=c['rows'],context_tokens=length,mode=mode)
            if not verify_existing(path,meta_path,spec):raise RuntimeError('Missing output')
            if ck_hash is None:
                ck_hash=info['checkpoint_sha256'];fingerprint=info['effective_checkpoint_fingerprint']
                condition_names=tuple(info['conditions'])
            elif (info['checkpoint_sha256']!=ck_hash or info['effective_checkpoint_fingerprint']!=fingerprint
                  or tuple(info['conditions'])!=condition_names):
                raise RuntimeError('Checkpoint / conditioning setup changes within one report')
            with path.open(newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames!=FIELDS:raise ValueError('Unexpected evaluation CSV schema')
                for row in reader:
                    condition=row['condition']
                    if condition not in condition_names:raise ValueError('Unexpected conditioning value')
                    v=[float(row['targets']),float(row['raw_nll_sum']),float(row['synonymous_nll_sum']),
                       float(row['raw_correct_count']),float(row['synonymous_correct_count'])]
                    add(totals[condition],v)
                    add(by_l[(condition,row['length_bucket'])],v)
                    add(by_e[(condition,row['training_exposure_bin'])],v)
                    add(by_g[(condition,gc_band(row['native_gc3']))],v)
                    add(by_s[(condition,row['species'])],v)
                    gene_pairs[(row['eval_id'],row['species'])][condition]=v
            if (i+1)%50==0:print('V2_SUMMARY_PROGRESS',length,mode,i+1,'/',len(index['chunks']),flush=True)
        # Check every prediction was evaluated under every condition with identical target count.
        if len(gene_pairs)!=index['records']:
            raise RuntimeError(f'Incomplete or duplicated paired records: {len(gene_pairs)} of {index["records"]}')
        for (eval_id,species),v in gene_pairs.items():
            if set(v)!=set(condition_names):
                raise RuntimeError(f'Incomplete condition pairs for {eval_id}')
            counts={int(w[0]) for w in v.values()}
            if len(counts)!=1:raise RuntimeError('Conditions do not share supervised target positions')
        common=dict(context_tokens=length,mode=mode,checkpoint_sha256=ck_hash,
                    checkpoint_fingerprint=fingerprint,records=index['records'])
        for condition,v in sorted(totals.items()):
            overall.append(dict(**common,condition=condition,**metrics(v)))
        for (condition,bucket),v in sorted(by_l.items()):
            by_length.append(dict(**common,condition=condition,length_bucket=bucket,**metrics(v)))
        for (condition,band),v in sorted(by_e.items()):
            by_exposure.append(dict(**common,condition=condition,training_exposure_bin=band,**metrics(v)))
        for (condition,band),v in sorted(by_g.items()):
            by_gc.append(dict(**common,condition=condition,native_gc3_bin=band,**metrics(v)))
        for (condition,species),v in sorted(by_s.items()):
            per_species.append(dict(**common,condition=condition,species=species,**metrics(v)))
        for condition in condition_names:
            species_v=[metrics(v) for (c,sp),v in by_s.items() if c==condition]
            gene_v=[metrics(group[condition]) for group in gene_pairs.values()]
            species_macro.append(dict(**common,condition=condition,species_n=len(species_v),
                raw_loss_macro=mean(v['raw_loss'] for v in species_v),
                synonymous_loss_macro=mean(v['synonymous_loss'] for v in species_v),
                raw_accuracy_macro=mean(v['raw_accuracy'] for v in species_v),
                synonymous_accuracy_macro=mean(v['synonymous_accuracy'] for v in species_v),
                synonymous_accuracy_species_median=median(v['synonymous_accuracy'] for v in species_v)))
            gene_macro.append(dict(**common,condition=condition,gene_n=len(gene_v),
                raw_loss_gene_mean=mean(v['raw_loss'] for v in gene_v),
                synonymous_loss_gene_mean=mean(v['synonymous_loss'] for v in gene_v),
                raw_accuracy_gene_mean=mean(v['raw_accuracy'] for v in gene_v),
                synonymous_accuracy_gene_mean=mean(v['synonymous_accuracy'] for v in gene_v)))
        if 'correct' in condition_names and len(condition_names)>1:
            # Use cluster-level paired sums; do not bootstrap genes within species.
            for other in condition_names:
                if other=='correct':continue
                species_pairs=[];wins=0;losses=0
                for species in sorted({k[1] for k in gene_pairs}):
                    c=by_s[('correct',species)];o=by_s[(other,species)]
                    if c[0]!=o[0]:raise ValueError('Paired species target counts differ')
                    species_pairs.append([c[0],o[1]-c[1],o[2]-c[2]])
                    wins+=(o[2]>c[2]);losses+=(o[2]<c[2])
                paired.append(dict(**common,other_condition=other,
                    species_helped_by_correct=wins,species_harmed_by_correct=losses,
                    fraction_species_helped_by_correct=wins/len(species_pairs),
                    **delta_ci(species_pairs,bootstrap=args.bootstrap)))
    write_csv(output/'overall.csv',overall)
    write_csv(output/'by_length.csv',by_length)
    write_csv(output/'by_training_exposure.csv',by_exposure)
    write_csv(output/'by_native_gc3.csv',by_gc)
    write_csv(output/'per_species.csv',per_species)
    write_csv(output/'species_macro.csv',species_macro)
    write_csv(output/'gene_macro.csv',gene_macro)
    if paired:write_csv(output/'paired_species_deltas.csv',paired)
    (output/'REPORT.md').write_text(
        '# CT2 V2 large-cohort predictive evaluation\n\n'
        f'Frozen input chunk-index SHA256: `{index_hash}`.\n\n'
        f'Total distinct input genes per context/mode: **{index["records"]:,}**.\n\n'
        'All losses/accuracies are target-token weighted; per-species metrics and '
        'species-clustered bootstrap deltas are reported separately. '
        'A prediction context of 512/1024/2048 is a **token window**, not a protein-length bucket. '
        'Sequence windows can be cropped during predictive evaluation; this is not full-length generation.\n\n'
        'Species frequency strata reflect **accepted training draws** in the stage-0 stream audit, '
        'NOT total unique genes in the train set. Exact 2% partition provenance has not been independently verified.\n')
    print('V2_PREDICTIVE_REPORT_READY',output,'contexts',len(combos),'records_per_context',index['records'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chunks',required=True)
    p.add_argument('--results',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--bootstrap',type=int,default=400)
    p.add_argument('--lengths',default='512,1024,2048')
    p.add_argument('--modes',default='mlm,protein_only')
    a=p.parse_args()
    if a.bootstrap<100:p.error('At least 100 cluster bootstrap replicates required')
    run(a)
if __name__=='__main__':main()
