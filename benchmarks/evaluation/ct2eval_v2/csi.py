"""Large-species formal CSI own + sampled-wrong reference scoring (CPU).

Preserves the ORIGINAL geometric-mean frequency/max-synonymous-frequency
formula and identical three rare-codon filters. Unlike the old 159-species
all-other mean, 'wrong' is a reproducible fixed-size SAMPLE from the scored
species set, clearly labelled as such; this prevents quadratic 26k-species
scoring. DO NOT numerically compare sampled wrong mean with old exhaustive
wrong mean without re-evaluating a matched universe.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from ct2eval.core import CODE,sha_file,dump_json,checked_native,checked_prediction,hashed,iter_jsonl

CODONS=tuple(sorted(c for c,v in CODE.items() if v!='*'))
CODON_INDEX={c:i for i,c in enumerate(CODONS)}
RARE=(('all',None),('no_rare_0_001','rare_lt_0_001'),('no_rare_0_01','rare_lt_0_01'))


def codon_counts(dna,protein_len):
    counts=np.zeros(len(CODONS),dtype=np.float64)
    for i in range(0,protein_len*3,3):
        codon=dna[i:i+3]
        if codon not in CODON_INDEX:raise ValueError(f'Non-sense or unknown codon {codon!r}')
        counts[CODON_INDEX[codon]]+=1
    return counts


def frequency_matrices(table,species,rarecol):
    """Rows are species; cols are sense codons, with legacy CSI logweights/masks."""
    subset=table if rarecol is None else table.loc[~table[rarecol].astype(bool)]
    maxima=subset.groupby(['species','aa'])['frequency'].transform('max')
    rows={s:i for i,s in enumerate(species)}
    logw=np.zeros((len(species),len(CODONS)),dtype=np.float64)
    mask=np.zeros_like(logw)
    for (sp,aa,codon,freq),mx in zip(subset[['species','aa','codon','frequency']].itertuples(index=False,name=None),maxima):
        if sp not in rows or codon not in CODON_INDEX or CODE[codon]!=aa:continue
        freq=float(freq);mx=float(mx)
        if freq>0 and mx>0:
            si=rows[sp];ci=CODON_INDEX[codon]
            if mask[si,ci]:raise ValueError('Duplicate codon-frequency species/codon entry')
            logw[si,ci]=math.log(freq/mx);mask[si,ci]=1.
    return logw,mask


def wrong_indices(species_index,n_species,n,seed,eval_id):
    if n_species<2:raise ValueError('At least two species needed for wrong-host CSI')
    rng=random.Random(int(hashed(f'v2_csi_wrong:{seed}:{eval_id}')[:16],16))
    # sample from range(n_species-1) without materializing the other-species list
    draws=rng.sample(range(n_species-1),min(n,n_species-1))
    return [k if k<species_index else k+1 for k in draws]


def score_batch(models,counts,ids,wrong,logw,mask):
    ownlog=logw[ids];ownmask=mask[ids]
    own_n=(counts*ownmask).sum(1)
    if (own_n<=0).any():raise ValueError('Zero valid codons after rare-mode filtering')
    own=np.exp((counts*ownlog).sum(1)/own_n)
    wrong_log=logw[wrong];wrong_mask=mask[wrong]
    wrong_n=(counts[:,None,:]*wrong_mask).sum(2)
    if (wrong_n<=0).any():raise ValueError('A sampled wrong species has no comparable surviving codons')
    wrong_scores=np.exp((counts[:,None,:]*wrong_log).sum(2)/wrong_n)
    mean_wrong=wrong_scores.mean(1)
    return own,mean_wrong


def run(args):
    import pandas as pd
    inp=Path(args.predictions).resolve();qc=Path(str(inp)+'.qc.json')
    if not qc.exists():raise FileNotFoundError('Validated predictions QC sidecar missing')
    doc=json.loads(qc.read_text())
    if doc.get('translation_checks_passed') is not True or doc.get('csv_sha256')!=sha_file(inp):
        raise ValueError('Predictions fail translation/QC provenance')
    source=pd.read_csv(inp,low_memory=False)
    needed={'eval_id','species','model','pred_dna','native_dna','protein_sequence'}
    if needed-set(source.columns):raise ValueError('Missing prediction fields')
    if len(source)!=doc.get('records') or source['eval_id'].duplicated().any():
        raise ValueError('Predictions count or eval IDs fail validation')
    table_path=Path(args.codon_table).resolve()
    table=pd.read_parquet(table_path,columns=['species','aa','codon','frequency','rare_lt_0_001','rare_lt_0_01'])
    table['codon']=table['codon'].astype(str).str.upper()
    species=sorted(set(source['species'].astype(str)))
    reference_species=set(table['species'].astype(str))
    missing=set(species)-reference_species
    if missing:raise ValueError(f'No codon reference for {len(missing)} species')
    ids={s:i for i,s in enumerate(species)}
    profiles={}
    if args.manifest:
        for _,r in iter_jsonl(args.manifest):
            profiles[r['eval_id']]=r
    def base_id(value):
        value=str(value)
        for suffix in ('::native','::baseline_hfc','::baseline_bfc','::baseline_uniform'):
            if value.endswith(suffix):return value[:-len(suffix)]
        return value
    if args.manifest and set(map(base_id,source['eval_id']))!=set(profiles):
        raise ValueError('Predictions do not cover the exact frozen gene manifest')
    source_has_native=bool((source['model']=='NATIVE_REFERENCE').any())
    rows=[]
    for record in source.itertuples(index=False):
        protein,native=checked_native(record.protein_sequence,record.native_dna)
        if str(record.model)!='NATIVE_REFERENCE':
            checked_prediction(protein,record.pred_dna)
        model_seq=[(str(record.model),str(record.pred_dna))]
        if not source_has_native:model_seq.append(('NATIVE_REFERENCE',native))
        for model,dna in model_seq:
            r=profiles.get(base_id(record.eval_id),{})
            rows.append(dict(eval_id=base_id(record.eval_id),species=str(record.species),model=model,
                 protein_len=len(protein),bucket=r.get('bucket',''),
                 training_exposure_bin=r.get('training_exposure_bin','unknown'),
                 counts=codon_counts(dna,len(protein))))
    if not rows:raise ValueError('Empty predictions')
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Existing score output; choose fresh path')
    out.mkdir(parents=True,exist_ok=True)
    fields=['rare_mode','eval_id','species','model','protein_len','bucket','training_exposure_bin',
            'formal_csi_own','formal_csi_wrong_sample_mean','ratio_own_over_wrong_sample',
            'delta_log_own_minus_wrong_sample','n_wrong_species_sampled']
    wrong=np.array([wrong_indices(ids[r['species']],len(species),args.wrong_species,args.seed,r['eval_id'])
                    for r in rows],dtype=np.int32)
    if len({len(w) for w in wrong})!=1:raise ValueError('Wrong-species sample count mismatch')
    counts=np.stack([r['counts'] for r in rows]);ownidx=np.array([ids[r['species']] for r in rows],dtype=np.int32)
    summary=[]
    with (out/'csi_by_sequence.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for rare,rarecol in RARE:
            logw,mask=frequency_matrices(table,species,rarecol)
            sums=defaultdict(lambda:dict(n=0,own=0.,wrong=0.,delta=0.))
            for start in range(0,len(rows),args.batch_size):
                end=min(start+args.batch_size,len(rows))
                own,wmean=score_batch(rows[start:end],counts[start:end],ownidx[start:end],
                                       wrong[start:end],logw,mask)
                for j in range(end-start):
                    r=rows[start+j];a=float(own[j]);b=float(wmean[j])
                    delta=math.log(a)-math.log(b)
                    writer.writerow(dict(rare_mode=rare,eval_id=r['eval_id'],species=r['species'],
                        model=r['model'],protein_len=r['protein_len'],bucket=r['bucket'],
                        training_exposure_bin=r['training_exposure_bin'],formal_csi_own=a,
                        formal_csi_wrong_sample_mean=b,ratio_own_over_wrong_sample=a/b,
                        delta_log_own_minus_wrong_sample=delta,n_wrong_species_sampled=wrong.shape[1]))
                    s=sums[r['model']];s['n']+=1;s['own']+=a;s['wrong']+=b;s['delta']+=delta
            for model,s in sorted(sums.items()):
                summary.append(dict(rare_mode=rare,model=model,n=s['n'],
                    formal_csi_own=s['own']/s['n'],
                    formal_csi_wrong_sample_mean=s['wrong']/s['n'],
                    delta_log_own_minus_wrong_sample=s['delta']/s['n'],
                    wrong_species_sample_size=wrong.shape[1]))
            print('V2_CSI_RARE_MODE_COMPLETE',rare,len(rows),flush=True)
    with (out/'csi_summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    dump_json(out/'score_manifest.json',dict(protocol='CT2_EVAL_V2_FORMAL_CSI_SAMPLED_WRONG',
        predictions_sha256=sha_file(inp),training_reference_sha256=sha_file(table_path),
        frozen_input_sha256=sha_file(args.manifest) if args.manifest else None,
        species=len(species),sequence_rows=len(rows),wrong_sample_size=wrong.shape[1],
        seed=args.seed,rare_modes=[a for a,_ in RARE],
        own_formula='exp(sum(log(frequency/max_same_aa_frequency))/number_of_surviving_codons)',
        wrong_formula='arithmetic mean of CSI over deterministic sampled distinct other species',
        warning='Wrong-host sampled CSI is NOT the all-other-species mean in the older 159/512-species reports; this is codon-table rescoring, NOT changing model host conditioning.'))
    print('V2_CSI_READY',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True)
    p.add_argument('--codon-table',required=True)
    p.add_argument('--manifest',help='Exact frozen generation JSONL, for exposure strata and identity')
    p.add_argument('--output',required=True)
    p.add_argument('--wrong-species',type=int,default=16)
    p.add_argument('--seed',type=int,default=20261010)
    p.add_argument('--batch-size',type=int,default=512)
    a=p.parse_args()
    if a.batch_size<1 or a.wrong_species<1:p.error('Positive batch-size and wrong-species required')
    run(a)
if __name__=='__main__':main()
