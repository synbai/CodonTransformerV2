"""Guarded adapters to the USER'S recovered, original CSI/CAI/MinMax scorers.

This module does not redefine their mathematical metrics. It checks data/table
compatibility and runs their known command line interfaces.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import math
import subprocess
import sys
from pathlib import Path
from .core import sha_file, dump_json

SCRIPTS=dict(csi='eval_formal_csi_own_wrong_rare.py',
             rank='eval_formal_csi_species_rank_gpu_rare.py',
             cai='eval_cai_top10csi_train_reference_safe_w8_rare.py',
             minmax='eval_minmax_dtw_ct2_stages.py')


def run(args):
    import pandas as pd
    pred=Path(args.predictions).resolve()
    qc=Path(str(pred)+'.qc.json')
    if not qc.exists():raise FileNotFoundError(f'Validated predictions QC sidecar is required: {qc}')
    report=json.loads(qc.read_text())
    if report.get('csv_sha256')!=sha_file(pred) or report.get('translation_checks_passed') is not True:
        raise ValueError('Prediction CSV fails its QC hash / translation proof')
    freq=Path(args.codon_table).resolve()
    if not freq.is_file():raise FileNotFoundError(freq)
    needed={'species','aa','codon','frequency','rare_lt_0_001','rare_lt_0_01'}
    try:
        table=pd.read_parquet(freq,columns=sorted(needed))
    except ImportError as exc:
        raise RuntimeError('Reading codon parquet requires pyarrow or fastparquet in the environment') from exc
    missing=needed-set(table.columns)
    if missing:raise ValueError(f'Missing expected frequency-table fields: {missing}')
    available=set(table['species'].dropna().astype(str))
    input_df=pd.read_csv(pred,low_memory=False)
    require={'eval_id','species','model','bucket','protein_len','pred_dna','native_dna'}
    if require-set(input_df.columns):raise ValueError(f'Missing prediction fields: {require-set(input_df.columns)}')
    if input_df['eval_id'].isna().any() or input_df['eval_id'].duplicated().any():
        raise ValueError('Prediction eval_id must be unique and nonempty')
    usable=input_df[input_df['species'].astype(str).isin(available)].copy()
    unsupported=input_df[~input_df['species'].astype(str).isin(available)]
    if len(usable)<2 or usable['species'].nunique()<2:
        raise ValueError('Fewer than two codon-table-supported prediction species; cannot calculate own-versus-wrong CSI')
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output must be a new empty directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    supported=out/'supported_predictions.csv'
    # Paired native control: score the same native CDS with identical species,
    # reference table and rare-codon filters. Keep model labels separate so
    # it never contaminates generated-model summaries.
    if args.native_baseline:
        native=usable.copy()
        native['pred_dna']=native['native_dna']
        native['model']='NATIVE_REFERENCE'
        native['eval_id']=native['eval_id'].astype(str)+'::native'
        scored=pd.concat([usable,native],ignore_index=True)
    else:
        scored=usable
    scored.to_csv(supported,index=False)
    lib=Path(args.legacy_dir).resolve()
    for key,name in SCRIPTS.items():
        if (key in args.metrics or (key=='rank' and args.rank)) and not (lib/name).is_file():
            raise FileNotFoundError(lib/name)
    prefix=out/'csi'
    cmds=[]
    if 'csi' in args.metrics:
        cmds.append(('csi',[sys.executable,str(lib/SCRIPTS['csi']),
            '--predictions',str(supported),'--codon_table',str(freq),
            '--out_prefix',str(prefix),'--batch_size',str(args.csi_batch),
            '--device',args.device]))
    if 'minmax' in args.metrics:
        cmds.append(('minmax',[sys.executable,str(lib/SCRIPTS['minmax']),
            '--predictions',str(supported),'--codon_table',str(freq),
            '--out_prefix',str(out/'minmax'),'--window','18',
            '--workers',str(args.workers)]))
    if args.rank:
        cmds.append(('rank',[sys.executable,str(lib/SCRIPTS['rank']),
            '--predictions',str(supported),'--codon_table',str(freq),
            '--out_prefix',str(out/'rank'),'--batch_size',str(args.rank_batch),
            '--device',args.device]))

    if 'cai' in args.metrics:
        if not args.cai_cache:raise ValueError('--cai-cache is required when requesting CAI')
        cache=Path(args.cai_cache).resolve()
        signature=dict(table_sha256=sha_file(freq),species=sorted(set(usable['species'].astype(str))),
            shards_per_batch=args.shards_per_batch, reference_protocol='top_frac_0.10_training_only')
        manifest=cache/'ct2eval_cache_manifest.json'
        existing=sorted(cache.glob('train_topcsi_batch_*.parquet')) if cache.exists() else []
        if existing:
            if not manifest.is_file():
                raise RuntimeError('Existing CAI cache lacks a matching provenance manifest. Do not reuse unknown/partial 159-species caches.')
            stored=json.loads(manifest.read_text())
            if any(stored.get(k)!=v for k,v in signature.items()):
                raise RuntimeError('CAI training reference cache belongs to a different table/species universe')
            if len(existing)!=stored.get('cache_batch_files'):raise RuntimeError('Incomplete CAI cache')
        elif not args.build_cai_cache:
            raise RuntimeError('CAI cache not built. Use --build-cai-cache with --shard-glob in one dedicated CPU run.')
        elif cache.exists() and any(cache.iterdir()):
            raise RuntimeError('CAI cache directory is nonempty but missing valid parquet batches; clean manually after inspecting.')
        cai_cmd=[sys.executable,str(lib/SCRIPTS['cai']),
            '--predictions',str(supported),'--codon_table',str(freq),
            '--out_prefix',str(out/'cai'),'--cache_dir',str(cache),
            '--top_frac','0.10','--workers',str(args.workers),
            '--shards_per_batch',str(args.shards_per_batch)]
        if not existing:
            if not args.shard_glob:raise ValueError('--shard-glob required to build new CAI reference')
            shards=glob.glob(args.shard_glob)
            if len(shards)!=args.expected_shards:
                raise ValueError(f'Expected {args.expected_shards} training shards but found {len(shards)}')
            cai_cmd+=['--shard_glob',args.shard_glob]
        cmds.append(('cai',cai_cmd))
    else:signature=None

    audit=dict(protocol='CT2_EVAL_V1_biological_legacy_adapters',prediction_sha256=sha_file(pred),
        codon_table_sha256=sha_file(freq),input_records=len(input_df),supported_records=len(usable),
        unsupported_records=len(unsupported),native_baseline=args.native_baseline,
        total_scored_rows=len(scored),supported_species=usable['species'].nunique(),
        unsupported_species=sorted(set(unsupported['species'].astype(str))),
        rank_requested=args.rank,metrics=args.metrics,reference_window_codons=18,
        command_labels=[name for name,_ in cmds],
        note='Only codon-table-supported rows are scored. Wrong CSI universe is the fixed supported prediction species; species rank uses all table species. CAI reference is training-only, top 10% CSI.')
    dump_json(out/'scoring_manifest.json',audit)
    for name,cmd in cmds:
        print('BEGIN',name,cmd,flush=True)
        with (out/f'{name}.log').open('w') as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        if name=='cai' and args.build_cai_cache and signature is not None:
            batchfiles=sorted(cache.glob('train_topcsi_batch_*.parquet'))
            if len(batchfiles)!=math.ceil(args.expected_shards/args.shards_per_batch):
                raise RuntimeError('CAI training cache incomplete; do NOT trust these scores')
            dump_json(cache/'ct2eval_cache_manifest.json',{**signature,'cache_batch_files':len(batchfiles),
                'shard_count':args.expected_shards,'shard_glob':args.shard_glob})
        print('FINISHED',name,flush=True)
    print('BIOLOGICAL_EVALUATION_READY',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True)
    p.add_argument('--codon-table',required=True)
    p.add_argument('--legacy-dir',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--metrics',default='csi,minmax',help='Comma-separated: csi,minmax,cai')
    p.add_argument('--no-native-baseline',dest='native_baseline',action='store_false',default=True)
    p.add_argument('--rank',action='store_true',help='Heavy all-species CSI ranking, opt in explicitly')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--csi-batch',type=int,default=64)
    p.add_argument('--rank-batch',type=int,default=32)
    p.add_argument('--cai-cache')
    p.add_argument('--build-cai-cache',action='store_true')
    p.add_argument('--shard-glob')
    p.add_argument('--expected-shards',type=int,default=5874)
    p.add_argument('--shards-per-batch',type=int,default=250)
    args=p.parse_args();args.metrics=tuple(x.strip() for x in args.metrics.split(',') if x.strip())
    if set(args.metrics)-{'csi','minmax','cai'}:p.error('Unknown metric')
    run(args)
if __name__=='__main__':main()
