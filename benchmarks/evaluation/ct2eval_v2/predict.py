"""Restartable, one-model-load CT2 held-out prediction on large frozen JSONL chunks.

Each chunk/context/mode is independently published with a SHA256 sidecar. This
supports 100k+ samples without loading all records or logits into memory.
Unlike V1 heldout_eval, no 1,024-record limit is imposed. No approximation of
protein-only/synonymous decoding; exact production FixedEvalCollator is used.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from ct2eval.core import sha_file, dump_json, iter_jsonl, checked_native, gc3
from .checkpoint import read_for_eval

FIELDS=['eval_id','species','species_id','protein_len','length_bucket',
        'native_gc3','training_draws','training_exposure_bin',
        'context_tokens','mode','condition','targets',
        'raw_nll_sum','synonymous_nll_sum','raw_correct_count','synonymous_correct_count']
SUPPORTED_CONDITIONS={'correct','wrong_1','wrong_2','wrong_3','unknown','zero'}


def result_paths(root,length,mode,chunk_name):
    folder=Path(root)/f'context_{length}'/mode
    return folder/chunk_name.replace('.jsonl','.csv'),folder/chunk_name.replace('.jsonl','.csv.meta.json')


def verify_existing(csv_path,meta_path,expected):
    if not csv_path.exists() and not meta_path.exists():return False
    if not csv_path.is_file() or not meta_path.is_file():
        raise RuntimeError(f'Orphan CSV or metadata; inspect before rerun: {csv_path}')
    info=json.loads(meta_path.read_text())
    for k,v in expected.items():
        if info.get(k)!=v:
            raise RuntimeError(f'Existing evaluation differs in {k}: {csv_path}')
    if info.get('output_sha256')!=sha_file(csv_path):
        raise RuntimeError(f'Existing evaluation CSV hash mismatch: {csv_path}')
    count=0
    with csv_path.open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=FIELDS:raise RuntimeError('Existing CSV schema differs')
        for _ in reader:count+=1
    if count!=info['result_rows']:raise RuntimeError('Existing CSV row count mismatch')
    return True


def run(args):
    import torch
    prod=Path(args.production).resolve()
    source=Path(args.checkpoint).resolve()
    chunk_dir=Path(args.chunks).resolve()
    index_file=chunk_dir/'chunk_index.json'
    index=json.loads(index_file.read_text())
    if not index.get('chunks') or index['records']<1:
        raise ValueError('Invalid chunk index')
    for c in index['chunks']:
        path=chunk_dir/c['name']
        if sha_file(path)!=c['sha256']:
            raise ValueError(f'Chunk input changed: {path}')
    input_hash=sha_file(index_file)
    cp_hash=sha_file(source)
    modes=tuple(x.strip() for x in args.modes.split(',') if x.strip())
    lengths=tuple(int(x) for x in args.lengths.split(','))
    conditions=tuple(x.strip() for x in args.conditions.split(',') if x.strip())
    if not modes or set(modes)-{'mlm','protein_only'} or len(set(modes))!=len(modes):
        raise ValueError('Modes must be mlm and/or protein_only')
    if not lengths or set(lengths)-{512,1024,2048} or len(set(lengths))!=len(lengths):
        raise ValueError('Lengths must be unique among 512,1024,2048')
    if not conditions or 'correct' not in conditions or set(conditions)-SUPPORTED_CONDITIONS or len(set(conditions))!=len(conditions):
        raise ValueError('Always include correct, and use supported conditions only')
    out=Path(args.output).resolve()
    cfg, effective_cfg, cp=read_for_eval(prod,source,args.branch_manifest)
    sys.path.insert(0,str(prod));sys.path.insert(0,str(prod/'source'))
    from common import stable_seed,resolve_species
    from model_io import build_model,tokenizer_at
    from phase1_support import FixedEvalCollator
    from diagnostic_metrics import row_statistics,synonymous_groups
    from execution import scoped_generation
    from engine import autocast
    mapping=json.loads(Path(cfg['mapping']).read_text())
    if not torch.cuda.is_available():raise RuntimeError('GPU is required; submit Slurm A100 job')
    with scoped_generation('cuda'):
        tokenizer=tokenizer_at(prod)
        model=build_model(cp,tokenizer,effective_cfg,'cuda',None)
        del cp
        model.eval()
        groups=torch.tensor(synonymous_groups(tokenizer.get_vocab()),device='cuda')
        print('V2_PREDICT_GPU_READY',torch.cuda.get_device_name(0),
              'checkpoint',cp_hash,'chunks',len(index['chunks']),flush=True)
        done=0
        deadline=time.monotonic()+args.max_runtime_seconds if args.max_runtime_seconds else None
        for c in index['chunks']:
            chunk_path=chunk_dir/c['name']
            for length in lengths:
                for mode in modes:
                    out_csv,out_meta=result_paths(out,length,mode,c['name'])
                    spec=dict(schema=2,checkpoint_sha256=cp_hash,chunk_index_sha256=input_hash,
                         input_sha256=c['sha256'],records=c['rows'],context_tokens=length,
                         mode=mode,conditions=list(conditions),
                         mapping_sha256=cfg['mapping_sha256'],
                         effective_checkpoint_fingerprint=effective_cfg['fingerprint'])
                    if verify_existing(out_csv,out_meta,spec):
                        print('V2_REUSED',c['name'],length,mode,flush=True)
                        continue
                    if deadline and time.monotonic()>deadline:
                        print('V2_PREDICT_PAUSED_SAFE',done,'completed chunk-modes',flush=True)
                        return
                    out_csv.parent.mkdir(parents=True,exist_ok=True)
                    tmp=out_csv.with_name(f'.{out_csv.name}.{os.getpid()}.tmp')
                    count=0;record_count=0
                    collator=FixedEvalCollator(tokenizer,species_to_id=mapping,
                        unknown_species_id=26678,max_species_id=28678,
                        species_dropout_prob=0.,species_random_frac=0.,mlm_probability=.15,
                        full_mask_probability=float(mode=='protein_only'),max_length=length)
                    def score_batch(batch,writer):
                        nonlocal count,record_count
                        cpu=collator([{'json':r} for r in batch])
                        gpu={k:v.to('cuda') for k,v in cpu.items()}
                        sid=gpu['species_id']
                        assigns={'correct':sid,'unknown':torch.full_like(sid,26678),
                                 'zero':torch.full_like(sid,26678)}
                        for draw in (1,2,3):
                            if f'wrong_{draw}' in conditions:
                                offsets=torch.tensor([1+stable_seed(f'wrong{draw}:'+str(r['eval_key']))%26677 for r in batch],device='cuda')
                                assigns[f'wrong_{draw}']=(sid+offsets)%26678
                        metrics={}
                        with torch.inference_mode():
                            for condition in conditions:
                                with autocast(torch.device('cuda')):
                                    logits=model(gpu['input_ids'],gpu['attention_mask'],assigns[condition],zero=condition=='zero')
                                metrics[condition]=row_statistics(logits,gpu['labels'],groups)
                        for i,r in enumerate(batch):
                            protein,native=checked_native(r['protein_sequence'],r['dna_sequence'])
                            sp=resolve_species(r['species'],mapping,26678)
                            for condition in conditions:
                                vals=metrics[condition][i].tolist()
                                if not all(math.isfinite(x) for x in vals) or vals[0]<=0:
                                    raise ValueError('Nonfinite or empty supervised codon metric')
                                writer.writerow(dict(eval_id=r['eval_id'],species=r['species'],species_id=sp,
                                    protein_len=len(protein),length_bucket=r.get('bucket',''),
                                    native_gc3=gc3(native[:3*len(protein)]),
                                    training_draws=r.get('training_draws',''),
                                    training_exposure_bin=r.get('training_exposure_bin','unknown'),
                                    context_tokens=length,mode=mode,condition=condition,
                                    targets=int(vals[0]),raw_nll_sum=vals[1],synonymous_nll_sum=vals[2],
                                    raw_correct_count=vals[3],synonymous_correct_count=vals[4]))
                                count+=1
                        record_count+=len(batch)
                    try:
                        with tmp.open('x',newline='') as f:
                            writer=csv.DictWriter(f,fieldnames=FIELDS)
                            writer.writeheader()
                            buffer=[]
                            for _,r in iter_jsonl(chunk_path):
                                buffer.append(r)
                                if len(buffer)==args.batch_size:
                                    score_batch(buffer,writer);buffer=[]
                            if buffer:score_batch(buffer,writer)
                            f.flush();os.fsync(f.fileno())
                        if record_count!=c['rows'] or count!=record_count*len(conditions):
                            raise ValueError('Chunk evaluation count mismatch')
                        os.link(tmp,out_csv)
                        dump_json(out_meta,{**spec,'result_rows':count,'output_sha256':sha_file(out_csv),
                                             'numeric_schema':'raw_nll_sum and synonymous_nll_sum are per-record sums'})
                    finally:
                        tmp.unlink(missing_ok=True)
                    done+=1
                    print('V2_PREDICT_CHUNK_COMPLETE',c['name'],length,mode,record_count,flush=True)
    print('V2_PREDICT_COMPLETE',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--production',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--branch-manifest',help='For provenance-validated phase-2 branch checkpoints')
    p.add_argument('--chunks',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--lengths',default='512,1024,2048')
    p.add_argument('--modes',default='mlm,protein_only')
    p.add_argument('--conditions',default='correct',help='correct,wrong_1,wrong_2,wrong_3,unknown,zero')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--max-runtime-seconds',type=int,default=0)
    args=p.parse_args()
    if args.batch_size<1 or args.max_runtime_seconds<0:p.error('Invalid batch-size/deadline')
    run(args)
if __name__=='__main__':main()
