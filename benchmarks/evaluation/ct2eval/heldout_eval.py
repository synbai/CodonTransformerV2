"""Held-out prediction loss, accuracy and species ablations on independent cohort.

Built from the reviewed CT2 FixedEvalCollator and diagnostic_metrics. This is
NOT the same as evaluating every gene in the full ~5.6GiB holdout directory.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from .core import sha_file, dump_json, iter_jsonl, length_group
from .species_analysis import summarize_species

CONDITIONS=('correct','wrong_1','wrong_2','wrong_3','unknown','zero')


def run(args):
    import torch
    prod=Path(args.production).resolve()
    sys.path.insert(0,str(prod))
    sys.path.insert(0,str(prod/'source'))
    from common import load_run, resolve_species, stable_seed
    from model_io import read_checkpoint, build_model, tokenizer_at
    from execution import scoped_generation
    from engine import autocast
    from diagnostic_metrics import row_statistics, aggregate, paired_deltas, synonymous_groups
    from phase1_support import FixedEvalCollator
    cfg=load_run(prod)
    ckpt=Path(args.checkpoint).resolve();input_path=Path(args.input).resolve()
    if not ckpt.is_file():raise FileNotFoundError(ckpt)
    rows=[r for _,r in iter_jsonl(input_path)]
    if args.max_records:rows=rows[:args.max_records]
    if not rows:raise ValueError('Empty benchmark')
    if len({r['eval_id'] for r in rows})!=len(rows):raise ValueError('Duplicated eval_id')
    inp_hash=sha_file(input_path);ckhash=sha_file(ckpt)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    requested_lengths=[int(x) for x in args.lengths.split(',')]
    requested_modes=args.modes.split(',')
    if len(set(requested_lengths))!=len(requested_lengths) or set(requested_lengths)-{512,1024,2048}:
        raise ValueError('Expected unique 512,1024,2048 token contexts')
    if set(requested_modes)-{'mlm','protein_only'}:raise ValueError('Expected mlm and/or protein_only')

    mapping=json.loads(Path(cfg['mapping']).read_text())
    for r in rows:
        if r.get('species') not in mapping or not r.get('eval_key'):
            raise ValueError('Input includes unmapped species or missing eval_key')
    summary=[]
    if not torch.cuda.is_available():raise RuntimeError('Use A100 Slurm GPU')
    with scoped_generation('cuda'):
        tok=tokenizer_at(prod)
        checkpoint=read_checkpoint(ckpt)
        model=build_model(checkpoint,tok,cfg,'cuda',None)
        del checkpoint
        model.eval()
        groups=torch.tensor(synonymous_groups(tok.get_vocab()),device='cuda')
        for length in requested_lengths:
            for mode in requested_modes:
                result_path=out/f'heldout_{length}_{mode}.json'
                if result_path.exists():
                    result=json.loads(result_path.read_text())
                    if any((result.get('checkpoint_sha256')!=ckhash,
                            result.get('input_sha256')!=inp_hash,
                            result.get('max_records')!=args.max_records,
                            result.get('context_tokens')!=length,
                            result.get('mode')!=mode)):
                        raise RuntimeError(f'Existing result provenance mismatch: {result_path}')
                    print('REUSED_HELDOUT',length,mode,flush=True)
                else:
                    collator=FixedEvalCollator(tok,species_to_id=mapping,
                        unknown_species_id=26678,max_species_id=28678,
                        species_dropout_prob=0.,species_random_frac=0.,
                        mlm_probability=.15,full_mask_probability=float(mode=='protein_only'),max_length=length)
                    values={k:[] for k in CONDITIONS};ids=[];strata=[]
                    with torch.inference_mode():
                        for start in range(0,len(rows),args.batch_size):
                            selected=rows[start:start+args.batch_size]
                            cpu=collator([{'json':r} for r in selected])
                            b={k:v.to('cuda') for k,v in cpu.items()}
                            sid=b['species_id']
                            assignments={'correct':sid,'unknown':torch.full_like(sid,26678),
                                         'zero':torch.full_like(sid,26678)}
                            for draw in (1,2,3):
                                offsets=torch.tensor([1+stable_seed(f'wrong{draw}:'+str(r['eval_key']))%26677 for r in selected],device='cuda')
                                assignments[f'wrong_{draw}']=(sid+offsets)%26678
                            for condition in CONDITIONS:
                                with autocast(torch.device('cuda')):
                                    logits=model(b['input_ids'],b['attention_mask'],assignments[condition],zero=condition=='zero')
                                vals=row_statistics(logits,b['labels'],groups)
                                values[condition].extend([v.clone() for v in vals])
                            ids.extend([resolve_species(r['species'],mapping,26678) for r in selected])
                            strata.extend([length_group(len(r['protein_sequence'].rstrip('*_'))) for r in selected])
                            if (start//args.batch_size)%100==0:
                                print('HELDOUT_PROGRESS',length,mode,start+len(selected),'/',len(rows),flush=True)
                    matrix={k:torch.stack(v) for k,v in values.items()}
                    matrix['wrong_mean']=torch.stack([matrix[k] for k in ('wrong_1','wrong_2','wrong_3')]).mean(0)
                    metrics={k:aggregate(v) for k,v in matrix.items()}
                    rev_mapping={int(v):k for k,v in mapping.items()}
                    detail,macro=summarize_species(matrix,ids,rev_mapping)
                    species_file=out/f'per_species_{length}_{mode}.csv'
                    with species_file.open('w',newline='') as f:
                        wr=csv.DictWriter(f,fieldnames=list(detail[0]));wr.writeheader();wr.writerows(detail)
                    deltas={k:paired_deltas(matrix['correct'],v,ids) for k,v in matrix.items() if k!='correct'}
                    by_length={}
                    for stratum in ('short','medium','long'):
                        take=[i for i,s in enumerate(strata) if s==stratum]
                        if take:
                            by_length[stratum]=dict(records=len(take),
                                correct=aggregate(matrix['correct'][take]),
                                wrong_mean_delta=paired_deltas(matrix['correct'][take],matrix['wrong_mean'][take],[ids[i] for i in take]))
                    result=dict(protocol='CT2_EVAL_V1_heldout',
                        checkpoint_sha256=ckhash,input_sha256=inp_hash,
                        checkpoint=str(ckpt),input=str(input_path),
                        max_records=args.max_records,records=len(rows),distinct_species=len(set(ids)),
                        context_tokens=length,mode=mode,conditions=metrics,deltas=deltas,length_strata=by_length,
                        macro_species_metrics=macro,
                        native_species_scale=model.scale,
                        note='Fixed held-out sample; not a full test set. Context length is tokens (protein <= tokens-3); long genes are evaluated on a cropped window for predictive loss only.')
                    dump_json(result_path,result)
                    print('HELDOUT_EVAL_FINISHED',length,mode,flush=True)
                for condition,metrics in result['conditions'].items():
                    d=result['deltas'].get(condition,{})
                    summary.append(dict(context=length,mode=mode,condition=condition,
                        records=result['records'],species=result['distinct_species'],targets=metrics['targets'],
                        raw_loss=metrics['raw_loss'],synonymous_loss=metrics['synonymous_loss'],
                        raw_accuracy=metrics['raw_accuracy'],synonymous_accuracy=metrics['synonymous_accuracy'],
                        raw_delta=d.get('raw_delta'),synonymous_delta=d.get('synonymous_delta'),
                        syn_ci_low=(d.get('synonymous_95pct_species_bootstrap') or [None,None])[0],
                        syn_ci_high=(d.get('synonymous_95pct_species_bootstrap') or [None,None])[1]))
        with (out/'heldout_summary.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(summary[0]));wr.writeheader();wr.writerows(summary)
        print('HELDOUT_EVALUATION_READY',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--production',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--lengths',default='512,1024,2048')
    p.add_argument('--modes',default='mlm,protein_only')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--max-records',type=int,default=1024,help='0 means all selected cohort rows')
    a=p.parse_args()
    if a.batch_size<1 or a.max_records<0:p.error('Invalid batch-size or max-records')
    run(a)
if __name__=='__main__':main()
