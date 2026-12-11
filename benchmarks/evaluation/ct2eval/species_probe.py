"""Inference-only CT2 species-scale sweep using the ORIGINAL supervised scorer.

Use development cohort only. Does not save or modify model weights; restores
native scale on exit. Real GPU/production integration needs Jean Zay validation.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from .core import sha_file, dump_json, iter_jsonl
from .species_analysis import summarize_species

CONDITIONS=('correct','wrong_1','wrong_2','wrong_3','unknown','zero')


def run(args):
    prod=Path(args.production).resolve()
    sys.path.insert(0,str(prod))
    sys.path.insert(0,str(prod/'source'))
    import torch
    from common import load_run, stable_seed, resolve_species
    from model_io import read_checkpoint, build_model, tokenizer_at
    from execution import scoped_generation
    from engine import autocast
    from diagnostic_metrics import row_statistics, aggregate, paired_deltas, synonymous_groups
    from phase1_support import FixedEvalCollator

    cfg=load_run(prod)
    ckpt=Path(args.checkpoint).resolve()
    if not ckpt.is_file():raise FileNotFoundError(ckpt)
    source=Path(args.input).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    rows=[r for _,r in iter_jsonl(source)]
    if args.max_records: rows=rows[:args.max_records]
    if not rows:raise ValueError('Empty development data')
    if len(set(r['species'] for r in rows))<2:raise ValueError('At least two real species are required')
    mapping=json.loads(Path(cfg['mapping']).read_text())
    for r in rows:
        if not r.get('eval_key') or r['species'] not in mapping:
            raise ValueError(f'Invalid eval key/species: {r.get("eval_id")}')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    ckhash=sha_file(ckpt);input_hash=sha_file(source)
    scales=[float(x) for x in args.scales.split(',')]
    if len(set(scales))!=len(scales) or any(x<0 or not math.isfinite(x) or x>1 for x in scales):
        raise ValueError('Scales must be unique finite values in [0,1]')
    if 0 not in scales or not any(math.isclose(x,0.0347,abs_tol=1e-10) for x in scales):
        raise ValueError('Include zero and native 0.0347 controls')

    device=torch.device('cuda')
    if not torch.cuda.is_available():raise RuntimeError('Use a one-GPU Slurm A100 allocation')
    with scoped_generation('cuda'):
        tok=tokenizer_at(prod)
        ck=read_checkpoint(ckpt)
        model=build_model(ck,tok,cfg,device,None)
        del ck
        model.eval()
        native_scale=model.scale
        groups=torch.tensor(synonymous_groups(tok.get_vocab()),device=device)
        collator=FixedEvalCollator(tok,species_to_id=mapping,
            unknown_species_id=26678,max_species_id=28678,
            species_dropout_prob=0.,species_random_frac=0.,
            mlm_probability=.15,full_mask_probability=float(args.mode=='protein_only'),
            max_length=args.length)
        tokweights=model.model.get_input_embeddings().weight.detach().float()
        speciesweights=model.species_embed.weight.detach().float()
        token_norm=float(tokweights.norm(dim=-1).mean())
        species_norm=float(speciesweights[:26678].norm(dim=-1).mean())
        unique_ids=sorted({resolve_species(r['species'],mapping,26678) for r in rows})
        selected_norm=float(speciesweights[unique_ids].norm(dim=-1).mean())
        summary=[]
        try:
            for scale in scales:
                label=f'scale_{scale:.8f}'.replace('.','p')
                checkpoint_result=out/(label+'.json')
                if checkpoint_result.exists():
                    result=json.loads(checkpoint_result.read_text())
                    if result.get('checkpoint_sha256')!=ckhash or result.get('input_sha256')!=input_hash or result.get('max_records')!=args.max_records or result.get('mode')!=args.mode or result.get('length')!=args.length:
                        raise RuntimeError(f'Existing scale result has different provenance: {checkpoint_result}')
                    print('REUSED_SCALE',scale,flush=True)
                else:
                    model.scale=scale
                    values={k:[] for k in CONDITIONS}; ids=[]
                    divergence={k:[0.,0.,0] for k in CONDITIONS if k!='correct'}
                    # For each mask, all conditions see IDENTICAL input tokens/labels.
                    with torch.inference_mode():
                        for start in range(0,len(rows),args.batch_size):
                            batch_rows=rows[start:start+args.batch_size]
                            batch=collator([{'json':r} for r in batch_rows])
                            b={k:v.to(device) for k,v in batch.items()}
                            sid=b['species_id']
                            wrong={}
                            for draw in (1,2,3):
                                offsets=torch.tensor([1+stable_seed(f'ct2_eval_wrong:{draw}:{r["eval_key"]}')%26677 for r in batch_rows],device=device)
                                wrong[f'wrong_{draw}']=(sid+offsets)%26678
                            assignments={'correct':sid,**wrong,'unknown':torch.full_like(sid,26678),'zero':torch.full_like(sid,26678)}
                            gold=b['labels'][b['labels'].ne(-100)]
                            allowed=groups[None,:].eq(groups[gold,None]) & groups[None,:].ge(0)
                            base_logits=None
                            for condition in CONDITIONS:
                                with autocast(device):
                                    logits=model(b['input_ids'],b['attention_mask'],assignments[condition],zero=condition=='zero')
                                sums=row_statistics(logits,b['labels'],groups)
                                values[condition].extend([s.clone() for s in sums])
                                target=logits[b['labels'].ne(-100)].float().masked_fill(~allowed,float('-inf'))
                                if condition=='correct':
                                    base_logits=target
                                else:
                                    logp=torch.log_softmax(base_logits,dim=-1)
                                    logq=torch.log_softmax(target,dim=-1)
                                    p=torch.exp(logp)
                                    kl=(p*(torch.where(allowed,logp-logq,torch.zeros_like(logp)))).sum(-1)
                                    changed=(base_logits.argmax(-1)!=target.argmax(-1)).sum().item()
                                    divergence[condition][0]+=float(kl.sum())
                                    divergence[condition][1]+=int(changed)
                                    divergence[condition][2]+=len(gold)
                            ids.extend([resolve_species(r['species'],mapping,26678) for r in batch_rows])
                            if (start//args.batch_size)%25==0:
                                print('PROBE_PROGRESS',scale,start+len(batch_rows),'/',len(rows),flush=True)
                    tensors={k:torch.stack(v) for k,v in values.items()}
                    wrong_mean=torch.stack([tensors[k] for k in ('wrong_1','wrong_2','wrong_3')]).mean(0)
                    tensors['wrong_mean']=wrong_mean
                    agg={k:aggregate(v) for k,v in tensors.items()}
                    rev_mapping={int(v):k for k,v in mapping.items()}
                    detail,macro=summarize_species(tensors,ids,rev_mapping)
                    with (out/(label+'_by_species.csv')).open('w',newline='') as f:
                        wr=csv.DictWriter(f,fieldnames=list(detail[0]));wr.writeheader();wr.writerows(detail)
                    delta={k:paired_deltas(tensors['correct'],v,ids) for k,v in tensors.items() if k!='correct'}
                    kl={k:dict(mean_synonymous_kl=v[0]/v[2],codon_flip_fraction=v[1]/v[2],
                               targets=v[2]) for k,v in divergence.items()}
                    result=dict(protocol='CT2_EVAL_V1_species_probe',checkpoint_sha256=ckhash,input_sha256=input_hash,
                        checkpoint=str(ckpt),input=str(source),length=args.length,mode=args.mode,
                        max_records=args.max_records,records=len(rows),distinct_species=len(set(ids)),
                        scale=scale,trained_species_scale=native_scale,
                        token_embedding_mean_norm=token_norm,species_embedding_mean_norm=species_norm,
                        selected_species_mean_norm=selected_norm,
                        scaled_selected_species_to_token_norm_ratio=scale*selected_norm/token_norm,
                        metrics=agg,paired_deltas=delta,condition_vs_correct=kl,
                        macro_species_metrics=macro,
                        gpu_name=torch.cuda.get_device_name(0),
                        note='Inference-only; correct-host improvement must be evaluated jointly with absolute loss. KL and flips measure sensitivity, not host fitness.')
                    dump_json(checkpoint_result,result)
                    print('SCALE_COMPLETED',scale,'correct_syn_loss',agg['correct']['synonymous_loss'],
                          'wrong_delta',delta['wrong_mean']['synonymous_delta'],flush=True)
                for name,metrics in result['metrics'].items():
                    ds=result['paired_deltas'].get(name,{})
                    diag=result['condition_vs_correct'].get(name,{})
                    summary.append(dict(scale=scale,condition=name,length=args.length,mode=args.mode,
                        records=result['records'],distinct_species=result['distinct_species'],
                        raw_loss=metrics['raw_loss'],synonymous_loss=metrics['synonymous_loss'],
                        raw_accuracy=metrics['raw_accuracy'],synonymous_accuracy=metrics['synonymous_accuracy'],
                        raw_delta=ds.get('raw_delta'),synonymous_delta=ds.get('synonymous_delta'),
                        syn_ci_low=(ds.get('synonymous_95pct_species_bootstrap') or [None,None])[0],
                        syn_ci_high=(ds.get('synonymous_95pct_species_bootstrap') or [None,None])[1],
                        synonymous_kl=diag.get('mean_synonymous_kl'),codon_flip_fraction=diag.get('codon_flip_fraction'),
                        embedding_ratio=result['scaled_selected_species_to_token_norm_ratio']))
        finally:
            model.scale=native_scale
        fieldnames=list(summary[0])
        with (out/'scale_sweep_summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(summary)
        print('SPECIES_SWEEP_READY',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--production',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--input',required=True,help='Development cohort only')
    p.add_argument('--output',required=True)
    p.add_argument('--length',type=int,default=512,choices=(512,1024,2048))
    p.add_argument('--mode',choices=('mlm','protein_only'),default='protein_only')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--max-records',type=int,default=96)
    p.add_argument('--scales',default='0,0.01735,0.0347,0.05,0.07,0.1')
    a=p.parse_args()
    if a.batch_size<1 or a.max_records<1:p.error('Require positive batch size/max-records')
    run(a)
if __name__=='__main__':main()
