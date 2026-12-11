"""Single-load, restartable CT2 generation on one GPU, preserving sealed model.

Calls production generation.generate_batch unchanged. Performs complete CPU
input validation, tests the longest real gene on GPU, then writes per-chunk
atomic outputs, and finally merges/validates every predicted CDS.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from ct2eval.core import checked_native, checked_prediction, sha_file, dump_json, iter_jsonl
from ct2eval.preflight import check as preflight_check


def run(args):
    prod=Path(args.production).resolve()
    sys.path.insert(0,str(prod))
    sys.path.insert(0,str(prod/'source'))
    from common import resolve_species
    from model_io import tokenizer_at, build_model
    from .checkpoint import read_for_eval
    from generation import generate_batch, generation_precision
    import torch

    ckpt=Path(args.checkpoint).resolve()
    cfg, effective_cfg, verified_checkpoint = read_for_eval(prod,ckpt,args.branch_manifest)
    if not ckpt.is_file():raise FileNotFoundError(ckpt)
    chunks=Path(args.chunks).resolve(); generated=Path(args.generated).resolve()
    index=json.loads((chunks/'chunk_index.json').read_text())
    mapping=json.loads(Path(cfg['mapping']).read_text())
    # Full preflight BEFORE loading a ~1.6 GB checkpoint or initializing CUDA.
    longest=None; seen=set();total=0
    for c in index['chunks']:
        path=chunks/c['name']
        if sha_file(path)!=c['sha256']:raise ValueError(f'Input chunk changed: {path}')
        count=0
        for lineno,r in iter_jsonl(path):
            protein,native=checked_native(r.get('protein_sequence'),r.get('dna_sequence'))
            resolve_species(r.get('species'),mapping,26678)
            key=r.get('eval_id')
            if not key or key in seen:raise ValueError(f'Duplicate/invalid eval_id at {path}:{lineno}')
            if r.get('native_gene_truncated'):raise ValueError('Truncated input forbidden in full-length cohort')
            seen.add(key);count+=1
            if longest is None or len(protein)>len(longest['protein_sequence']):
                longest=r
        if count!=c['rows']:raise ValueError(f'Input chunk count mismatch: {path}')
        total+=count
    if total!=index['records'] or total<1:raise ValueError('Input index count mismatch')
    print('GPU_INPUT_PREFLIGHT_PASSED',total,'longest',len(longest['protein_sequence']),flush=True)
    if not torch.cuda.is_available():raise RuntimeError('One CUDA GPU required inside A100 Slurm allocation')
    generated.mkdir(parents=True,exist_ok=True)
    ckhash=sha_file(ckpt)
    with generation_precision('cuda'):
        tok=tokenizer_at(prod)
        saved=verified_checkpoint
        checkpoint_record=dict(stage=saved.get('stage'),stage_step=saved.get('stage_step'),
            continuation_step=saved.get('continuation_step'),global_step=saved.get('global_step'),
            fingerprint=saved.get('fingerprint'))
        model=build_model(saved,tok,effective_cfg,'cuda',None)
        del saved
        model.eval()
        print('GPU_READY',torch.cuda.get_device_name(0),checkpoint_record,flush=True)
        # The longest valid input is the most useful context/memory smoke test.
        if not args.skip_smoke:
            with torch.inference_mode():
                prediction=generate_batch(model,tok,[longest],mapping)[0]
            checked_prediction(longest['protein_sequence'],prediction['predicted_dna'])
            print('LONGEST_GENE_SMOKE_PASSED',longest.get('eval_id'),
                len(longest['protein_sequence']),flush=True)
        for i,c in enumerate(index['chunks']):
            path=chunks/c['name'];target=generated/c['name'];meta=Path(str(target)+'.meta.json')
            if target.exists() or meta.exists():
                if not target.exists() or not meta.exists():
                    raise RuntimeError(f'Partial publication; inspect before retrying: {target}')
                info=json.loads(meta.read_text())
                if info.get('checkpoint_sha256')!=ckhash or info.get('input_sha256')!=c['sha256'] or info.get('records')!=c['rows'] or not info.get('all_translation_checks_passed'):
                    raise RuntimeError(f'Existing output has incompatible provenance: {target}')
                if info.get('output_sha256') is not None and sha_file(target)!=info['output_sha256']:
                    raise RuntimeError(f'Existing output checksum mismatch: {target}')
                if sum(1 for _ in iter_jsonl(target))!=c['rows']:
                    raise RuntimeError(f'Existing output incomplete: {target}')
                print('SKIPPED_VERIFIED_CHUNK',i,c['name'],flush=True)
                continue
            tmp=target.with_name(f'.{target.name}.{os.getpid()}.tmp')
            count=0
            try:
                with tmp.open('x') as out:
                    batch=[]
                    def emit(batch):
                        nonlocal count
                        predictions=generate_batch(model,tok,batch,mapping)
                        for original,prediction in zip(batch,predictions):
                            if prediction.get('eval_id')!=original.get('eval_id'):
                                raise ValueError('Production generation altered eval_id')
                            checked_prediction(original['protein_sequence'],prediction['predicted_dna'])
                            out.write(json.dumps(prediction,sort_keys=True)+'\n')
                            count+=1
                    with torch.inference_mode():
                        for _,record in iter_jsonl(path):
                            batch.append(record)
                            if len(batch)==args.batch_size:emit(batch);batch=[]
                        if batch:emit(batch)
                    out.flush();os.fsync(out.fileno())
                if count!=c['rows']:raise ValueError(f'Generated {count}/{c["rows"]} records in {c["name"]}')
                os.link(tmp,target)  # exclusive publish
                dump_json(meta,dict(checkpoint=str(ckpt),checkpoint_sha256=ckhash,
                    checkpoint_record=checkpoint_record,source_manifest=str(path),
                    input_sha256=c['sha256'],records=count,all_translation_checks_passed=True,
                    species_scale=model.scale,model_origin='sealed_CT2_production_generate_batch',
                    gpu_name=torch.cuda.get_device_name(0),output_sha256=sha_file(target)))
            finally:
                tmp.unlink(missing_ok=True)
            print('GENERATED_CHUNK',i+1,'/',len(index['chunks']),count,c['name'],flush=True)
    from ct2eval.merge import run as merge_run
    from ct2eval.convert import run as convert_run
    merged=Path(args.merged).resolve(); csv_file=Path(args.csv).resolve()
    if not merged.exists():
        if Path(str(merged)+'.meta.json').exists():
            raise RuntimeError(f'Orphan merged metadata; inspect before rerunning: {merged}')
        merge_run(chunks,generated,merged)
    else:
        merged_meta=Path(str(merged)+'.meta.json')
        if not merged_meta.is_file():
            raise RuntimeError(f'Existing merged output has no metadata: {merged}')
        merged_info=json.loads(merged_meta.read_text())
        if (merged_info.get('merged_sha256')!=sha_file(merged) or
            merged_info.get('checkpoint_sha256')!=ckhash or
            merged_info.get('chunk_index_sha256')!=sha_file(chunks/'chunk_index.json') or
            merged_info.get('records')!=index['records'] or
            merged_info.get('complete') is not True):
            raise RuntimeError(f'Existing merged output fails hash/record/checkpoint checks: {merged}')
    if not csv_file.exists():
        if Path(str(csv_file)+'.qc.json').exists():
            raise RuntimeError(f'Orphan CSV QC sidecar; inspect before rerunning: {csv_file}')
        convert_run(merged,csv_file,args.label)
    else:
        csv_meta=Path(str(csv_file)+'.qc.json')
        if not csv_meta.is_file():
            raise RuntimeError(f'Existing CSV lacks QC metadata: {csv_file}')
        csv_info=json.loads(csv_meta.read_text())
        if (csv_info.get('csv_sha256')!=sha_file(csv_file) or
            csv_info.get('source_sha256')!=sha_file(merged) or
            csv_info.get('checkpoint_sha256')!=ckhash or
            csv_info.get('records')!=index['records'] or
            csv_info.get('model')!=args.label or
            csv_info.get('translation_checks_passed') is not True):
            raise RuntimeError(f'Existing scorer CSV fails hash/checkpoint/count checks: {csv_file}')
    print('CT2_STAGE_GENERATION_COMPLETE',csv_file,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--production',required=True)
    p.add_argument('--branch-manifest',help='Required for a versioned A100 phase-2 branch checkpoint')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--chunks',required=True)
    p.add_argument('--generated',required=True)
    p.add_argument('--merged',required=True)
    p.add_argument('--csv',required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--skip-smoke',action='store_true',help='Only for reruns after successful smoke')
    args=p.parse_args()
    if args.batch_size<1:p.error('batch-size must be positive')
    run(args)
if __name__=='__main__':main()
