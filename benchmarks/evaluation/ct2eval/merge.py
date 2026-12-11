"""Validate every completed generation chunk before publishing a merged JSONL."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from .core import sha_file, dump_json, iter_jsonl


def run(chunks_dir, generated_dir, output):
    chunks_dir,generated_dir,output=map(Path,(chunks_dir,generated_dir,output))
    index=json.loads((chunks_dir/'chunk_index.json').read_text())
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() or Path(str(output)+'.meta.json').exists():
        raise FileExistsError(f'Existing result: {output}')
    seen=set();ckpt_hash=None;checkpoint_record=None;records=0
    # Verify every source chunk and completed metadata *before* publishing anything.
    for c in index['chunks']:
        src=chunks_dir/c['name']
        if sha_file(src)!=c['sha256'] or sum(1 for _ in iter_jsonl(src))!=c['rows']:
            raise ValueError(f'Source chunk modified: {src}')
        result=generated_dir/c['name']
        meta=Path(str(result)+'.meta.json')
        if not result.is_file() or not meta.is_file():raise FileNotFoundError(f'Missing generation output: {result} or metadata')
        info=json.loads(meta.read_text())
        if info.get('input_sha256')!=c['sha256'] or info.get('records')!=c['rows'] or not info.get('all_translation_checks_passed'):
            raise ValueError(f'Invalid generation metadata: {meta}')
        if ckpt_hash is None:
            ckpt_hash=info['checkpoint_sha256']
            checkpoint_record=info.get('checkpoint_record')
        elif ckpt_hash!=info['checkpoint_sha256'] or checkpoint_record!=info.get('checkpoint_record'):
            raise ValueError('Mixed checkpoint metadata across chunks')
        actual=sum(1 for _ in iter_jsonl(result))
        if actual!=c['rows']:raise ValueError(f'Wrong number of generated records: {result}')
        if info.get('output_sha256') is not None and sha_file(result)!=info['output_sha256']:
            raise ValueError(f'Generation chunk hash mismatch: {result}')
        source_rows=(r for _,r in iter_jsonl(src))
        result_rows=(r for _,r in iter_jsonl(result))
        for a,b in zip(source_rows,result_rows):
            for key in ('eval_id','species','protein_sequence','dna_sequence'):
                if a.get(key)!=b.get(key):
                    raise ValueError(f'Generated result altered {key} compared with source: {result}')
        records+=actual
    if records!=index['records']:raise ValueError('Incomplete evaluation')
    tmp=output.with_name(output.name+f'.tmp.{os.getpid()}')
    try:
        with tmp.open('x') as dest:
            for c in index['chunks']:
                result=generated_dir/c['name']
                for _,r in iter_jsonl(result):
                    k=r.get('eval_id')
                    if not k or k in seen:raise ValueError(f'Missing/duplicate eval_id: {k}')
                    seen.add(k)
                    dest.write(json.dumps(r,sort_keys=True)+'\n')
            dest.flush();os.fsync(dest.fileno())
        os.link(tmp,output)  # exclusive publication
        dump_json(Path(str(output)+'.meta.json'), dict(
            records=records,checkpoint_sha256=ckpt_hash,checkpoint_record=checkpoint_record,
            source_sha256=index['source_sha256'],source=index['source'],
            merged_sha256=sha_file(output),chunk_index_sha256=sha_file(chunks_dir/'chunk_index.json'),
            chunk_count=len(index['chunks']),complete=True))
    finally:
        tmp.unlink(missing_ok=True)
    print('MERGED',records,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chunks',required=True)
    p.add_argument('--generated',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();run(a.chunks,a.generated,a.output)
if __name__=='__main__':main()
