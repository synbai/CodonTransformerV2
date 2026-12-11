"""CPU-only streaming export of eligible full held-out genes to hashed GPU chunks.

Use only for major milestones/final model. It can produce millions of sequences
and several GiB of extra files. The 20%-species reserved final cohort requires
an explicit unlock; do not use it to select training hyperparameters.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from ct2eval.core import checked_native, gc3, length_group, hashed, sha_file, dump_json


def run(args):
    prepared=Path(args.prepared).resolve()
    audit=json.loads((prepared/'audit.json').read_text())
    root=Path(audit['source'])
    if args.cohort in ('final','all') and not args.unlock_final:
        raise ValueError('A full or reserved-final evaluation requires --unlock-final after model selection')
    final=set(json.loads((prepared/'reserved_final_species.json').read_text())['species'])
    exposure={}
    with (prepared/'training_exposure.csv').open(newline='') as f:
        for row in csv.DictReader(f):exposure[row['species']]=row
    files={}
    with (prepared/'source_file_sha256.jsonl').open() as f:
        for raw in f:
            d=json.loads(raw);files[d['file']]=d
    if len(files)!=audit['source_files']:raise ValueError('Source inventory count differs from frozen audit')
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Refusing to overwrite frozen full-heldout chunks')
    out.mkdir(parents=True,exist_ok=True)
    chunks=[];handle=None;records=0;in_chunk=0;path=None
    try:
        for i,(name,item) in enumerate(sorted(files.items()),1):
            src=root/name
            payload=src.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=item['sha256']:
                raise ValueError(f'Test source file changed since benchmark audit: {name}')
            doc=json.loads(payload)
            species=doc['species']
            if (args.cohort=='final' and species not in final) or \
               (args.cohort=='monitor' and exposure[species]['cohort']!='monitor'):
                continue
            for ix,g in enumerate(doc['genes']):
                try:protein,dna=checked_native(g.get('protein_sequence'),g.get('dna_sequence'))
                except ValueError:continue
                if handle is None or in_chunk==args.chunk_size:
                    if handle is not None:
                        handle.close()
                        chunks.append(dict(name=path.name,rows=in_chunk,sha256=sha_file(path)))
                    path=out/f'chunk_{len(chunks):05d}.jsonl'
                    handle=path.open('x');in_chunk=0
                key=f'{name}:{ix}:{g.get("protein_id","")}'
                record=dict(eval_id=key,eval_key=key,genome_id=doc.get('genome_id'),
                    protein_id=g.get('protein_id'),species=species,protein_sequence=protein,
                    dna_sequence=dna,protein_len=len(protein),bucket=length_group(len(protein)),
                    native_gc3=gc3(dna[:3*len(protein)]),
                    training_draws=int(exposure[species]['training_draws']),
                    training_exposure_bin=exposure[species]['exposure_bin'],
                    native_genetic_code='standard',native_gene_truncated=False)
                handle.write(json.dumps(record,sort_keys=True)+'\n')
                in_chunk+=1;records+=1
            if i%1000==0:print('FULL_EXPORT_FILES',i,'/',len(files),'genes',records,flush=True)
    finally:
        if handle:handle.close()
    if in_chunk:chunks.append(dict(name=path.name,rows=in_chunk,sha256=sha_file(path)))
    if not chunks:raise ValueError('No eligible sequences exported')
    if args.cohort=='all' and records!=audit['valid_full_length_standard_code_genes']:
        raise ValueError('All-heldout eligible count disagrees with frozen full audit')
    dump_json(out/'chunk_index.json',dict(protocol='CT2_EVAL_V2_full_heldout_export',
        source=str(root),source_audit_sha256=sha_file(prepared/'audit.json'),
        cohort=args.cohort,records=records,chunk_size=args.chunk_size,
        chunks=chunks,final_unlocked=args.unlock_final,
        note='Full-length strict standard genetic code; no silent truncation. Uses original test split.'))
    print('CT2_EVAL_V2_FULL_EXPORT_READY',args.cohort,records,len(chunks),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True)
    p.add_argument('--cohort',choices=['monitor','final','all'],required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--chunk-size',type=int,default=2048)
    p.add_argument('--unlock-final',action='store_true')
    a=p.parse_args()
    if a.chunk_size<1:p.error('chunk-size must be positive')
    run(a)
if __name__=='__main__':main()
