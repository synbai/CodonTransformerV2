"""Split preflighted JSONL into immutable, restartable Slurm GPU chunks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .core import sha_file, dump_json, iter_jsonl


def run(input_path, outdir, chunk_size):
    if chunk_size<1:raise ValueError('chunk-size must be >= 1')
    outdir=Path(outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f'{outdir} is not empty; refusing to overwrite chunk manifests')
    outdir.mkdir(parents=True,exist_ok=True)
    files=[];f=None;n=0;i=-1
    try:
        for _,doc in iter_jsonl(input_path):
            if n%chunk_size==0:
                if f:f.close()
                i+=1
                path=outdir/f'chunk_{i:05d}.jsonl'
                f=path.open('x')
                files.append([path,0])
            f.write(json.dumps(doc,sort_keys=True)+'\n')
            files[-1][1]+=1
            n+=1
    finally:
        if f:f.close()
    if n==0:raise ValueError('Empty input manifest')
    manifest=dict(source=str(Path(input_path).resolve()),source_sha256=sha_file(input_path),
        records=n,chunk_size=chunk_size,chunks=[dict(name=path.name,rows=rows,sha256=sha_file(path)) for path,rows in files])
    dump_json(outdir/'chunk_index.json',manifest)
    print(f'SPLIT {n} records across {len(files)} chunks:',outdir)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--chunk-size',type=int,default=128)
    args=p.parse_args();run(args.input,args.output,args.chunk_size)
if __name__=='__main__':main()
