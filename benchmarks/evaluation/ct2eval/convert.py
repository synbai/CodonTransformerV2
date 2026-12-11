"""Validate one-to-one predicted/native CDS and produce legacy scorer CSV + QC."""
from __future__ import annotations
import argparse
import collections
import csv
import json
from pathlib import Path
from .core import checked_native, checked_prediction, simple_stats, length_group, dump_json, sha_file, iter_jsonl

COLUMNS=['eval_id','model','species','genome_id','protein_id','bucket','protein_len',
         'protein_sequence','native_dna','pred_dna','native_gc3','predicted_gc3',
         'abs_gc3_error','native_codon_recovery','codon_disagreements','positions']


def run(source,output,label):
    source=Path(source);output=Path(output)
    if output.exists() or Path(str(output)+'.qc.json').exists():raise FileExistsError(output)
    meta=Path(str(source)+'.meta.json')
    if not meta.is_file():raise FileNotFoundError('Missing generation/merge metadata; cannot verify provenance')
    meta_data=json.loads(meta.read_text())
    if meta_data.get('complete') is not True:raise ValueError('Expected complete merged predictions; use ct2eval.merge first')
    if meta_data['merged_sha256']!=sha_file(source):raise ValueError('Predictions differ from merged manifest hash')
    tmp=output.with_name(output.name+'.tmp')
    if tmp.exists():raise FileExistsError(tmp)
    counts=collections.Counter();species=set();seen=set();sum_gc3=0.;sum_recovery=0.
    try:
        with tmp.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=COLUMNS)
            writer.writeheader()
            for lineno,row in iter_jsonl(source):
                key=row.get('eval_id')
                if not key or key in seen:raise ValueError(f'{source}:{lineno} missing/duplicate eval_id')
                seen.add(key)
                protein,native=checked_native(row.get('protein_sequence'),row.get('dna_sequence'))
                _,predicted=checked_prediction(protein,row.get('predicted_dna'))
                if row.get('species_id') is None or row.get('translation_matches') is not True:
                    raise ValueError(f'{key} missing species ID or translation verification')
                bucket=length_group(len(protein))
                if row.get('bucket')!=bucket:raise ValueError(f'{key} incorrect length stratum')
                metrics=simple_stats(protein,native,predicted)
                writer.writerow(dict(eval_id=key,model=label,species=row['species'],
                    genome_id=row.get('genome_id'),protein_id=row.get('protein_id'),
                    bucket=bucket,protein_len=len(protein),protein_sequence=protein,
                    native_dna=native,pred_dna=predicted,**metrics))
                counts[bucket]+=1;species.add(row['species'])
                sum_gc3+=metrics['abs_gc3_error'];sum_recovery+=metrics['native_codon_recovery']
        if sum(counts.values())!=meta_data['records']:
            raise ValueError(f'Expected {meta_data["records"]} records, verified {sum(counts.values())}')
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp.replace(output)
        n=sum(counts.values())
        dump_json(Path(str(output)+'.qc.json'),dict(source=str(source.resolve()),source_sha256=sha_file(source),
            csv_sha256=sha_file(output),model=label,records=n,distinct_species=len(species),
            lengths=dict(counts),mean_abs_gc3_error=sum_gc3/n,mean_native_codon_recovery=sum_recovery/n,
            translation_checks_passed=True,checkpoint_sha256=meta_data['checkpoint_sha256'],
            note='Generated DNA includes stop; biological codon metrics must compare coding positions only.'))
        print('CONVERTED_AND_VALIDATED',n,output)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--model-label',required=True)
    a=p.parse_args();run(a.input,a.output,a.model_label)
if __name__=='__main__':main()
