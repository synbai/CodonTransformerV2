"""CPU preflight every manifest row before any GPU submission."""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
from .core import checked_native, length_group, sha_file, dump_json, iter_jsonl


def check(input_path, mapping_path):
    mapping=json.loads(Path(mapping_path).read_text())
    counts=collections.Counter();by_species=collections.Counter();seen=set();issues=[]
    for lineno,r in iter_jsonl(input_path):
        try:
            key=r['eval_id']
            if not isinstance(key,str) or not key:raise ValueError('missing_eval_id')
            if key in seen:raise ValueError('duplicate_eval_id')
            seen.add(key)
            if r.get('species') not in mapping:raise ValueError('species_not_in_mapping')
            protein,dna=checked_native(r.get('protein_sequence'),r.get('dna_sequence'))
            if 'bucket' in r and r['bucket']!=length_group(len(protein)):
                raise ValueError('incorrect_length_bucket')
            if r.get('native_gene_truncated') is True: raise ValueError('truncated_gene_in_full_length_benchmark')
            counts[length_group(len(protein))]+=1
            by_species[r['species']]+=1
        except (ValueError,KeyError,TypeError) as exc:
            issues.append({'line':lineno,'eval_id':r.get('eval_id'), 'error':str(exc)})
    return dict(input=str(Path(input_path).resolve()),input_sha256=sha_file(input_path),
        mapping_sha256=sha_file(mapping_path),rows=sum(counts.values()),lengths=dict(counts),
        distinct_species=len(by_species),invalid_count=len(issues),errors=issues[:100])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--species-mapping',required=True)
    p.add_argument('--report',required=True)
    a=p.parse_args()
    report=check(a.input,a.species_mapping)
    dump_json(a.report,report)
    print(json.dumps(report,indent=2))
    if not report['rows'] or report['invalid_count']:raise SystemExit('PREFLIGHT FAILED: do not submit')
    print('PREFLIGHT PASSED')
if __name__=='__main__': main()
