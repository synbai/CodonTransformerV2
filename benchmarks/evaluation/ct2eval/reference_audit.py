"""CPU codon-frequency reference coverage audit BEFORE expensive GPU generation."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from .core import sha_file, dump_json, iter_jsonl


def run(args):
    import pandas as pd
    path=Path(args.codon_table)
    if not path.is_file():raise FileNotFoundError(path)
    cols=['species','aa','codon','frequency','rare_lt_0_001','rare_lt_0_01']
    freq=pd.read_parquet(path,columns=cols)
    if not set(cols)<=set(freq.columns):raise ValueError('Missing codon-reference columns')
    if freq.empty:raise ValueError('Codon reference is empty')
    if freq[['species','aa','codon']].isna().any().any():raise ValueError('Null species/AA/codon reference')
    if freq.duplicated(['species','aa','codon']).any():raise ValueError('Duplicate species/AA/codon reference entries')
    if not all(math.isfinite(float(x)) and float(x)>=0 for x in freq['frequency']):
        raise ValueError('Invalid codon-frequency values')
    reference=set(freq['species'].astype(str))
    report=dict(codon_table=str(path.resolve()),codon_table_sha256=sha_file(path),
        table_species=len(reference),reference_entries=len(freq),cohorts={})
    for label,input_path in [('dev',args.dev),('report',args.report)]:
        rows=[r for _,r in iter_jsonl(input_path)]
        species=set(r['species'] for r in rows)
        covered=[r for r in rows if r['species'] in reference]
        target_species=species & reference
        report['cohorts'][label]=dict(records=len(rows),species=len(species),
            supported_species=len(target_species),supported_records=len(covered),
            species_coverage=len(target_species)/len(species) if species else 0,
            record_coverage=len(covered)/len(rows) if rows else 0,
            missing_species_examples=sorted(species-reference)[:20],
            generation_input_sha256=sha_file(input_path))
        if len(target_species)<2:raise ValueError(f'{label} cohort has <2 codon-reference species; biological CSI own-vs-wrong impossible')
    dump_json(args.output,report)
    print(json.dumps(report,indent=2))
    print('REFERENCE_COVERAGE_AUDIT_PASSED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--codon-table',required=True)
    p.add_argument('--dev',required=True)
    p.add_argument('--report',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();run(a)
if __name__=='__main__':main()
