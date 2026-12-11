"""Exhaustively audit CT2's organism-heldout JSON files and freeze broad monitored panels.

Important: the 2% train/test partition was created upstream; this audits its
contents and internal metadata, not original split provenance or cross-split
sequence identity. An independent final-species set is assigned but not sampled
for use until method selection is over.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import heapq
import json
from pathlib import Path

from ct2eval.core import checked_native, gc3, hashed, length_group, dump_json, sha_file, iter_jsonl

BUCKETS=('short','medium','long')


def read_species(path):
    if not path:
        return set()
    return {str(row['species']) for _,row in iter_jsonl(path)}


def get_exposure(path,mapping):
    """Count actual accepted training STREAM DRAWS, not unique corpus genes."""
    if not path:
        raise ValueError('Require --exposure-audit for defensible rare/common labels')
    report=json.loads(Path(path).read_text())
    ranks=report.get('ranks')
    if not isinstance(ranks,list) or len(ranks)!=8:
        raise ValueError('Expected eight ranked training data-audit entries')
    id_to_species={int(v):str(k) for k,v in mapping.items()}
    counts=Counter()
    for r in ranks:
        row=r.get('per_species',{})
        if not isinstance(row,dict):raise ValueError('Missing training per_species draw counts')
        accepted=int(r['counts']['accepted'])
        if sum(int(n) for n in row.values())!=accepted:
            raise ValueError('Training per_species draws disagree with accepted count')
        for sid,n in row.items():
            sid=int(sid)
            if sid not in id_to_species or int(n)<0:
                raise ValueError('Unknown species ID in training audit')
            counts[id_to_species[sid]]+=int(n)
    if report.get('continuation_step')!=40000:
        raise ValueError('Expected completed stage-0 training draw audit')
    positive=sorted(v for v in (counts.get(s,0) for s in mapping) if v>0)
    if not positive:raise ValueError('No training exposure counts in data audit')
    thresholds=[positive[min(len(positive)-1,int(len(positive)*q/5))] for q in (1,2,3,4)]
    def group(species):
        n=counts.get(species,0)
        if n==0:return 'Q0_no_observed_draws'
        idx=sum(n>v for v in thresholds)
        return ['Q1_very_low','Q2_low','Q3_medium','Q4_high','Q5_very_high'][idx]
    return counts,group,thresholds,sha_file(path)


def push_pool(heap, score, row, limit=2):
    element=(-score,row['eval_id'],row)
    if len(heap)<limit: heapq.heappush(heap,element)
    elif score < -heap[0][0]:heapq.heapreplace(heap,element)


def balanced_select(pools,n,shift=0):
    """Use different available length buckets before choosing a second from one bucket."""
    order=BUCKETS[shift%3:]+BUCKETS[:shift%3]
    by_bucket={b:[x[2] for x in sorted(pools.get(b,()),key=lambda x:-x[0])] for b in BUCKETS}
    result=[]
    for round_index in range(2):
        for b in order:
            if len(by_bucket[b])>round_index:
                result.append(by_bucket[b][round_index])
                if len(result)==n:return result
    return result


def run(args):
    root=Path(args.test_dir).resolve()
    files=sorted(root.glob('*.json'))
    if args.max_files:files=files[:args.max_files]
    if not files:raise ValueError('No per-genome JSON files found')
    mapping=json.loads(Path(args.species_mapping).read_text())
    if len(mapping)!=26678 or set(mapping.values())!=set(range(26678)):
        if not (args.max_files and args.test_small_mapping):
            raise ValueError('Production mapping must be an exact 26,678-ID bijection')
    draws,exposure_bin,thresholds,draw_audit_sha=get_exposure(args.exposure_audit,mapping)
    excluded=read_species(args.panel)|read_species(args.v1_dev)|read_species(args.v1_report)
    excluded_meta={'panel':len(read_species(args.panel)),'v1_dev':len(read_species(args.v1_dev)),
                   'v1_report':len(read_species(args.v1_report))}
    final_species={s for s in mapping if s not in excluded and
                   int(hashed(f'v2_final:{args.seed}:{s}')[:16],16)/2**64 < args.final_fraction}
    monitor_species=set(mapping)-excluded-final_species
    if not monitor_species:raise ValueError('No monitor species remain after exclusions')

    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Output already has files; never overwrite a frozen evaluation cohort')
    out.mkdir(parents=True,exist_ok=True)
    heaps=defaultdict(list)
    gene_total=0;good_total=0
    rejects=Counter(); length_counts=Counter(); group_counts=Counter()
    eligible_by_species=Counter(); input_species=Counter()
    file_fingerprints=[]
    with (out/'source_file_sha256.jsonl').open('x') as file_manifest:
        for i,path in enumerate(files,1):
            raw=path.read_bytes();file_sha=hashlib.sha256(raw).hexdigest()
            doc=json.loads(raw)
            if not isinstance(doc,dict) or not isinstance(doc.get('genes'),list):
                raise ValueError(f'Malformed heldout genome: {path.name}')
            if doc.get('test_gene_count')!=len(doc['genes']):
                raise ValueError(f'Inconsistent declared test count: {path.name}')
            species=doc.get('species')
            if species not in mapping:raise ValueError(f'Unknown CT2 species: {species!r}, file={path}')
            input_species[species]+=1
            gene_total+=len(doc['genes'])
            inventory=dict(file=path.name,sha256=file_sha,bytes=len(raw),species=species,
                           genes=len(doc['genes']))
            file_manifest.write(json.dumps(inventory,sort_keys=True)+'\n')
            file_fingerprints.append(f'{path.name}\t{file_sha}')
            if species in excluded:cohort='excluded_used_diagnostics_or_pilot'
            elif species in final_species:cohort='reserved_final'
            else:cohort='monitor'
            for idx,gene in enumerate(doc['genes']):
                group_counts[cohort]+=1
                try:
                    protein,dna=checked_native(gene.get('protein_sequence'),gene.get('dna_sequence'))
                except ValueError as exc:
                    rejects[str(exc)]+=1
                    continue
                good_total+=1
                eligible_by_species[species]+=1
                bucket=length_group(len(protein))
                length_counts[bucket]+=1
                if cohort!='monitor':continue
                eval_id=f'{path.name}:{idx}:{gene.get("protein_id", "")}'
                dnahash=hashed(dna)
                row=dict(eval_id=eval_id,eval_key=eval_id,genome_id=doc.get('genome_id'),
                         species=species,protein_id=gene.get('protein_id'),
                         species_id=int(mapping[species]),protein_sequence=protein,
                         dna_sequence=dna,protein_len=len(protein),bucket=bucket,
                         native_gc3=gc3(dna[:3*len(protein)]),
                         training_draws=int(draws.get(species,0)),
                         training_exposure_bin=exposure_bin(species),
                         native_genetic_code='standard',native_gene_truncated=False,
                         source_dna_sha256=dnahash)
                score=int(hashed(f'v2_gene:{args.seed}:{eval_id}:{dnahash}'),16)
                push_pool(heaps[(species,bucket)],score,row)
            if i%1000==0:
                print('V2_AUDIT_PROGRESS',i,'/',len(files),'test_genes',gene_total,flush=True)
    if not good_total:raise ValueError('No standard-code eligible heldout genes')
    by_species={}
    for (species,b),heap in heaps.items():
        by_species.setdefault(species,{})[b]=heap
    datasets={'monitor_coverage':[],'monitor_generation':[],'monitor_predictive':[]}
    for s in sorted(by_species):
        pools=by_species[s]
        shift=int(hashed(f'v2_bucket_shift:{args.seed}:{s}')[:8],16)%3
        for name,n in (('monitor_coverage',1),('monitor_generation',2),('monitor_predictive',6)):
            datasets[name].extend(balanced_select(pools,n,shift))
    for name,rows in datasets.items():
        if not rows:raise ValueError(f'No rows selected: {name}')
        rows.sort(key=lambda r:hashed('v2_output:'+r['eval_id']))
        seen=set()
        with (out/f'{name}.jsonl').open('x') as f:
            for row in rows:
                if row['eval_id'] in seen:raise ValueError('Duplicate evaluation ID')
                seen.add(row['eval_id'])
                f.write(json.dumps(row,sort_keys=True)+'\n')
    with (out/'training_exposure.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['species','species_id','training_draws','exposure_bin','heldout_eligible_genes','heldout_genomes','cohort'])
        writer.writeheader()
        for s in sorted(mapping):
            writer.writerow(dict(species=s,species_id=mapping[s],training_draws=draws.get(s,0),
                exposure_bin=exposure_bin(s),heldout_eligible_genes=eligible_by_species[s],
                heldout_genomes=input_species[s],cohort=('excluded_used' if s in excluded else
                   'reserved_final' if s in final_species else 'monitor')))
    dump_json(out/'reserved_final_species.json',dict(
        protocol='CT2_EVAL_V2_RESERVED_FINAL_NO_SEQUENCE_EVALUATION',
        seed=args.seed,species=sorted(final_species),
        note='Do not evaluate/tune on these species until model selection is complete'))
    report=dict(protocol='CT2_EVAL_V2_full_heldout_audit_stratified_monitor',
        source=str(root),source_files=len(files),gene_count_declared_and_actual=gene_total,
        mapping_species=len(mapping),species_with_heldout_files=len(input_species),
        valid_full_length_standard_code_genes=good_total,
        ineligible_genes=gene_total-good_total,exclusion_reasons=dict(rejects),
        valid_by_length=dict(length_counts),all_gene_cohort_counts=dict(group_counts),
        excluded_species_counts=excluded_meta,unique_used_species_excluded=len(excluded),
        monitor_eligible_species=len(by_species),reserved_final_species=len(final_species),
        missing_monitor_species=len(monitor_species-set(by_species)),
        monitor_panels={name:dict(records=len(rows),species=len(set(r['species'] for r in rows)),
            length_counts=dict(Counter(r['bucket'] for r in rows)),
            exposure_bin_counts=dict(Counter(r['training_exposure_bin'] for r in rows)),
            sha256=sha_file(out/f'{name}.jsonl')) for name,rows in datasets.items()},
        source_file_manifest_sha256=sha_file(out/'source_file_sha256.jsonl'),
        source_file_listing_sha256=hashed('\n'.join(file_fingerprints)),
        training_draw_audit_sha256=draw_audit_sha,training_draw_quintile_thresholds=thresholds,
        training_exposure_definition='Accumulated accepted stream draws through fullmask512 step 40,000, not unique corpus genes',
        standard_code_only=True,full_length_only=True,
        holdout_split_provenance='Per-genome test directory; original 2 percent split membership not independently verified against all training shards',
        note='The earlier 3,581-gene pilot and 128-species development cohorts are excluded from new monitor and final groups. Reserved final species are not evaluated during model development.')
    dump_json(out/'audit.json',report)
    print('CT2_EVAL_V2_PREPARED',json.dumps({k:report[k] for k in
        ('gene_count_declared_and_actual','valid_full_length_standard_code_genes',
         'monitor_eligible_species','reserved_final_species','monitor_panels')},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-dir',required=True)
    p.add_argument('--species-mapping',required=True)
    p.add_argument('--exposure-audit',required=True,help='Fullmask512 data_audit.json with 8 ranks')
    p.add_argument('--panel',required=True)
    p.add_argument('--v1-dev',required=True)
    p.add_argument('--v1-report',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=20261010)
    p.add_argument('--final-fraction',type=float,default=.20)
    p.add_argument('--max-files',type=int,default=0,help='Fixture mode only')
    p.add_argument('--test-small-mapping',action='store_true',help='TEST FIXTURES ONLY')
    args=p.parse_args()
    if not 0<args.final_fraction<1:p.error('Invalid final fraction')
    if args.test_small_mapping and not args.max_files:p.error('Small mapping only permitted with --max-files')
    run(args)
if __name__=='__main__':main()
