"""Read-only full test-directory audit and deterministic species-balanced cohorts."""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
from .core import checked_native, length_group, hashed, sha_file, dump_json, iter_jsonl


def run(args):
    root=Path(args.test_dir).resolve()
    files=sorted(root.glob('*.json'))
    if args.max_files:files=files[:args.max_files]
    if not files:raise ValueError('No test JSON files found')
    mapping=json.loads(Path(args.species_mapping).read_text())
    if len(mapping)!=26678 or set(mapping.values())!=set(range(26678)):
        raise ValueError('CT2 mapping is not the expected 26,678-species bijection')
    panel_ids,panel_dna,panel_species=set(),set(),set()
    if args.panel:
        for _,r in iter_jsonl(args.panel):
            if r.get('eval_key'): panel_ids.add(r['eval_key'])
            if r.get('species') is not None:panel_species.add(r['species'])
            if r.get('dna_sequence'):panel_dna.add(hashed(''.join(r['dna_sequence'].split()).upper().replace('U','T')))
    out=Path(args.output).resolve()
    if any((out/n).exists() for n in ('dev.jsonl','report.jsonl','audit.json')):
        raise FileExistsError('Refusing to overwrite an existing benchmark; choose a new --output')
    out.mkdir(parents=True,exist_ok=True)

    # Pass 1: exhaustively check the declared test gene count and collect species.
    gene_total=0;count_mismatch=[];species_counts=collections.Counter();parse_errors=[]
    mapping_missing=collections.Counter()
    for i,path in enumerate(files):
        try:
            org=json.loads(path.read_text())
            if not isinstance(org,dict) or not isinstance(org.get('genes'),list):raise ValueError('missing genes list')
            declared=org.get('test_gene_count')
            if declared!=len(org['genes']): count_mismatch.append([path.name,declared,len(org['genes'])])
            gene_total+=len(org['genes'])
            sp=org.get('species')
            if sp not in mapping:mapping_missing[str(sp)]+=len(org['genes'])
            else:species_counts[sp]+=len(org['genes'])
        except Exception as exc:
            parse_errors.append([path.name,str(exc)])
        if (i+1)%5000==0:print('AUDIT_FILES',i+1,flush=True)
    if parse_errors or count_mismatch or mapping_missing:
        dump_json(out/'audit_failure.json',dict(parse_errors=parse_errors[:100],count_mismatch=count_mismatch[:100],
            missing_species=dict(mapping_missing.most_common(100)),source_files=len(files)))
        raise ValueError(f'Holdout audit failed: parse={len(parse_errors)}, counts={len(count_mismatch)}, mapping={len(mapping_missing)}; see audit_failure.json')

    species=sorted((s for s in species_counts if s not in panel_species), key=lambda s:hashed(f'{args.seed}:species:{s}'))
    if args.dev_species>len(species):
        raise ValueError('Not enough species for development cohort')
    dev=set(species[:args.dev_species])
    # Exclude diagnostic-panel species from BOTH cohorts, and keep the
    # development and reporting species disjoint from each other.
    candidates=[s for s in species if s not in dev]
    if args.report_species>len(candidates):
        raise ValueError('Not enough species remaining after original-panel species exclusion')
    groups={'dev':dev,'report':set(candidates[:args.report_species])}
    fold={s:k for k,v in groups.items() for s in v}
    selected=collections.defaultdict(list)
    rejected=collections.Counter();examined=collections.Counter()
    # Pass 2: only selected species; no arbitrary gene-order bias.
    for i,path in enumerate(files):
        org=json.loads(path.read_text())
        s=org.get('species')
        if s not in fold:continue
        for ix,gene in enumerate(org['genes']):
            examined[fold[s]]+=1
            evkey=f"{path.name}:{ix}:{gene.get('protein_id','')}"
            if evkey in panel_ids:
                rejected['existing_diagnostic_panel']+=1;continue
            try:
                protein,dna=checked_native(gene.get('protein_sequence'),gene.get('dna_sequence'))
            except ValueError as exc:
                rejected[str(exc)]+=1;continue
            if hashed(dna) in panel_dna:
                rejected['sequence_overlaps_diagnostic_panel']+=1;continue
            bucket=length_group(len(protein))
            key=(fold[s],s,bucket)
            score=hashed(f'{args.seed}:gene:{evkey}:{hashed(dna)}')
            row=dict(eval_id=evkey,eval_key=evkey,genome_id=org.get('genome_id'),
                protein_id=gene.get('protein_id'),species=s,protein_sequence=protein,
                dna_sequence=dna,protein_len=len(protein),bucket=bucket,
                native_genetic_code='standard',native_gene_truncated=False)
            pool=selected[key]
            pool.append((score,row))
            pool.sort(key=lambda x:x[0])
            if len(pool)>args.per_species_per_bucket:pool.pop()
        if (i+1)%5000==0:print('SAMPLE_FILES',i+1,flush=True)

    total_rows={};seen_dna=set();written_species={};by_length={};duplicates=0
    for cohort in ('dev','report'):
        rows=[]
        for (group,s,bucket), pool in selected.items():
            if group==cohort:rows.extend(r for _,r in pool)
        rows.sort(key=lambda r:hashed('output:'+r['eval_id']))
        clean=[]
        for row in rows:
            signature=hashed(row['dna_sequence'])
            if signature in seen_dna:
                duplicates+=1;continue
            seen_dna.add(signature);clean.append(row)
        if not clean:raise ValueError(f'Empty {cohort} benchmark; adjust sampling or gene eligibility')
        with (out/f'{cohort}.jsonl').open('w') as f:
            for r in clean:f.write(json.dumps(r,sort_keys=True)+'\n')
        total_rows[cohort]=len(clean)
        written_species[cohort]=len(set(r['species'] for r in clean))
        by_length[cohort]=dict(collections.Counter(r['bucket'] for r in clean))

    report=dict(protocol='CT2_EVAL_V1_species_disjoint_development_and_reporting',
        source=str(root),files=len(files),all_declared_and_actual_genes=gene_total,
        species_with_test_genes=len(species_counts),candidate_species_after_panel_exclusion=len(species),ct2_mapping_species=len(mapping),
        selected_species_target={k:len(v) for k,v in groups.items()},
        selected_species_observed=written_species,selected_genes=total_rows,
        lengths=by_length,rejections_on_selected_species=dict(rejected),
        genes_examined_in_selected_species=dict(examined),duplicate_cds_dropped=duplicates,
        excluded_original_diagnostic_panel=len(panel_ids),
        original_diagnostic_panel_species=len(panel_species),
        report_excludes_all_diagnostic_species=not bool(groups['report'] & panel_species),
        dev_excludes_all_diagnostic_species=not bool(groups['dev'] & panel_species),
        original_panel_sha256=sha_file(args.panel) if args.panel else None,
        species_mapping_sha256=sha_file(args.species_mapping),
        output_sha256={k:sha_file(out/f'{k}.jsonl') for k in groups},
        seed=args.seed,per_species_per_length=args.per_species_per_bucket,
        note='These are disjoint species development/report cohorts, NOT a verified 2% split proof. Strict standard-code full-length CDS only. No truncation or windowing. Exact gene split provenance must be audited separately.',
        full_audit=not bool(args.max_files))
    dump_json(out/'audit.json',report)
    print(json.dumps({k:report[k] for k in ('files','all_declared_and_actual_genes','species_with_test_genes','selected_genes','selected_species_observed','lengths','rejections_on_selected_species')},indent=2),flush=True)
    print('MANIFESTS_READY',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-dir',required=True)
    p.add_argument('--species-mapping',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--panel',help='Existing diagnostic eval_panel.jsonl, excluded from both benchmarks')
    p.add_argument('--dev-species',type=int,default=128)
    p.add_argument('--report-species',type=int,default=512)
    p.add_argument('--per-species-per-bucket',type=int,default=3)
    p.add_argument('--seed',type=int,default=20261008)
    p.add_argument('--max-files',type=int,help='TEST FIXTURES ONLY; partial directory audit')
    a=p.parse_args()
    if min(a.dev_species,a.report_species,a.per_species_per_bucket)<1: p.error('All sample counts must be positive')
    run(a)
if __name__=='__main__':main()
