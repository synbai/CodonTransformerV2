"""Recreate original-report HFC/BFC/Uniform synonymous-codon baselines.

All baselines use the *same* frozen gene set and per-species training codon
frequency table as CT2. No model inference, no held-out frequency estimation.

HFC: most frequent synonymous codon (stable lexical tie-break).
BFC: codons sampled independently with probabilities proportional to positive
     training frequencies within each amino acid.
Uniform: codons sampled independently uniformly among synonymous codons.

Original report defines these baselines, but its generation RNG/seed and precise
HFC tie-breaking implementation were not in the recovered code bundle. This
module documents a reproducible implementation; it is not presented as
bit-identical to historical stochastic baseline draws.
"""
from __future__ import annotations
import argparse
import bisect
import collections
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

from .core import CODE, STOP, checked_native, checked_prediction, simple_stats, sha_file, dump_json

SYN = {
    aa: tuple(sorted(c for c, residue in CODE.items() if residue == aa))
    for aa in sorted(set(CODE.values()) - {'*'})
}
BASELINE_LABELS = ('baseline_hfc', 'baseline_bfc', 'baseline_uniform')
REQUIRED = {'eval_id', 'model', 'species', 'protein_sequence', 'native_dna', 'pred_dna'}


def stable_rng(seed, eval_id, model):
    message = f'{seed}\x00{eval_id}\x00{model}'.encode('utf-8')
    return random.Random(int.from_bytes(hashlib.sha256(message).digest(), 'big'))


def build_choices(species, aa, observed):
    codons = SYN[aa]
    scores = [observed.get((species, aa, c), 0.) for c in codons]
    if not any(v > 0 for v in scores):
        raise ValueError(f'No positive reference codon frequencies for species={species!r} AA={aa!r}')
    if any(not math.isfinite(v) or v < 0 for v in scores):
        raise ValueError(f'Invalid frequency for species={species!r} AA={aa!r}')
    hfc = min((c for c, v in zip(codons, scores) if v == max(scores)))
    running = 0.
    cumulative = []
    for value in scores:
        running += value
        cumulative.append(running)
    return dict(codons=codons, hfc=hfc, cum=tuple(cumulative), total=running,
                missing=sum((species, aa, c) not in observed for c in codons))


def generate_baseline(protein, stop, choices_by_aa, model, seed, eval_id):
    rng = stable_rng(seed, eval_id, model)
    codons = []
    for aa in protein:
        v = choices_by_aa[aa]
        if model == 'baseline_hfc':
            codon = v['hfc']
        elif model == 'baseline_bfc':
            draw = rng.random() * v['total']
            index = min(bisect.bisect_right(v['cum'], draw), len(v['codons']) - 1)
            codon = v['codons'][index]
        elif model == 'baseline_uniform':
            codon = rng.choice(v['codons'])
        else:
            raise ValueError(f'Unsupported baseline: {model}')
        codons.append(codon)
    return ''.join(codons) + stop


def validate_csv_source(input_path):
    sidecar = Path(str(input_path) + '.qc.json')
    if not sidecar.is_file():
        raise FileNotFoundError(f'Missing validated CT2 predictions QC: {sidecar}')
    qc = json.loads(sidecar.read_text())
    if qc.get('translation_checks_passed') is not True or qc.get('csv_sha256') != sha_file(input_path):
        raise ValueError('Source CT2 prediction hash / translation QC is invalid')
    return qc


def run(input_path, table_path, output_path, seed=20261009):
    import pandas as pd

    source = Path(input_path).resolve()
    table_path = Path(table_path).resolve()
    dest = Path(output_path).resolve()
    qc_out = Path(str(dest) + '.qc.json')
    if dest.exists() or qc_out.exists():
        raise FileExistsError(f'Won\'t overwrite baseline CSV or QC file: {dest}')
    if not table_path.is_file():
        raise FileNotFoundError(table_path)
    source_qc = validate_csv_source(source)
    data = pd.read_csv(source, dtype={'eval_id': 'str', 'species': 'str', 'model': 'str'}, low_memory=False)
    missing_fields = REQUIRED - set(data.columns)
    if missing_fields:
        raise ValueError(f'Missing input columns: {sorted(missing_fields)}')
    if len(data) != source_qc.get('records'):
        raise ValueError('Source CSV row count disagrees with QC')
    if data['eval_id'].isna().any() or data['eval_id'].duplicated().any():
        raise ValueError('CT2 eval_id must be nonempty and unique')
    if data['species'].isna().any() or data['species'].eq('').any():
        raise ValueError('Missing species name')
    if data['model'].nunique() != 1:
        raise ValueError('Expected exactly one CT2 model in source CSV')
    if data['model'].iat[0] in ('NATIVE_REFERENCE',) + BASELINE_LABELS:
        raise ValueError('Source should contain only the trained model')

    required_species = set(data['species'].astype(str))
    print(f'LOADING_REFERENCE species={len(required_species)}', flush=True)
    frequency_table = pd.read_parquet(table_path, columns=['species','aa','codon','frequency'])
    frequency_table = frequency_table[frequency_table['species'].astype(str).isin(required_species)]
    observed = {}
    for species, aa, codon, value in frequency_table.itertuples(index=False, name=None):
        key = (str(species), str(aa), str(codon).upper())
        if key[2] not in CODE or CODE[key[2]] != key[1] or key[1] == '*':
            raise ValueError(f'Codon table has invalid synonymous key: {key}')
        if key in observed:
            raise ValueError(f'Duplicate codon-table reference entry: {key}')
        val = float(value)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f'Nonfinite/negative reference frequency: {key}: {value}')
        observed[key] = val
    del frequency_table
    print(f'LOADED_REFERENCE_ENTRIES {len(observed)}', flush=True)

    all_aa_by_species = collections.defaultdict(set)
    # Quick metadata-only pass validates exactly the same data used by all models.
    for record in data.itertuples(index=False):
        protein, native = checked_native(record.protein_sequence, record.native_dna)
        checked_prediction(protein, record.pred_dna)
        all_aa_by_species[str(record.species)].update(protein)

    choices = {}
    missing_codon_cells = 0
    for species, aas in sorted(all_aa_by_species.items()):
        for aa in sorted(aas):
            v = build_choices(species, aa, observed)
            choices[(species, aa)] = v
            missing_codon_cells += v['missing']
    if missing_codon_cells:
        print(f'WARNING missing frequency entries for {missing_codon_cells} codon cells; '
              'missing codons have zero BFC probability; HFC uses available frequencies; '
              'Uniform still uses all genetic-code synonyms', flush=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.{os.getpid()}.tmp')
    counts = collections.Counter()
    seen = set()
    mean_sums = collections.defaultdict(float)
    output_names = list(data.columns)
    try:
        with tmp.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=output_names, extrasaction='ignore')
            w.writeheader()
            for i, r in enumerate(data.to_dict('records'), start=1):
                protein, native = checked_native(r['protein_sequence'], r['native_dna'])
                _, predicted = checked_prediction(protein, r['pred_dna'])
                species = str(r['species'])
                base_id = str(r['eval_id'])
                stop = native[-3:] if len(native) == 3*(len(protein)+1) else 'TAA'
                if stop not in STOP:
                    raise ValueError(f'Invalid native terminal stop {base_id}')
                by_aa = {aa: choices[(species, aa)] for aa in set(protein)}
                for model in (r['model'], 'NATIVE_REFERENCE') + BASELINE_LABELS:
                    if model == r['model']:
                        dna = predicted
                        uid = base_id
                    elif model == 'NATIVE_REFERENCE':
                        # Native may use an alternative initiator. Do not run
                        # checked_prediction on native; checked_native verified it.
                        dna = native
                        uid = base_id + '::native'
                    else:
                        dna = generate_baseline(protein, stop, by_aa, model, seed, base_id)
                        checked_prediction(protein, dna)
                        uid = base_id + '::' + model
                    if uid in seen:
                        raise ValueError(f'Duplicate eval_id after baseline construction: {uid}')
                    seen.add(uid)
                    stats = simple_stats(protein, native, dna)
                    row = dict(r)
                    row.update(dict(eval_id=uid, model=model, pred_dna=dna,
                                    native_gc3=stats['native_gc3'],
                                    predicted_gc3=stats['predicted_gc3'],
                                    abs_gc3_error=stats['abs_gc3_error'],
                                    native_codon_recovery=stats['native_codon_recovery'],
                                    codon_disagreements=stats['codon_disagreements'],
                                    positions=stats['positions']))
                    w.writerow(row)
                    counts[model] += 1
                    mean_sums[(model, 'abs_gc3_error')] += stats['abs_gc3_error']
                    mean_sums[(model, 'native_codon_recovery')] += stats['native_codon_recovery']
                if i % 500 == 0:
                    print(f'BASELINES_PROGRESS {i}/{len(data)}', flush=True)
            f.flush(); os.fsync(f.fileno())
        if set(counts.values()) != {len(data)} or len(counts) != 5:
            raise AssertionError(f'Baseline coverage mismatch: {counts}')
        if sum(counts.values()) != len(data)*5:
            raise AssertionError('Unexpected number of baseline rows')
        os.replace(tmp, dest)
        details = {
            'source': str(source), 'source_sha256': sha_file(source),
            'codon_table': str(table_path), 'codon_table_sha256': sha_file(table_path),
            'csv_sha256': sha_file(dest), 'translation_checks_passed': True,
            'records': sum(counts.values()), 'underlying_genes': len(data),
            'distinct_species': len(required_species),
            'models': dict(counts),
            'mean_metrics_by_model': {
                name: {'mean_abs_gc3_error': mean_sums[(name, 'abs_gc3_error')]/count,
                       'mean_native_codon_recovery': mean_sums[(name, 'native_codon_recovery')]/count}
                for name, count in sorted(counts.items())},
            'seed': seed, 'deterministic_per_gene_sampling': True,
            'missing_reference_codon_cells_used': missing_codon_cells,
            'reference_used_only_for_baseline_generation': True,
            'reference_genes_from_heldout': False,
            'stop_rule': 'native terminal stop if present; TAA otherwise',
            'notes': [
                'HFC picks highest synonymous codon frequency; alphabetical tie break.',
                'BFC samples proportional to positive synonymous frequencies, normalized by AA.',
                'Uniform samples from standard-code synonyms, independently per codon.',
                'All five models use exactly the same input protein, native reference and species.',
                'The recovered historical report did not include baseline RNG or tie-breaking code; exact stochastic draws may differ.',
            ],
        }
        dump_json(qc_out, details)
    finally:
        tmp.unlink(missing_ok=True)
    print('BASELINES_READY', dest, 'genes', len(data), 'rows', sum(counts.values()),
          'species', len(required_species), flush=True)
    for name, count in sorted(counts.items()):
        mm = details['mean_metrics_by_model'][name]
        print(f'  {name}: n={count} recovery={mm["mean_native_codon_recovery"]:.6f} '
              f'abs_gc3_error={mm["mean_abs_gc3_error"]:.6f}', flush=True)
    return details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True, help='Existing validated CT2 legacy_predictions.csv')
    p.add_argument('--codon-table', required=True, help='Training-only codon-frequency Parquet')
    p.add_argument('--output', required=True, help='New all-model comparison CSV')
    p.add_argument('--seed', type=int, default=20261009)
    a = p.parse_args()
    run(a.predictions, a.codon_table, a.output, seed=a.seed)


if __name__ == '__main__':
    main()
