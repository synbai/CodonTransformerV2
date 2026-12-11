"""Baseline comparison tables/plots from checked multi-model sequences and scorers."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from .core import sha_file

GEN_COLUMNS = ('native_codon_recovery','abs_gc3_error','nt_identity')
MODEL_ORDER = ('NATIVE_REFERENCE','baseline_uniform','baseline_bfc','baseline_hfc')


def run(predictions, biology_dir, output, cai_dir=None):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    predictions = Path(predictions).resolve()
    biology_dir = Path(biology_dir).resolve()
    output = Path(output).resolve()
    qc_path = Path(str(predictions) + '.qc.json')
    if not qc_path.is_file(): raise FileNotFoundError(qc_path)
    qc = json.loads(qc_path.read_text())
    if qc.get('translation_checks_passed') is not True or qc.get('csv_sha256') != sha_file(predictions):
        raise ValueError('Multi-model CSV / translation QC failed')
    if not biology_dir.is_dir(): raise FileNotFoundError(biology_dir)
    df = pd.read_csv(predictions,low_memory=False)
    model_names = set(df['model'].astype(str))
    if not set(MODEL_ORDER).issubset(model_names):
        raise ValueError('Comparison is missing required three baselines or native')
    if any(len(x)!=qc['underlying_genes'] for _,x in df.groupby('model')):
        raise ValueError('Unequal gene counts across models')
    if df['species'].nunique()!=qc['distinct_species']:
        raise ValueError('Species coverage changed')

    def identity(row):
        n = int(row['protein_len'])
        a = row['native_dna'][:3*n]
        b = row['pred_dna'][:3*n]
        if len(a)!=len(b) or len(a)!=3*n: raise ValueError('Mismatched sequence length')
        return sum(x==y for x,y in zip(a,b))/(3*n)
    df['nt_identity'] = df.apply(identity,axis=1)
    generation = df.groupby('model',as_index=False).agg(n=('eval_id','size'),
            species=('species','nunique'),
            native_codon_recovery=('native_codon_recovery','mean'),
            abs_gc3_error=('abs_gc3_error','mean'),
            nt_identity=('nt_identity','mean'))
    output.mkdir(parents=True,exist_ok=True)
    generation.to_csv(output/'generation_baseline_comparison.csv',index=False)

    metric_settings = {
        'csi': ('csi_summary_by_model.csv',
                ('formal_csi_own','formal_csi_wrong_mean',
                 'delta_log_formal_csi_own_minus_wrong')),
        'minmax': ('minmax_summary_by_model.csv',
                   ('abs_mean_minmax_diff','profile_mae','profile_rmse',
                    'profile_corr','profile_dtw_norm')),
        'cai': ('cai_summary_by_model.csv',('cai_top10csi_train',)),
    }
    models = sorted(model_names,key=lambda name: (0,name) if name=='NATIVE_REFERENCE' else (1,name))
    figdir = output/'plots';figdir.mkdir(exist_ok=True)
    counts = {}
    for group,(filename,columns) in metric_settings.items():
        path=(Path(cai_dir).resolve() if group=='cai' and cai_dir else biology_dir)/filename
        if not path.is_file():
            continue
        table=pd.read_csv(path,low_memory=False)
        required={'model','rare_mode','n'}
        if required-set(table.columns):raise ValueError(f'Missing columns in {path.name}: {required-set(table.columns)}')
        if not model_names.issubset(set(table['model'].astype(str))):
            raise ValueError(f'Models missing from {path.name}')
        if table.duplicated(['model','rare_mode']).any():
            raise ValueError(f'Duplicate model/rare mode in {path.name}')
        if not all(int(x)==qc['underlying_genes'] for x in table['n']):
            raise ValueError(f'Unmatched counts in {path.name}')
        table.to_csv(output/f'{group}_baseline_comparison.csv',index=False)
        counts[group]=len(table)
        for metric in columns:
            if metric not in table.columns:continue
            for rare in sorted(table['rare_mode'].dropna().unique()):
                part=table[table['rare_mode']==rare].set_index('model')
                if part[metric].dropna().empty:continue
                part=part.loc[[m for m in models if m in part.index]]
                fig,ax=plt.subplots(figsize=(10,5))
                ax.bar(range(len(part)),part[metric].astype(float))
                ax.set_xticks(range(len(part)))
                ax.set_xticklabels(part.index,rotation=22,ha='right')
                ax.set_ylabel(metric)
                ax.set_title(f'{group.upper()} {metric} | {rare}')
                ax.grid(axis='y',alpha=.2)
                fig.tight_layout()
                fig.savefig(figdir/f'{group}_{metric}_{rare}.png',dpi=160)
                plt.close(fig)
    for metric in GEN_COLUMNS:
        sub=generation.set_index('model').loc[[m for m in models if m in set(generation['model'])]]
        fig,ax=plt.subplots(figsize=(10,5))
        ax.bar(range(len(sub)),sub[metric].astype(float))
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.index,rotation=22,ha='right')
        ax.set_ylabel(metric)
        ax.set_title('Generation: '+metric)
        ax.grid(axis='y',alpha=.2)
        fig.tight_layout()
        fig.savefig(figdir/f'generation_{metric}.png',dpi=160)
        plt.close(fig)
    lines = [
        '# CT2 vs original frequency baselines',
        '',
        f'- Frozen genes: **{qc["underlying_genes"]}**',
        f'- Species: **{qc["distinct_species"]}**',
        f'- Predictions SHA256: `{sha_file(predictions)}`',
        f'- Training codon table SHA256: `{qc["codon_table_sha256"]}`',
        f'- Seed: `{qc["seed"]}`',
        '- Baselines: HFC, BFC, Uniform; native is a reference, not a generator.',
        '- Stop codons are excluded from body metrics.',
        '- Native self-correlations and zero profile errors are trivial controls.',
        '- High CSI for HFC is expected by construction.',
        '- BFC / Uniform are seeded stochastic draws, so repeated seeds are useful for variance estimation.',
        '- The legacy report preserved the definitions but not the original stochastic seed and tie-break rule.',
        '',
        '## Generation summary',
        '',
        "```text",
        generation.to_string(index=False),
        "```",
        '',
        '## Biological score files',
        '',
    ]
    for group in ('csi','minmax','cai'):
        lines.append(f'- {group.upper()}: '+ ('available' if group in counts else 'not yet available'))
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('BASELINE_COMPARISON_READY',output,'generation_models',len(generation),
          'biological_score_tables',','.join(counts),flush=True)
    return counts


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',required=True)
    ap.add_argument('--biology-dir',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--cai-dir',help='Optional separately scored CAI baseline directory')
    a=ap.parse_args();run(a.predictions,a.biology_dir,a.output,a.cai_dir)


if __name__=='__main__':
    main()
