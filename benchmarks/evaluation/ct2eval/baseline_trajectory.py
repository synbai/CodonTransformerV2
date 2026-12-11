"""Build across-stage CT2 + HFC/BFC/Uniform/native comparison trajectories."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

METRICS={
    'csi':('csi_summary_by_model.csv',
           ('formal_csi_own','formal_csi_wrong_mean',
            'delta_log_formal_csi_own_minus_wrong')),
    'minmax':('minmax_summary_by_model.csv',
              ('abs_mean_minmax_diff','profile_mae','profile_rmse',
               'profile_corr','profile_dtw_norm')),
    'cai':('cai_summary_by_model.csv',('cai_top10csi_train',)),
}


def run(runs,output,cohort='report'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs=Path(runs);output=Path(output)
    biology_rows=[];gen_rows=[];signatures=[]
    for stage in sorted(p for p in runs.iterdir() if p.is_dir()):
        base=stage/cohort
        biological=base/'biological_with_baselines'
        if not biological.is_dir():continue
        meta_path=base/'predictions.jsonl.meta.json'
        baseline_qc=base/'baselines'/'all_models.csv.qc.json'
        if not meta_path.is_file() or not baseline_qc.is_file():
            raise FileNotFoundError(f'Missing baseline provenance for {stage.name}')
        info=json.loads(meta_path.read_text())
        qc=json.loads(baseline_qc.read_text())
        record=info.get('checkpoint_record') or {}
        step=record.get('continuation_step')
        if step is None:
            raise ValueError(f'No verified continuation step in {meta_path}')
        if info.get('source_sha256') is None:
            raise ValueError(f'No manifest source hash in {meta_path}')
        signatures.append((info['source_sha256'],qc['codon_table_sha256'],qc['seed'],
                           qc['underlying_genes'],qc['distinct_species']))
        pre=dict(stage_label=stage.name,continuation_step=int(step),
                 cohort=cohort,checkpoint_stage=record.get('stage'))
        for model,values in qc['mean_metrics_by_model'].items():
            for metric,value in values.items():
                gen_rows.append(dict(**pre,model=model,metric=metric,value=float(value),
                                     n=qc['underlying_genes']))
        for family,(filename,names) in METRICS.items():
            path=(base/'biological_cai_with_baselines'/filename) if family=='cai' and (base/'biological_cai_with_baselines'/filename).is_file() else (biological/filename)
            if not path.is_file():continue
            with path.open(newline='') as f:
                for r in csv.DictReader(f):
                    for metric in names:
                        if not r.get(metric):continue
                        v=float(r[metric])
                        if not math.isfinite(v):continue
                        biology_rows.append(dict(**pre,model=r['model'],
                            rare_mode=r.get('rare_mode','all'),family=family,
                            metric=metric,value=v,n=int(float(r['n']))))
    if not biology_rows:raise ValueError('No scored baseline trajectories found')
    if len(set(signatures)) != 1:
        raise ValueError('Cannot compare stages using inconsistent cohort/reference/seed/species counts')
    output.mkdir(parents=True,exist_ok=True)
    def csv_write(path,items):
        fields=list(items[0])
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
    csv_write(output/'biological_baseline_trajectories.csv',biology_rows)
    csv_write(output/'generation_baseline_trajectories.csv',gen_rows)
    plots=output/'plots';plots.mkdir(exist_ok=True)
    for rows in (biology_rows,gen_rows):
        signatures_here=sorted({(r.get('family','generation'),r['metric'],r.get('rare_mode','all')) for r in rows})
        for family,metric,rare in signatures_here:
            matched=[r for r in rows if (r.get('family','generation'),r['metric'],r.get('rare_mode','all'))==(family,metric,rare)]
            models=sorted(set(r['model'] for r in matched))
            fig,ax=plt.subplots(figsize=(10,5))
            for model in models:
                subset=sorted((r for r in matched if r['model']==model),key=lambda r:r['continuation_step'])
                ax.plot([r['continuation_step'] for r in subset],
                        [r['value'] for r in subset],marker='o',label=model)
            ax.set(xlabel='CT2 continuation optimizer updates', ylabel=metric,
                   title=f'{family.upper()} {metric} ({rare})')
            ax.legend(fontsize=8,ncol=2)
            ax.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(plots/f'{family}_{metric}_{rare}.png',dpi=160)
            plt.close(fig)
    print('BASELINE_TRAJECTORY_READY',output,'biological_rows',len(biology_rows),
          'generation_rows',len(gen_rows),flush=True)
    return biology_rows,gen_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--cohort',default='report')
    a=p.parse_args();run(a.runs,a.output,a.cohort)


if __name__=='__main__':main()
