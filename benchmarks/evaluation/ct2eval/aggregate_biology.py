"""Cross-stage CSI, CAI, MinMax, GC3 and recovery trajectories from checked files."""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

FILES={'csi':'csi_summary_by_model.csv',
       'cai':'cai_summary_by_model.csv',
       'minmax':'minmax_summary_by_model.csv'}
METRICS={'csi':('formal_csi_own','formal_csi_wrong_mean','delta_log_formal_csi_own_minus_wrong'),
         'cai':('cai_top10csi_train','missing_weight_frac','rare_skipped_frac'),
         'minmax':('abs_mean_minmax_diff','profile_mae','profile_rmse','profile_corr','profile_dtw_norm')}


def run(run_root,output):
    run_root=Path(run_root);output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    rows=[];qc_rows=[]
    for stage_dir in sorted(p for p in run_root.iterdir() if p.is_dir()):
        for cohort_dir in sorted(p for p in stage_dir.iterdir() if p.is_dir()):
            bio=cohort_dir/'biological_cpu'
            if not bio.is_dir():continue
            meta=cohort_dir/'predictions.jsonl.meta.json'
            if not meta.is_file():
                raise ValueError(f'Missing generation checkpoint provenance: {meta}')
            info=json.loads(meta.read_text())
            ck=info.get('checkpoint_record') or {}
            step=ck.get('continuation_step')
            if step is None:
                raise ValueError(f'Missing continuation_step in metadata: {meta}')
            run_stage=ck.get('stage')
            label=stage_dir.name;cohort=cohort_dir.name
            for metric_type,filename in FILES.items():
                csv_path=bio/filename
                if not csv_path.is_file():continue
                with csv_path.open(newline='') as f:
                    for r in csv.DictReader(f):
                        item=dict(stage_label=label,checkpoint_stage=run_stage,
                            continuation_step=step,cohort=cohort,metric_family=metric_type,
                            model=r.get('model'),rare_mode=r.get('rare_mode'))
                        for key in METRICS[metric_type]:
                            try:item[key]=float(r[key])
                            except (ValueError,TypeError,KeyError):item[key]=None
                        item['n']=int(float(r.get('n') or 0))
                        rows.append(item)
            qc=cohort_dir/'legacy_predictions.csv.qc.json'
            if qc.is_file():
                r=json.loads(qc.read_text())
                qc_rows.append(dict(stage_label=label,checkpoint_stage=run_stage,continuation_step=step,
                    cohort=cohort,model=r.get('model'),n=r['records'],
                    mean_abs_gc3_error=r['mean_abs_gc3_error'],
                    mean_native_codon_recovery=r['mean_native_codon_recovery']))
    if not rows and not qc_rows:raise ValueError('No biological or sequence QC reports yet')
    def to_csv(path,records):
        if not records:return
        cols=sorted({k for r in records for k in r})
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols)
            writer.writeheader();writer.writerows(records)
    to_csv(output/'biological_trajectories.csv',rows)
    to_csv(output/'generation_qc_trajectories.csv',qc_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs=output/'plots';figs.mkdir(exist_ok=True)
    for family,metric_names in METRICS.items():
        for metric in metric_names:
            groups=defaultdict(list)
            for r in rows:
                if r['metric_family']!=family or r.get(metric) is None or not math.isfinite(r[metric]):continue
                groups[(r['cohort'],r['model'],r['rare_mode'],r['checkpoint_stage'])].append(r)
            if not groups:continue
            fig,ax=plt.subplots(figsize=(11,6))
            for key,items in sorted(groups.items(),key=lambda kv:str(kv[0])):
                items=sorted(items,key=lambda x:x['continuation_step'])
                ax.plot([v['continuation_step'] for v in items],[v[metric] for v in items],
                    marker='o',markersize=3,label=' | '.join(map(str,key)))
            ax.set(xlabel='CT2 continuation optimizer updates',ylabel=metric,
                   title=f'{family.upper()} — {metric} across checkpoints')
            ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
            fig.tight_layout();fig.savefig(figs/f'{family}_{metric}.png',dpi=180);plt.close(fig)
    if qc_rows:
        for metric in ('mean_abs_gc3_error','mean_native_codon_recovery'):
            groups=defaultdict(list)
            for r in qc_rows:groups[(r['cohort'],r['checkpoint_stage'])].append(r)
            fig,ax=plt.subplots(figsize=(10,5))
            for label,items in groups.items():
                items=sorted(items,key=lambda x:x['continuation_step'])
                ax.plot([x['continuation_step'] for x in items],[x[metric] for x in items],marker='o',label=str(label))
            ax.set(xlabel='Continuation optimizer updates',ylabel=metric,title=f'Generated CDS: {metric}')
            ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
            fig.savefig(figs/f'generated_{metric}.png',dpi=180);plt.close(fig)
    print('BIOLOGICAL_TRAJECTORIES_READY',output,'biological_rows',len(rows),'qc_rows',len(qc_rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();run(a.runs,a.output)
if __name__=='__main__':main()
