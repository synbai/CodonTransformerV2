"""Stage-by-stage evaluation reports from CT2's real nested JSON schema."""
from __future__ import annotations
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def save_csv(path,rows,columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def parse(evaluation_root,log_root):
    rows,delta_rows,strata_rows,generation_rows=[],[],[],[]
    files=sorted(Path(evaluation_root).rglob('evaluation_*.json'))
    for f in files:
        if not re.fullmatch(r'evaluation_\d{6}\.json',f.name):continue
        doc=json.loads(f.read_text())
        if 'panels' not in doc:continue
        step=int(doc['continuation_step']);tag=doc.get('tag','')
        stage=f.parent.name
        for length, panel in doc['panels'].items():
            for mode,block in panel['modes'].items():
                for condition, metrics in block['conditions'].items():
                    rows.append(dict(stage=stage,tag=tag,step=step,length=int(length),
                        mode=mode,condition=condition,records=panel.get('records'),
                        species_scale=doc.get('species_embed_scale'),**metrics))
                for condition,d in block['deltas'].items():
                    delta_rows.append(dict(stage=stage,tag=tag,step=step,length=int(length),
                        mode=mode,condition=condition,
                        raw_delta=d.get('raw_delta'),synonymous_delta=d.get('synonymous_delta'),
                        raw_ci_low=(d.get('raw_95pct_species_bootstrap') or [None,None])[0],
                        raw_ci_high=(d.get('raw_95pct_species_bootstrap') or [None,None])[1],
                        syn_ci_low=(d.get('synonymous_95pct_species_bootstrap') or [None,None])[0],
                        syn_ci_high=(d.get('synonymous_95pct_species_bootstrap') or [None,None])[1]))
                for bucket,s in block.get('length_strata',{}).items():
                    c=s.get('correct',{}); d=s.get('wrong_mean_delta',{})
                    strata_rows.append(dict(stage=stage,step=step,length=int(length),mode=mode,
                        stratum=bucket,records=s.get('records'),
                        correct_synonymous_accuracy=c.get('synonymous_accuracy'),
                        correct_synonymous_loss=c.get('synonymous_loss'),
                        wrong_mean_synonymous_delta=d.get('synonymous_delta')))
        g=doc.get('generation',{})
        items=g.get('native_host',[]) if isinstance(g,dict) else []
        if items:
            metrics=[r['metrics'] for r in items]
            def avg(col):
                val=[float(r[col]) for r in metrics if r.get(col) is not None]
                return sum(val)/len(val) if val else None
            generation_rows.append(dict(stage=stage,step=step,generated_count=len(items),
                mean_native_recovery=avg('native_codon_recovery'),
                mean_gc3_error=avg('gc3_absolute_error'),
                note='Small fixed 24-sequence generation diagnostic; not a broad biological benchmark'))
    if not rows:raise ValueError(f'No nested CT2 evaluation JSONs found in {evaluation_root}')
    train=[]
    if log_root:
        for f in sorted(Path(log_root).rglob('*')):
            if not f.is_file() or f.suffix not in ('.out','.log','.txt'):continue
            try:
                with f.open(errors='replace') as stream:
                    for line in stream:
                        if 'CT2_TRAIN ' not in line:continue
                        try:
                            d=json.loads(line.split('CT2_TRAIN ',1)[1])
                            train.append({**d,'log_file':str(f)})
                        except (ValueError,KeyError):continue
            except OSError:continue
        # On resumed jobs the final line of one run may be repeated; retain last.
        latest={}
        for r in train:latest[(r.get('stage'),r.get('continuation_step'))]=r
        train=sorted(latest.values(),key=lambda r:(str(r.get('stage')),r.get('continuation_step',0)))
    return rows,delta_rows,strata_rows,generation_rows,train


def create_plots(base,conditions,deltas,trains,generation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=base/'plots';plots.mkdir(parents=True,exist_ok=True)
    def plot_lines(data, group_key, y_col, fname, title, ylabel, zero=False):
        fig,ax=plt.subplots(figsize=(10,5.5))
        for label, points in sorted(data.items()):
            vals=sorted([(int(p.get('step',p.get('continuation_step'))),p.get(y_col)) for p in points if p.get(y_col) is not None])
            if vals:ax.plot([v[0] for v in vals],[v[1] for v in vals],label=str(label))
        if zero:ax.axhline(0,color='gray',linewidth=.8,linestyle='--')
        ax.set(xlabel='Continuation optimizer updates',ylabel=ylabel,title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
        fig.savefig(plots/fname,dpi=180);plt.close(fig)
    stages=sorted(set(r['stage'] for r in conditions))
    for stage in stages:
        for mode in ('mlm','protein_only'):
            matched=[r for r in conditions if r['stage']==stage and r['mode']==mode and r['condition']=='correct']
            if matched:
                groups=defaultdict(list)
                for r in matched:groups[f"context {r['length']}"].append(r)
                for col in ('raw_loss','synonymous_loss','raw_accuracy','synonymous_accuracy'):
                    plot_lines(groups,None,col,f'{stage}_{mode}_{col}.png',
                        f'{stage}: correct-species {col} ({mode})',col)
            matched=[r for r in deltas if r['stage']==stage and r['mode']==mode and r['condition'] in ('wrong_mean','unknown','zero')]
            if matched:
                groups=defaultdict(list)
                for r in matched:groups[f"{r['condition']} / {r['length']}"].append(r)
                for col in ('synonymous_delta','raw_delta'):
                    plot_lines(groups,None,col,f'{stage}_{mode}_{col}_ablation.png',
                        f'{stage}: condition-minus-correct {col} ({mode})',col,zero=True)
        subset=[r for r in trains if r.get('stage')==stage]
        if subset:
            groups={'training':subset}
            for field in ('mlm_loss','full_mask_loss','lr','grad_preclip','update_seconds','full_mask_probability'):
                if any(r.get(field) is not None for r in subset):
                    plot_lines(groups,None,field,f'{stage}_train_{field}.png',f'{stage}: training {field}',field)
        g=[r for r in generation if r['stage']==stage]
        if g:
            groups={'24 native-host probes':g}
            for col in ('mean_native_recovery','mean_gc3_error'):
                plot_lines(groups,None,col,f'{stage}_generation_{col}.png',
                    f'{stage}: {col} (diagnostic only)',col)


def run(evaluation_root,log_root,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    conditions,deltas,strata,generation,train=parse(evaluation_root,log_root)
    save_csv(output/'conditions.csv',conditions,
        ['stage','tag','step','length','mode','condition','records','species_scale','targets',
         'raw_loss','synonymous_loss','raw_accuracy','synonymous_accuracy'])
    save_csv(output/'species_deltas.csv',deltas,
        ['stage','tag','step','length','mode','condition','raw_delta','synonymous_delta',
         'raw_ci_low','raw_ci_high','syn_ci_low','syn_ci_high'])
    save_csv(output/'length_strata.csv',strata,
        ['stage','step','length','mode','stratum','records','correct_synonymous_accuracy',
         'correct_synonymous_loss','wrong_mean_synonymous_delta'])
    save_csv(output/'native_generation_diagnostics.csv',generation,
        ['stage','step','generated_count','mean_native_recovery','mean_gc3_error','note'])
    if train:
        cols=['stage','stage_step','continuation_step','source_plus_updates','length','full_mask_probability','lr',
              'microbatch','accumulation','grad_preclip','mlm_loss','full_mask_loss','global_draws','valid_tokens','update_seconds','log_file']
        save_csv(output/'training_log.csv',train,cols)
    create_plots(output,conditions,deltas,train,generation)
    final={}
    for r in conditions:
        if r['condition']=='correct':
            key=(r['stage'],r['length'],r['mode'])
            if key not in final or r['step']>final[key]['step']:final[key]=r
    summaries=[]
    for key,r in sorted(final.items()):
        summaries.append(dict(stage=key[0],context=key[1],mode=key[2],step=r['step'],
            synonymous_loss=r['synonymous_loss'],synonymous_accuracy=r['synonymous_accuracy'],
            raw_loss=r['raw_loss'],raw_accuracy=r['raw_accuracy']))
    save_csv(output/'latest_stage_summary.csv',summaries,
        ['stage','context','mode','step','synonymous_loss','synonymous_accuracy','raw_loss','raw_accuracy'])
    intro=['# CT2 stage evaluation summary','',
           'All main metrics are token-weighted values from the built-in evaluator, NOT condition-averaged.',
           'The 512 panel contains 4,096 records; 1024 and 2048 each use 256 records.',
           'Positive species delta means correct conditioning has LOWER loss.',
           'Context lengths are **token windows**, not protein lengths.',
           'Existing generation diagnostics cover only 24 native-host proteins.',
           'These development-panel results are not equivalent to an independent full held-out test.',
           '',f'Extracted condition rows: {len(conditions)}; paired delta rows: {len(deltas)}; train log rows: {len(train)}.',
           '', '## Latest correct-conditioning results',
           '|Stage|Context|Mode|Step|Syn loss|Syn accuracy|Raw loss|Raw accuracy|',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        intro.append(f"|{r['stage']}|{r['context']}|{r['mode']}|{r['step']}|{r['synonymous_loss']:.5f}|{r['synonymous_accuracy']:.5f}|{r['raw_loss']:.5f}|{r['raw_accuracy']:.5f}|")
    (output/'REPORT.md').write_text('\n'.join(intro)+'\n')
    print('REPORT_READY',output, 'conditions=',len(conditions),'deltas=',len(deltas),'train_updates=',len(train))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation-root',required=True)
    p.add_argument('--log-root')
    p.add_argument('--output',required=True)
    a=p.parse_args();run(a.evaluation_root,a.log_root,a.output)
if __name__=='__main__':main()
