"""Per-species (macro) summaries alongside token-weighted (micro) metrics."""
from __future__ import annotations
from collections import defaultdict


def summarize_species(tensors, species_ids, species_names=None):
    """tensors: dict[condition] -> CPU torch.Tensor [rows, 5].

    Uses the original row_statistics [targets, raw CE sum, syn CE sum,
    raw correct count, syn correct count]. No independency assumption over genes.
    """
    groups=defaultdict(list)
    for i,sid in enumerate(species_ids):groups[int(sid)].append(i)
    rows=[];deltas=[]
    for sid,indices in sorted(groups.items()):
        sums={name:mat[indices].sum(0) for name,mat in tensors.items()}
        c=sums['correct'];target=float(c[0])
        if target<=0:raise ValueError('No supervised codon targets for species')
        for condition,v in sums.items():
            if float(v[0])!=target:raise ValueError('Species conditions have unequal target counts')
            syn_loss=float(v[2])/target
            other_minus_correct=(float(v[2])-float(c[2]))/target
            row=dict(species_id=sid,species=(species_names or {}).get(sid),
                records=len(indices),targets=int(target),condition=condition,
                synonymous_loss=syn_loss,raw_loss=float(v[1])/target,
                synonymous_accuracy=float(v[4])/target,
                raw_accuracy=float(v[3])/target,
                synonymous_delta_vs_correct=other_minus_correct,
                raw_delta_vs_correct=(float(v[1])-float(c[1]))/target)
            rows.append(row)
            if condition!='correct':deltas.append(row)
    macro={}
    for condition in tensors:
        subset=[x for x in deltas if x['condition']==condition]
        if not subset:continue
        vals=[r['synonymous_delta_vs_correct'] for r in subset]
        macro[condition]=dict(species_count=len(vals),macro_mean_synonymous_delta=sum(vals)/len(vals),
            proportion_species_improved_by_correct=sum(d>0 for d in vals)/len(vals),
            proportion_species_harmed_by_correct=sum(d<0 for d in vals)/len(vals))
    return rows,macro
