"""Standard-code validation and small reproducible utilities (stdlib only).

This is deliberately stricter than the production loss collator: biological
comparisons must use a native CDS that translates to the supplied protein.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

CODONS = [''.join((a,b,c)) for a in 'TCAG' for b in 'TCAG' for c in 'TCAG']
AA_SEQUENCE = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
CODE = dict(zip(CODONS, AA_SEQUENCE))
STOP = frozenset(c for c, aa in CODE.items() if aa == '*')
AMINO = frozenset('ACDEFGHIKLMNPQRSTVWY')
ALT_START = frozenset({'GTG','TTG','CTG','ATT','ATC','ATA'})
assert len(CODE) == 64 and len(STOP) == 3


def digest_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha_file(path, buffer=1024*1024):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(buffer),b''):
            h.update(block)
    return h.hexdigest()


def hashed(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def dump_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with tmp.open('w') as f:
            json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def length_group(n):
    if n <= 0: raise ValueError('Empty protein')
    return 'short' if n<=509 else ('medium' if n<=1021 else ('long' if n<=2045 else 'over_context'))


def normalized_protein(value):
    if not isinstance(value,str) or not value.strip(): raise ValueError('missing_protein')
    protein=''.join(value.split()).upper()
    if protein.endswith(('*','_')): protein=protein[:-1]
    if not protein: raise ValueError('empty_protein')
    if set(protein)-AMINO: raise ValueError('unsupported_protein_residue')
    return protein


def normalized_dna(value):
    if not isinstance(value,str) or not value.strip(): raise ValueError('missing_native_dna')
    dna=''.join(value.split()).upper().replace('U','T')
    if len(dna)%3: raise ValueError('dna_not_divisible_by_three')
    if set(dna)-set('ACGT'): raise ValueError('ambiguous_or_invalid_native_dna')
    return dna


def checked_native(protein_raw, dna_raw, max_residues=2045):
    """Return normalized native CDS (with optional terminal stop).

    Raises ValueError with a stable reason string. By default no truncation.
    Unlike the original loss collator, mismatched standard-code translations
    are excluded from biological comparison. Alternative initiator codons are
    accepted only for an initial M, exactly as in the Phase1 token policy.
    """
    protein=normalized_protein(protein_raw)
    if len(protein)>max_residues: raise ValueError('over_context')
    dna=normalized_dna(dna_raw)
    body_size=3*len(protein)
    if len(dna) not in (body_size,body_size+3):raise ValueError('protein_dna_length_mismatch')
    if len(dna)==body_size+3 and dna[-3:] not in STOP:raise ValueError('missing_native_terminal_stop')
    for i, aa in enumerate(protein):
        codon=dna[3*i:3*i+3]
        if CODE[codon]==aa:continue
        if i==0 and aa=='M' and codon in ALT_START:continue
        if CODE[codon]=='*':raise ValueError('internal_stop_or_alternative_genetic_code')
        raise ValueError('native_translation_mismatch_or_alternative_genetic_code')
    return protein,dna


def checked_prediction(protein_raw, predicted_dna):
    protein=normalized_protein(protein_raw)
    dna=normalized_dna(predicted_dna)
    if len(dna)!=3*(len(protein)+1):raise ValueError('predicted_dna_length')
    if dna[-3:] not in STOP:raise ValueError('predicted_dna_stop')
    for i,aa in enumerate(protein):
        if CODE[dna[3*i:3*i+3]]!=aa:raise ValueError('predicted_translation_mismatch')
    return protein,dna


def gc3(body):
    if len(body)%3:raise ValueError('DNA is not codon-aligned')
    n=len(body)//3
    return (sum(body[i+2] in 'GC' for i in range(0,len(body),3))/n) if n else None


def simple_stats(protein,native,predicted):
    n=len(protein)
    a=[native[i:i+3] for i in range(0,n*3,3)]
    b=[predicted[i:i+3] for i in range(0,n*3,3)]
    return dict(native_gc3=gc3(native[:3*n]),predicted_gc3=gc3(predicted[:3*n]),
        abs_gc3_error=abs(gc3(native[:3*n])-gc3(predicted[:3*n])),
        native_codon_recovery=sum(x==y for x,y in zip(a,b))/n,
        codon_disagreements=sum(x!=y for x,y in zip(a,b)),
        positions=n)


def iter_jsonl(path):
    with Path(path).open() as f:
        for lineno,raw in enumerate(f,1):
            if not raw.strip():continue
            try:doc=json.loads(raw)
            except json.JSONDecodeError as exc:raise ValueError(f'{path}:{lineno}: invalid JSON') from exc
            if not isinstance(doc,dict):raise ValueError(f'{path}:{lineno}: expected JSON object')
            yield lineno,doc
