"""Read-only provenance adapter for original sealed and versioned phase-2 CT2 checkpoints.

This NEVER re-fingerprints or edits a saved checkpoint. Branch checkpoints are
usable only when their original parent and branch manifest are supplied and
validated; otherwise fail closed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def branch_seal(manifest):
    return hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='fingerprint'},
        sort_keys=True,separators=(',',':')).encode()).hexdigest()


def adapt_config(original_cfg,cp,branch_manifest=None):
    """Return a model-loading config after strict offline checkpoint provenance checks."""
    if cp.get('ct2_format')!=1 or cp.get('mode')!='full':
        raise ValueError('Only actual completed-update CT2-format checkpoints can be evaluated')
    if cp.get('mapping_sha256')!=original_cfg['mapping_sha256']:
        raise ValueError('Checkpoint species mapping mismatch')
    if cp.get('world_size')!=8:
        raise ValueError('Unexpected distributed checkpoint world size')
    if cp.get('fingerprint')==original_cfg['fingerprint']:
        if branch_manifest is not None:
            raise ValueError('A branch manifest was provided for an original checkpoint')
        return original_cfg
    if not branch_manifest:raise ValueError('Branch checkpoint requires --branch-manifest')
    doc=json.loads(Path(branch_manifest).read_text())
    if doc.get('fingerprint')!=branch_seal(doc):
        raise ValueError('Invalid phase-2 branch manifest seal')
    if doc.get('parent_fingerprint')!=original_cfg['fingerprint']:
        raise ValueError('Branch does not descend from this sealed CT2 source')
    if not Path(doc['production_root']).resolve().samefile(Path(original_cfg['_source_root']).resolve()):
        raise ValueError('Manifest production root differs from loaded source')
    if cp.get('fingerprint')!=doc['fingerprint'] or cp.get('stage')!=doc['stage']:
        raise ValueError('Checkpoint identity is not the authorized branch')
    if not 0<cp.get('stage_step',-1)<=doc['stage_updates']:
        raise ValueError('Branch stage step is out of range')
    if cp.get('continuation_step')!=doc['stage_start']+cp['stage_step']:
        raise ValueError('Branch continuation steps do not match stage progress')
    if cp.get('branch',{}).get('fingerprint')!=doc['fingerprint'] or \
       cp['branch'].get('origin_checkpoint_sha256')!=doc['parent_checkpoint_sha256']:
        raise ValueError('Branch checkpoint ancestry mismatch')
    if cp['branch'].get('intervention')!=doc['intervention']:
        raise ValueError('Branch checkpoint intervention differs from manifest')
    if cp.get('species_embed_scale')!=doc['intervention']['species_embed_scale']:
        raise ValueError('Branch checkpoint scale changed')
    for name,digest in doc.get('program_hashes',{}).items():
        if sha(Path(doc['package'])/name)!=digest:
            raise ValueError('Branch training source modified since manifest was sealed')
    copy=dict(original_cfg)
    copy['fingerprint']=doc['fingerprint']
    return copy


def read_for_eval(prod,checkpoint_path,branch_manifest=None):
    """Requires controlled runtime. Returns (production_config, effective_config, checkpoint)."""
    from pathlib import Path
    import sys
    prod=Path(prod).resolve()
    sys.path.insert(0,str(prod));sys.path.insert(0,str(prod/'source'))
    from common import load_run
    from model_io import read_checkpoint
    cfg=load_run(prod)
    checkpoint=read_checkpoint(checkpoint_path)
    extended=dict(cfg,_source_root=str(prod))
    adapted=adapt_config(extended,checkpoint,branch_manifest)
    adapted.pop('_source_root',None)
    return cfg,adapted,checkpoint
