"""Checkpoint-initialized four-host training for prediction of observed native codons."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from panel import PANEL, load_split
from pilot_reference import load_model, sha


ARMS = ("ordinary", "host", "contrastive")
EPOCHS = 4
BACKBONE_LR = 2e-6
BIAS_LR = 2e-3
CONTRAST_WEIGHT = .0025
TEMPERATURE = .25
UNKNOWN_WEIGHT = .15


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def seed_for(*parts):
    raw = "/".join(str(p) for p in parts).encode("utf8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**63-1)


def atomic_save(path, payload):
    # Use the same filesystem for temporary and final files (shared FS on Jean Zay).
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        if path.suffix == ".json":
            temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf8")
        else:
            torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_base(run_dir, device):
    pin = read_json(run_dir / "pin.json")
    return load_model(Path(pin["production"]), Path(pin["source_run"]),
                      Path(pin["checkpoint"]), device)


class NativePredictor(nn.Module):
    """Add species-specific offsets for the four named hosts and zero for unknown."""
    def __init__(self, base, ids, vocab_size, arm):
        super().__init__()
        self.base = base
        if len(ids) != 5 or len(set(ids)) != 5:
            raise ValueError("Expected exactly four known species and the production unknown ID")
        self.register_buffer("condition_ids", torch.tensor(ids, dtype=torch.long))
        self.host_bias = nn.Parameter(torch.zeros(4, vocab_size)) if arm in ("host","contrastive") else None

    def forward(self, input_ids, attention_mask, species_ids):
        matches = species_ids[:, None] == self.condition_ids[None, :]
        if not matches.any(dim=1).all():
            raise ValueError("Condition outside the fixed four-host experiment")
        scores = self.base(input_ids, attention_mask, species_ids).float()
        if self.host_bias is not None:
            offsets = matches[:, :4].float() @ self.host_bias
            scores = scores + offsets[:, None, :]
        return scores


class NativeBatches:
    def __init__(self, tokenizer, seed):
        from candidate_collator import CODE, CandidateCollator, codon_token
        self.vocab = tokenizer.get_vocab()
        self.ids = {c: self.vocab[codon_token(c)] for c in CODE}
        self.family = torch.ones(len(self.vocab), len(self.vocab), dtype=torch.bool)
        self.variable = torch.zeros(len(self.vocab), dtype=torch.bool)
        for codon, aa in CODE.items():
            tok = self.ids[codon]
            synonymous = [self.ids[c] for c, a in CODE.items() if a == aa]
            self.family[tok].fill_(False)
            self.family[tok, synonymous] = True
            self.variable[tok] = aa != "*" and len(synonymous) > 1
        self.collate = CandidateCollator(tokenizer, seed=seed, unknown_probability=0.)

    def encode(self, records):
        windows = []
        for r in records:
            if r["species"] not in PANEL or PANEL[r["species"]][1] != r["species_id"]:
                raise ValueError("Native panel species name/ID mismatch")
            dna = r["native_dna"]
            ids = [self.ids[dna[i:i+3]] for i in range(0,len(dna),3)]
            if not 1 <= len(ids) <= 510 or not self.variable[ids].any():
                raise ValueError("No eligible variable native codons or unsupported protein length")
            windows.append(dict(token_ids=ids, species_id=r["species_id"], identity=r["gene"]))
        return windows

    def make(self, windows, step_seed, full_probability, device):
        width = max(len(w["token_ids"]) for w in windows)+2
        b = self.collate(windows, width, full_probability, step_seed, 0)
        # A sparse random mask can land exclusively on nonvariable residues.
        # Fall back on a fully masked copy of that same gene, identical in all arms.
        for i in range(len(windows)):
            if not self.variable[b["labels"][i].clamp_min(0)][b["labels"][i] >= 0].any():
                f = self.collate([windows[i]], width, 1., step_seed, 0)
                for k in ("input_ids","labels"):
                    b[k][i] = f[k][0]
        return tuple(b[k].to(device) for k in ("input_ids","attention_mask","species_id","labels"))


def native_losses(scores, labels, family, variable):
    # scores: [conditions,batch,positions,vocab]. Exclude unselected and singleton-family sites.
    target = labels.clamp_min(0)
    select = (labels >= 0) & variable[target]
    allowed = family[target]
    native = scores.gather(-1, target[None,:,:,None].expand(scores.shape[0],-1,-1,1)).squeeze(-1)
    log_norm = torch.logsumexp(scores.masked_fill(~allowed[None], -torch.inf), dim=-1)
    counts = select.sum(-1)
    if (counts == 0).any():
        raise ValueError("Empty scored record")
    return ((log_norm-native) * select[None]).sum(-1), counts


def conditional_forward(model, inputs, attention, species, labels, condition_rows, family, variable):
    n, batch = condition_rows.shape
    if not torch.equal(condition_rows[0], species):
        raise ValueError("First condition must be the recorded native species")
    repeated = inputs.repeat(n,1)
    amp = torch.autocast(device_type="cuda",dtype=torch.bfloat16) if inputs.device.type == "cuda" else nullcontext()
    with amp:
        scores = model(repeated, attention.repeat(n,1), condition_rows.reshape(-1))
    return native_losses(scores.reshape(n, batch, inputs.shape[1], -1).float(), labels, family, variable)


def epoch_batches(grouped, seed, epoch):
    shuffled = []
    for host_index, group in enumerate(grouped):
        order = list(group)
        random.Random(seed_for("order",seed,epoch,host_index)).shuffle(order)
        shuffled.append(order)
    if not shuffled[0] or len({len(group) for group in shuffled}) != 1:
        raise ValueError("Training split must use equal nonzero native gene counts for each host")
    return zip(*shuffled)


def validation(model, batcher, grouped, family, variable, device):
    model.eval()
    host_losses = []
    with torch.inference_mode():
        for group in grouped:
            total, count = 0., 0
            for start in range(0,len(group),4):
                b = batcher.make(group[start:start+4], 0, 1., device)
                values, sizes = conditional_forward(model, *b, b[2][None],family,variable)
                total += values.double().sum().item()
                count += sizes.sum().item()
            if not count:
                raise ValueError("Missing validation host")
            host_losses.append(total/count)
    result = sum(host_losses)/len(host_losses)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite validation score")
    return result, host_losses


def provenance(run_dir, metadata, arm, seed, epochs):
    return dict(format="ct2-native-finetune-v1",arm=arm,seed=seed,epochs=epochs,
                source_sha256=metadata["sha256"],source_completed_updates=metadata["completed_updates"],
                panel_sha256=sha(run_dir/"panel"/"manifest.json"),
                implementation_sha256=sha(Path(__file__)))


def checked_torch(path, identity):
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    if state["identity"] != identity:
        raise ValueError(f"Branch checkpoint does not match source, data or code: {path}")
    return state


def load_for_eval(run_dir, arm, seed, device):
    run_dir=Path(run_dir)
    if arm not in (*ARMS,"frozen"):
        raise ValueError(arm)
    base,tok,ids,meta = load_base(run_dir, device)
    model = NativePredictor(base,ids,len(tok.get_vocab()),arm).to(device).eval()
    if arm != "frozen":
        out=run_dir/"branches"/f"{arm}_s{seed}"
        done=read_json(out/"complete.json")
        identity=provenance(run_dir,meta,arm,seed,done["epochs"])
        path=out/"best.pt"
        if any(done.get(k)!=v for k,v in identity.items()) or done["best_sha256"] != sha(path):
            raise ValueError("Best checkpoint receipt or identity mismatch")
        state=checked_torch(path,identity)
        if state["epoch"]!=done["best_epoch"]:
            raise ValueError("Best epoch differs from completion receipt")
        model.load_state_dict(state["model"],strict=True)
        meta={**meta,"best_epoch":state["epoch"],"best_sha256":done["best_sha256"]}
    return model.requires_grad_(False),tok,ids,meta


def fit_branch(run_dir, arm, seed, device, *, epochs=EPOCHS):
    run_dir=Path(run_dir)
    if arm not in ARMS or epochs < 1:
        raise ValueError("Invalid experiment arm or training duration")
    torch.manual_seed(seed)
    base,tok,ids,meta=load_base(run_dir,device)
    identity=provenance(run_dir,meta,arm,seed,epochs)
    model=NativePredictor(base,ids,len(tok.get_vocab()),arm).to(device).requires_grad_(True)
    out=run_dir/"branches"/f"{arm}_s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/"complete.json"
    if receipt.exists():
        done=read_json(receipt)
        if any(done.get(k)!=v for k,v in identity.items()) or sha(out/"best.pt") != done.get("best_sha256"):
            raise ValueError("Completed branch provenance mismatch")
        return done
    batcher=NativeBatches(tok,seed)
    family,variable=batcher.family.to(device),batcher.variable.to(device)
    split={}
    for name in ("train","val"):
        rows=load_split(run_dir,name)
        split[name]=[batcher.encode([r for r in rows if r["species"]==host]) for host in PANEL]
    grad_groups=[]
    for param_group, lr in [(model.base.parameters(),BACKBONE_LR),([model.host_bias],BIAS_LR)]:
        params=[p for p in param_group if p is not None]
        if params:
            # No decay on the large host-ID table: IDs outside the panel have zero gradient.
            grad_groups.append({"params":params,"lr":lr})
    opt=torch.optim.AdamW(grad_groups,weight_decay=0.,foreach=False)
    matrices=[(n,p) for n,p in model.base.named_parameters() if p.ndim==2]
    pname,probe=next(((n,p) for n,p in matrices if "layers." in n),matrices[0])
    anchor=probe.detach().flatten()[:1024].clone()
    first_epoch=1
    history=[]
    count_train=len(split["train"][0])
    if not count_train:
        raise ValueError("Empty training panel")
    best_loss=math.inf
    best_epoch=None
    if (out/"last.pt").exists():
        resumed=checked_torch(out/"last.pt",identity)
        model.load_state_dict(resumed["model"],strict=True)
        opt.load_state_dict(resumed["optimizer"])
        history=resumed["history"]
        best_epoch,best_loss=resumed["best_epoch"],resumed["best_loss"]
        first_epoch=resumed["epoch"]+1
        if not (out/"best.pt").is_file():
            raise ValueError("Missing best checkpoint for resumable branch")
        del resumed
    for epoch in range(first_epoch,epochs+1):
        model.train()
        ce_sum=0.
        for k,windows in enumerate(epoch_batches(split["train"],seed,epoch)):
            step_seed=seed_for("update",seed,epoch,k)
            torch.manual_seed(step_seed)
            b=batcher.make(windows,step_seed,.5,device)
            own=b[2]
            wrong=own.roll(1 + ((k+epoch+seed)%3))
            conditions=torch.stack([own,torch.full_like(own,ids[-1]),wrong])
            opt.zero_grad(set_to_none=True)
            sums,sizes=conditional_forward(model,*b,conditions,family,variable)
            means=sums/sizes[None]
            pred=(1.-UNKNOWN_WEIGHT)*means[0].mean()+UNKNOWN_WEIGHT*means[1].mean()
            loss=pred
            if arm=="contrastive":
                loss=loss+CONTRAST_WEIGHT*torch.nn.functional.softplus((means[0]-means[2])/TEMPERATURE).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite branch objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
            opt.step()
            ce_sum+=float(pred.detach())
            if (k+1) % 64 == 0:
                update=(epoch-1)*count_train+k+1
                atomic_save(out/"progress.json",dict(epoch=epoch,updates=update,
                            planned_updates=epochs*count_train,epoch_steps=k+1,epoch_length=count_train))
                print(f"{arm} seed={seed} update={update}/{epochs*count_train}",flush=True)
        val,by_host=validation(model,batcher,split["val"],family,variable,device)
        change=float((probe.detach().flatten()[:1024]-anchor).abs().max())
        if not math.isfinite(change) or change <= 0.:
            raise RuntimeError("No measured change in the backbone weight sample")
        history.append(dict(epoch=epoch,updates=epoch*count_train,training_ce=ce_sum/count_train,
                            validation_own_ce=val,validation_own_ce_by_host=dict(zip(PANEL,by_host)),
                            backbone_weight_sample=pname,backbone_sample_max_abs_change=change))
        state=dict(identity=identity,model=model.state_dict(),epoch=epoch)
        # Publish best before last. Replaying a partially committed epoch uses the
        # same order, masks and RNG seeds and rewrites the same selected model.
        if val < best_loss:
            best_epoch,best_loss=epoch,val
            atomic_save(out/"best.pt",state)
        atomic_save(out/"last.pt",dict(**state,optimizer=opt.state_dict(),history=history,
                                        best_epoch=best_epoch,best_loss=best_loss))
        atomic_save(out/"progress.json",history[-1])
        print(f"{arm} seed={seed} epoch={epoch}/{epochs} validation correct-host CE={val:.7f}",flush=True)
    saved=checked_torch(out/"best.pt",identity)
    if saved["epoch"]!=best_epoch:
        raise ValueError("Selected checkpoint and epoch history disagree")
    del saved
    done=dict(**identity,completed_updates=epochs*count_train,best_epoch=best_epoch,
              best_validation_own_ce=best_loss,best_sha256=sha(out/"best.pt"),history=history,
              backbone_lr=BACKBONE_LR,head_lr=BIAS_LR if model.host_bias is not None else None,
              contrast_weight=CONTRAST_WEIGHT if arm=="contrastive" else 0.,
              contrast_temperature=TEMPERATURE if arm=="contrastive" else None,
              full_mask_probability=.5,unknown_supervised_weight=UNKNOWN_WEIGHT,
              optimizer="new AdamW with zero weight decay", gradient_clip_norm=1.,
              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    atomic_save(receipt,done)
    return done


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use the scheduled GPU job")
    fit_branch(a.run_dir.resolve(),a.arm,a.seed,torch.device("cuda"))


if __name__=="__main__":
    main()
