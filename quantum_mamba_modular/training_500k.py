#!/usr/bin/env python3
import os, math, json, glob, random
from pathlib import Path
from typing import Dict, Tuple, List
from glob import has_magic

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from config import QuantumMambaConfig
from model import QuantumCircuitModel

# --------------------
# CONFIG
# --------------------
DATA_GLOB = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_shard_00[0-9].pt"
FALLBACK_PILOT = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_pilot_Phase-invariant_5k.pt"

SAVE_DIR   = "./checkpoints_varlen"
BATCH_SIZE = 64
EPOCHS     = 30
LR         = 3e-4
WD         = 0.01
MAX_NORM   = 1.0
SEED       = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model defaults like before
USE_MLP           = False
SSM_LAYER         = "Mamba1"       # ← back to Mamba1, like your original
USE_RMSNORM       = False
USE_FUSED_ADDNORM = True

# --------------------
# Repro
# --------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# --------------------
# Dataset loader helpers
# --------------------
import glob, os
from glob import has_magic

def load_shards(path_or_glob: str):
    # 1) Resolve to a list of candidate files
    if os.path.isdir(path_or_glob):
        paths = sorted(glob.glob(os.path.join(path_or_glob, "*.pt")))
    elif has_magic(path_or_glob):
        paths = sorted(glob.glob(path_or_glob))
    elif os.path.isfile(path_or_glob):
        paths = [path_or_glob]
    else:
        paths = []

    # 2) Fallback
    if not paths:
        if os.path.exists(FALLBACK_PILOT):
            print(f"Warning: no shards matched; falling back to pilot: {FALLBACK_PILOT}")
            paths = [FALLBACK_PILOT]
        else:
            raise FileNotFoundError(f"No dataset found at {path_or_glob}")

    print("Matched shards:")
    for p in paths: print("  •", p)

    # 3) Load & concat
    shards = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    keys = shards[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.cat([s[k] for s in shards], dim=0) if isinstance(shards[0][k], torch.Tensor) else shards[0][k]
    print(f"Loaded {len(paths)} shard(s), total samples: {out['data'].shape[0]}")
    return out

# --------------------
# Dataset wrapper
# --------------------
class VarlenCircuitDataset(Dataset):
    def __init__(self, data_dict: Dict[str, torch.Tensor]):
        self.data = data_dict
        assert all(k in data_dict for k in [
            "data", "gate_types", "control_qubits", "target_qubits",
            "angles_sin_cos", "eos_pos", "lengths"
        ]), "Missing required keys in dataset file."

        self.has_masks = all(k in data_dict for k in ["angle_mask","control_mask","target_mask"])

    def __len__(self): return self.data["data"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        out = {
            "x":              self.data["data"][idx],
            "gate_types":     self.data["gate_types"][idx],
            "control_qubits": self.data["control_qubits"][idx],
            "target_qubits":  self.data["target_qubits"][idx],
            "angles_sin_cos": self.data["angles_sin_cos"][idx],
            "eos_pos":        self.data["eos_pos"][idx],
            "lengths":        self.data["lengths"][idx],
        }
        if self.has_masks:
            out["angle_mask"]   = self.data["angle_mask"][idx]
            out["control_mask"] = self.data["control_mask"][idx]
            out["target_mask"]  = self.data["target_mask"][idx]
        else:
            T = out["gate_types"].shape[0]
            RX, RZ, CX, H, SWAP = 0,1,2,3,4
            gt = out["gate_types"]
            one_q_mask = (gt==RX) | (gt==RZ) | (gt==H)
            out["angle_mask"]   = (gt==RX) | (gt==RZ)
            out["control_mask"] = ~one_q_mask
            out["target_mask"]  = torch.ones(T, dtype=torch.bool)
        return out

# --------------------
# Utilities
# --------------------
def angle_from_sincos(sincos: torch.Tensor) -> torch.Tensor:
    return torch.atan2(sincos[...,0], sincos[...,1])

def angle_err_deg(pred_sincos: torch.Tensor, tgt_sincos: torch.Tensor) -> torch.Tensor:
    pred = angle_from_sincos(pred_sincos)
    tgt  = angle_from_sincos(tgt_sincos)
    err  = (pred - tgt + math.pi) % (2*math.pi) - math.pi
    return err.abs() * (180.0 / math.pi)

def length_histogram(lengths: torch.Tensor, max_len: int) -> str:
    cpu = lengths.detach().cpu()
    bins = torch.bincount(cpu, minlength=max_len+1)
    items = []
    for L in range(1, max_len+1):
        cnt = int(bins[L].item())
        if cnt > 0:
            items.append(f"{L}:{cnt}")
    return "{" + ", ".join(items) + "}"

def grad_stats(model):
    total = 0.0
    count = 0
    maxn = 0.0
    for p in model.parameters():
        if p.grad is not None:
            n = p.grad.data.norm(2).item()
            total += n
            maxn = max(maxn, n)
            count += 1
    if count == 0:
        return "no-grad"
    return f"avg_grad={total/max(1,count):.3e}, max_grad={maxn:.3e}"

def to_device(batch: Dict[str, torch.Tensor], device: torch.device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}

def make_valid_mask(lengths: torch.Tensor, T: int) -> torch.Tensor:
    rng = torch.arange(T, device=lengths.device).unsqueeze(0)
    return (rng < lengths.unsqueeze(1))

def masked_ce_loss(logits, target, mask):
    B,T,C = logits.shape
    logits = logits.reshape(B*T, C)
    target = target.reshape(B*T)
    mask   = mask.reshape(B*T)
    if mask.any():
        return F.cross_entropy(logits[mask], target[mask])
    else:
        return torch.tensor(0.0, device=logits.device)

def masked_cosine_loss(pred, target, mask):
    pred = pred / (pred.norm(dim=-1, keepdim=True) + 1e-8)
    target = target / (target.norm(dim=-1, keepdim=True) + 1e-8)
    cos_sim = (pred * target).sum(dim=-1)
    loss = 1.0 - cos_sim
    if mask.any():
        return loss[mask].mean()
    else:
        return torch.tensor(0.0, device=pred.device)

def class_margin_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    idx = target.unsqueeze(-1)
    p_correct = torch.gather(probs, -1, idx).squeeze(-1)
    probs_scatter = probs.scatter(-1, idx, -1.0)
    p_wrong_max = probs_scatter.max(dim=-1).values
    return p_correct - p_wrong_max

def debug_compare_logits(outputs, batch, k_top=3, n_samples=2, max_steps=6):
    B, T = batch["gate_types"].shape
    dev = batch["lengths"].device

    gate_probs    = torch.softmax(outputs["gate_type_logits"], dim=-1)
    control_probs = torch.softmax(outputs["control_qubit_logits"], dim=-1)
    target_probs  = torch.softmax(outputs["target_qubit_logits"], dim=-1)
    eos_probs     = torch.softmax(outputs["eos_position_logits"], dim=-1)

    time_idx = torch.arange(T, device=dev).unsqueeze(0)
    valid_mask = time_idx < batch["lengths"].unsqueeze(1)
    amask = valid_mask & batch["angle_mask"]

    angle_err = angle_err_deg(outputs["angle_sin_cos"], batch["angles_sin_cos"])
    angle_err_mean = angle_err[amask].mean().item() if amask.any() else float('nan')

    gate_margin    = class_margin_from_logits(outputs["gate_type_logits"],     batch["gate_types"])
    control_margin = class_margin_from_logits(outputs["control_qubit_logits"], batch["control_qubits"])
    target_margin  = class_margin_from_logits(outputs["target_qubit_logits"],  batch["target_qubits"])

    gate_margin_m    = gate_margin[valid_mask].mean().item() if valid_mask.any() else float('nan')
    cmask = valid_mask & batch["control_mask"]
    tmask = valid_mask & batch["target_mask"]
    control_margin_m = control_margin[cmask].mean().item() if cmask.any() else float('nan')
    target_margin_m  = target_margin[tmask].mean().item()  if tmask.any() else float('nan')

    print(f"  • Batch stats: angle_err°(mean valid)={angle_err_mean:.2f}, "
          f"margin(gate)={gate_margin_m:.3f}, margin(ctrl)={control_margin_m:.3f}, margin(tgt)={target_margin_m:.3f}")

    def _topk_str(probs_row: torch.Tensor, k: int) -> str:
        k_eff = min(k, probs_row.shape[-1])
        p, idx = probs_row.topk(k_eff)
        items = [f"{int(idx[j].item())}:{p[j].item():.2f}" for j in range(k_eff)]
        return "[" + ", ".join(items) + "]"

    for i in range(min(n_samples, B)):
        L = int(batch["lengths"][i].item())
        print(f"  → Sample {i} (L={L})  EOS_true={int(batch['eos_pos'][i].item())}  EOS_topk={_topk_str(eos_probs[i], k_top)}")
        steps = min(L, max_steps)
        for t in range(steps):
            g_t = int(batch["gate_types"][i,t].item())
            g_topk = _topk_str(gate_probs[i,t], k_top)
            c_topk = _topk_str(control_probs[i,t], k_top)
            t_topk = _topk_str(target_probs[i,t], k_top)
            line = f"    t={t:02d} gate(gt={g_t}) top{k_top}={g_topk}"
            if batch["control_mask"][i,t]:
                line += f" | ctrl(gt={int(batch['control_qubits'][i,t].item())}) top{k_top}={c_topk}"
            else:
                line += " | ctrl(masked)"
            if batch["target_mask"][i,t]:
                line += f" | tgt(gt={int(batch['target_qubits'][i,t].item())}) top{k_top}={t_topk}"
            else:
                line += " | tgt(masked)"
            if batch["angle_mask"][i,t]:
                ae = angle_err[i,t].item()
                line += f" | angle_err°={ae:.2f}"
            else:
                line += " | angle(masked)"
            print(line)

def preview_batch(batch, outputs, n=3):
    B, T = batch["gate_types"].shape
    gate_pred    = outputs["gate_type_logits"].argmax(-1)
    control_pred = outputs["control_qubit_logits"].argmax(-1)
    target_pred  = outputs["target_qubit_logits"].argmax(-1)
    eos_pos_pred = outputs["eos_position_logits"].argmax(-1)
    for i in range(min(n, B)):
        L = int(batch["lengths"][i].item())
        gt_g = batch["gate_types"][i, :L].tolist()
        pr_g = gate_pred[i, :L].tolist()
        gt_c = batch["control_qubits"][i, :L].tolist()
        pr_c = control_pred[i, :L].tolist()
        gt_t = batch["target_qubits"][i, :L].tolist()
        pr_t = target_pred[i, :L].tolist()
        gt_e = int(batch["eos_pos"][i].item())
        pr_e = int(eos_pos_pred[i].item())
        print(f"  • Sample {i} (L={L}):")
        print(f"    gates  gt={gt_g}  pr={pr_g}")
        print(f"    ctrl   gt={gt_c}  pr={pr_c}")
        print(f"    target gt={gt_t}  pr={pr_t}")
        print(f"    EOS pos gt={gt_e} pr={pr_e}")

def count_perfect_sequences(outputs, batch) -> Tuple[int,int]:
    gate_pred    = outputs["gate_type_logits"].argmax(-1)
    control_pred = outputs["control_qubit_logits"].argmax(-1)
    target_pred  = outputs["target_qubit_logits"].argmax(-1)
    B, T = gate_pred.shape
    perfect = 0
    for i in range(B):
        L = int(batch["lengths"][i].item())
        ok = (
            torch.equal(gate_pred[i,:L],    batch["gate_types"][i,:L]) and
            torch.equal(control_pred[i,:L], batch["control_qubits"][i,:L]) and
            torch.equal(target_pred[i,:L],  batch["target_qubits"][i,:L])
        )
        if ok: perfect += 1
    return perfect, B

def compute_metrics(outputs, batch, valid_mask):
    
    out_eval = {
        "gate_type_logits": outputs["gate_type_logits"].clone(),
        "control_qubit_logits": outputs["control_qubit_logits"].clone(),
        "target_qubit_logits": outputs["target_qubit_logits"].clone(),
        "eos_position_logits": outputs["eos_position_logits"],
        "angle_sin_cos": outputs["angle_sin_cos"],
    }
    apply_qubit_constraints(out_eval, batch, valid_mask)
    gate_pred    = outputs["gate_type_logits"].argmax(-1)
    control_pred = outputs["control_qubit_logits"].argmax(-1)
    target_pred  = outputs["target_qubit_logits"].argmax(-1)
    eos_pos_pred = outputs["eos_position_logits"].argmax(-1)

    def acc_pos(pred, targ):
        correct = (pred == targ) & valid_mask
        denom = valid_mask.sum().clamp_min(1)
        return correct.sum().float() / denom

    gate_acc    = acc_pos(gate_pred, batch["gate_types"])
    cmask = valid_mask & batch["control_mask"]
    control_acc = ((control_pred == batch["control_qubits"]) & cmask).sum().float() / cmask.sum().clamp_min(1)
    tmask = valid_mask & batch["target_mask"]
    target_acc = ((target_pred == batch["target_qubits"]) & tmask).sum().float() / tmask.sum().clamp_min(1)
    eos_acc = (eos_pos_pred == batch["eos_pos"]).float().mean()

    return {
        "gate_acc": gate_acc.item(),
        "control_acc": control_acc.item(),
        "target_acc": target_acc.item(),
        "eos_acc": eos_acc.item(),
    }

# --------------------
# Feature standardization
# --------------------
def compute_data_stats(tensor_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = tensor_2d.mean(dim=0)
    std  = tensor_2d.std(dim=0).clamp_min(1e-6)
    return mean, std

# --------------------
# Qubit-constraint masking on logits (safe for all dtypes)
# --------------------
def apply_qubit_constraints(outputs, batch, valid_mask):
    """
    In-place edits:
      - CX: forbid control == target
      - SWAP: enforce (control=0, target=1)
    """
    ctl = outputs["control_qubit_logits"]   # [B,T,Q]
    tgt = outputs["target_qubit_logits"]    # [B,T,Q]
    gates = batch["gate_types"]             # [B,T]
    targets = batch["target_qubits"].clamp_min(0)

    B, T, Q = ctl.shape
    neg_large_ctl = torch.finfo(ctl.dtype).min
    neg_large_tgt = torch.finfo(tgt.dtype).min

    is_valid = valid_mask
    is_cx    = (gates == 2) & is_valid      # CX id = 2
    is_swap  = (gates == 4) & is_valid      # SWAP id = 4

    if is_cx.any():
        b_ix, t_ix = torch.where(is_cx)
        bad_ctl_ix = targets[is_cx]
        mask_ctl = torch.zeros_like(ctl, dtype=torch.bool)
        mask_ctl[b_ix, t_ix, bad_ctl_ix] = True
        ctl.masked_fill_(mask_ctl, neg_large_ctl)

    if is_swap.any():
        b_ix, t_ix = torch.where(is_swap)
        if Q > 1:
            mask_ctl = torch.zeros_like(ctl, dtype=torch.bool)
            mask_ctl[b_ix, t_ix, 1] = True
            ctl.masked_fill_(mask_ctl, neg_large_ctl)
        mask_tgt = torch.zeros_like(tgt, dtype=torch.bool)
        mask_tgt[b_ix, t_ix, 0] = True
        tgt.masked_fill_(mask_tgt, neg_large_tgt)
def masked_mse_vec2(pred, target, mask):
    # pred/target: [B,T,2], mask: [B,T]
    se = ((pred - target)**2).sum(dim=-1)   # [B,T]
    valid = mask
    if valid.any():
        return se[valid].mean()
    else:
        return torch.tensor(0.0, device=pred.device)
# --------------------
# Training / Eval step (no AMP)
# --------------------
def model_step(model, batch, train: bool, data_mean: torch.Tensor, data_std: torch.Tensor):
    B, T = batch["gate_types"].shape
    x = (batch["x"] - data_mean) / data_std

    out = model(x, seqlen=T)

    valid_mask = make_valid_mask(batch["lengths"], T)

    angle_mask   = valid_mask & batch["angle_mask"]
    control_mask = valid_mask & batch["control_mask"]
    target_mask  = valid_mask & batch["target_mask"]

    out_for_loss = {
        "gate_type_logits": out["gate_type_logits"].clone(),
        "control_qubit_logits": out["control_qubit_logits"].clone(),
        "target_qubit_logits": out["target_qubit_logits"].clone(),
        "eos_position_logits": out["eos_position_logits"],
        "angle_sin_cos": out["angle_sin_cos"],
    }
    apply_qubit_constraints(out_for_loss, batch, valid_mask)

    gate_loss    = masked_ce_loss(out_for_loss["gate_type_logits"],     batch["gate_types"],     valid_mask)
    control_loss = masked_ce_loss(out_for_loss["control_qubit_logits"], batch["control_qubits"], control_mask)
    target_loss  = masked_ce_loss(out_for_loss["target_qubit_logits"],  batch["target_qubits"],  target_mask)
    #angle_loss   = masked_cosine_loss(out_for_loss["angle_sin_cos"],    batch["angles_sin_cos"], angle_mask)
    angle_loss = masked_mse_vec2(out_for_loss["angle_sin_cos"], batch["angles_sin_cos"], angle_mask)
    eos_loss     = F.cross_entropy(out_for_loss["eos_position_logits"], batch["eos_pos"])

    total_loss = gate_loss + control_loss + target_loss + angle_loss + eos_loss

    metrics = compute_metrics(out, batch, valid_mask)
    metrics.update({
        "loss": total_loss.item(),
        "gate_loss": gate_loss.item(),
        "control_loss": control_loss.item(),
        "target_loss": target_loss.item(),
        "angle_loss": angle_loss.item(),
        "eos_loss": eos_loss.item(),
    })
    return total_loss, metrics

# --------------------
# Main
# --------------------
def main():
    print("== Load dataset shard(s) ==")
    shard = load_shards(DATA_GLOB)

    ds = VarlenCircuitDataset(shard)

    n_total = len(ds)
    n_val = 10_000 if n_total >= 200_000 else max(min(2_000, n_total // 10), 1)
    n_train = n_total - n_val
    gen = torch.Generator().manual_seed(1337)
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=gen)

    print("== Dataset summary ==")
    print(f"Total samples: {len(ds)}  |  Train: {len(train_ds)}  Val: {len(val_ds)}")
    print(f"Length histogram (full ds): {length_histogram(ds.data['lengths'], shard['gate_types'].shape[1])}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              pin_memory=True, drop_last=True, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              pin_memory=True, num_workers=4)

    # stats on TRAIN ONLY
    train_idx = torch.tensor(train_ds.indices, dtype=torch.long)
    data_mean, data_std = compute_data_stats(ds.data["data"][train_idx])
    data_mean = data_mean.to(DEVICE)
    data_std  = data_std.to(DEVICE)
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save({"mean": data_mean.cpu(), "std": data_std.cpu()},
               os.path.join(SAVE_DIR, "unitary_stats.pt"))
    print("Saved feature stats to checkpoints_varlen/unitary_stats.pt")

    cfg = QuantumMambaConfig(
        d_model=256,
        n_layer=6,
        d_intermediate=(1024 if USE_MLP else 0),
        num_qubits=2,
        num_gate_types=5,
        max_gates=shard["gate_types"].shape[1],
        residual_in_fp32=True,
        ssm_cfg={"layer": SSM_LAYER},
        fused_add_norm=USE_FUSED_ADDNORM,
        rms_norm=USE_RMSNORM,
        norm_epsilon=1e-5,
        attn_layer_idx=[],
        attn_cfg=None,
    )
    model = QuantumCircuitModel.from_config(cfg, device=DEVICE, dtype=torch.float32).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # ---- Train
        model.train()
        tr_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                      "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0

        for batch_cpu in train_loader:
            batch = to_device(batch_cpu, DEVICE)
            opt.zero_grad(set_to_none=True)

            loss, m = model_step(model, batch, train=True,
                                 data_mean=data_mean, data_std=data_std)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
            opt.step()

            if n_batches == 0:
                model.eval()
                with torch.no_grad():
                    x = (batch["x"] - data_mean) / data_std
                    out_dbg = model(x, seqlen=cfg.max_gates)
                    debug_compare_logits(out_dbg, batch, k_top=3, n_samples=2, max_steps=6)
                model.train()

            for k in tr_metrics:
                tr_metrics[k] += m.get(k, 0)
            n_batches += 1

        for k in tr_metrics:
            tr_metrics[k] /= max(n_batches, 1)
        sched.step()

        # ---- Val
        model.eval()
        val_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                       "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0
        with torch.no_grad():
            for batch_cpu in val_loader:
                batch = to_device(batch_cpu, DEVICE)
                loss, m = model_step(model, batch, train=False,
                                     data_mean=data_mean, data_std=data_std)
                for k in val_metrics:
                    val_metrics[k] += m.get(k, 0)
                n_batches += 1
        for k in val_metrics:
            val_metrics[k] /= max(n_batches, 1)

        print(f"[E{epoch:02d}] "
              f"train loss {tr_metrics['loss']:.4f} | val loss {val_metrics['loss']:.4f} | "
              f"gate_acc {val_metrics['gate_acc']:.3f} ctrl_acc {val_metrics['control_acc']:.3f} "
              f"tgt_acc {val_metrics['target_acc']:.3f} eos_acc {val_metrics['eos_acc']:.3f}")

        if (epoch <= 10) or (epoch % 5 == 0):
            model.eval()
            with torch.no_grad():
                for batch_cpu in val_loader:
                    batch = to_device(batch_cpu, DEVICE)
                    x = (batch["x"] - data_mean) / data_std
                    out = model(x, seqlen=cfg.max_gates)
                    print(f"  - Length histogram (this val batch): {length_histogram(batch['lengths'], cfg.max_gates)}")
                    preview_batch(batch, out, n=2)
                    perfect, total = count_perfect_sequences(out, batch)
                    print(f"  - Perfect sequences (val batch): {perfect}/{total}")
                    break
            print("  -", grad_stats(model))

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg.__dict__,
                "val_metrics": val_metrics,
                "unitary_stats": {"mean": data_mean.cpu(), "std": data_std.cpu()},
            }, os.path.join(SAVE_DIR, "best.pt"))
            print("  ↳ saved best.pt")

    # Final perfect-circuit eval
    model.eval()
    with torch.no_grad():
        perfect = 0
        total = 0
        for batch_cpu in val_loader:
            batch = to_device(batch_cpu, DEVICE)
            x = (batch["x"] - data_mean) / data_std
            out = model(x, seqlen=cfg.max_gates)
            gate_pred    = out["gate_type_logits"].argmax(-1)
            control_pred = out["control_qubit_logits"].argmax(-1)
            target_pred  = out["target_qubit_logits"].argmax(-1)

            B, T = gate_pred.shape
            for i in range(B):
                L = int(batch["lengths"][i].item())
                ok = (
                    torch.equal(gate_pred[i,:L],    batch["gate_types"][i,:L]) and
                    torch.equal(control_pred[i,:L], batch["control_qubits"][i,:L]) and
                    torch.equal(target_pred[i,:L],  batch["target_qubits"][i,:L])
                )
                perfect += int(ok)
                total += 1
        rate = 100.0 * perfect / max(total, 1)
        print(f"Perfect circuit rate on val: {perfect}/{total} ({rate:.1f}%)")

if __name__ == "__main__":
    main()
