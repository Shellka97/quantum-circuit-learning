#!/usr/bin/env python3
import os, sys, math, json, glob, random, time                          # EDIT: added sys,time
from pathlib import Path
from typing import Dict, Tuple, List
from glob import has_magic
from datetime import datetime                                           # EDIT: for run folder
import csv                                                              # EDIT: for metrics.csv

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from config import QuantumMambaConfig
from model import QuantumCircuitModel

# --------------------
# CONFIG
# --------------------
DATA_GLOB = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_shard_0[0-1][0-9].pt"
FALLBACK_PILOT = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_pilot_Phase-invariant_5k.pt"

SAVE_DIR   = "./checkpoints_1M"
BATCH_SIZE = 32  # Reduced for larger 768d/12-layer model
EPOCHS     = 30
LR         = 1e-4
WD         = 0.01
MAX_NORM   = 1.0
SEED       = 42

# Early stopping and improved training
EARLY_STOPPING_PATIENCE = 10   # Stop if no improvement for 10 epochs - allow more training
MIN_DELTA = 1e-4               # Minimum change to qualify as improvement
DROPOUT_RATE = 0.2             # Regularization - reduced for better learning
SCHEDULER_PATIENCE = 3         # LR reduction patience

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
# Tiny stdout/stderr tee so ALL prints are logged
# --------------------
class _Tee:                                                             # EDIT: tee class
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

# --------------------
# Dataset loader helpers
# --------------------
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
    return out, paths                                                     # EDIT: also return matched paths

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

# def masked_ce_loss(logits, target, mask):
#     B,T,C = logits.shape
#     logits = logits.reshape(B*T, C)
#     target = target.reshape(B*T)
#     mask   = mask.reshape(B*T)
#     if mask.any():
#         return F.cross_entropy(logits[mask], target[mask])
#     else:
#         return torch.tensor(0.0, device=logits.device)
def masked_ce_loss(logits, target, mask, weight=None, label_smoothing=0.0):
    """
    logits: [B,T,C]
    target: [B,T]
    mask:   [B,T]  (True = include)
    weight: optional 1D tensor of length C (class weights on the *train* distribution)
    """
    B, T, C = logits.shape
    logits = logits.reshape(B*T, C)
    target = target.reshape(B*T)
    mask   = mask.reshape(B*T)

    if mask.any():
        # Add numerical stability checks
        logits_masked = logits[mask]
        target_masked = target[mask]
        
        # Check for NaN/inf in logits
        if torch.isnan(logits_masked).any() or torch.isinf(logits_masked).any():
            print(f"WARNING: NaN/inf detected in logits, returning zero loss")
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
            
        loss = F.cross_entropy(
            logits_masked, target_masked,
            weight=weight,
            label_smoothing=label_smoothing,
            reduction='mean'
        )
        
        # Check output loss for NaN/inf
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"WARNING: NaN/inf loss detected, returning clamped loss")
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
            
        return loss
    else:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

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
    gate_pred    = out_eval["gate_type_logits"].argmax(-1)
    control_pred = out_eval["control_qubit_logits"].argmax(-1)
    target_pred  = out_eval["target_qubit_logits"].argmax(-1)
    eos_pos_pred = out_eval["eos_position_logits"].argmax(-1)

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
    se = ((pred - target)**2).sum(dim=-1)
    if mask.any():
        return se[mask].mean()
    else:
        return torch.tensor(0.0, device=pred.device)

# --------------------
# Training / Eval step (no AMP)
# --------------------
def model_step(model, batch, train: bool, data_mean: torch.Tensor, data_std: torch.Tensor, weights=None):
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

    gate_loss    = masked_ce_loss(out_for_loss["gate_type_logits"],
                                  batch["gate_types"],     valid_mask,
                                  weight=(weights["gate"] if weights else None), label_smoothing=0.0)
    control_loss = masked_ce_loss(out_for_loss["control_qubit_logits"],
                                  batch["control_qubits"], control_mask,
                                  weight=(weights["ctrl"] if weights else None), label_smoothing=0.0)
    target_loss  = masked_ce_loss(out_for_loss["target_qubit_logits"],
                                  batch["target_qubits"],  target_mask,
                                  weight=(weights["tgt"] if weights else None), label_smoothing=0.0)
    eos_loss     = F.cross_entropy(out_for_loss["eos_position_logits"],
                                   batch["eos_pos"],
                                   weight=(weights["eos"] if weights else None))
    # gate_loss    = masked_ce_loss(out_for_loss["gate_type_logits"],     batch["gate_types"],     valid_mask)
    # control_loss = masked_ce_loss(out_for_loss["control_qubit_logits"], batch["control_qubits"], control_mask)
    # target_loss  = masked_ce_loss(out_for_loss["target_qubit_logits"],  batch["target_qubits"],  target_mask)
    angle_loss   = masked_mse_vec2(out_for_loss["angle_sin_cos"],       batch["angles_sin_cos"], angle_mask)
    # eos_loss     = F.cross_entropy(out_for_loss["eos_position_logits"], batch["eos_pos"])

    # Increased EOS weight to improve sequence length prediction
    total_loss = 2.0*gate_loss + 1.5*control_loss + 1.5*target_loss + 1.0*eos_loss + 0.5*angle_loss
    
    # Add final loss validation
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        print(f"WARNING: Invalid total_loss={total_loss:.4f}, component losses:")
        print(f"  gate={gate_loss:.4f}, ctrl={control_loss:.4f}, tgt={target_loss:.4f}")
        print(f"  eos={eos_loss:.4f}, angle={angle_loss:.4f}")
        total_loss = torch.tensor(0.0, device=total_loss.device, requires_grad=True)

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
    # === Run folder, tee stdout/err, meta & CSV writers  =====================
    run_id  = datetime.now().strftime("%Y%m%d-%H%M%S")                    # EDIT
    run_dir = os.path.join(SAVE_DIR, run_id)                              # EDIT
    os.makedirs(run_dir, exist_ok=True)                                   # EDIT
    log_path = os.path.join(run_dir, "train.log")                         # EDIT
    log_fp = open(log_path, "a", buffering=1)                             # EDIT (line-buffered)
    sys.stdout = _Tee(sys.stdout, log_fp)                                  # EDIT
    sys.stderr = _Tee(sys.stderr, log_fp)                                  # EDIT
    print(f"== Run directory: {run_dir} ==")                               # EDIT

    # CSV metrics header
    csv_path = os.path.join(run_dir, "metrics.csv")                       # EDIT
    csv_f = open(csv_path, "a", newline="")                               # EDIT
    csv_w = csv.DictWriter(csv_f, fieldnames=[
        "epoch","lr",
        "train_loss","train_gate_loss","train_control_loss","train_target_loss","train_angle_loss","train_eos_loss",
        "train_gate_acc","train_control_acc","train_target_acc","train_eos_acc",
        "val_loss","val_gate_loss","val_control_loss","val_target_loss","val_angle_loss","val_eos_loss",
        "val_gate_acc","val_control_acc","val_target_acc","val_eos_acc",
    ])
    # Only write header if file is empty (new run) or doesn't exist
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        csv_w.writeheader()

    # === Load data ===========================================================
    print("== Load dataset shard(s) ==")
    shard, matched_paths = load_shards(DATA_GLOB)                         # EDIT: also receive matched list

    ds = VarlenCircuitDataset(shard)

    n_total = len(ds)
    n_val = 20_000 if n_total >= 800_000 else 10_000 if n_total >= 200_000 else max(min(2_000, n_total // 10), 1)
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

    # Save stats into the RUN folder (not global)
    stats_path = os.path.join(run_dir, "unitary_stats.pt")                # EDIT
    torch.save({"mean": data_mean.cpu(), "std": data_std.cpu()}, stats_path) # EDIT
    print(f"Saved feature stats to {stats_path}")                         # EDIT
    
    with torch.no_grad():
        T_max = shard["gate_types"].shape[1]
        n_classes_gate = 5
        n_classes_q    = 2

        train_lengths = ds.data["lengths"][train_idx]
        rng = torch.arange(T_max, device=train_lengths.device).unsqueeze(0)
        train_valid = (rng < train_lengths.unsqueeze(1))  # [n_train, T]

        # Gate weights
        gate_labels = ds.data["gate_types"][train_idx][train_valid]
        gate_counts = torch.bincount(gate_labels, minlength=n_classes_gate).float()

        # Control weights (only where defined)
        ctrl_mask_all = train_valid & ds.data["control_mask"][train_idx].bool()
        ctrl_labels = ds.data["control_qubits"][train_idx][ctrl_mask_all]
        ctrl_counts = torch.bincount(ctrl_labels, minlength=n_classes_q).float()

        # Target weights (only where defined)
        tgt_mask_all = train_valid & ds.data["target_mask"][train_idx].bool()
        tgt_labels = ds.data["target_qubits"][train_idx][tgt_mask_all]
        tgt_counts = torch.bincount(tgt_labels, minlength=n_classes_q).float()

        # EOS weights (1 label per sample)
        eos_labels = ds.data["eos_pos"][train_idx]
        eos_counts = torch.bincount(eos_labels, minlength=T_max).float()

        # ---- ADD THESE LOGS HERE ----
        print("--- Train class distributions ---")
        print("Gate counts:", gate_counts.detach().cpu().tolist())
        print("Ctrl counts:", ctrl_counts.detach().cpu().tolist())
        print("Tgt counts:",  tgt_counts.detach().cpu().tolist())
        print(f"EOS counts (first 20/{T_max}):", eos_counts[:20].detach().cpu().tolist())

        # Compute class weights with proper numerical stability
        epsilon = 1e-6
        
        # Ensure we don't divide by zero and handle empty classes
        gate_total = gate_counts.sum().clamp_min(epsilon)
        ctrl_total = ctrl_counts.sum().clamp_min(epsilon) 
        tgt_total = tgt_counts.sum().clamp_min(epsilon)
        eos_total = eos_counts.sum().clamp_min(epsilon)
        
        gate_w = (gate_total / (gate_counts.clamp_min(epsilon) * n_classes_gate)).clamp(0.1, 10.0).to(DEVICE)
        ctrl_w = (ctrl_total / (ctrl_counts.clamp_min(epsilon) * n_classes_q)).clamp(0.1, 10.0).to(DEVICE)
        tgt_w  = (tgt_total / (tgt_counts.clamp_min(epsilon) * n_classes_q)).clamp(0.1, 10.0).to(DEVICE)
        eos_w  = (eos_total / (eos_counts.clamp_min(epsilon) * T_max)).clamp(0.1, 10.0).to(DEVICE)

        weights = {"gate": gate_w, "ctrl": ctrl_w, "tgt": tgt_w, "eos": eos_w}

        # (Optional) also log the weights
        print("--- Class weights ---")
        print({k: v.detach().cpu().tolist() for k, v in weights.items()})
        
    # --- Loss signature for comparability across runs/checkpoints ---------  # EDIT
    LOSS_SIGNATURE = {                                                        # EDIT
        "weighted_loss": True,            # you now use class weights         # EDIT
        "label_smoothing": 0.05,           # bump if you enable it later       # EDIT
        # task loss coefficients used in total_loss                           # EDIT
        "coeffs": {"gate": 2.0, "ctrl": 1.5, "tgt": 1.5, "eos": 0.5, "angle": 0.5},  # EDIT
        "num_classes": { "gate": 5, "qubit": 2, "eos": int(T_max) },          # EDIT
    }                                                                          # EDIT


    # Save weights for reproducibility
    torch.save({k: v.detach().cpu() for k, v in weights.items()},
               os.path.join(run_dir, "class_weights.pt"))
    print("Saved class weights:", {k: v.detach().cpu().tolist() for k, v in weights.items()})

    
    # Save run metadata
    meta = {                                                              # EDIT
        "run_id": run_id,
        "data_glob": DATA_GLOB,
        "matched_shards": matched_paths,
        "device": str(DEVICE),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WD,
        "max_norm": MAX_NORM,
        "class_weights": {k: v.detach().cpu().tolist() for k, v in weights.items()}, 
        "loss_signature": LOSS_SIGNATURE,  
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:         # EDIT
        json.dump(meta, f, indent=2)

    cfg = QuantumMambaConfig(
        d_model=768,
        n_layer=12,
        d_intermediate=(3072 if USE_MLP else 0),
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
        dropout=DROPOUT_RATE,  # Add dropout for regularization
    )
    model = QuantumCircuitModel.from_config(cfg, device=DEVICE, dtype=torch.float32).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=SCHEDULER_PATIENCE, 
        min_lr=1e-6, verbose=True
    )

    best_val = float("inf")
    
    # Early stopping variables
    patience_counter = 0
    early_stop = False

    # === RESUME FROM CHECKPOINT ===
    # Resume from the best previous checkpoint but with new architecture
    RESUME_CHECKPOINT = None  # Starting fresh for 1M training
    start_epoch = 1
    
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        print(f"Loading checkpoint: {RESUME_CHECKPOINT}")
        ckpt = torch.load(RESUME_CHECKPOINT, map_location=DEVICE)
        
        # Try to load compatible weights (will skip incompatible layers)
        try:
            model.load_state_dict(ckpt["model_state"], strict=False)
            print(f"✅ Loaded compatible weights from epoch {ckpt['epoch']}")
            print("⚠️  Note: Some weights skipped due to architecture changes (256→512d, 6→8 layers)")
        except Exception as e:
            print(f"⚠️  Could not load checkpoint weights: {e}")
            print("Starting fresh training with new architecture")
        
        # Use lower learning rate for fine-tuning
        for pg in opt.param_groups:
            pg["lr"] = 5e-5  # Even lower for transfer learning
        
        print(f"Using transfer learning LR: {opt.param_groups[0]['lr']}")
        best_val = float("inf")
        patience_counter = 0
    else:
        print("Starting fresh training with improved architecture")

    # helper to save a checkpoint every epoch
    def save_ckpt(tag: str, epoch: int, val_metrics: Dict, extra: Dict = None):  # EDIT
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict(),
            "config": cfg.__dict__,
            "val_metrics": val_metrics,
            "unitary_stats": {"mean": data_mean.cpu(), "std": data_std.cpu()},
            "class_weights": {k: v.detach().cpu() for k, v in weights.items()}, 
            "loss_signature": LOSS_SIGNATURE, 
        }
        if extra:
            state.update(extra)
        path = os.path.join(run_dir, f"{tag}.pt")
        torch.save(state, path)
        print(f"  ↳ saved {path}")

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()                                                  # EDIT: timing
        # ---- Train
        model.train()
        tr_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                      "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0

        for batch_cpu in train_loader:
            batch = to_device(batch_cpu, DEVICE)
            opt.zero_grad(set_to_none=True)

            loss, m = model_step(model, batch, train=True,
                     data_mean=data_mean, data_std=data_std,
                     weights=weights)
            loss.backward()
            
            # Check for NaN gradients before optimization step
            has_nan_grad = False
            for name, param in model.named_parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    has_nan_grad = True
                    print(f"WARNING: NaN/inf gradient in {name}")
                    break
                    
            if has_nan_grad:
                print("Skipping optimization step due to NaN gradients")
                opt.zero_grad(set_to_none=True)
                continue
                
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

        # ---- Val
        model.eval()
        val_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                       "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0
        with torch.no_grad():
            for batch_cpu in val_loader:
                batch = to_device(batch_cpu, DEVICE)
                loss, m = model_step(model, batch, train=False,
                     data_mean=data_mean, data_std=data_std,
                     weights=weights)
                for k in val_metrics:
                    val_metrics[k] += m.get(k, 0)
                n_batches += 1
        for k in val_metrics:
            val_metrics[k] /= max(n_batches, 1)

        # Epoch summary
        lr_now = opt.param_groups[0]['lr']  # Get current LR from optimizer
        dur = time.time() - t0                                                    # EDIT
        print(f"[E{epoch:02d}] "
              f"train loss {tr_metrics['loss']:.4f} | val loss {val_metrics['loss']:.4f} | "
              f"gate_acc {val_metrics['gate_acc']:.3f} ctrl_acc {val_metrics['control_acc']:.3f} "
              f"tgt_acc {val_metrics['target_acc']:.3f} eos_acc {val_metrics['eos_acc']:.3f} | "
              f"lr {lr_now:.2e} | {dur:.1f}s")                                    # EDIT: add lr/time

        # Write CSV row
        csv_w.writerow({                                                   # EDIT
            "epoch": epoch, "lr": lr_now,
            "train_loss": tr_metrics["loss"],
            "train_gate_loss": tr_metrics["gate_loss"],
            "train_control_loss": tr_metrics["control_loss"],
            "train_target_loss": tr_metrics["target_loss"],
            "train_angle_loss": tr_metrics["angle_loss"],
            "train_eos_loss": tr_metrics["eos_loss"],
            "train_gate_acc": tr_metrics["gate_acc"],
            "train_control_acc": tr_metrics["control_acc"],
            "train_target_acc": tr_metrics["target_acc"],
            "train_eos_acc": tr_metrics["eos_acc"],
            "val_loss": val_metrics["loss"],
            "val_gate_loss": val_metrics["gate_loss"],
            "val_control_loss": val_metrics["control_loss"],
            "val_target_loss": val_metrics["target_loss"],
            "val_angle_loss": val_metrics["angle_loss"],
            "val_eos_loss": val_metrics["eos_loss"],
            "val_gate_acc": val_metrics["gate_acc"],
            "val_control_acc": val_metrics["control_acc"],
            "val_target_acc": val_metrics["target_acc"],
            "val_eos_acc": val_metrics["eos_acc"],
        })
        csv_f.flush()                                                       # EDIT

        # Update scheduler with validation loss
        sched.step(val_metrics["loss"])
        
        # Early stopping check
        if val_metrics["loss"] < best_val - MIN_DELTA:
            best_val = val_metrics["loss"]
            patience_counter = 0
            print(f"  ★ New best validation loss: {best_val:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"  ⚠ Early stopping triggered after {EARLY_STOPPING_PATIENCE} epochs without improvement")
                early_stop = True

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

        # Save per-epoch checkpoint, and latest
        save_ckpt(f"epoch_{epoch:03d}", epoch, val_metrics)                 # EDIT
        save_ckpt("latest", epoch, val_metrics)                             # EDIT

        # Save best if we found improvement
        if patience_counter == 0:  # We just found a new best
            save_ckpt("best", epoch, val_metrics)                           # EDIT
        
        # Check if we should stop early
        if early_stop:
            print(f"Training stopped early at epoch {epoch}")
            break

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
        # Store a tiny summary file too
        with open(os.path.join(run_dir, "final_eval.json"), "w") as f:     # EDIT
            json.dump({"perfect": perfect, "total": total, "rate_pct": rate}, f, indent=2)

    # close files neatly
    csv_f.close()                                                          # EDIT
    log_fp.close()                                                         # EDIT

if __name__ == "__main__":
    main()
