#!/usr/bin/env python3
import os, math, json
from pathlib import Path
from typing import Dict, Tuple
import logging
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from config import QuantumMambaConfig
from model_with_sophisticated_encoder import QuantumCircuitModel

# --------------------
# CONFIG
# --------------------
DATA_PATH = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_shard_000.pt"  # 50k pilot data
SAVE_DIR  = "./checkpoints_sophisticated_encoder"
BATCH_SIZE = 64
EPOCHS = 30
LR = 3e-4
WD = 0.01
MAX_NORM = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        # Optional masks from generator
        self.has_masks = all(k in data_dict for k in ["angle_mask","control_mask","target_mask"])

    def __len__(self): return self.data["data"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        out = {
            "x":              self.data["data"][idx],            # [32]
            "gate_types":     self.data["gate_types"][idx],      # [T]
            "control_qubits": self.data["control_qubits"][idx],  # [T]
            "target_qubits":  self.data["target_qubits"][idx],   # [T]
            "angles_sin_cos": self.data["angles_sin_cos"][idx],  # [T,2]
            "eos_pos":        self.data["eos_pos"][idx],         # []
            "lengths":        self.data["lengths"][idx],         # []
        }
        if self.has_masks:
            out["angle_mask"]   = self.data["angle_mask"][idx]    # [T]
            out["control_mask"] = self.data["control_mask"][idx]  # [T]
            out["target_mask"]  = self.data["target_mask"][idx]   # [T]
        else:
            T = out["gate_types"].shape[0]
            # fallback masks (angles only when RX/RZ; control only for 2q gates; target always)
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
import math

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)

def topk_str(probs_row: torch.Tensor, k: int, id2name=None) -> str:
    p, idx = probs_row.topk(k)
    trip = []
    for j in range(k):
        name = id2name[idx[j].item()] if id2name is not None else str(idx[j].item())
        trip.append(f"{name}:{p[j].item():.2f}")
    return "[" + ", ".join(trip) + "]"

def angle_from_sincos(sincos: torch.Tensor) -> torch.Tensor:
    # sincos: [..., 2]
    return torch.atan2(sincos[...,0], sincos[...,1])  # returns radians in (-pi, pi]

def angle_err_deg(pred_sincos: torch.Tensor, tgt_sincos: torch.Tensor) -> torch.Tensor:
    pred = angle_from_sincos(pred_sincos)
    tgt  = angle_from_sincos(tgt_sincos)
    err  = (pred - tgt + math.pi) % (2*math.pi) - math.pi  # wrap to (-pi,pi]
    return err.abs() * (180.0 / math.pi)

def class_margin_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    logits: [B,T,C], target: [B,T]
    returns: [B,T] margin = p(correct) - max p(incorrect)
    """
    probs = torch.softmax(logits, dim=-1)
    B,T,C = probs.shape
    idx = target.unsqueeze(-1)  # [B,T,1]
    p_correct = torch.gather(probs, -1, idx).squeeze(-1)  # [B,T]
    # mask out the true class to get best wrong prob
    probs_scatter = probs.scatter(-1, idx, -1.0)          # set correct to -1 so it's never top
    p_wrong_max = probs_scatter.max(dim=-1).values        # [B,T]
    return p_correct - p_wrong_max

def debug_compare_logits(outputs, batch, k_top=3, n_samples=2, max_steps=6):
    """
    Prints per-sample, per-step comparisons for the current TRAIN batch.
    Shows top-k class probs and angle errors; also EOS position distribution.
    """
    B, T = batch["gate_types"].shape
    dev = batch["lengths"].device

    # Softmax for human-readable top-k
    gate_probs    = torch.softmax(outputs["gate_type_logits"], dim=-1)        # [B,T,G]
    control_probs = torch.softmax(outputs["control_qubit_logits"], dim=-1)    # [B,T,Q]
    target_probs  = torch.softmax(outputs["target_qubit_logits"], dim=-1)     # [B,T,Q]
    eos_probs     = torch.softmax(outputs["eos_position_logits"], dim=-1)     # [B,Tpos]

    # Angle batch stats (only valid & angle-masked)
    time_idx = torch.arange(T, device=dev).unsqueeze(0)                       # [1,T]
    valid_mask = time_idx < batch["lengths"].unsqueeze(1)                     # [B,T]
    amask = valid_mask & batch["angle_mask"]                                   # [B,T]

    angle_err = angle_err_deg(outputs["angle_sin_cos"], batch["angles_sin_cos"])  # [B,T]
    angle_err_mean = angle_err[amask].mean().item() if amask.any() else float('nan')

    # Confidence margins (correct prob − best wrong prob)
    def class_margin_from_logits(logits, target):
        probs = torch.softmax(logits, dim=-1)
        idx = target.unsqueeze(-1)                   # [B,T,1]
        p_correct = torch.gather(probs, -1, idx).squeeze(-1)  # [B,T]
        probs_scatter = probs.scatter(-1, idx, -1.0)          # set true class to -1 so it won't be max
        p_wrong_max = probs_scatter.max(dim=-1).values
        return p_correct - p_wrong_max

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

    # Per-sample previews
    def topk_str(probs_row: torch.Tensor, k: int, id2name=None) -> str:
        # Clamp k so it's never > number of classes
        k_eff = min(k, probs_row.shape[-1])
        p, idx = probs_row.topk(k_eff)
        items = []
        for j in range(k_eff):
            name = id2name[idx[j].item()] if id2name is not None else str(int(idx[j].item()))
            items.append(f"{name}:{p[j].item():.2f}")
        return "[" + ", ".join(items) + "]"


    for i in range(min(n_samples, B)):
        L = int(batch["lengths"][i].item())
        print(f"  → Sample {i} (L={L})  EOS_true={int(batch['eos_pos'][i].item())}  EOS_topk={topk_str(eos_probs[i], k_top)}")
        steps = min(L, max_steps)
        for t in range(steps):
            g_t = int(batch["gate_types"][i,t].item())
            g_topk = topk_str(gate_probs[i,t], k_top)
            c_topk = topk_str(control_probs[i,t], k_top)
            t_topk = topk_str(target_probs[i,t], k_top)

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


def length_histogram(lengths: torch.Tensor, max_len: int) -> str:
    """Return a compact histogram string of sequence lengths."""
    cpu = lengths.detach().cpu()
    bins = torch.bincount(cpu, minlength=max_len+1)  # lengths ∈ [1..T]
    items = []
    for L in range(1, max_len+1):
        cnt = int(bins[L].item())
        if cnt > 0:
            items.append(f"{L}:{cnt}")
    return "{" + ", ".join(items) + "}"

def preview_batch(batch, outputs, n=3):
    """Print a few examples from the current batch with preds vs targets."""
    B, T = batch["gate_types"].shape
    gate_pred    = outputs["gate_type_logits"].argmax(-1)     # [B,T]
    control_pred = outputs["control_qubit_logits"].argmax(-1) # [B,T]
    target_pred  = outputs["target_qubit_logits"].argmax(-1)  # [B,T]
    eos_pos_pred = outputs["eos_position_logits"].argmax(-1)  # [B]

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
    """Count how many sequences are perfectly predicted for gates/ctrl/target up to true L."""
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

def grad_stats(model):
    """Return a tiny string with grad norms for quick sanity."""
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
    # [B,T] True where t < length
    rng = torch.arange(T, device=lengths.device).unsqueeze(0)
    return (rng < lengths.unsqueeze(1))

def masked_ce_loss(logits, target, mask):
    # logits: [B,T,C], target: [B,T], mask: [B,T]
    B,T,C = logits.shape
    logits = logits.reshape(B*T, C)
    target = target.reshape(B*T)
    mask   = mask.reshape(B*T)
    if mask.any():
        return F.cross_entropy(logits[mask], target[mask])
    else:
        return torch.tensor(0.0, device=logits.device)

def masked_mse_vec2(pred, target, mask):
    # pred/target: [B,T,2], mask: [B,T]
    se = ((pred - target)**2).sum(dim=-1)   # [B,T]
    valid = mask
    if valid.any():
        return se[valid].mean()
    else:
        return torch.tensor(0.0, device=pred.device)

def compute_metrics(outputs, batch, valid_mask):
    # Argmax predictions
    gate_pred    = outputs["gate_type_logits"].argmax(-1)     # [B,T]
    control_pred = outputs["control_qubit_logits"].argmax(-1) # [B,T]
    target_pred  = outputs["target_qubit_logits"].argmax(-1)  # [B,T]
    eos_pos_pred = outputs["eos_position_logits"].argmax(-1)  # [B]

    # Accuracies over valid positions
    def acc_pos(pred, targ):
        correct = (pred == targ) & valid_mask
        denom = valid_mask.sum().clamp_min(1)
        return correct.sum().float() / denom

    gate_acc    = acc_pos(gate_pred, batch["gate_types"])
    control_acc = acc_pos(control_pred, batch["control_qubits"] & batch["control_mask"])  # avoid counting masked True’s
    # For control_acc: compute only where control_mask & valid_mask
    cmask = valid_mask & batch["control_mask"]
    control_acc = ((control_pred == batch["control_qubits"]) & cmask).sum().float() / cmask.sum().clamp_min(1)

    # Target acc over valid positions (you can also restrict with target_mask if you want)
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
# Training / Eval step
# --------------------
def model_step(model, batch, train: bool):
    B, T = batch["gate_types"].shape
    x = batch["x"]                           # [B,32]
    out = model(x, seqlen=T)                 # dict with logits

    valid_mask = make_valid_mask(batch["lengths"], T)  # [B,T]

    # Per-head masks
    angle_mask   = valid_mask & batch["angle_mask"]      # [B,T]
    control_mask = valid_mask & batch["control_mask"]    # [B,T]
    target_mask  = valid_mask & batch["target_mask"]     # [B,T]

    # Losses
    gate_loss    = masked_ce_loss(out["gate_type_logits"],     batch["gate_types"],     valid_mask)
    control_loss = masked_ce_loss(out["control_qubit_logits"], batch["control_qubits"], control_mask)
    target_loss  = masked_ce_loss(out["target_qubit_logits"],  batch["target_qubits"],  target_mask)
    angle_loss   = masked_mse_vec2(out["angle_sin_cos"], batch["angles_sin_cos"], angle_mask)
    eos_loss     = F.cross_entropy(out["eos_position_logits"], batch["eos_pos"])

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
    # Create save directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(SAVE_DIR, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    # Setup logging
    log_file = os.path.join(run_dir, "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # Create a custom print function that logs everything
    import builtins
    original_print = builtins.print
    def custom_print(*args, **kwargs):
        # Print to console
        original_print(*args, **kwargs)
        # Also log to file
        message = ' '.join(str(arg) for arg in args)
        logger.info(message)
    
    # Replace built-in print with our logging version
    builtins.print = custom_print
    
    # Save training configuration
    config_dict = {
        'DATA_PATH': DATA_PATH,
        'BATCH_SIZE': BATCH_SIZE,
        'EPOCHS': EPOCHS,
        'LR': LR,
        'WD': WD,
        'MAX_NORM': MAX_NORM,
        'DEVICE': str(DEVICE),
        'model_type': 'sophisticated_encoder',
        'timestamp': timestamp
    }
    
    logger.info("== Load dataset shard ==")
    shard = torch.load(DATA_PATH, map_location="cpu")
    ds = VarlenCircuitDataset(shard)


    # Split train/val
    n_total = len(ds)
    n_val = max( min(2000, n_total//10), 1 )
    n_train = n_total - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])
    logger.info("== Dataset summary ==")
    logger.info(f"Total samples: {len(ds)}  |  Train: {len(train_ds)}  Val: {len(val_ds)}")
    logger.info(f"Length histogram (full ds): {length_histogram(ds.data['lengths'], shard['gate_types'].shape[1])}")
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    # Build model from dataset config (2 qubits, 5 gate types, T=10)
    cfg = QuantumMambaConfig(
        d_model= 256,
        n_layer= 6,
        d_intermediate=  1024,
        num_qubits=2,                               # must match dataset
        num_gate_types=5,                           # RX,RZ,CX,H,SWAP
        max_gates=shard["gate_types"].shape[1],     # e.g., 10
        residual_in_fp32=True,
        ssm_cfg={"layer":"Mamba1"},
        fused_add_norm=True,
        rms_norm=False,
        norm_epsilon=1e-5,
        attn_layer_idx=[],                          # all Mamba
        attn_cfg=None,
    )

    model = QuantumCircuitModel.from_config(cfg, device=DEVICE, dtype=torch.float32).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

    # Save config after dataset is loaded
    with open(os.path.join(run_dir, "config.json"), 'w') as f:
        json.dump(config_dict, f, indent=2)
        
    # Initialize metrics tracking
    train_history = []
    val_history = []
    best_val = float("inf")
    os.makedirs(run_dir, exist_ok=True)

    for epoch in range(1, EPOCHS+1):
        # ---- Train
        model.train()
        tr_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                      "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0
        for batch_cpu in train_loader:
            batch = to_device(batch_cpu, DEVICE)
            opt.zero_grad()
            loss, m = model_step(model, batch, train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
            opt.step()
            # Debug print for the first train batch of this epoch
            if n_batches == 0:
                model.eval()
                with torch.no_grad():
                    out_dbg = model(batch["x"], seqlen=cfg.max_gates)
                    debug_compare_logits(out_dbg, batch, k_top=3, n_samples=2, max_steps=6)
                model.train()


            for k in tr_metrics: tr_metrics[k] += m.get(k,0)
            n_batches += 1

        for k in tr_metrics: tr_metrics[k] /= max(n_batches,1)
        sched.step()

        # ---- Val
        model.eval()
        val_metrics = {"loss":0, "gate_loss":0, "control_loss":0, "target_loss":0, "angle_loss":0, "eos_loss":0,
                       "gate_acc":0, "control_acc":0, "target_acc":0, "eos_acc":0}
        n_batches = 0
        with torch.no_grad():
            for batch_cpu in val_loader:
                batch = to_device(batch_cpu, DEVICE)
                loss, m = model_step(model, batch, train=False)
                for k in val_metrics: val_metrics[k] += m.get(k,0)
                n_batches += 1
        for k in val_metrics: val_metrics[k] /= max(n_batches,1)

        print(f"[E{epoch:02d}] "
              f"train loss {tr_metrics['loss']:.4f} | val loss {val_metrics['loss']:.4f} | "
              f"gate_acc {val_metrics['gate_acc']:.3f} ctrl_acc {val_metrics['control_acc']:.3f} "
              f"tgt_acc {val_metrics['target_acc']:.3f} eos_acc {val_metrics['eos_acc']:.3f}")
        
        # Store metrics for analysis
        train_history.append({**tr_metrics, 'epoch': epoch, 'lr': sched.get_last_lr()[0]})
        val_history.append({**val_metrics, 'epoch': epoch})
        
        if (epoch <= 10) or (epoch % 5 == 0):
            # Peek at one val batch for detailed debugging
            model.eval()
            with torch.no_grad():
                for batch_cpu in val_loader:
                    batch = to_device(batch_cpu, DEVICE)
                    out = model(batch["x"], seqlen=cfg.max_gates)
                    print(f"  - Length histogram (this val batch): {length_histogram(batch['lengths'], cfg.max_gates)}")
                    preview_batch(batch, out, n=2)
                    perfect, total = count_perfect_sequences(out, batch)
                    print(f"  - Perfect sequences (val batch): {perfect}/{total}")
                    break  # only first val batch
            # Optional: show grad stats **from last train step**
            print("  -", grad_stats(model))

        # Save best
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": sched.state_dict(),
                "config": cfg.__dict__,
                "epoch": epoch,
                "train_metrics": tr_metrics,
                "val_metrics": val_metrics,
                "best_val_loss": best_val
            }, os.path.join(run_dir, "best.pt"))
            print("  ↳ saved best.pt")
        
        # Save metrics after each epoch
        metrics_data = {
            'train_history': train_history,
            'val_history': val_history,
            'best_val_loss': best_val,
            'config': config_dict
        }
        with open(os.path.join(run_dir, "metrics.json"), 'w') as f:
            json.dump(metrics_data, f, indent=2)

    # Final eval on full val set for “perfect circuit” metric (like your demo)
    model.eval()
    with torch.no_grad():
        perfect = 0
        total = 0
        for batch_cpu in val_loader:
            batch = to_device(batch_cpu, DEVICE)
            out = model(batch["x"], seqlen=cfg.max_gates)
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
        rate = 100.0 * perfect / max(total,1)
        print(f"Perfect circuit rate on val: {perfect}/{total} ({rate:.1f}%)")
    
    # Save final analysis
    final_analysis = {
        'final_perfect_circuit_rate': rate,
        'final_perfect_circuits': perfect,
        'final_total_circuits': total,
        'total_epochs': EPOCHS,
        'best_val_loss': best_val,
        'final_train_metrics': train_history[-1] if train_history else {},
        'final_val_metrics': val_history[-1] if val_history else {},
        'training_completed': True
    }
    
    with open(os.path.join(run_dir, "final_analysis.json"), 'w') as f:
        json.dump(final_analysis, f, indent=2)
    
    print(f"\n=== Training completed ===")
    print(f"Results saved in: {run_dir}")
    print(f"- training.log: Full training logs")
    print(f"- config.json: Training configuration")
    print(f"- metrics.json: Per-epoch training/validation metrics")
    print(f"- best.pt: Best model checkpoint")
    print(f"- final_analysis.json: Final performance analysis")

if __name__ == "__main__":
    main()
