# train.py
"""
Training entrypoint with ANTI-OVERFITTING FIXES:
- Config (qubits, model dims, optimizer, LR schedule)
- Dataset creation/growth (with resume)
- Split management (persisted and auto-extended)
- Training/validation loops with masked MSE + structural penalties
- Best checkpoints, plots, and circuit images
- INTEGRATED: Anti-overfitting measures while maintaining checkpoint compatibility

GPU Selection:
- Set CUDA_VISIBLE_DEVICES environment variable to choose GPU(s)
- Examples:
  CUDA_VISIBLE_DEVICES=0 python train.py     # Use only GPU 0
  CUDA_VISIBLE_DEVICES=1,3 python train.py   # Use GPUs 1 and 3 (logical 0,1)
  CUDA_VISIBLE_DEVICES=4 python train.py     # Use only GPU 4 (logical 0)
- Code always uses logical device 0 (first visible GPU)
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from qutils import (
    get_logger, ensure_dir, ensure_parent_dir, ts, ts_tag, seed_everything,
    MAX_GATES, NEW_SAMPLES_PER_RUN,
    save_circuit_image, save_loss_plot,
    vector_to_circuit, circuit_to_unitary,
    avg_gate_fidelity, frobenius_norm_phase_invariant,
    load_or_refresh_split, reverse_qubit_order, GATE_ENCODING,
)
# Check qiskit availability
try:
    import qiskit
    from qiskit.quantum_info import Operator
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False

from qutils import two_qubit_soft_mask, same_qubit_hinge, identity_soft_mask
from dataset import UnitaryDataset
# from model import QuantumCircuitModel, WarmupCosine, AMP_DTYPE, GradScaler, autocast
from Model_with_mixer import (
    QuantumCircuitModel, WarmupCosine, AMP_DTYPE,
    create_enhanced_quantum_model, WeightedQuantumLoss
)
# ANTI-OVERFITTING INTEGRATION
from overfitting_fixes import (
    OVERFITTING_FIX_CONFIG,
    create_regularized_optimizer,
    create_lr_scheduler,
    create_mixed_precision_scaler,
    get_autocast_context,
    apply_label_smoothing,
    print_overfitting_fixes
)

from torch.amp import GradScaler, autocast
from qiskit.quantum_info import Operator

# ------------------------ Basic setup ------------------------ #
logger = get_logger("2Q_OPTIMIZED")
logger.info("🚀 Starting ANTI-OVERFITTING training script…")

# Show overfitting fixes being applied
print_overfitting_fixes()

logger.info("Checking CUDA…")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required. Enable GPU and try again.")
device = torch.device("cuda:4")  # Use GPU 4 specifically

logger.info(f"CUDA version in PyTorch: {torch.version.cuda}")
try:
    logger.info(f"GPU: {torch.cuda.get_device_name(4)}")
    _ = torch.tensor([1.0], device="cuda:4")
    torch.cuda.synchronize(device=4)
    logger.info("CUDA sanity check OK")
    
    # Initial memory cleanup to start fresh
    from overfitting_fixes import cleanup_cuda_memory
    cleanup_cuda_memory(force_gc=True)
except Exception as e:
    logger.exception(f"CUDA check failed: {e}")
    raise

# ------------------------ Config with ANTI-OVERFITTING ------------------------ #
SEED = 1337
seed_everything(SEED)

# Circuit generation - CORRECTED for 2Q system
num_qubits = 2  # CORRECTED: Using 2-qubit system to match checkpoints
USE_MIXED_LENGTHS = True
MIN_GEN_GATES = 5
TRAIN_GATES = MAX_GATES  # the model always predicts MAX_GATES rows

# Input size: real + imag of unitary (2^n x 2^n) -> flatten and concatenate
d_state = (2 ** num_qubits) ** 2 * 2  # For 2Q: (4 * 4) * 2 = 32

# Get anti-overfitting configuration
config = OVERFITTING_FIX_CONFIG
logger.info(f"Using anti-overfitting config: {config}")

# Optimization - ANTI-OVERFITTING settings with adaptive batch sizing
from overfitting_fixes import adaptive_batch_size, check_memory_usage
base_batch_size = config['batch_size']  # 256 - reduced from 512 due to CUDA OOM
batch_size = adaptive_batch_size(base_batch_size, memory_threshold=0.80)
num_epochs = config['max_epochs']  # 75 - optimized epoch count
base_lr = config['base_lr']  # 1e-3 - higher learning rate
warmup_ep = config['warmup_epochs']  # 3 - faster warmup
grad_clip = config['gradient_clip_norm']  # 0.5 - matched to original

# Mamba model dims - MATCHED to checkpoint architecture
mamba_d_model = config['mamba_d_model']  # 512 - matches checkpoints
mamba_d_state = config['mamba_d_state']  # 64 - matches checkpoints
d_conv = 4
expand = 2
p_drop = config['dropout_rate']  # 0.15 - INCREASED for anti-overfitting

logger.info(f"Model architecture: d_model={mamba_d_model}, d_state={mamba_d_state}, dropout={p_drop}")
logger.info(f"Training: batch_size={batch_size} (adaptive from {base_batch_size}), lr={base_lr}, epochs={num_epochs}")

# Log initial memory status
initial_mem = check_memory_usage()
if initial_mem:
    logger.info(f"Initial CUDA Memory: {initial_mem['allocated_gb']:.2f}GB allocated, "
               f"{initial_mem['total_gb']:.2f}GB total, {initial_mem['utilization']:.1f}% utilization")

# Data & artifacts
dataset_dir = f"dataset_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g"
ckpt_dir    = f"Checkpoints_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g_mamba"
img_dir     = f"quantum_circuit_img/{num_qubits}q_{TRAIN_GATES}g"
plots_dir   = f"plots_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g"
for d in (dataset_dir, ckpt_dir, img_dir, plots_dir):
    ensure_dir(d)

split_file = os.path.join(dataset_dir, f"split_{SEED}.pt")
dataset_file = os.path.join(dataset_dir, f"dataset_max{MAX_GATES}g.pt")
DETERMINISTIC_ORDER = False

logger.info(f"Dataset dir: {dataset_dir}")
logger.info(f"Checkpoint dir: {ckpt_dir}")

# ------------------------ Dataset grow/resume with OPTIMIZATIONS ------------------------ #
logger.info("🔧 Setting up dataset with anti-overfitting optimizations...")

if os.path.exists(dataset_file):
    logger.info(f"Loading existing dataset: {dataset_file}")
    saved = torch.load(dataset_file, map_location="cpu")
    existing_data   = list(saved.get("data", []))
    existing_labels = list(saved.get("labels", []))
    logger.info(f"[DATA] Loaded existing dataset: {len(existing_data)} samples")

    dataset = UnitaryDataset(
        num_qubits=num_qubits, d_state=d_state, data_dir=dataset_dir,
        train_gates=(MAX_GATES if USE_MIXED_LENGTHS else TRAIN_GATES),
        existing_data=existing_data, existing_labels=existing_labels,
        new_samples=NEW_SAMPLES_PER_RUN,
        use_mixed_lengths=USE_MIXED_LENGTHS, min_gen_gates=MIN_GEN_GATES
    )
else:
    logger.info("Creating new dataset...")
    dataset = UnitaryDataset(
        num_qubits=num_qubits, d_state=d_state, data_dir=dataset_dir,
        train_gates=(MAX_GATES if USE_MIXED_LENGTHS else TRAIN_GATES),
        existing_data=None, existing_labels=None,
        new_samples=NEW_SAMPLES_PER_RUN,
        use_mixed_lengths=USE_MIXED_LENGTHS, min_gen_gates=MIN_GEN_GATES
    )

# # Save raw tensors back (so the dataset accumulates across runs)
# ensure_parent_dir(dataset_file)
# if not isinstance(dataset, Subset):
#     torch.save({"data": dataset.data, "labels": dataset.labels}, dataset_file)
#     logger.info(f"[DATA] Saved dataset tensors -> {dataset_file}")

# # ------------------------ Splits & loaders ------------------------ #
# n_total = len(dataset)
# train_idx, val_idx, test_idx = load_or_refresh_split(
#     split_file=split_file, n_total=n_total, seed=SEED, mode="extend"
# )
# train_ds = Subset(dataset, train_idx)
# val_ds   = Subset(dataset, val_idx)
# test_ds  = Subset(dataset, test_idx)  # kept for later eval
# logger.info(f"[SPLIT] Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

# # Freeze normalization stats to TRAIN ONLY
# train_data = dataset.data[train_idx]
# dataset.mean = train_data.mean(dim=0)
# dataset.std  = (train_data.var(dim=0, unbiased=False) + 1e-6).sqrt().clamp_min(1e-3)

# loader_kw = dict(batch_size=batch_size, num_workers=8, pin_memory=True,
#                  persistent_workers=True, drop_last=False)
# if DETERMINISTIC_ORDER:
#     g = torch.Generator().manual_seed(SEED)
#     train_loader = DataLoader(train_ds, shuffle=False, generator=g, **loader_kw)
# else:
#     train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
# val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

# # ------------------------ Model / Optim ------------------------ #
# model = QuantumCircuitModel(
#     d_state=d_state, train_gates=MAX_GATES,
#     mamba_d_model=mamba_d_model, mamba_d_state=mamba_d_state,
#     d_conv=d_conv, expand=expand, p_drop=p_drop
# ).to(device)

# with torch.no_grad():
#     dummy_out = model(torch.zeros(1, d_state, device=device))
#     fourL = dummy_out.size(1)
#     logger.info(f"[MODEL] Output width (4L): {fourL} -> L={fourL//4}")

# optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.3)
# mse = nn.MSELoss(reduction="none")
# scheduler = WarmupCosine(optimizer, warmup_epochs=warmup_ep, total_epochs=num_epochs, base_lr=base_lr)
# scaler = GradScaler('cuda')

# # ------------------------ Checkpoint resume ------------------------ #
# last_ckpt_path    = os.path.join(ckpt_dir, "last_checkpoint.pt")
# best_ckpt_path    = os.path.join(ckpt_dir, "best_checkpoint.pt")
# best_weights_path = os.path.join(ckpt_dir, "model_best.pt")  # state_dict only (for images/analysis)

# train_losses, val_losses = [], []
# best_val = float("inf")
# best_epoch = -1
# start_epoch = 0

# best_frob_norm = None
# best_frob_epoch = None
# best_fidelity = float('-inf')
# best_fidelity_epoch = None

# resume_path = best_ckpt_path if os.path.exists(best_ckpt_path) else (
#               last_ckpt_path if os.path.exists(last_ckpt_path) else None)

# if resume_path is not None:
#     ck = torch.load(resume_path, map_location="cpu")
#     try:
#         model.load_state_dict(ck["model_state_dict"], strict=True)
#         optimizer.load_state_dict(ck["optimizer_state_dict"])
#         if "scaler_state_dict" in ck:
#             scaler.load_state_dict(ck["scaler_state_dict"])
#         train_losses = ck.get("train_losses", [])
#         val_losses   = ck.get("val_losses", [])
#         best_val     = ck.get("best_val_loss", float("inf"))
#         best_epoch   = ck.get("best_epoch", -1)
#         best_fidelity       = ck.get("best_fidelity", float("-inf"))
#         best_fidelity_epoch = ck.get("best_fidelity_epoch", None)
#         best_frob_norm      = ck.get("best_frob_norm", None)
#         best_frob_epoch     = ck.get("best_frob_epoch", None)

#         # continue from the epoch after the best in the checkpoint
#         start_epoch = int(best_epoch) + 1 if best_epoch is not None and best_epoch >= 0 else ck.get("epoch", 0) + 1
#         for pg in optimizer.param_groups:
#             pg["lr"] = min(pg["lr"], base_lr)  # safety cap

#         logger.info(f"[CKPT] Resuming from {os.path.basename(resume_path)} at best epoch {best_epoch} -> start at {start_epoch}")
#     except Exception as e:
#         logger.exception(f"[CKPT] Could not strictly load checkpoint, starting fresh. Reason: {e}")
# else:
#     logger.info("[CKPT] No checkpoint found. Starting fresh.")

# # ------------------------ Quick self‑test: encode/decode ------------------------ #
# # Create a random circuit, re-decode it, and verify unitary closeness
# qc0, rows0 = (None, None)
# try:
#     from qutils import create_random_circuit_fixed_len, pad_rows_to_max_gates
#     qc0, rows0 = create_random_circuit_fixed_len(num_qubits=num_qubits, exact_gates=10)
#     U_dataset = reverse_qubit_order(Operator(qc0).data)
#     rows_padded = pad_rows_to_max_gates(rows0, MAX_GATES)
#     qc_rebuilt = vector_to_circuit(rows_padded, num_qubits=num_qubits)
#     U_rebuilt = circuit_to_unitary(qc_rebuilt, reverse=True)
#     frob = frobenius_norm_phase_invariant(U_dataset, U_rebuilt, normalize=True)
#     fid = avg_gate_fidelity(U_dataset, U_rebuilt)
#     logger.info(f"[SELFTEST] Rebuild check -> Frobenius={frob:.4f}, Fidelity={fid:.4f}")
# except Exception as e:
#     logger.warning(f"[SELFTEST] Skipped: {e}")

# # ------------------------ Training loop ------------------------ #
# rising_patience = 8
# no_improve_pat = 16
# rising_count = 0
# no_improve_count = 0

# # One-time shape logs
# logged_train_shapes = False
# logged_val_shapes = False

# def _masked_mse(outputs, targets, mask_full):
#     """Compute mean squared error **only** over non-padded elements."""
#     per_el = (outputs - targets) ** 2
#     denom = mask_full.sum().clamp_min(1.0)
#     return (per_el * mask_full).sum() / denom

# for epoch in range(start_epoch, num_epochs):
#     epoch_start = time.time()
#     scheduler.step(epoch)
#     logger.info(f"[EPOCH {epoch+1}] lr={optimizer.param_groups[0]['lr']:.3e}")

#     # -------- Train -------- #
#     model.train()
#     running = 0.0
#     batch_count = 0
#     max_grad_norm = 0.0

#     for unitary_inputs, target_circuits in train_loader:
#         unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
#         target_circuits = target_circuits.to(device, non_blocking=False)  # [B, 4L]
#         assert target_circuits.size(1) % 4 == 0, "Labels width must be divisible by 4"

#         unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
#         target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

#         B, fourL = target_circuits.shape
#         L = fourL // 4
#         rows = target_circuits.view(B, L, 4).contiguous()
#         is_pad_row = (
#             (rows[..., 0].round() == GATE_ENCODING["I"]) &
#             (rows[..., 1].abs() < 1e-6) &
#             (rows[..., 2].abs() < 1e-6) &
#             (rows[..., 3].round() == -1)
#         )
#         mask_rows = (~is_pad_row).float()  # [B, L]
#         mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)

#         if not logged_train_shapes:
#             logger.debug(f"[TRAIN] B={B}, L={L}, fourL={fourL}, valid_rows/elt="
#                          f"{mask_rows.sum().item():.0f}/{mask_full.sum().item():.0f}")
#             logged_train_shapes = True

#         optimizer.zero_grad(set_to_none=True)

#         if AMP_DTYPE is not None:
#             with autocast(device_type='cuda', dtype=AMP_DTYPE):
#                 outputs = model(unitary_inputs)  # [B, 4L]
#                 outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                 masked_mse = _masked_mse(outputs, target_circuits, mask_full)

#                 out_seq = outputs.view(B, L, 4)
#                 gtype_pred = out_seq[..., 0]
#                 qubit_pred = out_seq[..., 1]
#                 targt_pred = out_seq[..., 3]

#                 mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
#                 hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#                 penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)

#                 id_mask = identity_soft_mask(gtype_pred)
#                 id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

#                 loss = masked_mse + 0.25 * penalty + 0.15 * id_penalty
#         else:
#             outputs = model(unitary_inputs)
#             outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#             masked_mse = _masked_mse(outputs, target_circuits, mask_full)

#             out_seq = outputs.view(B, L, 4)
#             gtype_pred = out_seq[..., 0]
#             qubit_pred = out_seq[..., 1]
#             targt_pred = out_seq[..., 3]

#             mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
#             hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#             penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)

#             id_mask = identity_soft_mask(gtype_pred)
#             id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

#             loss = masked_mse + 0.25 * penalty + 0.15 * id_penalty

#         if not torch.isfinite(loss):
#             for pg in optimizer.param_groups:
#                 pg['lr'] = max(pg['lr'] * 0.5, 1e-6)
#             logger.warning(f"[WARN] Non-finite loss. Skip batch. New LR={optimizer.param_groups[0]['lr']:.3e}")
#             continue

#         scaler.scale(loss).backward()
#         scaler.unscale_(optimizer)
#         grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
#         max_grad_norm = max(max_grad_norm, float(grad_norm))

#         scaler.step(optimizer)
#         scaler.update()

#         running += float(loss.detach().cpu())
#         batch_count += 1

#     train_loss = running / max(1, batch_count)
#     logger.info(f"[EPOCH {epoch+1}] Train loss={train_loss:.6f} | max_grad_norm={max_grad_norm:.3f}")

#     # -------- Validate -------- #
#     model.eval()
#     v_running = 0.0
#     batches = 0
#     best_sample_pair = None
#     best_sample_loss = None

#     with torch.no_grad():
#         for unitary_inputs, target_circuits in val_loader:
#             unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
#             target_circuits = target_circuits.to(device, non_blocking=False)
#             assert target_circuits.size(1) % 4 == 0

#             unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
#             target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

#             B, fourL = target_circuits.shape
#             L = fourL // 4
#             rows = target_circuits.view(B, L, 4).contiguous()
#             is_pad_row = (
#                 (rows[..., 0].round() == GATE_ENCODING["I"]) &
#                 (rows[..., 1].abs() < 1e-6) &
#                 (rows[..., 2].abs() < 1e-6) &
#                 (rows[..., 3].round() == -1)
#             )
#             mask_rows = (~is_pad_row).float()
#             mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)

#             if not logged_val_shapes:
#                 avg_rows = mask_rows.sum(dim=1).float().mean().item()
#                 logger.debug(f"[VAL] avg non-padded rows per sample: {avg_rows:.2f}")
#                 logged_val_shapes = True

#             if AMP_DTYPE is not None:
#                 with autocast(device_type='cuda', dtype=AMP_DTYPE):
#                     outputs = model(unitary_inputs)
#                     outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                     masked_mse = _masked_mse(outputs, target_circuits, mask_full)

#                     out_seq = outputs.view(B, L, 4)
#                     gtype_pred = out_seq[..., 0]
#                     qubit_pred = out_seq[..., 1]
#                     targt_pred = out_seq[..., 3]
#                     mask2q = two_qubit_soft_mask(gtype_pred) * mask_rows
#                     hinge = same_qubit_hinge(qubit_pred, targt_pred)
#                     penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
#                     id_mask = identity_soft_mask(gtype_pred)
#                     id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
#                     v_loss = masked_mse + 0.25 * penalty + 0.15 * id_penalty
#             else:
#                 outputs = model(unitary_inputs)
#                 outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                 masked_mse = _masked_mse(outputs, target_circuits, mask_full)

#                 out_seq = outputs.view(B, L, 4)
#                 gtype_pred = out_seq[..., 0]
#                 qubit_pred = out_seq[..., 1]
#                 targt_pred = out_seq[..., 3]
#                 mask2q = two_qubit_soft_mask(gtype_pred) * mask_rows
#                 hinge = same_qubit_hinge(qubit_pred, targt_pred)
#                 penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
#                 id_mask = identity_soft_mask(gtype_pred)
#                 id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
#                 v_loss = masked_mse + 0.25 * penalty + 0.15 * id_penalty

#             if not torch.isfinite(v_loss):
#                 continue

#             v_running += float(v_loss.detach().cpu())
#             batches += 1

#             # Pick the "best" example in this batch by masked per-sample loss
#             diff = (outputs - target_circuits).view(B, L, 4)
#             per_row = diff.pow(2).mean(dim=-1) * mask_rows
#             per_sample = per_row.sum(dim=1) / mask_rows.sum(dim=1).clamp_min(1.0)
#             b_idx = torch.argmin(per_sample)
#             b_best = per_sample[b_idx].item()
#             if (best_sample_loss is None) or (b_best < best_sample_loss):
#                 best_sample_loss = b_best
#                 pred_vec_full = outputs[b_idx].detach().float().cpu().view(L, 4).numpy()
#                 tgt_vec_full  = target_circuits[b_idx].detach().float().cpu().view(L, 4).numpy()
#                 Ltrue = int(mask_rows[b_idx].sum().item())
#                 best_sample_pair = (pred_vec_full[:Ltrue], tgt_vec_full[:Ltrue])

#     val_loss = v_running / max(1, batches)
#     train_losses.append(train_loss)
#     val_losses.append(val_loss)

#     improved = val_loss < best_val - 1e-12
#     if improved:
#         best_val = val_loss
#         best_epoch = epoch
#         rising_count = 0
#         no_improve_count = 0

#         # Save model weights + a full checkpoint for resuming
#         ensure_parent_dir(best_weights_path)
#         torch.save(model.state_dict(), best_weights_path)

#         torch.save({
#             "epoch": epoch,
#             "model_state_dict": model.state_dict(),
#             "optimizer_state_dict": optimizer.state_dict(),
#             "scaler_state_dict": scaler.state_dict(),
#             "best_val_loss": best_val,
#             "best_epoch": epoch,
#             "train_losses": train_losses,
#             "val_losses": val_losses,
#             "best_fidelity": best_fidelity,
#             "best_fidelity_epoch": best_fidelity_epoch,
#             "best_frob_norm": best_frob_norm,
#             "best_frob_epoch": best_frob_epoch,
#             "meta": {
#                 "num_qubits": num_qubits,
#                 "train_gates": TRAIN_GATES,
#                 "max_gates": MAX_GATES,
#                 "d_state": d_state,
#                 "timestamp": ts()
#             }
#         }, best_ckpt_path)

#         # Save pictures of the best sample this epoch
#         if best_sample_pair is not None:
#             pred_vec, tgt_vec = best_sample_pair
#             qc_pred = vector_to_circuit(pred_vec, num_qubits)
#             qc_tgt  = vector_to_circuit(tgt_vec, num_qubits)
#             save_circuit_image(qc_tgt,  os.path.join(img_dir, f"best_target_epoch{epoch+1}.png"))
#             save_circuit_image(qc_pred, os.path.join(img_dir, f"best_pred_epoch{epoch+1}.png"))

#             # Update "best of run" metrics
#             U_pred = circuit_to_unitary(qc_pred, reverse=True)
#             U_tgt  = circuit_to_unitary(qc_tgt,  reverse=True)
#             this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
#             best_frob_norm = this_frob
#             best_frob_epoch = epoch + 1
#             logger.info(f"[METRIC] New best Frobenius (epoch {best_frob_epoch}): {best_frob_norm:.6e}")
#     else:
#         no_improve_count += 1
#         if len(val_losses) >= 2 and val_losses[-1] > val_losses[-2] + 1e-12:
#             rising_count += 1
#         else:
#             rising_count = 0

#     # Always save a rolling "last" checkpoint for easy resume
#     torch.save({
#         "epoch": epoch,
#         "model_state_dict": model.state_dict(),
#         "optimizer_state_dict": optimizer.state_dict(),
#         "scaler_state_dict": scaler.state_dict(),
#         "best_val_loss": best_val,
#         "best_epoch": best_epoch,
#         "train_losses": train_losses,
#         "val_losses": val_losses,
#         "meta": {
#             "num_qubits": num_qubits,
#             "train_gates": TRAIN_GATES,
#             "max_gates": MAX_GATES,
#             "d_state": d_state,
#             "timestamp": ts()
#         }
#     }, last_ckpt_path)

#     # Per-epoch fidelity & Frobenius for the best sample this epoch (if any)
#     if best_sample_pair is not None:
#         pred_vec, tgt_vec = best_sample_pair
#         qc_pred = vector_to_circuit(pred_vec, num_qubits)
#         qc_tgt  = vector_to_circuit(tgt_vec, num_qubits)
#         U_pred = circuit_to_unitary(qc_pred, reverse=True)
#         U_tgt  = circuit_to_unitary(qc_tgt,  reverse=True)
#         this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
#         this_fid  = avg_gate_fidelity(U_pred, U_tgt)

#         if (best_frob_norm is None) or (this_frob < best_frob_norm):
#             best_frob_norm = this_frob
#             best_frob_epoch = epoch + 1
#         if this_fid > best_fidelity:
#             best_fidelity = this_fid
#             best_fidelity_epoch = epoch + 1

#         bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
#         bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"
#         logger.info(f"[EPOCH {epoch+1}] Val loss={val_loss:.6f} | Fidelity={this_fid:.6f} | Best Fidelity={bf} | "
#                     f"Frobenius={this_frob:.6e} | Best Frobenius={bfro}")
#     else:
#         bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
#         bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"
#         logger.info(f"[EPOCH {epoch+1}] Val loss={val_loss:.6f} | Fidelity=n/a | Best Fidelity={bf} | Frobenius=n/a | Best Frobenius={bfro}")

#     # Save plots every epoch
#     save_loss_plot(train_losses, val_losses, os.path.join(plots_dir, f"loss_plot_{ts_tag()}.png"))

#     # Early stopping: either consistently rising or no improvement
#     if rising_count >= rising_patience or no_improve_count >= no_improve_pat:
#         logger.info(f"[STOP] Early stopping (rising={rising_count}/{rising_patience}, "
#                     f"no_improve={no_improve_count}/{no_improve_pat}).")
#         break

# # ------------------------ Final summary ------------------------ #
# if best_frob_norm is not None:
#     logger.info(f"[RESULT] Best-of-run Frobenius norm: {best_frob_norm:.6e} (epoch {best_frob_epoch})")
# else:
#     logger.info("[RESULT] No Frobenius norm computed.")
# if best_fidelity_epoch is not None:
#     logger.info(f"[RESULT] Best-of-run Fidelity: {best_fidelity:.6f} (epoch {best_fidelity_epoch})")
# else:
#     logger.info("[RESULT] No Fidelity computed.")

# logger.info("[DONE] Training complete.")



#with tests and debugs
# train.py
"""
Enhanced training entrypoint with comprehensive debugging and testing:
- Enhanced config validation and management
- Dataset creation/growth with comprehensive monitoring
- Split management with integrity checking
- Training/validation loops with detailed diagnostics
- Best checkpoints, plots, and circuit images with validation
- Memory monitoring and performance profiling
- Comprehensive error handling and recovery
- Built-in testing and benchmarking capabilities
"""

import os
import time
import math
import json
import traceback
import warnings
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass
import gc

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
import numpy as np

# choose the GPU index you want to use
GPU_INDEX = "2"                     # <-- set this to the GPU you want
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_INDEX

# only after setting env vars, import torch
import torch
print("CUDA_VISIBLE_DEVICES =", os.getenv("CUDA_VISIBLE_DEVICES", "Not set (all GPUs visible)"))
print("device_count (visible) =", torch.cuda.device_count())
print("current_device (logical index) =", torch.cuda.current_device() if torch.cuda.is_available() else None)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"logical {i} -> {torch.cuda.get_device_name(i)}")
    print(f"Will use logical device 0: {torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else 'None'}")



# Import with error handling
try:
    from qiskit.quantum_info import Operator
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    warnings.warn("Qiskit not available - some functionality limited")

from qutils import (
    get_logger, ensure_dir, ensure_parent_dir, ts, ts_tag, seed_everything,
    MAX_GATES, NEW_SAMPLES_PER_RUN,
    save_circuit_image, save_loss_plot,
    vector_to_circuit, circuit_to_unitary,
    avg_gate_fidelity, frobenius_norm_phase_invariant,
    load_or_refresh_split, reverse_qubit_order, GATE_ENCODING,
    two_qubit_soft_mask, same_qubit_hinge, identity_soft_mask,
    validator, ValidationError, check_tensor_health
)
from dataset import UnitaryDataset, run_dataset_tests
from Model_with_mixer import (
    QuantumCircuitModel, WarmupCosine, AMP_DTYPE,
    create_enhanced_quantum_model, WeightedQuantumLoss
)

# ANTI-OVERFITTING INTEGRATION
from overfitting_fixes import (
    OVERFITTING_FIX_CONFIG,
    create_regularized_optimizer,
    create_lr_scheduler,
    create_mixed_precision_scaler,
    get_autocast_context,
    apply_label_smoothing,
    print_overfitting_fixes
)

# ------------------------ Enhanced Configuration Management ------------------------ #
@dataclass
class TrainingConfig:
    """Comprehensive training configuration with validation"""
    # Basic setup
    seed: int = 1337
    device: str = "cuda:4"  # Use GPU 4 specifically
    grad_warn_every: int = 50          # log/warn at most once every N steps
    grad_warn_threshold: float = 1.5   # warn if post-clip norm > this
    discrete_penalty_weight: float = 0.05

    # Circuit generation
    num_qubits: int = 2
    use_mixed_lengths: bool = True
    min_gen_gates: int = 5
    train_gates: int = MAX_GATES  # Both dataset and training: 15 gates
    
    # GPU-optimized architecture for 2Q/15G quantum circuits
    mamba_d_model: int = 512   # GPU-optimized: powers of 2 are efficient
    mamba_d_state: int = 64    # Increased for better representation capacity
    mamba_layers: int = 2      # Optimal depth for learning gate dependencies
    d_conv: int = 4           # Keep at 4 (Mamba constraint)
    expand: int = 2           # Conservative expansion
    p_drop: float = 0.15      # ANTI-OVERFITTING: Increased from 0.1 to 0.15
    ssm_layer: str = "Mamba1"
    use_enhanced_encoder: bool = False
    enable_input_scaling: bool = False
    
    # Training hyperparameters - GPU-optimized WITH ANTI-OVERFITTING
    batch_size: int = 512     # OPTIMIZED: Doubled from 32 to 512 for GPU efficiency
    num_epochs: int = 75      # OPTIMIZED: Reduced from 100 to 75 with better early stopping
    base_lr: float = 1e-3     # OPTIMIZED: Increased from 1e-4 for faster convergence  
    warmup_epochs: int = 3    # OPTIMIZED: Reduced from 5 for faster start
    grad_clip: float = 0.5    # OPTIMIZED: Matched to original successful config
    weight_decay: float = 1e-2  # OPTIMIZED: Matched to original (0.01)
    
    # ANTI-OVERFITTING specific parameters
    use_mixed_precision: bool = True   # NEW: Enable FP16 for speed
    compile_model: bool = True         # NEW: Use torch.compile for acceleration  
    label_smoothing: float = 0.1       # NEW: Reduce overconfidence
    ema_decay: float = 0.999          # NEW: Exponential moving average
    
    # Loss weights
    twoq_penalty_weight: float = 0.001
    id_penalty_weight: float = 0.0005
    use_weighted_loss: bool = True
    
    # Data and paths
    new_samples_per_run: int = NEW_SAMPLES_PER_RUN
    deterministic_order: bool = False
    enable_validation: bool = True
    validation_freq: int = 1  # Validate every epoch to prevent list length mismatch
    enable_profiling: bool = False
    memory_limit_gb: float = 32.0  # Higher memory limit for 500K samples
    
    # Early stopping - ANTI-OVERFITTING optimized
    rising_patience: int = 8    # OPTIMIZED: Reduced from 10 for faster overfitting detection  
    no_improve_patience: int = 8  # OPTIMIZED: Reduced from 15 to 8 epochs

    print_best_vectors: bool = True          # turn printing on/off
    print_every_n_epochs: int = 1           # print every N epochs
    max_print_gate_rows: int = 24            # how many rows to show
    round_decimals: int = 3                  # rounding for readability
    
    def __post_init__(self):
        """Validate configuration parameters"""
        # Basic validation
        self.num_qubits = validator.validate_positive_int(self.num_qubits, "num_qubits")
        self.train_gates = validator.validate_positive_int(self.train_gates, "train_gates")
        self.batch_size = validator.validate_positive_int(self.batch_size, "batch_size")
        self.num_epochs = validator.validate_positive_int(self.num_epochs, "num_epochs")
        
        # Validate ranges
        if not (0 < self.base_lr < 1):
            raise ValidationError(f"base_lr must be in (0,1), got {self.base_lr}")
        if not (0 <= self.p_drop < 1):
            raise ValidationError(f"p_drop must be in [0,1), got {self.p_drop}")
        
        # Validate SSM layer
        if self.ssm_layer not in ["Mamba1", "Mamba2"]:
            raise ValidationError(f"Invalid ssm_layer: {self.ssm_layer}")
        
        # Compute derived values
        self.d_state = (2 ** self.num_qubits) ** 2 * 2
        
        # Validate dimensions for 2-qubit system
        expected_d_state = 32  # (2^2)^2 * 2 = 16 * 2 = 32
        if self.d_state != expected_d_state:
            logger.error(f"CRITICAL: d_state mismatch! Expected {expected_d_state} for 2-qubit, got {self.d_state}")
            raise ValueError(f"Configuration error: d_state={self.d_state}, expected={expected_d_state}")
        
        # Create directory structure
        base_name = f"{self.num_qubits}q_{self.train_gates}g"
        self.dataset_dir = f"dataset_quantum_circuits/{base_name}"
        self.ckpt_dir = f"Checkpoints_quantum_circuits/{base_name}_enhanced"
        self.img_dir = f"quantum_circuit_img/{base_name}"
        self.plots_dir = f"plots_quantum_circuits/{base_name}"
        
        # File paths
        self.split_file = os.path.join(self.dataset_dir, f"split_{self.seed}.pt")
        self.dataset_file = os.path.join(self.dataset_dir, f"dataset_max{MAX_GATES}g.pt")


class TrainingMonitor:
    """Monitor training progress with comprehensive metrics"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.logger = get_logger("training_monitor")
        self.reset()
    
    def reset(self):
        """Reset all monitoring statistics"""
        self.epoch_times = []
        self.memory_usage = []
        self.gradient_norms = []
        self.loss_components = {"mse": [], "twoq_penalty": [], "id_penalty": []}
        self.learning_rates = []
        self.validation_metrics = {"fidelity": [], "frobenius": []}
        self.early_stopping_triggered = False
        self.training_interrupted = False
        self.start_time = time.time()
    
    def log_epoch_start(self, epoch: int, lr: float):
        """Log epoch start"""
        self.current_epoch = epoch
        self.epoch_start_time = time.time()
        self.learning_rates.append(lr)
        
        # Memory monitoring
        if torch.cuda.is_available():
            memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
            self.memory_usage.append(memory_mb)
            
            if memory_mb > self.config.memory_limit_gb * 1024:
                self.logger.warning(f"Memory usage high: {memory_mb:.1f} MB")
    
    # def log_training_batch(self, loss: float, grad_norm: float, loss_components: Dict[str, float]):
    #     """Log training batch results"""
    #     for component, value in loss_components.items():
    #         if component in self.loss_components:
    #             self.loss_components[component].append(value)
        
    #     self.gradient_norms.append(grad_norm)
        
    #     # Check for problematic gradients
    #     if grad_norm > 5.0:
    #         self.logger.warning(f"Large gradient norm: {grad_norm:.4f}")
    #     elif grad_norm < 1e-6:
    #         self.logger.warning(f"Very small gradient norm: {grad_norm:.8f}")
    
    def log_epoch_end(self, train_loss: float, val_loss: float, 
                     fidelity: Optional[float] = None, frobenius: Optional[float] = None):
        """Log epoch completion"""
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        
        if fidelity is not None:
            self.validation_metrics["fidelity"].append(fidelity)
        if frobenius is not None:
            self.validation_metrics["frobenius"].append(frobenius)
        
        # Log detailed epoch summary
        self.logger.debug(f"Epoch {self.current_epoch + 1} completed in {epoch_time:.2f}s")
        self.logger.debug(f"  Train loss: {train_loss:.6f}, Val loss: {val_loss:.6f}")
        if fidelity:
            self.logger.debug(f"  Fidelity: {fidelity:.6f}")
        if frobenius:
            self.logger.debug(f"  Frobenius: {frobenius:.6e}")
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        total_time = time.time() - self.start_time
        avg_epoch_time = np.mean(self.epoch_times) if self.epoch_times else 0
        
        return {
            "total_training_time": total_time,
            "average_epoch_time": avg_epoch_time,
            "epochs_completed": len(self.epoch_times),
            "max_memory_usage_mb": max(self.memory_usage) if self.memory_usage else 0,
            "average_gradient_norm": np.mean(self.gradient_norms) if self.gradient_norms else 0,
            "max_gradient_norm": max(self.gradient_norms) if self.gradient_norms else 0,
            "final_learning_rate": self.learning_rates[-1] if self.learning_rates else 0,
            "best_fidelity": max(self.validation_metrics["fidelity"]) if self.validation_metrics["fidelity"] else None,
            "best_frobenius": min(self.validation_metrics["frobenius"]) if self.validation_metrics["frobenius"] else None,
            "early_stopping_triggered": self.early_stopping_triggered,
            "training_interrupted": self.training_interrupted
        }
    def log_training_batch(self, loss: float, grad_norm_postclip: float, loss_components: Dict[str, float], step: int = 0):
        for k, v in loss_components.items():
            if k in self.loss_components:
                self.loss_components[k].append(v)
        self.gradient_norms.append(grad_norm_postclip)

        # warn rarely, and only on post-clip norm
        if (step % getattr(self, "grad_warn_every", 50) == 0) and \
        (grad_norm_postclip > getattr(self, "grad_warn_threshold", 1.5)):
            self.logger.warning(f"Large (post-clip) gradient norm: {grad_norm_postclip:.4f}")



# ------------------------ Enhanced Training Functions ------------------------ #
def setup_cuda_and_logging(config: TrainingConfig) -> torch.device:
    """Setup CUDA and logging with comprehensive validation"""
    logger = get_logger("2Q_enhanced")
    
    logger.info("=" * 50)
    logger.info("ENHANCED QUANTUM CIRCUIT TRAINING")
    logger.info("=" * 50)
    
    logger.debug("Starting script; checking CUDA…")
    
    if not torch.cuda.is_available():
        logger.error("CUDA not available")
        raise RuntimeError("CUDA GPU required. Enable GPU and try again.")
    
    device = torch.device(config.device)
    
    # Set the current device to the first available GPU (respects CUDA_VISIBLE_DEVICES)
    torch.cuda.set_device(4)  # Use GPU 4
    
    # CUDA validation
    try:
        logger.debug(f"CUDA version in PyTorch: {torch.version.cuda}")
        gpu_name = torch.cuda.get_device_name(device)
        logger.debug(f"GPU: {gpu_name}")

        # Test CUDA functionality
        test_tensor = torch.tensor([1.0], device=device)
        torch.cuda.synchronize()
        del test_tensor
        
        # Log GPU memory info
        total_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3
        logger.info(f"GPU memory available: {total_memory:.1f} GB")
        
        logger.debug("CUDA sanity check OK")
        
    except Exception as e:
        logger.exception("CUDA check failed")
        raise
    
    return device

def create_directories(config: TrainingConfig):
    """Create directory structure with validation"""
    logger = get_logger("directories")
    
    directories = [
        config.dataset_dir,
        config.ckpt_dir, 
        config.img_dir,
        config.plots_dir
    ]
    
    for directory in directories:
        try:
            ensure_dir(directory)
            logger.debug(f"Directory ensured: {directory}")
        except Exception as e:
            logger.exception(f"Failed to create directory {directory}")
            raise

def load_or_create_dataset(config: TrainingConfig) -> UnitaryDataset:
    """Load existing dataset or create new one with comprehensive error handling"""
    logger = get_logger("dataset_loader")
    
    logger.info("Loading/creating dataset...")
    
    try:
        if os.path.exists(config.dataset_file):
            logger.info(f"Loading existing dataset from {config.dataset_file}")
            saved = torch.load(config.dataset_file, map_location="cpu", weights_only=False)
            existing_data = list(saved.get("data", []))
            existing_labels = list(saved.get("labels", []))
            logger.info(f"Loaded {len(existing_data)} existing samples")
        else:
            logger.info("No existing dataset found, creating new one")
            existing_data, existing_labels = None, None
        
        # Create dataset with enhanced configuration
        dataset = UnitaryDataset(
            num_qubits=config.num_qubits,
            d_state=config.d_state,
            data_dir=config.dataset_dir,
            train_gates=(MAX_GATES if config.use_mixed_lengths else config.train_gates),
            existing_data=existing_data,
            existing_labels=existing_labels,
            new_samples=config.new_samples_per_run,
            use_mixed_lengths=config.use_mixed_lengths,
            min_gen_gates=config.min_gen_gates,
            enable_validation=config.enable_validation,
            enable_profiling=config.enable_profiling,
            memory_limit_gb=config.memory_limit_gb
        )
        
        # Save updated dataset
        if not isinstance(dataset, Subset):
            ensure_parent_dir(config.dataset_file)
            torch.save({
                "data": dataset.data, 
                "labels": dataset.labels,
                "metadata": {
                    "timestamp": ts(),
                    "config": config.__dict__,
                    "sample_count": len(dataset)
                }
            }, config.dataset_file)
            logger.info(f"Saved dataset to {config.dataset_file}")
        
        # Log dataset statistics
        dataset_info = dataset.get_dataset_info()
        logger.info(f"Dataset created: {dataset_info['statistics']['sample_count']} samples")
        logger.info(f"Memory usage: {dataset_info['statistics']['memory_usage_mb']:.1f} MB")
        
        return dataset
        
    except Exception as e:
        logger.exception("Failed to load/create dataset")
        raise
    

def create_data_splits(dataset: UnitaryDataset, config: TrainingConfig) -> Tuple[Subset, Subset, Subset]:
    """Create train/val/test splits with integrity checking"""
    logger = get_logger("data_splits")
    
    logger.info("Creating data splits...")
    
    try:
        n_total = len(dataset)
        train_idx, val_idx, test_idx = load_or_refresh_split(
            split_file=config.split_file,
            n_total=n_total,
            seed=config.seed,
            mode="extend"
        )
        
        # Create subsets
        train_ds = Subset(dataset, train_idx)
        val_ds = Subset(dataset, val_idx)
        test_ds = Subset(dataset, test_idx)
        
        logger.info(f"Data splits: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
        
        # Validate split integrity
        total_split = len(train_ds) + len(val_ds) + len(test_ds)
        if total_split != n_total:
            raise ValidationError(f"Split size mismatch: {total_split} != {n_total}")
        
        # Check for overlaps
        train_set = set(train_idx)
        val_set = set(val_idx) 
        test_set = set(test_idx)
        
        if train_set & val_set:
            raise ValidationError("Train/val split overlap detected")
        if train_set & test_set:
            raise ValidationError("Train/test split overlap detected")
        if val_set & test_set:
            raise ValidationError("Val/test split overlap detected")
        
        # Freeze normalization to training set only
        train_data = dataset.data[train_idx]
        dataset.mean = train_data.mean(dim=0)
        dataset.std = (train_data.var(dim=0, unbiased=False) + 1e-6).sqrt().clamp_min(1e-3)
        
        logger.info("Normalization stats computed from training set only")
        
        return train_ds, val_ds, test_ds
        
    except Exception as e:
        logger.exception("Failed to create data splits")
        raise

def _log_best_gate_vectors(best_sample_pair, epoch: int, cfg: TrainingConfig):
    """
    Pretty-print the best sample's predicted/target gate rows:
      columns: [gate_id, qubit, angle_norm, target]
    Also shows per-row angle abs error and aggregated MSE on angle.
    """
    if best_sample_pair is None:
        return
    pred_vec, tgt_vec = best_sample_pair  # each is shape [valid_L, 4] (numpy)
    if pred_vec.size == 0 or tgt_vec.size == 0:
        return

    import numpy as np
    logger = get_logger("training_loop")

    # clip how many rows we display
    L = min(len(pred_vec), len(tgt_vec))
    show = min(L, cfg.max_print_gate_rows)

    # compute angle metrics on the valid portion we show
    angle_pred = pred_vec[:L, 2]
    angle_tgt  = tgt_vec[:L, 2]
    angle_diff = angle_pred - angle_tgt
    angle_mse  = float(np.mean((angle_diff) ** 2)) if L > 0 else 0.0

    # header
    logger.info(
        f"[EPOCH {epoch+1}] Best sample gate vectors "
        f"(showing first {show}/{L} rows) | angle_MSE={angle_mse:.6f}"
    )

    # table header
    header = (
        "idx | "
        "g_id_pred qubit_pred ang_pred  tgt_pred  ||  "
        "g_id_tgt  qubit_tgt  ang_tgt   tgt_tgt   ||  "
        "ang_abs_err"
    )
    logger.info(header)

    # rows
    rd = cfg.round_decimals
    for i in range(show):
        gp, qp, ap, tp = pred_vec[i]
        gt, qt, at, tt = tgt_vec[i]
        ang_err = abs(ap - at)
        line = (
            f"{i:3d} | "
            f"{gp:7.3f} {qp:9.3f} {round(ap, rd):8.3f} {tp:9.3f}  ||  "
            f"{gt:7.3f} {qt:9.3f} {round(at, rd):8.3f} {tt:9.3f}  ||  "
            f"{ang_err:10.3f}"
        )
        logger.info(line)

    if L > show:
        logger.info(f"... ({L - show} more rows not shown)")

def create_data_loaders(train_ds: Subset, val_ds: Subset, config: TrainingConfig) -> Tuple[DataLoader, DataLoader]:
    """Create data loaders with proper configuration and fallback options"""
    logger = get_logger("data_loaders")
    
    # Try different configurations from most to least optimal
    fallback_configs = [
        # Configuration 1: Conservative but efficient (recommended)
        {"batch_size": config.batch_size, "num_workers": 8, "pin_memory": False, "persistent_workers": True, "drop_last": False},
        # Configuration 2: Reduced workers only (preserve batch size for model performance)
        {"batch_size": config.batch_size, "num_workers": 4, "pin_memory": False, "persistent_workers": False, "drop_last": False},
        # Configuration 3: Single-threaded (minimal fallback)
        {"batch_size": config.batch_size, "num_workers": 0, "pin_memory": False, "persistent_workers": False, "drop_last": False},
    ]
    
    for i, loader_kwargs in enumerate(fallback_configs):
        try:
            logger.info(f"Attempting DataLoader configuration {i+1}: {loader_kwargs}")
            
            if config.deterministic_order:
                g = torch.Generator().manual_seed(config.seed)
                train_loader = DataLoader(train_ds, shuffle=False, generator=g, **loader_kwargs)
            else:
                train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
            
            val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
            
            # Test the loaders creation (without consuming data)
            try:
                # Just verify the loaders can be created and are iterable
                iter(train_loader)
                iter(val_loader)
                logger.info(f"DataLoader configuration {i+1} successful: {loader_kwargs}")
                return train_loader, val_loader
            except Exception as test_e:
                logger.warning(f"DataLoader test failed for config {i+1}: {test_e}")
                continue
                
        except Exception as e:
            logger.warning(f"DataLoader configuration {i+1} failed: {e}")
            continue
    
    logger.error("All DataLoader configurations failed")
    raise RuntimeError("Unable to create working DataLoaders with any configuration")

def create_model_and_optimizer(config: TrainingConfig, device: torch.device) -> Tuple[nn.Module, torch.optim.Optimizer, nn.Module, WarmupCosine, GradScaler]:
    """Create model, optimizer, loss function, scheduler, and scaler"""
    logger = get_logger("model_creation")
    
    try:
        # 🔹 Align model gates with dataset labels
        model_train_gates = (MAX_GATES if config.use_mixed_lengths else config.train_gates)

        # Create enhanced model
        if config.use_enhanced_encoder:
            model = create_enhanced_quantum_model(
                d_state=config.d_state,
                train_gates=model_train_gates,
                num_qubits=config.num_qubits,
                mamba_d_model=config.mamba_d_model,
                mamba_d_state=config.mamba_d_state,
                mamba_layers=config.mamba_layers,
                d_conv=config.d_conv,
                expand=config.expand,
                p_drop=config.p_drop,
                ssm_layer=config.ssm_layer,
                use_enhanced_encoder=config.use_enhanced_encoder,
            ).to(device)
        else:
            model = QuantumCircuitModel(
                d_state=config.d_state,
                train_gates=model_train_gates,
                num_qubits=config.num_qubits,
                mamba_d_model=config.mamba_d_model,
                mamba_d_state=config.mamba_d_state,
                mamba_layers=config.mamba_layers,
                d_conv=config.d_conv,
                expand=config.expand,
                p_drop=config.p_drop,
                ssm_layer=config.ssm_layer,
                use_enhanced_encoder=config.use_enhanced_encoder,
            ).to(device)
        
        # 🔹 Validate output matches expected size
        with torch.no_grad():
            # Use random input instead of zeros to avoid zero-input detection
            dummy_input = torch.randn(1, config.d_state, device=device) * 0.5
            dummy_output = model(dummy_input)
            expected_output_size = model_train_gates * 4
            if dummy_output.size(1) != expected_output_size:
                raise ValidationError(
                    f"Model output size mismatch: {dummy_output.size(1)} != {expected_output_size}"
                )
        
            logger.info(f"Model output validated: {dummy_output.shape}")
        
        # Create optimizer with ANTI-OVERFITTING configuration
        print_overfitting_fixes()  # Show what anti-overfitting measures are applied
        
        optimizer = create_regularized_optimizer(model.parameters())
        logger.info(f"Using anti-overfitting optimizer: AdamW(lr={OVERFITTING_FIX_CONFIG['base_lr']}, wd={OVERFITTING_FIX_CONFIG['weight_decay']})")
        
        # Create loss function
        if config.use_weighted_loss:
            loss_fn = WeightedQuantumLoss(
                gate_weight=1.0,   # Balanced weight for discrete gate learning
                qubit_weight=1.0,  # Balanced weight for discrete qubit learning
                angle_weight=1.0,  # Standard weight for continuous angle
                target_weight=1.0, # Balanced weight for discrete target 
                num_qubits=config.num_qubits
            )
            logger.info("Using weighted quantum loss")
        else:
            loss_fn = nn.MSELoss(reduction="none")
            logger.info("Using standard MSE loss")
        
        # Create scheduler with ANTI-OVERFITTING configuration  
        scheduler = create_lr_scheduler(optimizer)
        logger.info(f"Using anti-overfitting scheduler: CosineAnnealingWarmRestarts")
        
        # Create mixed precision scaler with ANTI-OVERFITTING
        scaler = create_mixed_precision_scaler()
        if scaler:
            logger.info("Mixed precision training enabled (FP16)")
        else:
            logger.info("Mixed precision disabled")

        
        # Log model information
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model created: {total_params:,} total parameters, {trainable_params:,} trainable")
        
        return model, optimizer, loss_fn, scheduler, scaler
        
    except Exception as e:
        logger.error("Failed to create model and optimizer", exc_info=True)
        raise

def load_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, 
                   scheduler: WarmupCosine, scaler: GradScaler, config: TrainingConfig) -> Dict[str, Any]:
    """Load checkpoint with comprehensive validation"""
    logger = get_logger("checkpoint")
    
    checkpoint_state = {
        "train_losses": [],
        "val_losses": [],
        "best_val": float("inf"),
        "best_epoch": -1,
        "start_epoch": 0,  # Internal 0-based indexing
        "best_frob_norm": None,
        "best_frob_epoch": None,
        "best_fidelity": float('-inf'),
        "best_fidelity_epoch": None
    }
    
    # Determine checkpoint to load
    # 🔄 FRESH RESTART MODE: Set to True for clean epoch 105 restart
    USE_FRESH_RESTART = False  # Toggle this to switch back to normal loading
    
    if USE_FRESH_RESTART:
        fresh_restart_path = os.path.join(config.ckpt_dir, "fresh_restart_epoch105.pt")
        resume_path = fresh_restart_path if os.path.exists(fresh_restart_path) else None
        if resume_path:
            logger.info("🔄 Using FRESH RESTART mode - clean epoch 105 restart with reset optimizer")
    else:
        # Normal checkpoint loading
        best_ckpt_path = os.path.join(config.ckpt_dir, "best_checkpoint.pt")
        last_ckpt_path = os.path.join(config.ckpt_dir, "last_checkpoint.pt")
        
        resume_path = best_ckpt_path if os.path.exists(best_ckpt_path) else (
                      last_ckpt_path if os.path.exists(last_ckpt_path) else None)
    
    if resume_path is None:
        logger.info("No checkpoint found, starting fresh training")
        return checkpoint_state
    
    # Check if the best checkpoint has suspicious zero loss (epoch 0 bug)
    if "best_checkpoint.pt" in resume_path:
        try:
            test_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            if test_ckpt.get("best_val_loss", float('inf')) == 0.0 and test_ckpt.get("best_epoch", -1) == 0:
                logger.warning("Detected corrupted best checkpoint with zero loss at epoch 0 - removing it")
                os.remove(resume_path)
                # Try last checkpoint instead
                resume_path = last_ckpt_path if os.path.exists(last_ckpt_path) else None
                if resume_path is None:
                    logger.info("No valid checkpoints found, starting fresh training")
                    return checkpoint_state
        except Exception as e:
            logger.warning(f"Could not validate checkpoint {resume_path}: {e}")
            # Continue with loading attempt
    
    try:
        logger.info(f"Loading checkpoint from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        
        # Validate checkpoint structure
        required_keys = ["model_state_dict", "optimizer_state_dict"]
        missing_keys = [key for key in required_keys if key not in ckpt]
        if missing_keys:
            logger.warning(f"Checkpoint missing keys: {missing_keys}")
        
        # Load model state with architecture flexibility
        try:
            # First try strict loading
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            logger.info("Model state loaded successfully (strict)")
        except Exception as e:
            # If strict fails, load compatible weights only
            logger.warning(f"Strict loading failed: {e}")
            
            # Load with strict=False and report what was loaded/skipped
            missing_keys, unexpected_keys = model.load_state_dict(ckpt["model_state_dict"], strict=False)
            
            if missing_keys:
                logger.info(f"New model parameters (randomly initialized): {missing_keys}")
                # Initialize new layer norms properly
                for key in missing_keys:
                    if 'layer_norms' in key:
                        param = model.get_parameter(key)
                        if 'weight' in key:
                            torch.nn.init.ones_(param)
                        elif 'bias' in key:
                            torch.nn.init.zeros_(param)
                        logger.debug(f"Initialized {key} for stability")
            if unexpected_keys:
                logger.info(f"Checkpoint parameters (ignored): {len(unexpected_keys)} keys")
            
            logger.info("Model state loaded partially - compatible weights restored")
        
        # Load optimizer state (handle fresh restart)
        if USE_FRESH_RESTART and ckpt.get("optimizer_state_dict") is None:
            logger.info("🔄 Fresh restart mode: Starting with fresh optimizer state")
        else:
            try:
                if ckpt.get("optimizer_state_dict") is not None:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    logger.info("Optimizer state loaded successfully")
                else:
                    logger.info("No optimizer state in checkpoint - starting fresh")
            except Exception as e:
                logger.warning(f"Failed to load optimizer state (starting fresh): {e}")
                # This is common when model architecture changes - optimizer will restart
        
        # Load scaler state (handle fresh restart)
        if USE_FRESH_RESTART and ckpt.get("scaler_state_dict") is None:
            logger.info("🔄 Fresh restart mode: Starting with fresh scaler state")
        elif "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
                logger.info("Scaler state loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load scaler state: {e}")
        else:
            logger.info("No scaler state in checkpoint - starting fresh")
        
        # Load training state (handle fresh restart)
        if USE_FRESH_RESTART:
            # For fresh restart, set the known best values from epoch 105
            checkpoint_state.update({
                "train_losses": [],  # Start fresh loss tracking
                "val_losses": [],   # Start fresh loss tracking  
                "best_val": ckpt.get("best_loss", 0.240228),  # Known best validation loss
                "best_epoch": ckpt.get("epoch", 105),         # Best epoch (105)
                "best_fidelity": 0.518807,                    # Known best fidelity from logs
                "best_fidelity_epoch": ckpt.get("epoch", 105),
                "best_frob_norm": 8.587481e-01,               # Known best frobenius from logs
                "best_frob_epoch": ckpt.get("epoch", 105)
            })
        else:
            # Normal checkpoint loading
            checkpoint_state.update({
                "train_losses": ckpt.get("train_losses", []),
                "val_losses": ckpt.get("val_losses", []),
                "best_val": ckpt.get("best_val_loss", float("inf")),
                "best_epoch": ckpt.get("best_epoch", -1),
                "best_fidelity": ckpt.get("best_fidelity", float("-inf")),
                "best_fidelity_epoch": ckpt.get("best_fidelity_epoch", None),
                "best_frob_norm": ckpt.get("best_frob_norm", None),
                "best_frob_epoch": ckpt.get("best_frob_epoch", None)
            })
        
        # Determine start epoch (handle fresh restart)
        if USE_FRESH_RESTART and "epoch" in ckpt:
            # For fresh restart, use the exact epoch from the checkpoint (105)
            checkpoint_state["start_epoch"] = ckpt["epoch"]
            logger.info(f"🔄 Fresh restart: Starting exactly from epoch {ckpt['epoch']}")
        else:
            # Normal resume: start from best_epoch + 1 (0-based indexing)
            start_epoch = checkpoint_state["best_epoch"] + 1 if checkpoint_state["best_epoch"] >= 0 else 0
            checkpoint_state["start_epoch"] = max(0, start_epoch)  # 0-based indexing internally
        
        # Safety cap on learning rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = min(param_group["lr"], config.base_lr)
        
        # Fix LR scheduler position for fresh restart
        if USE_FRESH_RESTART and checkpoint_state['start_epoch'] > 0:
            # Set scheduler to the correct LR for the current epoch
            # WarmupCosine.step() takes the actual epoch number
            target_epoch = checkpoint_state['start_epoch'] - 1  # Set to epoch 104, so next call with 105 is correct
            logger.info(f"🔄 Fresh restart: Setting scheduler LR for epoch {target_epoch} (next will be {checkpoint_state['start_epoch']})")
            
            # Set the scheduler to the correct epoch position
            scheduler.step(target_epoch)
            
            # Verify the LR is correct
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"🔄 Fresh restart: LR corrected to {current_lr:.2e} for resuming epoch {checkpoint_state['start_epoch']}")
        
        logger.info(f"Checkpoint loaded: resuming from epoch {checkpoint_state['start_epoch']}")
        # Display 1-indexed epoch numbers for user clarity
        display_best_epoch = checkpoint_state['best_epoch'] + 1 if checkpoint_state['best_epoch'] >= 0 else "none"
        logger.info(f"Best validation loss: {checkpoint_state['best_val']:.6f} (epoch {display_best_epoch})")
        
        return checkpoint_state
        
    except Exception as e:
        logger.exception(f"Failed to load checkpoint from {resume_path}")
        logger.warning("Starting fresh training due to checkpoint load failure")
        return checkpoint_state
# ---- Qiskit availability (define once, top of file) ----
import warnings
try:
    from qiskit.quantum_info import Operator  # noqa: F401
    QISKIT_AVAILABLE = True
except Exception:
    QISKIT_AVAILABLE = False
    warnings.warn("Qiskit not available - some functionality limited")
    Operator = None  # optional: keeps references safe


def run_self_test(config: TrainingConfig):
    """Run comprehensive self-test of encoding/decoding pipeline"""
    logger = get_logger("self_test")
    
    if not QISKIT_AVAILABLE:
        logger.warning("Skipping self-test - Qiskit not available")
        return
    
    logger.info("Running self-test of encoding/decoding pipeline...")
    
    try:
        from qutils import create_random_circuit_fixed_len, pad_rows_to_max_gates
        
        # Create test circuit
        qc, rows = create_random_circuit_fixed_len(num_qubits=config.num_qubits, exact_gates=10)
        U_original = reverse_qubit_order(Operator(qc).data)
        
        # Encode and decode
        rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
        qc_rebuilt = vector_to_circuit(rows_padded, num_qubits=config.num_qubits)
        U_rebuilt = circuit_to_unitary(qc_rebuilt, reverse=True)
        
        # Calculate metrics
        frob_error = frobenius_norm_phase_invariant(U_original, U_rebuilt, normalize=True)
        fidelity = avg_gate_fidelity(U_original, U_rebuilt)
        
        logger.info(f"Self-test results:")
        logger.info(f"  Frobenius error: {frob_error:.6f}")
        logger.info(f"  Gate fidelity: {fidelity:.6f}")
        
        # Validate results
        if frob_error > 1e-10:
            logger.warning("High encoding/decoding error detected")
        if fidelity < 0.99:
            logger.warning("Low gate fidelity in encoding/decoding")
        
        logger.info("Self-test completed successfully")
        
    except Exception as e:
        logger.exception("Self-test failed")

def compute_loss_with_penalties(outputs: torch.Tensor, targets: torch.Tensor, 
                               mask_full: torch.Tensor, mask_rows: torch.Tensor,
                               loss_fn, config: TrainingConfig) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute loss with structural penalties and detailed breakdown"""
    
    dev = outputs.device
    targets = targets.to(dev, non_blocking=True)
    mask_full = mask_full.to(dev, non_blocking=True)
    mask_rows = mask_rows.to(dev, non_blocking=True)

    B, fourL = outputs.shape
    L = fourL // 4
    
    # Compute base loss
    if isinstance(loss_fn, WeightedQuantumLoss):
        base_loss = loss_fn(outputs, targets, mask_full)
    else:
        per_element_loss = loss_fn(outputs, targets)
        base_loss = (per_element_loss * mask_full).sum() / mask_full.sum().clamp_min(1.0)
    
    # Add discrete penalty after base loss computation (masked)
    out_seq = outputs.view(B, L, 4)
    mask_seq = mask_full.view(B, L, 4)
    
    # Simplified discrete penalties for speed (original epoch 105 approach)
    gate_errors = (out_seq[..., 0] - torch.round(out_seq[..., 0]))**2
    qubit_errors = (out_seq[..., 1] - torch.round(out_seq[..., 1]))**2
    
    gate_discrete_penalty = (gate_errors * mask_seq[..., 0]).sum() / mask_seq[..., 0].sum().clamp_min(1.0)
    qubit_discrete_penalty = (qubit_errors * mask_seq[..., 1]).sum() / mask_seq[..., 1].sum().clamp_min(1.0)
    discrete_penalty = 0.1 * (gate_discrete_penalty + qubit_discrete_penalty)
    
    # Compute structural penalties (reuse out_seq)
    gtype_pred = out_seq[..., 0]
    qubit_pred = out_seq[..., 1]
    target_pred = out_seq[..., 3]
    
    # Two-qubit penalty (prevent control == target)
    mask2q = two_qubit_soft_mask(gtype_pred) * mask_rows
    hinge = same_qubit_hinge(qubit_pred, target_pred)
    twoq_penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
    
    # Identity penalty (discourage predicting identity on real gates)
    id_mask = identity_soft_mask(gtype_pred)
    id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
    
    # Remove aggressive diversity penalty - focus on quantum circuit reconstruction
    # Let the model learn proper gate patterns first before enforcing diversity
    diversity_penalty = 0.0
    
    # Combined loss
    total_loss = (base_loss + discrete_penalty + diversity_penalty +
                  config.twoq_penalty_weight * twoq_penalty + 
                  config.id_penalty_weight * id_penalty)
    
    # Check for numerical issues
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        logger.warning(f"Numerical issue in loss: base={base_loss.item():.6f}, "
                      f"discrete={discrete_penalty.item():.6f}, "
                      f"diversity={diversity_penalty if isinstance(diversity_penalty, (int, float)) else diversity_penalty.item():.6f}, "
                      f"twoq={twoq_penalty.item():.6f}, id={id_penalty.item():.6f}")
        # Return base loss only as fallback
        total_loss = base_loss
    
    # Loss breakdown for monitoring
    loss_components = {
        "mse": base_loss.item(),
        "discrete_penalty": discrete_penalty.item(),
        "diversity_penalty": diversity_penalty.item() if isinstance(diversity_penalty, torch.Tensor) else diversity_penalty,
        "twoq_penalty": twoq_penalty.item(),
        "id_penalty": id_penalty.item(),
        "total": total_loss.item()
    }
    
    return total_loss, loss_components

def training_epoch(model: nn.Module, train_loader: DataLoader, optimizer: torch.optim.Optimizer,
                   loss_fn, scaler: GradScaler, config: TrainingConfig, monitor: TrainingMonitor) -> float:
    """Run one training epoch with comprehensive monitoring"""
    logger = get_logger("training")

    model.train()
    total_loss = 0.0
    batch_count = 0
    max_pre_clip_grad_norm = 0.0
    loss_components_sum = {"mse": 0.0, "twoq_penalty": 0.0, "id_penalty": 0.0}

    # Shape logging (once per epoch)
    logged_shapes = False

    for batch_idx, (unitary_inputs, target_circuits) in enumerate(train_loader):
        try:
            # Move to device and clean inputs
            unitary_inputs = unitary_inputs.to(config.device, non_blocking=True)
            target_circuits = target_circuits.to(config.device, non_blocking=True)

            # Validate inputs
            if target_circuits.size(1) % 4 != 0:
                logger.error(f"Invalid target_circuits shape: {target_circuits.shape}")
                continue

            # Clean problematic values
            unitary_inputs  = torch.nan_to_num(unitary_inputs,  nan=0.0, posinf=1e4, neginf=-1e4)
            target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

            # Create padding mask
            B, fourL = target_circuits.shape
            L = fourL // 4
            rows = target_circuits.view(B, L, 4).contiguous()
            is_pad_row = (
                (rows[..., 0].round() == GATE_ENCODING["I"]) &
                (rows[..., 1].abs() < 1e-6) &
                (rows[..., 2].abs() < 1e-6) &
                (rows[..., 3].round() == -1)
            )
            mask_rows = (~is_pad_row).float()  # [B, L]
            mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL).to(target_circuits.device)
            mask_rows = mask_rows.to(target_circuits.device)

            # Log shapes once per epoch
            if not logged_shapes:
                valid_elements = mask_full.sum().item()
                total_elements = mask_full.numel()
                logger.debug(f"Batch shapes: B={B}, L={L}, valid_elements={valid_elements}/{total_elements}")
                logged_shapes = True

            # -------------------- OPTIM STEP (single, correct order) --------------------
            optimizer.zero_grad(set_to_none=True)

            # Input scaling to prevent high activations
            if config.enable_input_scaling:
                # Scale inputs to have std ~1.0 for stability
                input_std = unitary_inputs.std().clamp_min(1e-8)
                if input_std > 2.0:  # Only scale if std is high
                    unitary_inputs = unitary_inputs / input_std

            # Forward + loss with ANTI-OVERFITTING autocast
            with get_autocast_context():
                outputs = model(unitary_inputs)
                outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                loss, loss_breakdown = compute_loss_with_penalties(
                    outputs, target_circuits, mask_full, mask_rows, loss_fn, config
                )

            # Bail early if loss is bad (before unscale/clip)
            if not torch.isfinite(loss):
                for pg in optimizer.param_groups:
                    pg['lr'] = max(pg['lr'] * 0.5, 1e-6)
                logger.warning("Non-finite loss; skipping step")
                continue

            # Backward (scaled)
            scaler.scale(loss).backward()

            # Unscale once → clip once → step → update
            scaler.unscale_(optimizer)
            pre_clip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            max_pre_clip_grad_norm = max(max_pre_clip_grad_norm, float(pre_clip_norm))
            
            # Log gradient information for debugging large std issues
            if batch_idx % 200 == 0 or pre_clip_norm > config.grad_clip * 2:
                logger.debug(f"[GRAD] Step {batch_idx}: pre_clip_norm={pre_clip_norm:.4f}, clip_threshold={config.grad_clip}")
                
                # Monitor per-layer gradient norms for severe instability
                if pre_clip_norm > config.grad_clip * 5:
                    mixer_model = model.model if hasattr(model, 'model') else model
                    if hasattr(mixer_model, 'layers'):
                        for i, layer in enumerate(mixer_model.layers):
                            layer_grad_norm = sum(p.grad.norm().item()**2 for p in layer.parameters() if p.grad is not None)**0.5
                            if layer_grad_norm > 100:
                                logger.warning(f"[GRAD] Layer {i} has excessive gradients: {layer_grad_norm:.2f}")
                                # Apply additional gradient scaling to this layer
                                for p in layer.parameters():
                                    if p.grad is not None:
                                        p.grad.data *= 0.1

            scaler.step(optimizer)
            scaler.update()
            # ---------------------------------------------------------------------------

            # Compute post-clip norm for monitoring (optional but useful)
            with torch.no_grad():
                post_sq = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        g = p.grad.detach()
                        post_sq += g.norm(2).item() ** 2
                post_clip_norm = post_sq ** 0.5

            # Accumulate statistics
            total_loss += loss.item()
            batch_count += 1
            for k, v in loss_breakdown.items():
                if k in loss_components_sum:
                    loss_components_sum[k] += v

            # Log to monitor (use post-clip norm to avoid spammy warnings)
            monitor.log_training_batch(loss.item(), float(post_clip_norm), loss_breakdown, step=batch_idx)


            # Enhanced memory cleanup using overfitting_fixes utilities
            cleanup_freq = config.get('memory_cleanup_frequency', 10)
            if batch_idx % cleanup_freq == 0:
                from overfitting_fixes import cleanup_cuda_memory, check_memory_usage
                cleanup_cuda_memory()
                
                # Log memory usage periodically
                if batch_idx % 50 == 0:
                    mem_stats = check_memory_usage()
                    if mem_stats:
                        logger.debug(f"CUDA Memory: {mem_stats['allocated_gb']:.2f}GB allocated, "
                                   f"{mem_stats['cached_gb']:.2f}GB cached, "
                                   f"{mem_stats['utilization']:.1f}% utilization")
                    monitor.log_epoch_start(monitor.current_epoch, optimizer.param_groups[0]['lr'])

        except Exception as e:
            # Special handling for CUDA OOM errors
            if "out of memory" in str(e).lower() or "cuda error" in str(e).lower():
                logger.error(f"CUDA OOM in batch {batch_idx}. Attempting recovery...")
                from overfitting_fixes import cleanup_cuda_memory
                cleanup_cuda_memory(force_gc=True)
                
                # Skip this batch and continue
                if scaler._scale is not None:
                    scaler.update()
                else:
                    scaler = GradScaler()
                continue
            else:
                logger.error(f"Error in training batch {batch_idx}", exc_info=True)
                # Reset scaler state to prevent unscale_() error on next iteration
                # Only update if we actually scaled something in this iteration
                if scaler._scale is not None:
                    scaler.update()
                else:
                    # Reset the scaler to a clean state
                    scaler = GradScaler()
                continue

    # Compute average losses
    if batch_count == 0:
        logger.error("No valid batches processed in training epoch - model may be unstable")
        return float('inf')  # Don't let this be saved as "best" checkpoint

    avg_loss = total_loss / batch_count
    avg_components = {k: v / batch_count for k, v in loss_components_sum.items()}

    logger.info(f"Training completed: loss={avg_loss:.6f}, max_pre_clip_grad_norm={max_pre_clip_grad_norm:.4f}")
    logger.debug(f"Loss components: {avg_components}")

    return avg_loss

def validation_epoch(model: nn.Module, val_loader: DataLoader, loss_fn, 
                    config: TrainingConfig) -> Tuple[float, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Run validation epoch with comprehensive monitoring"""
    logger = get_logger("validation")
    
    model.eval()
    total_loss = 0.0
    batch_count = 0
    best_sample_pair = None
    best_sample_loss = float('inf')
    
    # Shape logging
    logged_shapes = False
    
    with torch.no_grad():
        for batch_idx, (unitary_inputs, target_circuits) in enumerate(val_loader):
            try:
                # Clear CUDA cache periodically to prevent memory issues
                if batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
                # Move to device and clean inputs
                unitary_inputs = unitary_inputs.to(config.device, non_blocking=True)
                target_circuits = target_circuits.to(config.device, non_blocking=True)
                
                if target_circuits.size(1) % 4 != 0:
                    continue
                
                unitary_inputs = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
                target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)
                
                # Create mask
                B, fourL = target_circuits.shape
                L = fourL // 4
                rows = target_circuits.view(B, L, 4).contiguous()
                is_pad_row = (
                    (rows[..., 0].round() == GATE_ENCODING["I"]) &
                    (rows[..., 1].abs() < 1e-6) &
                    (rows[..., 2].abs() < 1e-6) &
                    (rows[..., 3].round() == -1)
                )
                mask_rows = (~is_pad_row).float()
                mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)
                dev = target_circuits.device
                mask_rows = mask_rows.to(dev, non_blocking=True)
                mask_full = mask_full.to(dev, non_blocking=True)


                if not logged_shapes:
                    avg_valid_rows = mask_rows.sum(dim=1).mean().item()
                    logger.debug(f"Validation: avg valid rows per sample: {avg_valid_rows:.2f}")
                    logged_shapes = True
                
                # Input scaling to prevent high activations (same as training)
                if config.enable_input_scaling:
                    input_std = unitary_inputs.std().clamp_min(1e-8)
                    if input_std > 2.0:
                        unitary_inputs = unitary_inputs / input_std

                # Forward pass with ANTI-OVERFITTING autocast
                with get_autocast_context():
                    outputs = model(unitary_inputs)
                    outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                    loss, _ = compute_loss_with_penalties(
                        outputs, target_circuits, mask_full, mask_rows, loss_fn, config
                    )
                
                if not torch.isfinite(loss):
                    continue
                
                total_loss += loss.item()
                batch_count += 1
                
                # Find best sample in batch
                diff = (outputs - target_circuits).view(B, L, 4)
                per_row_loss = diff.pow(2).mean(dim=-1) * mask_rows
                per_sample_loss = per_row_loss.sum(dim=1) / mask_rows.sum(dim=1).clamp_min(1.0)
                
                best_idx = torch.argmin(per_sample_loss)
                best_loss = per_sample_loss[best_idx].item()
                
                if best_loss < best_sample_loss:
                    best_sample_loss = best_loss
                    # Extract the best sample
                    pred_vec = outputs[best_idx].detach().float().cpu().view(L, 4).numpy()
                    tgt_vec = target_circuits[best_idx].detach().float().cpu().view(L, 4).numpy()
                    valid_length = int(mask_rows[best_idx].sum().item())
                    best_sample_pair = (pred_vec[:valid_length], tgt_vec[:valid_length])
                
            except Exception as e:
                logger.error(f"Error in validation batch {batch_idx}", exc_info=True)
                # If this is a pin memory error, try to recover
                if "pin memory" in str(e).lower():
                    logger.warning("Pin memory error detected - clearing CUDA cache and continuing")
                    torch.cuda.empty_cache()
                # Skip this batch but continue validation
                continue
    
    if batch_count == 0:
        logger.error("No valid batches processed in validation epoch - model may be unstable")
        return float('inf'), None
    
    avg_loss = total_loss / batch_count
    logger.info(f"Validation completed: loss={avg_loss:.6f}")
    
    return avg_loss, best_sample_pair

def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, scaler: GradScaler,
                   epoch: int, train_losses: List[float], val_losses: List[float],
                   best_val: float, best_epoch: int, config: TrainingConfig,
                   metrics: Dict[str, Any], checkpoint_type: str = "last"):
    """Save checkpoint with comprehensive metadata"""
    logger = get_logger("checkpoint")
    
    try:
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "config": config.__dict__,
            "timestamp": ts(),
            **metrics  # Include all metrics
        }
        
        # Determine save path
        if checkpoint_type == "best":
            save_path = os.path.join(config.ckpt_dir, "best_checkpoint.pt")
            # Also save just the model weights
            weights_path = os.path.join(config.ckpt_dir, "model_best.pt")
            ensure_parent_dir(weights_path)
            torch.save(model.state_dict(), weights_path)
        else:
            save_path = os.path.join(config.ckpt_dir, "last_checkpoint.pt")
        
        ensure_parent_dir(save_path)
        torch.save(checkpoint_data, save_path)
        
        logger.debug(f"Saved {checkpoint_type} checkpoint to {save_path}")
        
    except Exception as e:
        logger.error(f"Failed to save {checkpoint_type} checkpoint", exc_info=True)

def save_best_sample_images(best_sample_pair: Tuple[np.ndarray, np.ndarray], 
                           epoch: int, config: TrainingConfig) -> Tuple[Optional[float], Optional[float]]:
    """Save circuit images and compute metrics for best sample"""
    if best_sample_pair is None:
        return None, None
    
    logger = get_logger("sample_images")
    
    try:
        pred_vec, tgt_vec = best_sample_pair
        
        # Convert to circuits
        qc_pred = vector_to_circuit(pred_vec, config.num_qubits)
        qc_tgt = vector_to_circuit(tgt_vec, config.num_qubits)
        
        # Save images
        ensure_dir(config.img_dir)
        pred_path = os.path.join(config.img_dir, f"best_pred_epoch{epoch+1}.png")
        tgt_path = os.path.join(config.img_dir, f"best_target_epoch{epoch+1}.png")
        
        save_success_pred = save_circuit_image(qc_pred, pred_path)
        save_success_tgt = save_circuit_image(qc_tgt, tgt_path)
        
        if not (save_success_pred and save_success_tgt):
            logger.warning("Failed to save some circuit images")
        
        # Compute metrics
        if QISKIT_AVAILABLE:
            try:
                U_pred = circuit_to_unitary(qc_pred, reverse=True)
                U_tgt = circuit_to_unitary(qc_tgt, reverse=True)
                
                frobenius = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
                fidelity = avg_gate_fidelity(U_pred, U_tgt)
                
                logger.debug(f"Best sample metrics: Frobenius={frobenius:.6e}, Fidelity={fidelity:.6f}")
                return frobenius, fidelity
                
            except Exception as e:
                logger.warning(f"Failed to compute metrics: {e}")
        
        return None, None
        
    except Exception as e:
        logger.error("Failed to process best sample", exc_info=True)
        return None, None

def run_training_loop(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                     optimizer: torch.optim.Optimizer, loss_fn, scheduler: WarmupCosine, 
                     scaler: GradScaler, config: TrainingConfig, 
                     checkpoint_state: Dict[str, Any]) -> Dict[str, Any]:
    """Main training loop with comprehensive monitoring and error handling"""
    logger = get_logger("training_loop")
    
    # Initialize monitoring
    monitor = TrainingMonitor(config)
    
    # Initialize state
    train_losses = checkpoint_state["train_losses"]
    val_losses = checkpoint_state["val_losses"] 
    best_val = checkpoint_state["best_val"]
    best_epoch = checkpoint_state["best_epoch"]
    start_epoch = checkpoint_state["start_epoch"]
    
    # Metrics tracking
    best_frob_norm = checkpoint_state["best_frob_norm"]
    best_frob_epoch = checkpoint_state["best_frob_epoch"]
    best_fidelity = checkpoint_state["best_fidelity"]
    best_fidelity_epoch = checkpoint_state["best_fidelity_epoch"]
    
    # Early stopping
    rising_count = 0
    no_improve_count = 0
    
    logger.info(f"Starting training loop: epochs {start_epoch} to {config.num_epochs}")
    
    try:
        for epoch in range(start_epoch, config.num_epochs):
            epoch_start_time = time.time()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Update scheduler
            scheduler.step(epoch)
            monitor.log_epoch_start(epoch, current_lr)
            
            logger.info(f"[EPOCH {epoch+1}/{config.num_epochs}] LR={current_lr:.3e}")
            
            # Training phase
            try:
                # Monitor GPU memory before training
                if torch.cuda.is_available():
                    mem_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
                    logger.debug(f"Pre-training GPU memory: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
                
                train_loss = training_epoch(model, train_loader, optimizer, loss_fn, scaler, config, monitor)
                train_losses.append(train_loss)
            except Exception as e:
                logger.error(f"Training epoch {epoch+1} failed", exc_info=True)
                # Clear memory and try to continue
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                continue
            
            # Validation phase (only every N epochs)
            if config.enable_validation and (epoch + 1) % config.validation_freq == 0:
                try:
                    val_loss, best_sample_pair = validation_epoch(model, val_loader, loss_fn, config)
                    val_losses.append(val_loss)
                except Exception as e:
                    logger.error(f"Validation epoch {epoch+1} failed | Exception: {e}")
                    # Attempt recovery for pin memory errors
                    if "pin memory" in str(e).lower():
                        logger.warning("Pin memory failure - attempting to recover by clearing CUDA cache")
                        torch.cuda.empty_cache()
                        # Try validation once more with cache cleared
                        try:
                            val_loss, best_sample_pair = validation_epoch(model, val_loader, loss_fn, config)
                            logger.info("Validation recovered successfully after pin memory error")
                        except Exception as e2:
                            logger.error(f"Validation retry failed: {e2}")
                            val_loss = float('inf')
                            best_sample_pair = None
                    else:
                        val_loss = float('inf')
                        best_sample_pair = None
                    val_losses.append(val_loss)
            else:
                # Skip validation this epoch
                val_loss = val_losses[-1] if val_losses else float('inf')
                best_sample_pair = None
            
            # Process best sample and compute metrics
            frobenius, fidelity = save_best_sample_images(best_sample_pair, epoch, config)
            if config.print_best_vectors and ((epoch % config.print_every_n_epochs) == 0):
                _log_best_gate_vectors(best_sample_pair, epoch, config)

            # Update best metrics
            if frobenius is not None:
                if best_frob_norm is None or frobenius < best_frob_norm:
                    best_frob_norm = frobenius
                    best_frob_epoch = epoch + 1
            
            if fidelity is not None:
                if fidelity > best_fidelity:
                    best_fidelity = fidelity
                    best_fidelity_epoch = epoch + 1
            
            # Check for improvement
            improved = val_loss < best_val - 1e-12
            if improved:
                best_val = val_loss
                best_epoch = epoch
                rising_count = 0
                no_improve_count = 0
                
                # Save best checkpoint
                metrics = {
                    "best_fidelity": best_fidelity,
                    "best_fidelity_epoch": best_fidelity_epoch,
                    "best_frob_norm": best_frob_norm,
                    "best_frob_epoch": best_frob_epoch
                }
                save_checkpoint(model, optimizer, scaler, epoch, train_losses, val_losses,
                              best_val, best_epoch, config, metrics, "best")
                
                # Calculate improvement properly for first epoch vs previous epochs
                if best_epoch == 0 or len(val_losses) <= 1:
                    # First epoch of fresh training - no previous loss to compare against
                    improvement = 0.0
                    improvement_msg = "first epoch"
                else:
                    # Compare against previous best validation loss 
                    previous_best = min(val_losses[:best_epoch]) if best_epoch > 0 else float('inf')
                    improvement = previous_best - best_val
                    improvement_msg = f"improvement: {improvement:.6f}"
                logger.info(f"🎯 NEW BEST validation loss: {best_val:.6f} ({improvement_msg}) at epoch {epoch+1}!")
                
            else:
                no_improve_count += 1
                if len(val_losses) >= 2 and val_losses[-1] > val_losses[-2] + 1e-12:
                    rising_count += 1
                else:
                    rising_count = 0
            
            # Log epoch results
            monitor.log_epoch_end(train_loss, val_loss, fidelity, frobenius)
            
            # Create summary strings for metrics
            fidelity_str = f"{fidelity:.6f}" if fidelity else "n/a"
            frobenius_str = f"{frobenius:.6e}" if frobenius else "n/a"
            best_fid_str = f"{best_fidelity:.6f} (ep {best_fidelity_epoch})" if best_fidelity_epoch else "n/a"
            best_frob_str = f"{best_frob_norm:.6e} (ep {best_frob_epoch})" if best_frob_epoch else "n/a"
            
            epoch_time = time.time() - epoch_start_time
            best_val_str = f"{best_val:.6f} (ep {best_epoch+1})" if best_epoch >= 0 else "n/a"
            
            logger.info(f"[EPOCH {epoch+1}] Train: {train_loss:.6f} | Val: {val_loss:.6f} (Best: {best_val_str}) | "
                       f"Rising: {rising_count}/{config.rising_patience} | No-improve: {no_improve_count}/{config.no_improve_patience}")
            logger.info(f"[EPOCH {epoch+1}] Fidelity: {fidelity_str} (Best: {best_fid_str}) | "
                       f"Frobenius: {frobenius_str} (Best: {best_frob_str}) | Time: {epoch_time:.1f}s")
            
            # Save last checkpoint
            metrics = {
                "best_fidelity": best_fidelity,
                "best_fidelity_epoch": best_fidelity_epoch,
                "best_frob_norm": best_frob_norm,
                "best_frob_epoch": best_frob_epoch
            }
            save_checkpoint(model, optimizer, scaler, epoch, train_losses, val_losses,
                          best_val, best_epoch, config, metrics, "last")
            
            # Save loss plot
            ensure_dir(config.plots_dir)
            plot_path = os.path.join(config.plots_dir, f"loss_plot_{ts_tag()}.png")
            save_loss_plot(train_losses, val_losses, plot_path)
            
            # Early stopping warnings and check
            if rising_count >= config.rising_patience * 0.75 or no_improve_count >= config.no_improve_patience * 0.75:
                logger.warning(f"⚠️  Approaching early stopping: rising={rising_count}/{config.rising_patience}, "
                              f"no_improve={no_improve_count}/{config.no_improve_patience}")
            
            if rising_count >= config.rising_patience or no_improve_count >= config.no_improve_patience:
                logger.info(f"🛑 Early stopping triggered: rising={rising_count}/{config.rising_patience}, "
                           f"no_improve={no_improve_count}/{config.no_improve_patience}")
                monitor.early_stopping_triggered = True
                break
            
            # Memory cleanup
            if epoch % 5 == 0:
                torch.cuda.empty_cache()
                gc.collect()
    
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        monitor.training_interrupted = True
    except Exception as e:
        logger.error("Training loop failed", exc_info=True)
        monitor.training_interrupted = True
        raise
    
    # Final summary
    training_summary = monitor.get_training_summary()
    logger.info("=" * 50)
    logger.info("TRAINING COMPLETED")
    logger.info("=" * 50)
    logger.info(f"Total training time: {training_summary['total_training_time']:.1f}s")
    logger.info(f"Epochs completed: {training_summary['epochs_completed']}")
    logger.info(f"Best validation loss: {best_val:.6f} (epoch {best_epoch+1})")
    
    if best_fidelity_epoch:
        logger.info(f"Best fidelity: {best_fidelity:.6f} (epoch {best_fidelity_epoch})")
    if best_frob_epoch:
        logger.info(f"Best Frobenius: {best_frob_norm:.6e} (epoch {best_frob_epoch})")
    
    logger.info(f"Max memory usage: {training_summary['max_memory_usage_mb']:.1f} MB")
    
    if training_summary['early_stopping_triggered']:
        logger.info("Training ended due to early stopping")
    elif training_summary['training_interrupted']:
        logger.info("Training was interrupted")
    
    return training_summary

# ------------------------ Testing and Benchmarking ------------------------ #
def run_comprehensive_tests() -> Dict[str, bool]:
    """Run comprehensive test suite for entire training pipeline"""
    logger = get_logger("comprehensive_tests")
    
    logger.info("Running comprehensive test suite...")
    test_results = {}
    
    # Test dataset functionality
    try:
        logger.info("Testing dataset functionality...")
        dataset_results = run_dataset_tests()
        test_results.update(dataset_results)
        logger.info(f"Dataset tests: {sum(dataset_results.values())}/{len(dataset_results)} passed")
    except Exception as e:
        logger.error("Dataset tests failed", exc_info=True)
        test_results["dataset_tests"] = False
    
    # Test configuration validation
    try:
        logger.info("Testing configuration validation...")
        
        # Valid config should work
        valid_config = TrainingConfig(num_qubits=2, batch_size=4, num_epochs=2)
        test_results["valid_config"] = True
        
        # Invalid configs should raise errors
        try:
            TrainingConfig(num_qubits=-1)
            test_results["invalid_config_detection"] = False
        except ValidationError:
            test_results["invalid_config_detection"] = True
            
    except Exception as e:
        logger.error("Configuration tests failed", exc_info=True)
        test_results["config_tests"] = False
    
    # Test model creation
    try:
        logger.info("Testing model creation...")
        config = TrainingConfig(num_qubits=2, batch_size=4)
        device = torch.device("cpu")  # Use CPU for testing
        
        model, optimizer, loss_fn, scheduler, scaler = create_model_and_optimizer(config, device)
        
        # Test forward pass
        dummy_input = torch.randn(2, config.d_state)
        output = model(dummy_input)
        
        assert output.shape == (2, config.train_gates * 4)
        test_results["model_creation"] = True
        
    except Exception as e:
        logger.error("Model creation tests failed", exc_info=True)
        test_results["model_creation"] = False
    
    # Summary
    passed = sum(test_results.values())
    total = len(test_results)
    logger.info(f"Comprehensive tests completed: {passed}/{total} passed")
    
    return test_results

def benchmark_training_components() -> Dict[str, float]:
    """Benchmark key training components"""
    logger = get_logger("benchmark")
    
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, skipping benchmarks")
        return {}
    
    logger.info("Running training component benchmarks...")
    benchmarks = {}
    
    try:
        # Setup
        config = TrainingConfig(num_qubits=3, batch_size=16, mamba_d_model=256)
        device = torch.device("cuda")  # Use first available GPU
        
        # Benchmark model creation
        start = time.time()
        model, optimizer, loss_fn, scheduler, scaler = create_model_and_optimizer(config, device)
        benchmarks["model_creation"] = time.time() - start
        
        # Benchmark forward pass
        dummy_input = torch.randn(16, config.d_state, device=device)
        
        # Warmup
        for _ in range(5):
            _ = model(dummy_input)
        
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            output = model(dummy_input)
        torch.cuda.synchronize()
        benchmarks["forward_pass"] = (time.time() - start) / 100
        
        # Benchmark loss computation
        dummy_targets = torch.randn(16, config.train_gates * 4, device=device)
        dummy_mask = torch.ones(16, config.train_gates * 4, device=device)
        dummy_mask_rows = torch.ones(16, config.train_gates, device=device)
        
        start = time.time()
        for _ in range(100):
            loss, _ = compute_loss_with_penalties(output, dummy_targets, dummy_mask, dummy_mask_rows, loss_fn, config)
        benchmarks["loss_computation"] = (time.time() - start) / 100
        
        for component, time_ms in benchmarks.items():
            logger.info(f"Benchmark {component}: {time_ms*1000:.2f} ms")
        
    except Exception as e:
        logger.error("Benchmarking failed", exc_info=True)
    
    return benchmarks

# ------------------------ Main Training Function ------------------------ #
def main():
    """Main training function with comprehensive error handling"""
    logger = get_logger("main")
    
    try:
        # Initialize configuration
        config = TrainingConfig()
        logger.info(f"Training configuration: {config.num_qubits} qubits, {config.num_epochs} epochs")
        
        # Setup environment
        seed_everything(config.seed, deterministic=config.deterministic_order)
        device = setup_cuda_and_logging(config)
        create_directories(config)
        
        # Run self-test
        run_self_test(config)
        
        # Create dataset and splits
        dataset = load_or_create_dataset(config)
        train_ds, val_ds, test_ds = create_data_splits(dataset, config)
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(train_ds, val_ds, config)
        
        # Create model and optimizer
        model, optimizer, loss_fn, scheduler, scaler = create_model_and_optimizer(config, device)
        
        # Load checkpoint if available - prefer "best" over "last"
        checkpoint_state = load_checkpoint(model, optimizer, scheduler, scaler, config)
        
        # Run training loop
        training_summary = run_training_loop(
            model, train_loader, val_loader, optimizer, loss_fn, 
            scheduler, scaler, config, checkpoint_state
        )
        
        logger.info("Training completed successfully!")
        return training_summary
        
    except Exception as e:
        logger.exception("Training failed")
        raise

if __name__ == "__main__":
    # Run tests if requested
    if os.getenv("RUN_TESTS", "0") == "1":
        test_results = run_comprehensive_tests()
        print(f"Tests completed: {sum(test_results.values())}/{len(test_results)} passed")
    
    # Run benchmarks if requested
    if os.getenv("RUN_BENCHMARKS", "0") == "1":
        benchmark_results = benchmark_training_components()
        print("Benchmarks completed")
    
    # Run main training
    if os.getenv("SKIP_TRAINING", "0") != "1":
        main()